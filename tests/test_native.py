"""Run the actual response lifecycle and installed entry points on a tiny tower."""

from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from particle_sliders.execution.session_worker import deliver_native, save_checkpoint
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from particle_sliders.inference import inference_backend, open_inference, read_inference
from particle_sliders.lifecycle import UnsupportedOperation
from particle_sliders.response import open_response, response_backend
from particle_sliders_vibe import file_digest, write_json
from particle_sliders_vibe.text_model import fit, freeze_rows
from safetensors.torch import load_file

from muse_glimmer_sliders import MODEL, delivery, native
from muse_glimmer_sliders.backend import BACKEND, TARGETS


def test_response_registration():
    assert response_backend(MODEL) is delivery.RESPONSE
    assert inference_backend(MODEL) is native.INFERENCE
    assert native.CAPS.response_shape == (1, 6656)
    assert native.CAPS.penalty_input_domain == "continuous"
    with pytest.raises(UnsupportedOperation):
        native.CAPS.check("render")
    with pytest.raises(UnsupportedOperation):
        native.CAPS.check("response", strength=3)
    with pytest.raises(ValueError, match="runtime options"):
        native.validate({})


@pytest.fixture
def cpu_runtime(tmp_path, tiny, monkeypatch):
    @contextmanager
    def local(name, snapshot):
        assert name == MODEL and Path(snapshot) == tmp_path
        try:
            yield tiny
        finally:
            tiny.mixer.close()

    caps = replace(native.CAPS, response_shape=(1, 32), base_precisions=("float32",))
    monkeypatch.setattr(delivery, "RESPONSE", replace(delivery.RESPONSE, capabilities=caps))
    for name, value in {
        "WIDTH": 32,
        "VOCAB": 96,
        "DEVICE": "cpu",
        "PRECISION": "float32",
        "TARGETS": TARGETS[:8],
        "identity": lambda: tiny.identity,
        "text_host": local,
        "verify_snapshot": lambda p: None,
        "RESPONSE": replace(native.RESPONSE, capabilities=caps),
        "INFERENCE": replace(native.INFERENCE, capabilities=caps),
    }.items():
        monkeypatch.setattr(native, name, value)
    pairs = [
        {
            "prompt": f"Task {i}",
            "cue": "Make it musical",
            "neutral": {"tokens": [7, 3, 2], "finish_reason": "stop"},
            "positive": {"tokens": [9, 5, 2], "finish_reason": "stop"},
        }
        for i in range(16)
    ]
    rows = freeze_rows(tiny, pairs)
    root = tmp_path / "source"
    root.mkdir()
    write_json(
        root / "teachers.json", {"qualified": pairs, "binding": {"max_tokens": 4096}}
    )
    torch.save([asdict(row) for row in rows], root / "frozen-targets.pt")
    write_json(
        root / "frozen-source.json",
        {
            "identity": tiny.identity,
            "vibe": "music",
            "format": "text-vibe-frozen-v1",
            "teachers_sha256": file_digest(root / "teachers.json"),
            "targets_sha256": file_digest(root / "frozen-targets.pt"),
        },
    )
    recipe = replace(BACKEND.recipe, steps=2, horizon=8)
    config = native.response_config(
        tmp_path, root, cohort="test", vibe="music", recipe=recipe
    )
    return tiny, config, rows, recipe


def test_graded_intermediate_teacher_matches_an_independent_endpoint(cpu_runtime, tmp_path):
    from research import compare

    host, _, rows, recipe = cpu_runtime
    plan = {"steps": 2, "checkpoints": [1, 2]}
    write_json(tmp_path / "delivery.json", {"policy": EXPORT_V2, "checkpoints": plan["checkpoints"]})

    def grade(step):
        if step == 1:
            compare.deliver_checkpoint(host, rows, tmp_path, step)

    fit(host, rows, tmp_path / "trained.safetensors", check_output=grade, **asdict(recipe))
    host.mixer.close()
    for step in plan["checkpoints"]:
        delivered = compare.candidate_file(tmp_path, plan, step)
        path = tmp_path / f"independent-{step}.safetensors"
        fit(host, rows, path, **asdict(replace(recipe, steps=step)))
        host.mixer.close()
        reference = load_file(path)
        assert all(torch.equal(reference[name], value) for name, value in load_file(delivered).items())
    (tmp_path / "raw-1.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="different training checkpoint"):
        compare.candidate_file(tmp_path, plan, 1)


def test_response_resume_and_standalone_inference(cpu_runtime, tmp_path, monkeypatch):
    host, config, rows, recipe = cpu_runtime
    checkpoint = tmp_path / "step-1.pt"
    export = tmp_path / "raw.pt"
    with open_response(config) as session:
        assert torch.equal(session.evaluate(strength=0), rows[0].neutral)
        session.step()
        session.checkpoint(checkpoint)
        session.train(stop_after=recipe.steps)
        expected = session.evaluate(strength=1)
        assert not torch.equal(expected, rows[0].neutral)
    assert not host.mixer.handles
    with open_response(config, resume=checkpoint) as resumed:
        resumed.step()
        assert torch.equal(expected, resumed.evaluate(strength=1))
        with pytest.raises(ValueError, match="row"):
            resumed.evaluate(split="missing")
        final = tmp_path / "training.pt"
        record = save_checkpoint(resumed, final, EXPORT_V2)
        deliver_native(resumed, export, checkpoint=final, policy=EXPORT_V2)
        assert verify_receipt(export)["training_sha256"] == record["sha256"]
        assert torch.equal(expected, resumed.evaluate(strength=1))
    packet = read_inference(export)
    assert packet["origin"]["completed_steps"] == 2
    assert str(tmp_path) not in str(packet["specification"])
    assert not host.tower.is_gradient_checkpointing
    # The separate core entry point must follow the same updates as Vibe.
    observed = {}

    @torch.no_grad()
    def sample(step):
        observed[step] = host.response(rows[0].row.neutral).clone()

    fit(host, rows, tmp_path / "vibe.safetensors", steps=2, horizon=8, check_output=sample)
    expected = observed[2]
    expected_weights = load_file(tmp_path / "vibe.safetensors")
    assert expected_weights.keys() == packet["network"].keys()
    assert all(
        torch.equal(value, packet["network"][name])
        for name, value in expected_weights.items()
    )
    host.mixer.close()
    # Prove inference needs neither a training game nor the frozen teachers.
    monkeypatch.setattr(native, "Joint2Game", None)
    monkeypatch.setattr(native, "load_frozen", None)
    opts = native.runtime(tmp_path)
    with pytest.raises(ValueError, match="runtime options"):
        open_inference(export, operation="response", options={**opts, "vibe": "music"})
    with open_inference(export, options=opts, operation="response") as reader:
        assert torch.equal(
            reader.response(prompt="Task 0", strength=0), rows[0].neutral
        )
        assert torch.equal(reader.response(prompt="Task 0", strength=1), expected)
        with pytest.raises(ValueError, match="prompt"):
            reader.response(prompt=" ")
        with pytest.raises(UnsupportedOperation):
            reader.train()
    assert not host.mixer.handles


def test_invalid_frozen_source_rejected_before_acquiring_device(
    cpu_runtime, monkeypatch
):
    host, config, _, _ = cpu_runtime
    monkeypatch.setattr(native, "text_host", None)
    root = Path(config.options["frozen_source"])
    (root / "teachers.json").write_text("{}")
    with pytest.raises(ValueError, match="source hash"):
        open_response(config)
    assert not host.mixer.handles


@pytest.mark.parametrize("fresh_control", [False, True])
def test_replay_study_needs_only_the_export_and_saved_vectors(
    cpu_runtime, tmp_path, fresh_control
):
    from particle_sliders_vibe import read_json

    from research import check_response

    host, _, rows, recipe = cpu_runtime
    raw = tmp_path / "vibe.safetensors"
    fit(host, rows, raw, **asdict(recipe))
    host.mixer.close()
    ref = {
        "recipe": asdict(recipe),
        "raw": str(raw),
        "sha256": file_digest(raw),
        "vibe": "music",
        "prompt": "Task 0",
    }
    write_json(tmp_path / "reference.json", ref)
    if fresh_control:
        check_response.control(tmp_path, tmp_path)
        with pytest.raises(ValueError, match="new directory"):
            check_response.control(tmp_path, tmp_path)
        write_json(tmp_path / "reference.json", {**ref, "vibe": "different"})
        with pytest.raises(ValueError, match="study reference"):
            check_response.train(tmp_path, tmp_path, False)
        write_json(tmp_path / "reference.json", ref)
    check_response.train(tmp_path, tmp_path, False)
    check_response.train(tmp_path, tmp_path, True)
    weights = load_file(raw)
    with pytest.raises(ValueError, match="Different resumed tensor"):
        key = next(iter(weights))
        check_response.check_weights({**weights, key: weights[key] + 1}, ref)
    raw.unlink()
    with pytest.raises(FileNotFoundError):
        check_response.check_weights(weights, ref)
    isolated = tmp_path / "reader"
    isolated.mkdir()
    for name in ("resumed.json", "response.pt"):
        (tmp_path / name).rename(isolated / name)
    check_response.replay(tmp_path, isolated)
    proof = read_json(isolated / "proof.json")
    assert proof["deterministic_control"] is fresh_control
    assert proof["matching_tensors"] == len(weights)
    assert proof["on"] != proof["off"] and proof["replay"]
    (isolated / "response.pt").write_bytes(b"altered")
    with pytest.raises(ValueError, match="export changed"):
        check_response.replay(tmp_path, isolated)
