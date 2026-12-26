"""Test resumed core training and independent numerical replay on the short screen."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from shutil import copyfile

import torch
from particle_sliders.execution.session_worker import export_policy, save_checkpoint
from particle_sliders.export_v2 import EXPORT_V2, RAW, export_weights, verify_receipt, write_receipt
from particle_sliders.inference import open_inference
from particle_sliders.response import open_response
from particle_sliders_vibe import file_digest, read_json, write_json
from particle_sliders_vibe.text_backend import TextRecipe
from safetensors import safe_open

from muse_glimmer_sliders import native
from muse_glimmer_sliders.backend import identity

if __package__:
    from . import compare, prepare_refit
else:
    import compare
    import prepare_refit


def fingerprint(tensor):
    if (
        tensor.shape != (1, native.WIDTH)
        or tensor.dtype != torch.float32
        or not torch.isfinite(tensor).all()
    ):
        raise ValueError("Invalid final-token vector")
    return sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def prepare(study, root):
    """Repackage existing teachers using Vibe's frozen refit format."""
    card = read_json(study / "plan.json")
    plan = card["plan"]
    if card["model"] != identity() or plan != read_json(
        Path(__file__).with_name("kvothe.json")
    ):
        raise ValueError("Expected the original Kvothe screen and model")
    reserve = compare.validated_reserve(plan, None, study)
    frozen, pairs, paths = prepare_refit.frozen_cohort(study, plan, reserve)
    # Fix the first saved checkpoint of the second rate pair independently
    # of the eventual style winner. This checks optimizer continuity.
    step = plan["checkpoints"][0]
    ref = read_json(study / "arm-1" / f"step-{step}" / "binding.json")
    if ref["frozen"] != frozen:
        raise ValueError("Vibe and response sessions require identical teachers")
    raw = compare.selected_file(
        study, plan, {"arm": 1, "updates": step, "sha256": ref["sha256"]}
    )
    recipe = dict(
        steps=step, seed=plan["seed"], horizon=plan["horizon"], **plan["rates"][1]
    )
    source = root / "source"
    root.mkdir(parents=True, exist_ok=False)
    # This collection is suitable for frozen training only. It has no
    # adaptive prompt search to resume.
    write_json(
        source / "teachers.json",
        {
            "qualified": pairs,
            "attempts": [read_json(path) for path in paths],
            "binding": {"max_tokens": plan["max_tokens"]},
            "collection": "fixed-panel",
        },
    )
    copyfile(study / "frozen.pt", source / "frozen-targets.pt")
    write_json(
        source / "frozen-source.json",
        {
            "format": "text-vibe-frozen-v1",
            "identity": identity(),
            "vibe": plan["effect"],
            "teachers_sha256": file_digest(source / "teachers.json"),
            "targets_sha256": frozen["sha256"],
        },
    )
    write_json(
        root / "reference.json",
        {
            "raw": str(raw.resolve()),
            "sha256": ref["sha256"],
            "recipe": recipe,
            "prompt": pairs[0]["prompt"],
            "vibe": plan["effect"],
        },
    )


def check_weights(network, ref):
    raw = Path(ref["raw"])
    if file_digest(raw) != ref["sha256"]:
        raise ValueError("Reference Vibe checkpoint changed")
    with safe_open(raw, framework="pt", device="cpu") as weights:
        if not network or set(weights.keys()) != set(network):
            raise ValueError("Different adapter tensors")
        for name, tensor in network.items():
            original = weights.get_tensor(name)
            if original.dtype != tensor.dtype or not torch.equal(
                original, tensor.cpu()
            ):
                raise ValueError(f"Different resumed tensor {name}")
    return len(network)


def control(snapshot, root):
    """Run the original Vibe trainer with a deterministic backward pass."""
    if (root / "step-one.pt").exists() or (root / "control.json").exists():
        raise ValueError("Select a new directory before changing the reference")
    ref = read_json(root / "reference.json")
    if file_digest(Path(ref["raw"])) != ref["sha256"]:
        raise ValueError("Reference Vibe checkpoint changed")
    rows = native._rows({"frozen_source": root / "source", "vibe": ref["vibe"]})
    raw = root / "control" / "vibe.safetensors"
    raw.parent.mkdir(exist_ok=True)
    with native.text_host(native.MODEL, snapshot) as host:
        compare.fit(
            host,
            rows,
            raw,
            progress=lambda step, total: compare.log("control", step, total),
            **ref["recipe"],
        )
    write_json(
        root / "control.json",
        {
            "reference_sha256": file_digest(root / "reference.json"),
            "sha256": file_digest(raw),
        },
    )


def train(snapshot, root, resume):
    ref = read_json(root / "reference.json")
    controlled = (root / "control.json").exists()
    if controlled:
        record = read_json(root / "control.json")
        if file_digest(root / "reference.json") != record["reference_sha256"]:
            raise ValueError("The original study reference changed")
        ref.update(raw=root / "control" / "vibe.safetensors", sha256=record["sha256"])
    recipe = TextRecipe(**ref["recipe"])
    config = native.response_config(
        snapshot,
        root / "source",
        cohort="kvothe-resume",
        vibe=ref["vibe"],
        recipe=recipe,
    )
    checkpoint = root / "step-one.pt"
    export = root / "response.pt"
    # An exact replay of an older Vibe control must retain its original weights.
    with safe_open(ref["raw"], framework="pt", device="cpu") as source:
        policy = json.loads(source.metadata()["text_vibe"]).get("export_policy", RAW)
    if policy == EXPORT_V2:
        verify_receipt(ref["raw"])
    if not resume:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        off = fingerprint(native._rows(config.options)[0].neutral)
        with open_response(config) as run:
            if any(
                fingerprint(run.evaluate(index=0, strength=w)) != off for w in (0, 1)
            ):
                raise ValueError("Initial response differs from the frozen control")
            run.step()
            save_checkpoint(run, checkpoint, policy)
            first = fingerprint(run.evaluate(index=0, strength=1))
            if first == off:
                raise ValueError("First update did not change the response")
            write_json(
                root / "first.json",
                {"off": off, "first": first, "raw_sha256": ref["sha256"]},
            )
        return
    previous = read_json(root / "first.json")
    if previous["raw_sha256"] != ref["sha256"] or export_policy(None, checkpoint) != policy:
        raise ValueError("The chosen Vibe control changed after the first step")
    with open_response(config, resume=checkpoint) as run:
        if (
            run.game.completed_steps != 1
            or fingerprint(run.evaluate(index=0, strength=1)) != previous["first"]
        ):
            raise ValueError("Checkpoint did not restore the first update")
        run.train(
            stop_after=recipe.steps, on_step=lambda m: compare.log("step", m["step"])
        )
        record = save_checkpoint(run, root / "training.pt", policy)
        with export_weights(run.game, policy=policy, groups=run.binding.export_groups,
                            observation=run.binding.observation) as correction:
            on = fingerprint(run.evaluate(index=0, strength=1))
            packet = run.export_inference(export)
        if policy == EXPORT_V2:
            write_receipt(export, dict(correction, training_sha256=record["sha256"]))
            verify_receipt(export)
        if packet["origin"]["completed_steps"] != recipe.steps or on == previous["off"]:
            raise ValueError("Unchanged or incomplete response export")
        measured = check_weights(packet["network"], ref)
        write_json(
            root / "resumed.json",
            {
                "prompt": ref["prompt"],
                "on": on,
                "off": previous["off"],
                "raw_sha256": ref["sha256"],
                "export_sha256": file_digest(export),
                "matching_tensors": measured,
                "updates": recipe.steps,
                "deterministic_control": controlled,
            },
        )
        compare.log("Matched Vibe RAW tensors", measured)


def replay(snapshot, root):
    # Only these two files are needed. No reference weights or teacher data.
    expected = read_json(root / "resumed.json")
    export = root / "response.pt"
    if file_digest(export) != expected["export_sha256"]:
        raise ValueError("Standalone response export changed")
    prompt = expected.pop("prompt")
    with open_inference(
        export,
        options=native.runtime(snapshot),
        operation="response",
        native_request={"prompt": prompt},
    ) as reader:
        for weight, key in [(0, "off"), (1, "on")]:
            if (
                fingerprint(reader.response(prompt=prompt, strength=weight))
                != expected[key]
            ):
                raise ValueError(f"Standalone response mismatch at {weight}")
    write_json(root / "proof.json", dict(expected, replay=True))
    compare.log("Matched both numerical responses")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=["prepare", "control", "first", "resume", "replay"]
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--study", type=Path)
    parser.add_argument("--snapshot", type=Path)
    a = parser.parse_args()
    if a.phase == "prepare":
        if not a.study:
            parser.error("prepare requires --study")
        prepare(a.study, a.out)
        return
    if not a.snapshot:
        parser.error("GPU phases require --snapshot")
    deterministic = (
        read_json(a.out / "resumed.json").get("deterministic_control", False)
        if a.phase == "replay"
        else a.phase == "control" or (a.out / "control.json").exists()
    )
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if a.phase == "control":
        control(a.snapshot, a.out)
    elif a.phase == "replay":
        replay(a.snapshot, a.out)
    else:
        train(a.snapshot, a.out, a.phase == "resume")


if __name__ == "__main__":
    main()
