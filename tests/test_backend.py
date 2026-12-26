"""Exercise the installed plugin with a small, randomly initialized Glimmer."""

import json
from importlib.metadata import entry_points, version

import pytest
import torch
from particle_slider_merging.task import merge
from particle_sliders.calibration import calibrate, stamp
from particle_sliders_vibe.text_backend import text_backend
from particle_sliders_vibe.text_model import TextModel, fit, freeze_rows, text_recipe
from safetensors.torch import load_file, save_file

from muse_glimmer_sliders import MODEL, main
from muse_glimmer_sliders.backend import BACKEND, TARGETS, gpu_limits


def test_bounded_profile_caps_memory_without_changing_host_limits():
    standard = gpu_limits("standard")
    bounded = gpu_limits("bounded")
    assert (standard.min_gpu_gib, standard.max_gpu_gib) == (26, 35)
    assert bounded.min_gpu_gib == bounded.max_gpu_gib == 23
    assert bounded.max_rss_gib == standard.max_rss_gib == 78
    assert bounded.load_headroom_gib == standard.load_headroom_gib == 18
    for value in ("", "unbounded", "23", "private value"):
        with pytest.raises(ValueError, match="standard or bounded") as error:
            gpu_limits(value)
        assert "private value" not in str(error.value)


def test_discovery_and_cli():
    assert text_backend(MODEL) is BACKEND
    assert text_recipe(MODEL) == BACKEND.recipe
    assert len(set(TARGETS)) == 208
    assert TARGETS[0] == "layers.0.self_attn.q_proj"
    assert TARGETS[-1] == "layers.51.self_attn.o_proj"
    assert TARGETS == BACKEND.formulation_targets
    (entry,) = entry_points(group="particle_sliders.merge_backends", name=MODEL)
    assert callable(entry.load())
    with pytest.raises(SystemExit) as result:
        main(["--help"])
    assert result.value.code == 0


def test_answer_channel_and_budget(tiny):
    tiny.encode("a task", "a cue")
    assert tiny.tokenizer.messages == [{"role": "user", "content": "a cue\n\na task"}]
    assert tiny.tokenizer.options == {
        "tokenize": False,
        "add_generation_prompt": True,
        "reasoning_effort": "low",
        "current_date": "2026-12-18",
    }
    assert tiny.tokenizer.prefix.endswith("<|start|>assistant to=user<|message|>")
    with pytest.raises(ValueError, match="2048"):
        tiny.encode("x" * 2049)


@pytest.mark.parametrize(
    ("tokens", "answer"),
    [
        ([65, 2], "A"),
        ([66, 91, 92, 8, 9, 93, 65, 2], "A"),
        ([66, 91, 92, 8, 10, 93, 67, 91, 92, 8, 9, 93, 65, 2], "A"),
        ([66, 91, 92, 8, 10, 93, 67, 2], ""),
        ([66, 91, 92, 8, 9, 93, 65, 91, 2], ""),
        ([66, 91, 92, 8, 9, 93, 2], ""),
        ([66, 91, 92, 8], ""),
        ([65, 66], ""),
        ([66, 91, 92, 8, 9, 93, 65], ""),
        ([], ""),
    ],
)
def test_only_final_user_message_is_visible(tiny, monkeypatch, tokens, answer):
    def generate(*_args, **_kwargs):
        return {"tokens": tokens.copy(), "text": "A" if len(tokens) == 2 else "joined"}

    monkeypatch.setattr(TextModel, "reply", generate)
    assert tiny.reply("Hello") == {"tokens": tokens, "text": answer}


def test_truncation_keeps_the_stop_reason_and_no_partial_answer(tiny, monkeypatch):
    monkeypatch.setattr(
        TextModel,
        "reply",
        lambda *_args, **_kwargs: {
            "tokens": [65, 66],
            "finish_reason": "length",
            "text": "AB",
        },
    )
    assert tiny.reply("answer") == {
        "tokens": [65, 66],
        "finish_reason": "length",
        "text": "",
    }


def test_training_skips_truncated_candidates_before_judging(tiny, tmp_path):
    from unittest.mock import Mock

    from particle_sliders_vibe import text_workflow as flow

    capped = {"tokens": [65] * 4096, "text": "", "finish_reason": "length"}
    judge = flow.TextJudge(tmp_path, "a musician")
    judge.reader = Mock()
    saved, score, reason = flow.measured_reply(
        tiny, judge, "A story", saved_reply=capped
    )
    assert saved == capped and score is None and "token limit" in reason
    with pytest.raises(ValueError, match="token limit"):
        judge.measure("A story", capped)
    judge.reader.decide.assert_not_called()


def test_calibration_resumes_after_a_capped_muse_strength(tiny, tmp_path):
    from unittest.mock import Mock

    from particle_sliders_vibe import text_workflow as flow

    # An earlier worker could already have stored this reply before failing.
    path = tmp_path / "0.json"
    capped = {"tokens": [65] * 4096, "text": "", "finish_reason": "length"}
    request = {"prompt": "Tell me something", "alpha": 4.5, "schedule": "constant"}
    flow.write_json(path, {"request": request, "reply": capped, "score": None})
    control = {"text": "Done", "tokens": [2], "finish_reason": "stop"}
    controls = [(control, {"effect": 0, "broken": 0})]
    tiny.reply = Mock(side_effect=AssertionError("Must reuse the cached tokens"))
    judge = Mock()
    result = flow.compare(
        tiny, judge, [request["prompt"]], controls, 4.5, "constant", evidence=tmp_path
    )
    assert not result["intact"] and result["gain"] is None
    assert result["pairs"][0]["on_score"] is None
    judge.measure.assert_not_called()
    with pytest.raises(ValueError, match="token limit"):
        flow.compare(
            tiny,
            judge,
            [request["prompt"]],
            controls,
            4.5,
            "constant",
            evidence=tmp_path,
            sealed=True,
        )


def test_hidden_head_matches_native_forward(tiny):
    ids = tiny.encode("A small test.")
    with torch.no_grad():
        native = tiny.model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        )
        expected = native.logits[:, -1, :]
        observed = tiny.next_token_logits(tiny.response(ids))
    torch.testing.assert_close(observed, expected)


def teaching_rows(tiny):
    pairs = [
        {
            "prompt": prompt,
            "cue": "Sing",
            "neutral": {"tokens": [4, 6, 2], "finish_reason": "stop"},
            "positive": {"tokens": [7, 5, 2], "finish_reason": "stop"},
        }
        for prompt in ("North", "South")
    ]
    return freeze_rows(tiny, pairs)


def test_joint2_training_uses_the_matched_continuous_game(tiny, tmp_path, monkeypatch):
    """Observe the tensors consumed by the installed loss during a real update."""
    from particle_sliders.joint2 import JointComparatorCritic
    from particle_sliders.joint2_game import Joint2Game

    rows = teaching_rows(tiny)
    step = Joint2Game.step
    seen = []

    def audited_step(game):
        assert isinstance(game.critic, JointComparatorCritic)
        assert game.signature["penalty_input_domain"] == "continuous"
        assert game.loss.record is game.opt_d.record
        assert game.loss.conditional_fibre == "slack" and game.loss.cond_ot_weight > 0
        assert game.loss.t1c.weight > 0
        assert game.recipe.optimizer_family == game.recipe.name + "_equil"
        resolve = game.loss._resolve_pair_parts

        def capture(*args, **kwargs):
            parts = resolve(*args, **kwargs)
            _, _, _, _, record, continuous, fake, real, captured = parts
            assert captured and continuous and record is game.opt_d.record
            seen.append((fake, real))
            return parts

        monkeypatch.setattr(game.loss, "_resolve_pair_parts", capture)
        result = step(game)
        assert len(seen) == 2
        for (phase, offset), (fake, real) in zip((("d", 20), ("g", 40)), seen):
            batch = [rows[i] for i in result[phase + "_rows"]]
            target = torch.cat([r.target for r in batch])
            neutral = torch.cat([r.neutral for r in batch])
            condition = torch.cat((target, neutral), dim=1)
            rng = torch.Generator().manual_seed(7 + offset)
            noise = torch.randn(target.shape, generator=rng) * 0.15
            # Zero-initialized up projections make the first candidate neutral.
            # The critic adds the target back to these residual coordinates.
            assert torch.equal(real[0], noise)
            assert torch.equal(fake[0], noise + (neutral - target))
            assert torch.equal(real[1], condition) and torch.equal(fake[1], condition)
            assert fake[0].requires_grad == (phase == "g")
            assert not any(x.requires_grad for x in (*real, fake[1]))
        return result

    monkeypatch.setattr(Joint2Game, "step", audited_step)
    fit(tiny, rows, tmp_path / "slider.safetensors", steps=1, horizon=1024, seed=7)
    assert len(seen) == 2


def test_stock_fit_reload_and_zero(tiny, tmp_path):
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt

    rows = teaching_rows(tiny)
    ids = tiny.encode("West")
    off = tiny.response(ids).detach()
    path = tmp_path / "slider.safetensors"
    observed = {}

    @torch.no_grad()
    def sample(step):
        observed[step] = tiny.response(ids).clone()

    meta = fit(tiny, rows, path, steps=2, horizon=8, check_output=sample)
    assert meta["export_policy"] == verify_receipt(path)["policy"] == EXPORT_V2
    assert meta["weights"] == "raw" and meta["updates"] == 2
    assert meta["formulation"] == "particle-joint2-r16-v1"
    assert (
        meta["particlegan"]
        == version("particlegan")
        == version("particle-sliders-core")
    )
    assert (meta["particlegan"], meta["preset"]) == ("0.20.1", "unified_v22")
    assert meta["geometry"]["preset"] == meta["preset"]
    assert meta["geometry"]["rank"] == 16
    assert meta["geometry"]["critic"] == "joint2"
    assert meta["geometry"]["shared_net"]
    assert meta["geometry"]["shared_cloud"]
    assert meta["engine"]["pg_version"] == meta["particlegan"]
    assert meta["ema_decay"] is None
    assert meta["targets"] == list(TARGETS[:8])
    assert not any(p.requires_grad for p in tiny.model.parameters())
    on = observed[2]
    assert torch.isfinite(on).all() and not torch.equal(on, off)
    tiny.mixer.close()
    invalid = tmp_path / "mislabeled.safetensors"
    save_file(
        load_file(path),
        invalid,
        metadata={"text_vibe": json.dumps({**meta, "preset": "wrong"})},
    )
    with pytest.raises(ValueError, match="Incompatible"):
        tiny.load_adapter("test", invalid, calibrated=False)
    assert not tiny.mixer.adapters
    tiny.identity["model"] = "glimmer"
    with pytest.raises(ValueError, match="Incompatible"):
        tiny.load_adapter("test", path, calibrated=False)
    assert not tiny.mixer.adapters
    tiny.identity["model"] = MODEL
    tiny.load_adapter("test", path, calibrated=False)
    with tiny.mixer.scales({"test": 0}):
        assert torch.equal(tiny.response(ids), off)
    with tiny.mixer.scales({"test": 1.0}):
        assert torch.equal(tiny.response(ids), on)


@pytest.mark.parametrize("tiny", [52], indirect=True)
def test_signed_merge_replays_each_calibrated_source_once(tiny, tmp_path):
    # Use the full projection layout on a narrow tower so the installed
    # provider applies the same admission checks used on 30B adapters.
    paths = []
    rows = teaching_rows(tiny)
    for seed, dose in [(7, 0.5), (8, 1.5)]:
        raw = tmp_path / f"{seed}.safetensors"
        fit(tiny, rows, raw, steps=1, horizon=8, seed=seed)
        tiny.mixer.close()
        dest = tmp_path / f"export-{seed}.safetensors"
        stamp(raw, dest, calibrate(dose, method="fixture"))
        paths.append(dest)

    output = tmp_path / "merged.safetensors"
    receipt = merge(MODEL, [(paths[0], 1.0), (paths[1], -0.25)], output)
    assert receipt["scores"]["projections"] == 208
    assert receipt["scores"]["ensemble_retention"] >= 0.999999
    ids = tiny.encode("East")
    off = tiny.response(ids).detach()
    tiny.load_adapter("a", paths[0])
    tiny.load_adapter("b", paths[1])
    with tiny.mixer.scales({"a": 0.5, "b": -0.375}):
        expected = tiny.response(ids).detach()
    assert not torch.equal(expected, off)
    tiny.mixer.close()
    tiny.load_adapter("ab", output)
    with tiny.mixer.scales({"ab": 1.0}):
        torch.testing.assert_close(tiny.response(ids), expected, atol=2e-5, rtol=2e-5)
    with tiny.mixer.scales({"ab": 0.0}):
        assert torch.equal(tiny.response(ids), off)


@pytest.mark.parametrize(
    "generator,critic", [(0.00075, 0.009), (0.0005, 0.009), (0.00075, 0.0045)]
)
def test_frozen_first_loss_matches_live_fit(
    tiny, tmp_path, monkeypatch, generator, critic
):
    from dataclasses import asdict

    from research import first_loss

    rows = teaching_rows(tiny)
    meta = fit(
        tiny,
        rows,
        tmp_path / "trained.safetensors",
        steps=1,
        horizon=1024,
        generator_lr=generator,
        critic_lr=critic,
        seed=7,
    )
    first = json.loads((tmp_path / "metrics.jsonl").read_text().splitlines()[1])
    # Use the same toy geometry and identity. Only the first fit invokes the LLM.
    monkeypatch.setattr(first_loss, "TARGETS", meta["targets"])
    monkeypatch.setattr(first_loss, "WIDTH", rows[0].target.shape[1])
    monkeypatch.setattr(first_loss, "ProjectionLayout", lambda: tiny.tower)
    monkeypatch.setattr(first_loss, "identity", lambda: tiny.identity)
    frozen = [asdict(r) for r in rows]
    report = first_loss.replay(meta, frozen, first)
    assert report["constant_schedule_steps"] == 1024
    assert report["rates"] == {"g": generator, "d": critic, "particle": 0.03}
    assert report["gradient_norm"] > 0 and report["conditional_gradient_norm"] > 0
    assert report["pair"] + report["conditional"] == pytest.approx(first["g_adv"])
    with pytest.raises(ValueError, match="row draw"):
        first_loss.batch(frozen, 7, {**first, "g_rows": []}, "g")
    with pytest.raises(ValueError, match="trace"):
        first_loss.compare(first, {"g_loss": torch.tensor(report["pair"])})
