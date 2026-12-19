"""Exercise the installed plugin with a small, randomly initialized Glimmer."""

from importlib.metadata import entry_points, version

import pytest
import torch
from particle_slider_merging.task import merge
from particle_sliders.calibration import calibrate, stamp
from particle_sliders_vibe.text_backend import text_backend
from particle_sliders_vibe.text_model import TextModel, fit, freeze_rows, text_recipe
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from muse_glimmer_sliders import MODEL, main
from muse_glimmer_sliders.backend import BACKEND, TARGETS, MuseGlimmer, identity


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2
    all_special_ids = (0, 1, 2, 91, 92, 93)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        assert text == "<|eom|><|start|>assistant to=user<|message|>"
        return [91, 92, 8, 9, 93]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.options = kwargs
        return messages[0]["content"] + "<|start|>assistant"

    def __call__(self, text, *, add_special_tokens, return_tensors):
        assert not add_special_tokens and return_tensors == "pt"
        self.prefix = text
        return {"input_ids": torch.tensor([[ord(c) % 90 + 3 for c in text]])}


@pytest.fixture
def tiny(request):
    torch.manual_seed(123)
    layers = getattr(request, "param", 2)
    config = MuseGlimmerConfig(
        text_config={
            "num_hidden_layers": layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "hidden_size": 32,
            "intermediate_size": 64,
            "vocab_size": 96,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "layer_types": ["sliding_attention", "full_attention"] * (layers // 2),
            "layer_rope_theta": [500000.0, 0.0] * (layers // 2),
        },
        vision_config={
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
        },
        projector_hidden_size=32,
        out_hidden_size=32,
    )
    model = MuseGlimmerForConditionalGeneration(config)
    host = MuseGlimmer(
        model,
        Tokenizer(),
        model.model.language_model,
        dict(identity(), revision="fixture"),
    )
    yield host
    host.mixer.close()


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
            "neutral": {"tokens": [4, 6, 2]},
            "positive": {"tokens": [7, 5, 2]},
        }
        for prompt in ("North", "South")
    ]
    return freeze_rows(tiny, pairs)


def test_stock_fit_reload_and_zero(tiny, tmp_path):
    rows = teaching_rows(tiny)
    ids = tiny.encode("West")
    off = tiny.response(ids).detach()
    path = tmp_path / "slider.safetensors"
    meta = fit(tiny, rows, path, steps=2, horizon=8)
    assert meta["weights"] == "raw" and meta["updates"] == 2
    assert meta["formulation"] == "particle-joint2-r16-v1"
    assert (
        meta["particlegan"]
        == version("particlegan")
        == version("particle-sliders-core")
    )
    assert (meta["particlegan"], meta["preset"]) in {
        ("0.18.1", "unified_v20"),
        ("0.19.0", "unified_v21"),
    }
    assert meta["targets"] == list(TARGETS[:8])
    assert not any(p.requires_grad for p in tiny.model.parameters())
    with tiny.mixer.scales({"training": 1.0}):
        on = tiny.response(ids).detach()
    assert torch.isfinite(on).all() and not torch.equal(on, off)
    tiny.mixer.close()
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
