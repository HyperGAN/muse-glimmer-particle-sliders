"""Exercise the installed plugin with a small, randomly initialized Glimmer."""

from importlib.metadata import entry_points

import pytest
import torch
from particle_sliders_vibe.text_backend import text_backend
from particle_sliders_vibe.text_model import fit, freeze_rows, text_recipe
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from muse_glimmer_sliders import MODEL, main
from muse_glimmer_sliders.backend import BACKEND, TARGETS, MuseGlimmer, identity


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.options = kwargs
        return messages[0]["content"] + "<|start|>assistant"

    def __call__(self, text, *, add_special_tokens, return_tensors):
        assert not add_special_tokens and return_tensors == "pt"
        self.prefix = text
        return {"input_ids": torch.tensor([[ord(c) % 90 + 3 for c in text]])}


@pytest.fixture
def tiny():
    torch.manual_seed(123)
    config = MuseGlimmerConfig(
        text_config={
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "hidden_size": 32,
            "intermediate_size": 64,
            "vocab_size": 96,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0.0],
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


def test_hidden_head_matches_native_forward(tiny):
    ids = tiny.encode("A small test.")
    with torch.no_grad():
        native = tiny.model(
            input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False
        )
        expected = native.logits[:, -1, :]
        observed = tiny.next_token_logits(tiny.response(ids))
    torch.testing.assert_close(observed, expected)


def test_stock_fit_reload_and_zero(tiny, tmp_path):
    pairs = [
        {
            "prompt": prompt,
            "cue": "Sing",
            "neutral": {"tokens": [4, 6, 2]},
            "positive": {"tokens": [7, 5, 2]},
        }
        for prompt in ("North", "South")
    ]
    rows = freeze_rows(tiny, pairs)
    ids = tiny.encode("West")
    off = tiny.response(ids).detach()
    path = tmp_path / "slider.safetensors"
    meta = fit(tiny, rows, path, steps=2, horizon=8)
    assert meta["weights"] == "raw" and meta["updates"] == 2
    assert meta["formulation"] == "particle-joint2-r16-v1"
    assert meta["particlegan"] == "0.18.1"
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
