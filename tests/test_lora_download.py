from copy import deepcopy

import pytest
from safetensors.torch import save_file

from research import check_lora


def example(tmp_path, gain=0.5):
    def answer(s):
        return {"text": s, "finish_reason": "stop", "tokens": [7, 2]}

    source = {
        "prompt": "Choose a tune",
        "off": answer("control"),
        "on": answer("native"),
        "off_score": {"broken": 0, "effect": 0.25},
        "on_score": {"broken": 0, "effect": 0.75},
        "intact": True,
        "gain": 0.5,
    }
    trial = {
        "prompt": source["prompt"],
        "on": answer("LoRA"),
        "on_score": {"broken": 0, "effect": 0.25 + gain},
        "source_gain": 0.5,
        "intact": True,
        "gain": gain,
    }
    for role, text in (("off", "control"), ("particle", "native"), ("regular", "LoRA")):
        (tmp_path / f"comparison-0-{role}.txt").write_bytes(
            f"Choose a tune\n\n{text}\n".encode()
        )
    return (
        {"pairs": [source], "gain": 0.5, "intact": True},
        {
            "pairs": [trial],
            "gain": gain,
            "source_gain": 0.5,
            "intact": True,
            "passed": True,
            "tolerance": 0.25,
        },
    )


def test_recheck_delivered_previews_and_gain_at_tolerance(tmp_path):
    ranking, acceptance = example(tmp_path, 0.375)
    result = check_lora.compare(tmp_path, ranking, acceptance)
    assert result == {"comparisons": 1, "native_gain": 0.5, "regular_gain": 0.375}
    (tmp_path / "comparison-0-regular.txt").write_bytes(b"Choose a tune\n\nLoRA")
    with pytest.raises(ValueError, match="regular preview"):
        check_lora.compare(tmp_path, ranking, acceptance)


def test_conversion_cannot_substitute_the_control_or_trust_a_pass_flag(tmp_path):
    ranking, acceptance = example(tmp_path, 0.25)
    with pytest.raises(ValueError, match="gain test"):
        check_lora.compare(tmp_path, ranking, acceptance)
    ranking["pairs"][0]["off_score"]["effect"] = 0.125
    with pytest.raises(ValueError, match="pair gains"):
        check_lora.compare(tmp_path, ranking, acceptance)
    broken = deepcopy(acceptance)
    broken["pairs"][0]["on"]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="Incomplete"):
        check_lora.compare(tmp_path, ranking, broken)


def test_verify_projection_directions_and_precision(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(check_lora, "TARGETS", ("layers.0.self_attn.k_proj",))
    name = "model.language_model.layers.0.self_attn.k_proj"
    cfg = {
        "target_modules": [name],
        "r": 16,
        "lora_alpha": 16,
        "lora_dropout": 0,
        "bias": "none",
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
    }
    a, b = (f"base_model.model.{name}.lora_{i}.weight" for i in ("A", "B"))
    path = tmp_path / "adapter_model.safetensors"
    weights = {a: torch.zeros(16, 6656), b: torch.zeros(256, 16)}
    save_file(weights, path)
    assert check_lora.matrices(path, cfg) == 2
    for wrong in (weights[b].half(), torch.zeros(16, 256)):
        save_file({**weights, b: wrong}, path)
        with pytest.raises(ValueError, match="precision or shape"):
            check_lora.matrices(path, cfg)
