"""Check a Studio Muse LoRA download against its native slider and saved replies."""

import argparse
import json
from math import isclose
from pathlib import Path

from particle_sliders.calibration import read_record
from particle_sliders_vibe import file_digest, read_json
from safetensors import safe_open

from muse_glimmer_sliders.backend import TARGETS, identity


def effect(row, side):
    reply, score = row[side], row[side + "_score"]
    if (
        reply["finish_reason"] != "stop"
        or not reply["tokens"]
        or not reply["text"].strip()
        or not score
        or not 0 <= score["broken"] < 0.5
        or not 0 <= score["effect"] <= 1
    ):
        raise ValueError("Incomplete or broken comparison")
    return score["effect"]


def compare(attempt, ranking, acceptance):
    """Recompute gains over the original controls and check all three previews."""
    original, converted = [], []
    rows = ranking["pairs"]
    if not rows or len({row["prompt"] for row in rows}) != len(rows):
        raise ValueError("Expected distinct comparison prompts")
    for i, (source, trial) in enumerate(zip(rows, acceptance["pairs"], strict=True)):
        prompt = source["prompt"]
        if trial["prompt"] != prompt or not source["intact"] or not trial["intact"]:
            raise ValueError("Mismatched comparison")
        off = effect(source, "off")
        native = effect(source, "on") - off
        lora = effect(trial, "on") - off
        if not (
            native == source["gain"] == trial["source_gain"] and lora == trial["gain"]
        ):
            raise ValueError("Recorded pair gains differ")
        original.append(native)
        converted.append(lora)
        for name, reply in (
            ("off", source["off"]),
            ("particle", source["on"]),
            ("regular", trial["on"]),
        ):
            expected = f"{prompt}\n\n{reply['text']}\n".encode()
            if (attempt / f"comparison-{i}-{name}.txt").read_bytes() != expected:
                raise ValueError(f"Changed {name} preview at index {i}")
    mean = sum(original) / len(rows)
    result = sum(converted) / len(rows)
    if not (
        ranking["intact"]
        and acceptance["intact"]
        and acceptance["passed"]
        and isclose(mean, ranking["gain"], abs_tol=1e-12)
        and ranking["gain"] == acceptance["source_gain"]
        and result == acceptance["gain"]
        and acceptance["tolerance"] == 0.25
        and abs(result - mean) <= 0.25 * abs(mean)
    ):
        raise ValueError("Conversion fails the recorded gain test")
    return {"comparisons": len(rows), "native_gain": mean, "regular_gain": result}


def matrices(path, config):
    targets = ["model.language_model." + name for name in TARGETS]
    if not (
        config["target_modules"] == targets
        and config["r"] == config["lora_alpha"] == 16
        and config["lora_dropout"] == 0
        and config["bias"] == "none"
        and config["peft_type"] == "LORA"
        and config["task_type"] == "CAUSAL_LM"
        and config["inference_mode"] is True
    ):
        raise ValueError("Unexpected Muse LoRA configuration")
    shapes = {}
    for target in targets:
        name = "base_model.model." + target
        inputs = 4096 if target.endswith(".o_proj") else 6656
        outputs = (
            6656
            if target.endswith(".o_proj")
            else 4096
            if target.endswith(".q_proj")
            else 256
        )
        shapes[name + ".lora_A.weight"] = [16, inputs]
        shapes[name + ".lora_B.weight"] = [outputs, 16]
    with safe_open(path, framework="pt", device="cpu") as weights:
        if set(weights.keys()) != set(shapes):
            raise ValueError("Unexpected LoRA matrices")
        for name, shape in shapes.items():
            matrix = weights.get_slice(name)
            if matrix.get_dtype() != "F32" or matrix.get_shape() != shape:
                raise ValueError("Unexpected LoRA precision or shape")
    return len(shapes)


def verify(fit, native, folder):
    published = read_json(fit / "publication.json")
    report = published["report"]
    receipt = read_json(fit / "distillation" / "distillation.json")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if file_digest(folder / name) != receipt["files"][name]:
            raise ValueError(f"Download changed: {name}")
    weights = folder / "adapter_model.safetensors"
    _, adapter = read_record(native, "text_vibe")
    _, meta = read_record(weights, "text_distillation")
    source = receipt["identity"]
    acceptance = receipt["acceptance"]
    ranking = report["ranking"]
    if not (
        source["teacher_sha256"] == file_digest(native) == published["adapter_sha256"]
        and source["base"] == report["identity"] == adapter["identity"] == identity()
        and source["schedule"]
        == report["schedule"]
        == ranking["schedule"]
        == "constant"
        and source["strength"]
        == report["alpha"]
        == ranking["alpha"]
        == adapter["alpha"]
        and receipt["rank"] == 16
        and source["format"] == "text-vibe-distillation-v1"
        and adapter["alpha_detail"]["gain"] == ranking["gain"]
        and all(meta[k] == v for k, v in source.items())
        and meta["alpha"] == 1
        and meta["alpha_detail"]["intact"] is True
        and meta["alpha_detail"]["confirmation"] == "passed"
        and meta["alpha_detail"]["source_alpha"] == source["strength"]
        and meta["alpha_detail"]["gain"] == acceptance["gain"]
    ):
        raise ValueError("The conversion does not match this calibrated slider")
    count = matrices(weights, read_json(folder / "adapter_config.json"))
    return {"matrices": count, **compare(fit.parent, ranking, acceptance)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="Studio attempt's fit directory")
    parser.add_argument("native", type=Path, help="Downloaded native slider")
    parser.add_argument("folder", type=Path, help="Downloaded PEFT weights and config")
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
