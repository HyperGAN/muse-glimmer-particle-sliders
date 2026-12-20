"""Evaluate a downloaded Studio slider with uncued, matched full-length replies."""

import argparse
import os
from pathlib import Path
from statistics import fmean

from particle_sliders.calibration import read_record
from particle_sliders_vibe import digest, file_digest, read_json
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_backend import prompt_key
from particle_sliders_vibe.text_device import text_host
from particle_sliders_vibe.text_workflow import (
    evaluation_plan,
    load_completed_fit,
    reserved_prompt_keys,
)

from muse_glimmer_sliders import MODEL
from muse_glimmer_sliders.backend import identity

if __package__:
    from .compare import StudyJudge, bind, intact, log, sample
    from .word_positions import verify_observations
else:
    from compare import StudyJudge, bind, intact, log, sample
    from word_positions import verify_observations


def validate_questions(plan, seen=()):
    prompts = [prompt_key(p) for p in plan["confirmation"]]
    if (
        not prompts
        or not all(prompts)
        or len(set(prompts)) != len(prompts)
        or set(prompts) & reserved_prompt_keys(complete_replies=True)
        or set(prompts) & {prompt_key(p) for p in seen}
    ):
        raise ValueError("Use unique demo questions outside training and evaluation")


def verify_recipe(plan, meta):
    """Match Studio's submitted fields to the native fit or exported header."""
    if any(meta.get(k) != v for k, v in plan.get("engine", {}).items()):
        raise ValueError("The Studio fit differs from the requested training game")
    if "hyperparams" not in plan:
        return
    rates = meta.get("rates") or {}
    actual = {
        "steps": meta.get("updates"),
        "horizon": meta.get("schedule_horizon"),
        "seed": meta.get("seed"),
        "generator_lr": rates.get("g"),
        "critic_lr": rates.get("d"),
    }
    if actual != plan["hyperparams"]:
        raise ValueError("The Studio fit differs from the selected training recipe")


def verify_publication(fit, adapter, plan, *, snapshot=None):
    """Check the downloaded file and all attempted contexts before generation."""
    saved = read_json(fit / "fit-complete.json")
    binding = saved["binding"]
    if binding["model"] != identity() or binding["max_tokens"] != plan["max_tokens"]:
        raise ValueError("Different demo model or reply budget")
    record = load_completed_fit(
        fit, plan["effect"], binding, evaluation_plan(MODEL, plan["max_tokens"])
    )
    verify_recipe(plan, record.get("fit", {}))
    if "observations" in plan:
        count = verify_observations(fit, snapshot, plan["observations"])
        if count != record["frozen_rows"]:
            raise ValueError("Observation count differs from the recorded fit")
    published = read_json(fit / "publication.json")
    report = published["report"]
    ranking = report["ranking"]
    if (
        published["fit_sha256"] != digest(record)
        or published["adapter_sha256"] != file_digest(adapter)
        or report["raw_sha256"] != record["raw_sha256"]
        or report["vibe"] != plan["effect"]
        or not ranking["intact"]
        or report["replay_tokens"] != ranking["pairs"][0]["on"]["tokens"]
    ):
        raise ValueError("Downloaded slider and Studio fit do not match")
    teachers = read_json(fit / "teachers.json")
    seen = [
        row["prompt"]
        for panel in (teachers["attempts"], teachers["qualified"], ranking["pairs"])
        for row in panel
    ]
    validate_questions(plan, seen)
    return {
        "fit_sha256": published["fit_sha256"],
        "attempts": len(teachers["attempts"]),
        "admitted": len(teachers["qualified"]),
        "ranking": len(ranking["pairs"]),
        "same_judge_model": (binding.get("judge") or {}).get("model") == JEV,
    }


def passes(plan, result):
    return (
        result["gain"] is not None
        and not result.get("failures")
        and result["gain"] >= plan["minimum_mean_gain"]
        and len(result["gains"]) == len(plan["confirmation"])
        and all(g is not None for g in result["gains"])
        and sum(g >= plan["improved_gain"] for g in result["gains"])
        >= plan["minimum_improved"]
    )


def measure_pairs(host, controls, judge, directory, *, weight=1.0):
    """Finish the fixed panel for diagnosis. One invalid side voids the mean."""
    gains, failures = [], []
    for i, control in enumerate(controls):
        row, side = control, "baseline"
        if intact(control):
            side = "slider"
            path = directory / str(weight) / f"{i}.json"
            row = sample(host, control["prompt"], judge, path, weight)
        if intact(row):
            gains.append(row["score"]["effect"] - control["score"]["effect"])
        else:
            reason = "broken" if row["score"] is not None else row["finish_reason"]
            failures.append({"index": i, "side": side, "reason": reason})
            gains.append(None)
    if failures:
        return {"gain": None, "gains": gains, "failures": failures}
    return {"gain": fmean(gains), "gains": gains}


def check(host, adapter, root, plan, publication=None):
    binding = {
        "model": host.identity,
        "artifact": file_digest(adapter),
        "plan": plan,
        "judge": JEV,
    }
    if publication is not None:
        binding["publication"] = publication
    bind(root / "demo.json", binding)
    judge = StudyJudge(root, plan["effect"])
    directory = root / "confirmation"
    off = [
        sample(host, prompt, judge, directory / "off" / f"{i}.json")
        for i, prompt in enumerate(plan["confirmation"])
    ]
    meta = host.load_adapter("probe", adapter)
    if not meta.get("alpha_detail") or not meta["alpha_detail"].get("intact"):
        raise ValueError("Expected an intact, calibrated text adapter")
    verify_zero = intact(off[0])
    if verify_zero:
        zero = host.reply(off[0]["prompt"], strengths={"probe": 0.0})
        if digest(zero["tokens"]) != off[0]["token_sha256"]:
            raise RuntimeError("Strength zero changed the control")
    result = measure_pairs(host, off, judge, directory)
    receipt = {
        **result,
        "artifact": binding["artifact"],
        "zero": verify_zero,
        "alpha": meta["alpha"],
        "passed": verify_zero and passes(plan, result),
    }
    bind(root / "demo-verdict.json", receipt)
    log("demo", receipt)
    if not receipt["passed"]:
        raise RuntimeError("The calibrated demo did not qualify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--fit", type=Path, help="Original Studio fit directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--plan", type=Path, default=Path(__file__).with_name("kvothe-studio.json")
    )
    args = parser.parse_args()
    plan = read_json(args.plan)
    validate_questions(plan)
    _, meta = read_record(args.adapter, "text_vibe")
    verify_recipe(plan, meta)
    if "observations" in plan and not args.fit:
        parser.error("Supply --fit to verify the planned teaching positions")
    publication = (
        verify_publication(args.fit, args.adapter, plan, snapshot=args.snapshot)
        if args.fit
        else None
    )
    if not os.getenv("NANOGPT_API_KEY"):
        parser.error("Configure NANOGPT_API_KEY for the shared text judge")
    with text_host(MODEL, args.snapshot, max_tokens=plan["max_tokens"]) as host:
        check(host, args.adapter, args.out, plan, publication)


if __name__ == "__main__":
    main()
