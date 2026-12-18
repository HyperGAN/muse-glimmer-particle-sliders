"""Evaluate a downloaded Studio slider with uncued, matched full-length replies."""

import argparse
import os
from pathlib import Path

from particle_sliders_vibe import digest, file_digest, read_json
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_backend import prompt_key
from particle_sliders_vibe.text_device import text_host
from particle_sliders_vibe.text_workflow import reserved_prompt_keys

from muse_glimmer_sliders import MODEL

if __package__:
    from .compare import StudyJudge, baseline, bind, evaluate, log
else:
    from compare import StudyJudge, baseline, bind, evaluate, log


def validate_questions(plan):
    prompts = [prompt_key(p) for p in plan["confirmation"]]
    if (
        not prompts
        or not all(prompts)
        or len(set(prompts)) != len(prompts)
        or set(prompts) & reserved_prompt_keys(complete_replies=True)
    ):
        raise ValueError("Use unique demo questions outside Vibe's evaluation panels")


def passes(plan, result):
    return (
        result["gain"] is not None
        and result["gain"] >= plan["minimum_mean_gain"]
        and len(result["gains"]) == len(plan["confirmation"])
        and sum(g >= plan["improved_gain"] for g in result["gains"])
        >= plan["minimum_improved"]
    )


def check(host, adapter, root, plan):
    binding = {
        "model": host.identity,
        "artifact": file_digest(adapter),
        "plan": plan,
        "judge": JEV,
    }
    bind(root / "demo.json", binding)
    judge = StudyJudge(root, plan["effect"])
    off = baseline(host, plan, "confirmation", root, judge)
    meta = host.load_adapter("probe", adapter)
    if not meta.get("alpha_detail") or not meta["alpha_detail"].get("intact"):
        raise ValueError("Expected an intact, calibrated text adapter")
    zero = host.reply(off[0]["prompt"], strengths={"probe": 0.0})
    if digest(zero["tokens"]) != off[0]["token_sha256"]:
        raise RuntimeError("Strength zero changed the control")
    result = evaluate(host, "confirmation", off, judge, root, 1.0)
    receipt = {
        **result,
        "artifact": binding["artifact"],
        "zero": True,
        "alpha": meta["alpha"],
        "passed": passes(plan, result),
    }
    bind(root / "demo-verdict.json", receipt)
    log("demo", receipt)
    if not receipt["passed"]:
        raise RuntimeError("The calibrated demo did not qualify")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--plan", type=Path, default=Path(__file__).with_name("keeper.json")
    )
    args = parser.parse_args()
    plan = read_json(args.plan)
    validate_questions(plan)
    if not os.getenv("NANOGPT_API_KEY"):
        parser.error("Configure NANOGPT_API_KEY for the shared text judge")
    with text_host(MODEL, args.snapshot, max_tokens=plan["max_tokens"]) as host:
        check(host, args.adapter, args.out, plan)


if __name__ == "__main__":
    main()
