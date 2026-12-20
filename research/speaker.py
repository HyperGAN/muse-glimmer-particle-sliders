"""Check the style judge with authored contrasts and two known calibration errors."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from particle_sliders_vibe import read_json
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_workflow import text_questions

if __package__:
    from .compare import StudyJudge, bind
else:
    from compare import StudyJudge, bind


HERE = Path(__file__).parent
PLAN = read_json(HERE / "kvothe-speaker.json")
EFFECT = read_json(HERE / PLAN["source"])["effect"]
OBSERVED = {
    "denial": "401c9d3faa176ae23d28163bd65f260c39ed74ee2d86f63528efd857e0eb1e70",
    "other_trade": "98a8f917f68c67da712573e4cae5088c873e586ec8471b54e5c5bad56db3415a",
}


def questions(override):
    result = text_questions(EFFECT)
    if override:
        effect = result["effect"]
        effect["instructions"] = PLAN["judge_effect"].replace(
            "{{default}}", effect["instructions"]
        )
    return result


def observed(fit):
    """Only use the two complete answers registered for this diagnostic."""
    meta = read_json(fit / "fit-complete.json")
    if meta["vibe"] != EFFECT or meta["binding"]["judge"]["model"] != JEV:
        raise ValueError("Expected the original Silver Pipes judge")
    settings = read_json(fit / "strengths.json")
    cases = {}
    for item in PLAN["observed_misses"]:
        name = item["case"]
        (setting,) = [v for v in settings if v["alpha"] == item["raw_strength"]]
        pair = setting["pairs"][item["question"] - 1]
        prompt, reply = pair["prompt"], pair["on"]
        data = json.dumps(
            [prompt, reply["text"]], ensure_ascii=False, separators=(",", ":")
        )
        if (
            reply["finish_reason"] != "stop"
            or sha256(data.encode()).hexdigest() != OBSERVED[name]
        ):
            raise ValueError("Different recorded answer")
        cases[name] = (prompt, reply["text"])
    return cases


def summarize(pairs, misses):
    if set(pairs) != {p["case"] for p in PLAN["pairs"]} or set(misses) != set(OBSERVED):
        raise ValueError("Incomplete speaker check")
    qualified = 0
    correct = True
    for pair in pairs.values():
        pos, neg = pair["speaker"], pair["other"]
        gap = pos["effect"] - neg["effect"]
        correct &= gap > 0 and max(pos["broken"], neg["broken"]) < 0.5
        qualified += (
            pos["effect"] >= PLAN["minimum_positive"] and gap >= PLAN["minimum_gap"]
        )
    negatives = [p["other"] for p in pairs.values()] + list(misses.values())
    maximum = max(r["effect"] for r in negatives)
    return {
        "qualified_pairs": qualified,
        "maximum_negative": maximum,
        "passed": correct
        and qualified >= PLAN["required_pairs"]
        and maximum < PLAN["negative_ceiling_exclusive"],
    }


def run(root, misses):
    """Each request contains just one question and answer, with no case labels."""
    study = {"plan": PLAN, "judge": JEV, "effect": EFFECT, "observed_sha256": OBSERVED}
    bind(root / "binding.json", study)
    result = {}
    for mode in ("built_in", "speaker"):
        judge = StudyJudge(root, EFFECT)
        judge.questions = questions(mode == "speaker")

        def measure(q, answer, judge=judge):
            return judge.measure(q, {"text": answer, "finish_reason": "stop"})

        pairs = {
            item["case"]: {
                key: measure(item["question"], item[key])
                for key in ("speaker", "other")
            }
            for item in PLAN["pairs"]
        }
        recorded = {name: measure(*pair) for name, pair in misses.items()}
        result[mode] = {
            "authored": pairs,
            "observed": recorded,
            **summarize(pairs, recorded),
        }
    bind(root / "scores.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.resolve().is_relative_to(args.fit.resolve()):
        p.error("Use a separate private study directory")
    print(json.dumps(run(args.out, observed(args.fit)), indent=2))
