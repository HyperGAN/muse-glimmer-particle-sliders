"""Compare calibrated Studio weights on questions about the speaker."""

import argparse
from pathlib import Path

from particle_sliders.calibration import effective_dose, read_record
from particle_sliders_vibe import digest, file_digest, read_json
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_device import text_host

from muse_glimmer_sliders import MODEL

if __package__:
    from . import check_demo, compare
else:
    import check_demo
    import compare


HERE = Path(__file__).parent
PLAN = read_json(HERE / "kvothe-conversation.json")
REPLICATION = read_json(HERE / "kvothe-replication.json")


def panel(phase):
    if phase == "confirmation":
        return PLAN
    if phase == "replication":
        return {**PLAN, "confirmation": REPLICATION["confirmation"]}
    if phase != "selection":
        raise ValueError("Unknown panel")
    return {
        **PLAN,
        "confirmation": PLAN["selection"],
        "minimum_improved": PLAN["selection_minimum_improved"],
    }


def collect(host, judge, root, phase, alpha, weights, *, adapter=None):
    """Use one control per question, including when checking the files on CPU."""
    plan = panel(phase)
    if phase == "replication" and weights != [REPLICATION["choice"]["weight"]]:
        raise ValueError("Keep the selected weight for replication")
    folder = root / phase
    controls = [
        compare.sample(host, q, judge, folder / "off" / f"{i}.json")
        for i, q in enumerate(plan["confirmation"])
    ]
    control = [row["token_sha256"] for row in controls]
    if host is not None:
        host.load_adapter("probe", adapter)
        if host.alphas["probe"] != alpha:
            raise ValueError("Slider calibration changed")
        zero = host.reply(controls[0]["prompt"], strengths={"probe": 0.0})
        if digest(zero["tokens"]) != control[0]:
            raise ValueError("Zero changed the first control")
    scores = {}
    for weight in weights:
        result = check_demo.measure_pairs(host, controls, judge, folder, weight=weight)
        scores[str(weight)] = {
            "raw_strength": effective_dose(weight, alpha),
            "numerical_pass": check_demo.passes(plan, result),
            **result,
        }
    report = {"control": control, "scores": scores}
    saved = folder / "scores.json"
    if host is None and read_json(saved) != report:
        raise ValueError("Scorecard differs from the paired readings")
    if host is not None:
        compare.bind(saved, report)
    return report


def select(root, reviews):
    """Choose by distinct musical answers after checking numerical eligibility."""
    sources, weights = PLAN["sources"], PLAN["studio_weights"]
    if set(reviews) != set(sources):
        raise ValueError("Review both sources")
    control = None
    eligible = []
    for i, source in enumerate(sources):
        folder = root / source
        saved = read_json(folder / "binding.json")
        if saved["plan"] != PLAN or saved["source"] != source:
            raise ValueError("Different conversation study")
        report = collect(None, None, folder, "selection", saved["alpha"], weights)
        if control is not None and report["control"] != control:
            raise ValueError("Different controls across sources")
        control = report["control"]
        if set(reviews[source]) != set(report["scores"]):
            raise ValueError("Review every weight")
        for w in weights:
            passed = reviews[source][str(w)]
            if (
                not isinstance(passed, list)
                or any(
                    type(k) is not int or not 1 <= k <= len(PLAN["selection"])
                    for k in passed
                )
                or len(set(passed)) != len(passed)
            ):
                raise ValueError("Use unique one-based question numbers")
            if (
                report["scores"][str(w)]["numerical_pass"]
                and len(passed) >= PLAN["selection_minimum_improved"]
            ):
                eligible.append((-len(passed), abs(w - 1), w, i))
    if not eligible:
        return None
    _, _, w, i = min(eligible)
    return {"source": sources[i], "weight": w}


def replicate(folder, choice, alpha):
    """Keep the incomplete panel and test the locked setting on new questions."""
    if choice != REPLICATION["choice"]:
        raise ValueError("Keep the recorded choice for replication")
    weight = choice["weight"]
    previous = collect(None, None, folder, "confirmation", alpha, [weight])
    failures = previous["scores"][str(weight)].get("failures")
    if failures != [{"index": 7, "side": "baseline", "reason": "length"}]:
        raise ValueError("Expected the original incomplete control")
    compare.bind(folder / "replication.json", REPLICATION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("snapshot", "adapter", "fit", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--source", required=True, choices=PLAN["sources"])
    parser.add_argument("--review", type=Path, help="Confirm the recorded choice")
    parser.add_argument(
        "--replicate", action="store_true", help="Run the fixed independent panel"
    )
    a = parser.parse_args()
    if a.replicate and not a.review:
        parser.error("Use the same review for replication")
    if a.out.resolve().is_relative_to(a.fit.resolve()):
        parser.error("Use a separate private study folder")
    original = read_json(HERE / f"{a.source}.json")
    study = {
        **original,
        "observations": "standard",
        "confirmation": PLAN["selection"] + PLAN["confirmation"],
    }
    if a.replicate:
        study["confirmation"] += REPLICATION["confirmation"]
    check_demo.validate_questions(study, original["confirmation"])
    pub = check_demo.verify_publication(a.fit, a.adapter, study, snapshot=a.snapshot)
    if not pub["same_judge_model"] or study["max_tokens"] != PLAN["max_tokens"]:
        parser.error("Expected the original judge and full answer budget")
    _, meta = read_record(a.adapter, "text_vibe")
    check_demo.verify_recipe(original, meta)
    folder = a.out / a.source
    binding = {
        "source": a.source,
        "plan": PLAN,
        "publication": pub,
        "judge": JEV,
        "artifact": file_digest(a.adapter),
        "alpha": meta["alpha"],
    }
    compare.bind(folder / "binding.json", binding)
    phase, weights = "selection", PLAN["studio_weights"]
    if a.review:
        reviews = read_json(a.review)
        choice = select(a.out, reviews)
        if not choice or choice["source"] != a.source:
            parser.error("No qualifying choice for this source")
        compare.bind(a.out / "choice.json", {"review": reviews, "choice": choice})
        phase, weights = "confirmation", [choice["weight"]]
        if a.replicate:
            replicate(folder, choice, binding["alpha"])
            phase = "replication"
    judge = compare.StudyJudge(folder, original["effect"])
    with text_host(MODEL, a.snapshot, max_tokens=PLAN["max_tokens"]) as host:
        result = collect(
            host, judge, folder, phase, binding["alpha"], weights, adapter=a.adapter
        )
    compare.log(phase, result["scores"])


if __name__ == "__main__":
    main()
