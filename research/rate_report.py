"""Recompute the Road screen from saved evidence without a GPU or new readings."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from particle_sliders import engine
from particle_sliders_vibe import digest, read_json
from particle_sliders_vibe.image_judge import JEV
from safetensors import safe_open

if __package__:
    from . import compare, road_rates, trajectory, voice_checks
else:
    import compare
    import road_rates
    import trajectory
    import voice_checks


def check(path, expected):
    if read_json(path) != expected:
        raise ValueError(f"Mismatched study evidence in {path.name}")


def draws(metrics, preset, count):
    """Check the actual engine trace and both sides of every update."""
    if [m["step"] for m in metrics] != list(range(count + 1)):
        raise ValueError("Unexpected training step sequence")
    result = []
    for m in metrics[1:]:
        scales = [
            k for k in m if k.startswith("unified_") and k.endswith("_step_scale")
        ]
        if scales != [preset + "_step_scale"]:
            raise ValueError("Unexpected formulation in the update trace")
        pair = (m["g_rows"], m["d_rows"])
        if any(len(batch) != 2 for batch in pair):
            raise ValueError("Expected two generator and two critic examples")
        result.append(pair)
    return result


def inputs(meta):
    """Engine versions may differ. Require identical rows, conditions and initial tensors."""
    receipt = meta["engine"]
    if receipt["pg_version"] != meta["particlegan"]:
        raise ValueError("Mismatched engine version")
    if meta["particlegan"] == engine.PG_VERSION and (
        receipt["pg_source_profile"] != engine.PG_SOURCE_PROFILE
        or receipt["pg_release_wheel_sha256"] != engine.PG_WHEEL_SHA256
        or receipt["pg_source_commit"] != engine.PG_SOURCE_COMMIT
        or receipt["pg_sources_sha256"] != engine.PG_SOURCES_SHA256
    ):
        raise ValueError("Mismatched engine build")
    return (
        receipt["rows_sha256"],
        receipt["conditions_sha256"],
        digest(meta["initialization"]["components"]),
    )


def decisions(data):
    """Only aggregate, complete counts from the fixed raw-strength-1 probe."""
    fields = {
        "observations",
        "cued_matches_saved",
        "cued_differs",
        "moved_to_cued",
        "retained_plain",
        "other",
        "left_agreement",
    }
    if (
        set(data) != {"pairs", "positions", "strength"}
        or data["pairs"] != 16
        or data["strength"] != 1
        or set(data["positions"]) != {"0", "1", "2"}
    ):
        raise ValueError("Expected the Road three-position probe")
    for row in data["positions"].values():
        if (
            set(row) != fields
            or any(type(v) is not int or not 0 <= v <= 16 for v in row.values())
            or row["observations"] != 16
            or row["cued_differs"] + row["left_agreement"] > 16
            or row["moved_to_cued"] + row["retained_plain"] + row["other"]
            != row["cued_differs"]
        ):
            raise ValueError("Invalid probe counts")
    return data


def read_arm(root, plan, i, off, *, source=None, reference=None):
    """Rebuild all measurements from one completed set of saved replies."""
    frozen = read_json(root / "frozen.json")
    archived = i == "studio"
    path = root / f"arm-{i}"
    rates = plan["rates"][0 if archived else i]
    preset = "unified_v20" if archived else plan["preset"]
    weights = (
        {336: source / "trained.safetensors"}
        if archived
        else road_rates.arm_weights(root, plan, i)
    )
    metrics = [
        json.loads(line)
        for line in ((source if archived else path) / "metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    sequence = draws(metrics, preset, max(weights))
    probes, scores = [], []
    for step, raw in weights.items():
        sha = road_rates.verify(raw, plan, rates, step, archived=archived)
        with safe_open(raw, framework="pt", device="cpu") as f:
            header = json.loads(f.metadata()["text_vibe"])
        if reference is None:
            reference = inputs(header)
        if inputs(header) != reference:
            raise ValueError(f"Different training inputs for arm {i} at {step}")
        folder = path / f"step-{step}"
        check(folder / "engine.json", {"sha256": sha, "frozen": frozen})
        m = metrics[step]
        probes.append(
            {
                "step": step,
                "kl": m["kl_to_teacher"],
                "top1_pct": m["teacher_top1_pct"],
                "probe_rows": m["teacher_probe_rows"],
            }
        )
        for alpha in plan["strengths"]:
            result = compare.evaluate(None, "selection", off, None, folder, alpha)
            scores.append(
                dict(arm=i, **rates, updates=step, alpha=alpha, sha256=sha, **result)
            )
    check(path / "scores.json", scores)
    run = {
        "arm": i,
        "preset": preset,
        "draws_sha256": digest(sequence),
        "updates": len(sequence),
        "seconds_per_update": round(fmean(m["seconds"] for m in metrics[1:]), 3),
        "decisions_at_336": decisions(read_json(path / "step-336" / "decisions.json")),
        "references": voice_checks.screen(path, scores, off),
        "probes": probes,
        "scores": scores,
    }
    return run, sequence, reference


def report(source, root):
    plan, pairs = road_rates.plan_for(source)
    road_rates.check_runtime(plan)
    saved, _, _ = trajectory.load_source(source, plan["selection"])
    frozen = read_json(source / "frozen-source.json")
    check(root / "frozen.json", frozen)
    check(
        root / "plan.json",
        {
            "plan": plan,
            "model": saved["binding"]["model"],
            "judge": JEV,
            "rows": saved["frozen_rows"],
        },
    )
    reference = inputs(saved["fit"])
    off = compare.baseline(None, plan, "selection", root, None)
    all_scores, runs, reference_draws = [], [], None
    for i in [*range(len(plan["rates"])), "studio"]:
        run, sequence, _ = read_arm(
            root, plan, i, off, source=source, reference=reference
        )
        if reference_draws is None:
            reference_draws = sequence
        if sequence != reference_draws[: len(sequence)]:
            raise ValueError(f"Different training draws for arm {i}")
        if i != "studio":
            all_scores.extend(run["scores"])
        runs.append(run)
    return {
        "plan": "kvothe-road-rates.json",
        "judge": JEV,
        "examples": len(pairs),
        "teachers": voice_checks.teachers(pairs),
        "observations": saved["frozen_rows"],
        "inputs_sha256": digest(reference),
        "runs": runs,
        "selected": road_rates.candidate(all_scores),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.fit, args.study), indent=2, allow_nan=False))
