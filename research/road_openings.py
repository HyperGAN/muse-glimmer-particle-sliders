"""Compare consecutive teacher positions to the original first v21 rate pair."""

import argparse
import json
from pathlib import Path

from particle_sliders_vibe import digest, read_json
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_device import text_host

from muse_glimmer_sliders import MODEL

if __package__:
    from . import compare, rate_report, road_rates, trajectory
else:
    import compare
    import rate_report
    import road_rates
    import trajectory


def prepare_study(source, base, root, *, read_only=False):
    for protected in (source, base):
        if root.resolve().is_relative_to(
            protected.resolve()
        ) or protected.resolve().is_relative_to(root.resolve()):
            raise ValueError("Use a separate study directory")
    plan, pairs = road_rates.plan_for(source)
    road_rates.check_runtime(plan)
    record, _, _ = trajectory.load_source(source, plan["selection"])
    frozen = read_json(source / "frozen-source.json")
    rate_report.check(base / "frozen.json", frozen)
    binding = {
        "plan": plan,
        "model": record["binding"]["model"],
        "judge": JEV,
        "rows": record["frozen_rows"],
    }
    rate_report.check(base / "plan.json", binding)
    off = compare.baseline(None, plan, "selection", base, None)
    original, _, signature = rate_report.read_arm(
        base, plan, 0, off, reference=rate_report.inputs(record["fit"])
    )
    reference = original["scores"]
    proposed = [trajectory.openings(p) for p in pairs]
    count = sum(map(len, proposed))
    bind = rate_report.check if read_only else compare.bind
    bind(
        root / "plan.json",
        {
            **binding,
            "rows": count,
            "policy": "consecutive",
            "reference": digest(reference),
        },
    )
    bind(root / "frozen.json", {"original": frozen, "histories": digest(proposed)})
    for i, row in enumerate(off):
        bind(root / "selection" / "off" / f"{i}.json", row)
    return plan, pairs, count, reference, signature


def report(base, root, plan, count, reference, signature):
    off = compare.baseline(None, plan, "selection", base, None)
    run, _, changed = rate_report.read_arm(root, plan, 0, off)
    if (
        changed[2] != signature[2]
        or changed[0] == signature[0]
        or changed[1] == signature[1]
    ):
        raise ValueError("Expected the same initial tensors with changed observations")
    return {
        "plan": "kvothe-road-rates.json",
        "judge": JEV,
        "observations": count,
        "original_inputs_sha256": digest(signature),
        "inputs_sha256": digest(changed),
        "initialization_sha256": changed[2],
        "original_scores_sha256": digest(reference),
        "original_selected": road_rates.candidate(reference),
        "selected": road_rates.candidate(run["scores"]),
        "run": run,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("fit", "base", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", type=Path)
    mode.add_argument(
        "--report", action="store_true", help="Verify existing runs on CPU"
    )
    args = parser.parse_args()
    plan, pairs, count, reference, signature = prepare_study(
        args.fit, args.base, args.out, read_only=args.report
    )
    if args.report:
        data = report(args.base, args.out, plan, count, reference, signature)
        print(json.dumps(data, indent=2, allow_nan=False))
        return
    with text_host(MODEL, args.snapshot, max_tokens=plan["max_tokens"]) as host:
        rows = []
        if not (args.out / "arm-0" / "trained.safetensors").exists():
            rows = trajectory.prepare(host, pairs, policy=trajectory.openings)
            if len(rows) != count:
                raise ValueError("Unexpected number of observed positions")
            compare.log("training on consecutive teacher histories", count)
        road_rates.run(host, args.fit, args.out, plan, pairs, rows, "0", False)
    data = report(args.base, args.out, plan, count, reference, signature)
    for name in ("original_selected", "selected"):
        compare.log(name, data[name])


if __name__ == "__main__":
    main()
