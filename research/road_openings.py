"""Compare consecutive teacher positions to the original first v21 rate pair."""

import argparse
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


def prepare_study(source, base, root):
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
    compare.bind(
        root / "plan.json",
        {
            **binding,
            "rows": count,
            "policy": "consecutive",
            "reference": digest(reference),
        },
    )
    compare.bind(
        root / "frozen.json", {"original": frozen, "histories": digest(proposed)}
    )
    for i, row in enumerate(off):
        compare.bind(root / "selection" / "off" / f"{i}.json", row)
    return plan, pairs, count, reference, signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("fit", "base", "out", "snapshot"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    plan, pairs, count, reference, signature = prepare_study(
        args.fit, args.base, args.out
    )
    with text_host(MODEL, args.snapshot, max_tokens=plan["max_tokens"]) as host:
        rows = []
        if not (args.out / "arm-0" / "trained.safetensors").exists():
            rows = trajectory.prepare(host, pairs, policy=trajectory.openings)
            if len(rows) != count:
                raise ValueError("Unexpected number of observed positions")
            compare.log("training on consecutive teacher histories", count)
        road_rates.run(host, args.fit, args.out, plan, pairs, rows, "0", False)
    off = compare.baseline(None, plan, "selection", args.base, None)
    run, _, changed = rate_report.read_arm(args.out, plan, 0, off)
    if (
        changed[2] != signature[2]
        or changed[0] == signature[0]
        or changed[1] == signature[1]
    ):
        raise ValueError("Expected the same initial tensors with changed observations")
    repeat = run["scores"]
    for name, rows in (("earlier", reference), ("consecutive", repeat)):
        compare.log(name, road_rates.candidate(rows))


if __name__ == "__main__":
    main()
