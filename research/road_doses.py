"""Explore doses outside the first Road screen on saved v21 weights."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

from particle_sliders_vibe import digest
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_device import text_host

from muse_glimmer_sliders import MODEL

if __package__:
    from . import compare, rate_report, road_openings, road_rates, voice_checks
else:
    import compare
    import rate_report
    import road_openings
    import road_rates
    import voice_checks


PANELS = {
    "consecutive": ([224, 336, 448], [0.5, 0.625, 0.75, 0.875]),
    "original": ([336], [2.25, 2.5, 2.75, 3.0]),
}


def panel(host, judge, path, root, plan, label, off, *, report=False):
    steps, doses = PANELS[label]
    weights = road_rates.arm_weights(root, plan, 0)
    rates = plan["rates"][0]
    out = []
    for step in steps:
        raw = weights[step]
        sha = road_rates.verify(raw, plan, rates, step)
        folder = path / f"step-{step}"
        binding = {"sha256": sha, "step": step, "policy": label, "doses": doses}
        (rate_report.check if report else compare.bind)(
            folder / "weights.json", binding
        )
        if host is not None:
            compare.clear(host)
            host.load_adapter("probe", raw, calibrated=False)
        for alpha in doses:
            r = compare.evaluate(host, "selection", off, judge, folder, alpha)
            out.append(dict(updates=step, alpha=alpha, sha256=sha, **r))
            if not report:
                compare.log(label, step, alpha, r)
    return {
        "scores": out,
        "selected": road_rates.candidate(out),
        "references": voice_checks.screen(path, out, off),
    }


def run(source, base, openings, out, snapshot):
    for path in (source, base, openings):
        if out.resolve().is_relative_to(
            path.resolve()
        ) or path.resolve().is_relative_to(out.resolve()):
            raise ValueError("Use an independent directory for the dose study")
    plan, _, count, ref, sig = road_openings.prepare_study(
        source, base, openings, read_only=True
    )
    earlier = road_openings.report(base, openings, plan, count, ref, sig)
    off = compare.baseline(None, plan, "selection", base, None)
    report = snapshot is None
    bind = rate_report.check if report else compare.bind
    binding = {
        "plan_sha256": digest(plan),
        "prior_sha256": digest(earlier),
        "control_sha256": digest(off),
        "judge": JEV,
        "max_tokens": plan["max_tokens"],
    }
    bind(out / "binding.json", binding)
    judge = None if report else compare.StudyJudge(out, plan["effect"])
    device = (
        nullcontext()
        if report
        else text_host(MODEL, snapshot, max_tokens=plan["max_tokens"])
    )
    with device as host:
        result = {"binding": binding}
        for label, root in (("consecutive", openings), ("original", base)):
            result[label] = panel(
                host, judge, out / label, root, plan, label, off, report=report
            )
    bind(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("fit", "base", "openings", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snapshot", type=Path)
    mode.add_argument("--report", action="store_true")
    a = parser.parse_args()
    result = run(a.fit, a.base, a.openings, a.out, a.snapshot)
    if a.report:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
