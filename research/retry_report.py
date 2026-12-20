"""Reconcile the interrupted Broken String fit and its fresh Studio refit on CPU."""

import argparse
import json
from pathlib import Path
from runpy import run_path
from statistics import fmean

from particle_sliders_vibe import digest, file_digest, read_json
from safetensors import safe_open

if __package__:
    from . import check_demo, rate_report, refit_report
else:
    import check_demo
    import rate_report
    import refit_report


def compare_traces(old, new, preset, steps):
    interrupted = len(old) - 1
    if not 0 < interrupted < steps or len(new) != steps + 1 or old[0] != new[0]:
        raise ValueError(
            "Expected a partial fit and a complete fit with the same initial probe"
        )
    original = rate_report.draws(old, preset, interrupted)
    repeated = rate_report.draws(new, preset, steps)
    if original != repeated[:interrupted]:
        raise ValueError("Different generator or critic draws")
    return {"matched_updates": interrupted, "draws_sha256": digest(original)}


def checkpoints(source, refit, plan, expected, overlap):
    checks = []
    for step in range(56, overlap + 1, 56):
        name = f"raw-{step}.safetensors"
        with (
            safe_open(source / name, framework="pt", device="cpu") as a,
            safe_open(refit / name, framework="pt", device="cpu") as b,
        ):
            first, second = (json.loads(r.metadata()["text_vibe"]) for r in (a, b))
            recipe = {**plan["hyperparams"], "steps": step}
            check_demo.verify_recipe({**plan, "hyperparams": recipe}, first)
            if (
                first != second
                or rate_report.inputs(first) != expected
                or first["rates"]["particle"] != 0.03
            ):
                raise ValueError("Different inputs, initialization or training game")
            checks.append({"updates": step, "weights": refit_report.distances(a, b)})
    return checks


def report(source, refit):
    here = Path(__file__).resolve().parent
    checks = run_path(
        str(
            here.parent
            / "skills/add-particle-slider-model/scripts/check_text_binding.py"
        )
    )
    plan = read_json(here / "kvothe-strings.json")
    if (source / "fit-complete.json").exists():
        raise ValueError("Expected an interrupted first fit")
    frozen = ("teachers.json", "frozen-source.json", "frozen-targets.pt")
    if any(file_digest(source / n) != file_digest(refit / n) for n in frozen):
        raise ValueError("Different frozen teaching examples")
    saved = read_json(refit / "fit-complete.json")
    meta = saved["fit"]
    if saved["vibe"] != plan["effect"] or meta["rates"]["particle"] != 0.03:
        raise ValueError("Unexpected effect or particle rate")
    check_demo.verify_recipe(plan, meta)
    checks["check_provenance"](meta, True)
    trace = checks["check_fit"](refit, meta, file_digest(refit / "trained.safetensors"))
    old, new = (
        [
            json.loads(line)
            for line in (folder / "metrics.jsonl").read_text().splitlines()
        ]
        for folder in (source, refit)
    )
    same = compare_traces(old, new, meta["preset"], meta["updates"])
    inputs = rate_report.inputs(meta)
    probes = read_json(refit / "fit-checks.json")
    if [p["updates"] for p in probes] != [56, 112, 168, 224]:
        raise ValueError("Unexpected diagnostic steps")
    return {
        "plan": "kvothe-strings.json",
        "engine": plan["engine"],
        "fit": plan["hyperparams"],
        "particle_lr": meta["rates"]["particle"],
        "sources_sha256": meta["engine"]["pg_sources_sha256"],
        "refit_sha256": saved["raw_sha256"],
        "matched_frozen_files": len(frozen),
        "inputs_sha256": digest(inputs),
        **same,
        "checkpoints": checkpoints(
            source, refit, plan, inputs, same["matched_updates"]
        ),
        "refit_trace": trace,
        "mean_seconds_per_update": fmean(r["seconds"] for r in new[1:]),
        "teacher_probes": [
            {
                k: row[k]
                for k in (
                    "step",
                    "teacher_probe_rows",
                    "teacher_top1_pct",
                    "kl_to_teacher",
                )
            }
            for row in new
            if "teacher_top1_pct" in row
        ],
        "raw_strength_one_examples": [
            {
                "updates": p["updates"],
                "tokens": len(p["reply"]["tokens"]),
                "score": {k: p["score"][k] for k in ("effect", "broken")},
            }
            for p in probes
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--refit", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.source, args.refit), indent=2, allow_nan=False))
