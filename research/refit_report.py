"""Reconcile the fresh Encore fit with the selected Road checkpoint on CPU."""

import argparse
import json
import math
from pathlib import Path

import torch
from particle_sliders_vibe import digest, read_json
from safetensors import safe_open

if __package__:
    from . import check_demo, rate_report, road_rates, trajectory
else:
    import check_demo
    import rate_report
    import road_rates
    import trajectory


def distances(reference, refit):
    """Measure drift across all named tensors without flattening the whole adapter."""
    names = set(reference.keys())
    if not names or names != set(refit.keys()):
        raise ValueError("Different adapter tensor names")
    total, exact, largest = 0, 0, 0.0
    square_delta, square_base = [], []
    for name in sorted(names):
        left, right = (reader.get_tensor(name) for reader in (reference, refit))
        if left.shape != right.shape or left.dtype != right.dtype or not left.numel():
            raise ValueError("Different or empty tensor layouts")
        total += left.numel()
        exact += int(torch.equal(left, right))
        delta = right.double() - left.double()
        if not torch.isfinite(delta).all():
            raise ValueError("Nonfinite weights")
        largest = max(largest, delta.abs().max().item())
        square_delta.append(delta.square().sum().item())
        square_base.append(left.double().square().sum().item())
    if not any(square_base):
        raise ValueError("Empty reference norm")
    return {
        "tensors": len(names),
        "values": total,
        "equal_tensors": exact,
        "largest_absolute_difference": largest,
        "relative_l2": math.sqrt(math.fsum(square_delta) / math.fsum(square_base)),
    }


def read_trace(root, plan, count):
    metrics = [
        json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()
    ]
    return rate_report.draws(metrics, plan["preset"], count)


def report(source, study, refit):
    root = Path(__file__).parent
    plan, _ = road_rates.plan_for(source)
    road_rates.check_runtime(plan)
    summary = read_json(root / "kvothe-road-rate-measurements.json")
    encore = read_json(root / "kvothe-encore.json")
    chosen = summary["selected"]
    arm, steps = chosen["arm"], chosen["updates"]
    rates = plan["rates"][arm]
    old, _, _ = trajectory.load_source(source, plan["selection"])
    new, _, _ = trajectory.load_source(refit, plan["selection"])
    if (
        old["source"] != new["source"]
        or old["binding"] != new["binding"]
        or new["vibe"] != encore["effect"]
        or new["frozen_rows"] != summary["observations"]
        or new["teachers"] != summary["examples"]
    ):
        raise ValueError("Different frozen collection or teaching conditions")
    check_demo.verify_recipe(encore, new["fit"])
    rate_report.check(study / "frozen.json", read_json(source / "frozen-source.json"))
    selected = road_rates.arm_weights(study, plan, arm)[steps]
    trained = refit / "trained.safetensors"
    if (
        road_rates.verify(selected, plan, rates, steps) != chosen["sha256"]
        or road_rates.verify(trained, plan, rates, steps) != new["raw_sha256"]
    ):
        raise ValueError("Weights differ from the recorded checkpoints")
    reference = read_trace(selected.parent, plan, plan["steps"])
    observed = read_trace(refit, plan, steps)
    (run,) = [r for r in summary["runs"] if r["arm"] == arm]
    if digest(reference) != run["draws_sha256"] or observed != reference[:steps]:
        raise ValueError("Training examples or draw order changed")
    with (
        safe_open(selected, framework="pt", device="cpu") as a,
        safe_open(trained, framework="pt", device="cpu") as b,
    ):
        original, fresh = (json.loads(r.metadata()["text_vibe"]) for r in (a, b))
        if fresh != new["fit"] or any(
            digest(rate_report.inputs(m)) != summary["inputs_sha256"]
            for m in (original, fresh)
        ):
            raise ValueError("Training inputs or initialization changed")
        weights = distances(a, b)
    return {
        "plan": "kvothe-encore.json",
        "reference": "kvothe-road-rate-measurements.json",
        "verified_updates": len(observed),
        "observations": new["frozen_rows"],
        "inputs_sha256": summary["inputs_sha256"],
        "matched_draws_sha256": digest(observed),
        "engine": encore["engine"],
        "sources_sha256": fresh["engine"]["pg_sources_sha256"],
        "fit": encore["hyperparams"],
        "reference_sha256": chosen["sha256"],
        "refit_sha256": new["raw_sha256"],
        "weights": weights,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--refit", required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            report(args.source, args.study, args.refit), indent=2, allow_nan=False
        )
    )
