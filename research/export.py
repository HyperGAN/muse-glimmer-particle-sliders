"""Calibrate the confirmed Kvothe RAW and verify signed native replay offline."""

import argparse
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from particle_slider_merging.task import merge
from particle_sliders.calibration import calibrate, stamp, uncalibrated
from particle_sliders.export_v2 import verify_receipt
from particle_sliders_vibe import weight_export
from particle_sliders_vibe import digest, file_digest, read_json
from particle_sliders_vibe.text_device import text_host

from muse_glimmer_sliders import MODEL
from muse_glimmer_sliders.backend import TARGETS, identity

if __package__:
    from . import compare
else:
    import compare


def verify_search(root, plan):
    """Reject missing trials, substituted weights or edited aggregate scores."""
    off = compare.baseline(None, plan, "selection", root, None)
    frozen = read_json(root / "frozen.json")
    scores = []
    for i, rates in enumerate(plan["rates"]):
        directory = root / f"arm-{i}"
        cases = []
        for step in plan["checkpoints"]:
            arm = directory / f"step-{step}"
            binding = read_json(arm / "binding.json")
            if binding["frozen"] != frozen:
                raise ValueError("Mismatched frozen teachers")
            config = {"arm": i, **rates, "updates": step, "sha256": binding["sha256"]}
            compare.selected_file(root, plan, config)
            for alpha in plan["strengths"]:
                result = compare.evaluate(None, "selection", off, None, arm, alpha)
                cases.append({**config, "alpha": alpha, **result})
        if cases != read_json(directory / "scores.json"):
            raise ValueError(f"Arm {i} scores differ from the complete planned sweep")
        scores.extend(cases)
    return scores


def qualifies(confirmation):
    """Require the predeclared character threshold before calibrating a RAW."""
    gains = confirmation.get("gains", [])
    return (
        len(gains) == 8
        and all(-1 <= g <= 1 for g in gains)
        and fmean(gains) == confirmation.get("gain")
        and confirmation["gain"] >= 0.20
        and sum(g >= 0.10 for g in gains) >= 4
    )


def verify_choice(winner, confirmation, scores):
    if (
        compare.choose(scores) != winner
        or confirmation.get("sha256") != winner["sha256"]
        or confirmation.get("replay") is not True
        or not qualifies(confirmation)
    ):
        raise ValueError(
            "Expected a replayed, confirmed winner with mean gain >= 0.20 "
            "and gain >= 0.10 on at least four of eight questions"
        )
    sweep = sorted(
        [row["alpha"], row["gain"]]
        for row in scores
        if row["sha256"] == winner["sha256"]
    )
    return calibrate(
        winner["alpha"],
        method="kvothe-fixed-panel-v1",
        gain=winner["gain"],
        intact=True,
        confirmation="passed",
        sweep=sweep,
        source_checkpoint_sha256=winner["sha256"],
    )


def verify_panel(root, plan, winner, confirmation):
    gains = []
    for i, prompt in enumerate(plan["confirmation"]):
        panel = root / "confirmation"
        off = read_json(panel / "off" / f"{i}.json")
        on = read_json(panel / str(winner["alpha"]) / f"{i}.json")
        if (
            any(
                row["prompt"] != prompt
                or row["finish_reason"] != "stop"
                or not compare.intact(row)
                for row in (off, on)
            )
            or off["strength"] is not None
            or on["strength"] != winner["alpha"]
        ):
            raise ValueError("Mismatched or unusable confirmation reply")
        gains.append(on["score"]["effect"] - off["score"]["effect"])
    if (
        not gains
        or gains != confirmation["gains"]
        or fmean(gains) != confirmation["gain"]
    ):
        raise ValueError("Confirmation scores differ from saved replies")


def check_reply(host, prompt, weights):
    record = host.reply(prompt, strengths=weights)
    if record["finish_reason"] != "stop":
        raise ValueError("Incomplete reply on reload")
    return digest(record["tokens"])


def replay(host, prompt, slider, peer, union, expected):
    host.load_adapter("a", slider)
    off = check_reply(host, prompt, {"a": 0.0})
    on = check_reply(host, prompt, {"a": 1.0})
    if (off, on) != expected:
        raise ValueError("Strength 0 or 1 differs from the selected RAW replay")
    host.load_adapter("b", peer)
    direct = check_reply(host, prompt, {"a": 1.0, "b": -0.25})
    compare.clear(host)
    host.load_adapter("union", union)
    merged = check_reply(host, prompt, {"union": 1.0})
    if direct != merged:
        raise ValueError("Reloaded signed union changed the reply")
    return {"off": off, "on": on, "direct": direct, "merged": merged}


def export(snapshot, root):
    binding = read_json(root / "plan.json")
    if binding["model"] != identity():
        raise ValueError("Study and installed model identities differ")
    plan = binding["plan"]
    winner = read_json(root / "selected.json")
    confirmation = read_json(root / "confirmed.json")
    scores = verify_search(root, plan)
    fields = verify_choice(winner, confirmation, scores)
    verify_panel(root, plan, winner, confirmation)
    raw = compare.selected_file(root, plan, winner)
    # The second checkpoint is only a numerical probe. It is never published.
    other = next(
        row
        for row in scores
        if row["arm"] != winner["arm"] and row["updates"] == winner["updates"]
    )
    ref = compare.selected_file(root, plan, other)
    baseline = read_json(root / "reload.json")
    expected = (baseline["0.0"], baseline[str(winner["alpha"])])
    out = root / "kvothe.safetensors"
    with TemporaryDirectory(dir=root) as work:
        temp = Path(work)
        adapter, peer, union = [
            temp / f"{key}.safetensors" for key in ("a", "b", "union")
        ]
        stamp(raw, adapter, fields)
        stamp(ref, peer, uncalibrated())
        receipt = merge(MODEL, [(adapter, 1.0), (peer, -0.25)], union)
        scores = receipt["scores"]
        if (
            scores["projections"] != len(TARGETS)
            or scores["ensemble_retention"] < 0.999999
        ):
            raise ValueError("Signed merge failed native branch verification")
        compare.log("merge", receipt["method"], scores["ensemble_retention"])
        with text_host(MODEL, snapshot, max_tokens=plan["max_tokens"]) as host:
            hashes = replay(host, plan["selection"][0], adapter, peer, union, expected)
        result = {
            "raw_sha256": winner["sha256"],
            "alpha": winner["alpha"],
            "export_sha256": file_digest(adapter),
            "reference_sha256": other["sha256"],
            "method": receipt["method"],
            "retention": scores["ensemble_retention"],
            "projections": scores["projections"],
            "token_digests": hashes,
        }
        if out.exists():
            if file_digest(out) != result["export_sha256"]:
                raise ValueError("Existing export conflicts with the checked adapter")
        else:
            adapter.rename(out)
        if weight_export.sidecar(raw).exists():
            result["export_v2"] = weight_export.bind(out, verify_receipt(raw))
        compare.bind(root / "export.json", result)
        compare.log("verified calibrated export", result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Confirmed study directory")
    args = p.parse_args()
    export(args.snapshot, args.out)


if __name__ == "__main__":
    main()
