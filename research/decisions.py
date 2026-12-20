"""Read next-token choices at identical teacher histories, without generation or scoring."""

import torch
from particle_sliders.calibration import effective_dose
from particle_sliders_vibe.text_device import check_resources


@torch.no_grad()
def probe(host, pairs, key, strength, offsets=(0, 1, 2, 4, 8, 12)):
    """Give every condition the same teacher prefix, never the next word."""
    if (
        not pairs
        or not offsets
        or min(offsets) < 0
        or len(set(offsets)) != len(offsets)
    ):
        raise ValueError("Need pairs and distinct non-negative offsets")
    if key not in host.mixer.adapters:
        raise ValueError("Attach the slider before probing its decisions")
    if host.profiles.get(key, "constant") != "constant":
        raise ValueError("Whole-prefix probes require a constant strength schedule")
    # The mixer takes raw doses. Match TextModel.reply for a calibrated export.
    # A RAW loaded with calibrated=False records an alpha of one.
    dose = effective_dose(strength, host.alphas.get(key, 1.0))
    rows = {str(i): [] for i in offsets}
    for pair in pairs:
        t = pair["positive"]
        if t.get("finish_reason") != "stop" or not t["tokens"]:
            raise ValueError("Expected complete teaching replies")
        plain = host.encode(pair["prompt"])
        cued = host.encode(pair["prompt"], pair["cue"])
        for k in offsets:
            if k >= len(t["tokens"]) - 1:
                continue
            check_resources()
            history = plain.new_tensor([t["tokens"][:k]])
            n, p = [torch.cat((prefix, history), dim=1) for prefix in (plain, cued)]
            with host.mixer.scales({}):
                a, b = host.response(n), host.response(p)
            with host.mixer.scales({key: dose}):
                c = host.response(n)
            logits = host.next_token_logits(torch.cat([a, b, c])).float()
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite readout")
            x, y, z = logits.argmax(dim=-1).tolist()
            rows[str(k)].append((x, y, z, t["tokens"][k]))
    return {
        "pairs": len(pairs),
        "strength": strength,
        "positions": {k: summary(v) for k, v in rows.items()},
    }


def summary(values):
    return {
        "observations": len(values),
        "cued_matches_saved": sum(b == target for a, b, c, target in values),
        "cued_differs": sum(a != b for a, b, c, _ in values),
        "moved_to_cued": sum(a != b and c == b for a, b, c, _ in values),
        "retained_plain": sum(a != b and c == a for a, b, c, _ in values),
        "other": sum(a != b and c not in (a, b) for a, b, c, _ in values),
        "left_agreement": sum(a == b and c != a for a, b, c, _ in values),
    }


def main():
    import argparse
    from pathlib import Path

    from particle_sliders_vibe import file_digest, read_json, write_json
    from particle_sliders_vibe.text_device import text_host

    from muse_glimmer_sliders import MODEL

    if __package__:
        from .check_demo import verify_publication
    else:
        from check_demo import verify_publication

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "plan", "snapshot", "adapter", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.fit.resolve()):
        p.error("Use a new file outside the original run")
    plan = read_json(a.plan)
    verify_publication(a.fit, a.adapter, plan, snapshot=a.snapshot)
    pairs = read_json(a.fit / "teachers.json")["qualified"]
    with text_host(MODEL, a.snapshot, max_tokens=plan["max_tokens"]) as host:
        host.load_adapter("probe", a.adapter)
        result = probe(host, pairs, "probe", 1.0)
        raw_strength = effective_dose(result["strength"], host.alphas["probe"])
    write_json(
        a.out,
        {
            "artifact_sha256": file_digest(a.adapter),
            "raw_strength": raw_strength,
            **result,
        },
    )


if __name__ == "__main__":
    main()
