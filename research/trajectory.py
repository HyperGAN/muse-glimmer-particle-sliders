"""Compare a Studio RAW with a refit on the same teachers' opening tokens."""

import argparse
from pathlib import Path

import torch
from particle_sliders.backends import PreparedResponse, ResponseRow
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_backend import prompt_key
from particle_sliders_vibe.text_device import check_resources, text_host
from particle_sliders_vibe.text_model import fit
from particle_sliders_vibe.text_workflow import (
    TEACHER_TARGET,
    evaluation_plan,
    load_completed_fit,
    reserved_prompt_keys,
)

from muse_glimmer_sliders import MODEL
from muse_glimmer_sliders.backend import identity

if __package__:
    from .compare import StudyJudge, baseline, bind, clear, evaluate, log
else:
    from compare import StudyJudge, baseline, bind, clear, evaluate, log


def _responses(pair):
    neutral, positive = (pair[k] for k in ("neutral", "positive"))
    if any(
        r.get("finish_reason") != "stop" or not r["tokens"] for r in (neutral, positive)
    ):
        raise ValueError("Expected complete teaching replies")
    return tuple(neutral["tokens"][:-1]), tuple(positive["tokens"][:-1])


def standard(pair):
    """Reconstruct the default full-reply positions independently of the fitter."""
    n, p = _responses(pair)
    shorter, longer = sorted((n, p), key=len)
    # The fitter counts the stop ID when finding the midpoint, then omits
    # it from every history. On a tie the positive reply is the longer one.
    middle = (len(longer) + 1) // 2
    return tuple(dict.fromkeys(((), n[:4], n[:12], shorter, longer[:middle], longer)))


def histories(pair):
    """Keep the first token prediction, then follow both plausible histories."""
    n, p = _responses(pair)
    # In particular, observe the token AFTER a common first word. Leave stop
    # tokens out of all input histories, including the two ending probes.
    return tuple(
        dict.fromkeys([p[:i] for i in (0, 1, 2, 4, 8, 12, 20)] + [n[:4], p, n])
    )


def openings(pair):
    """Follow the first nine teacher decisions, a neutral prefix and both ends."""
    n, p = _responses(pair)
    return tuple(dict.fromkeys([p[:i] for i in range(9)] + [n[:4], p, n]))


@torch.no_grad()
def prepare(host, pairs, *, policy=histories):
    rows = []
    with host.mixer.scales({}):
        for pair in pairs:
            plain = host.encode(pair["prompt"])
            cued = host.encode(pair["prompt"], pair["cue"])
            for history in policy(pair):
                check_resources()
                suffix = plain.new_tensor([history])
                n, p = (torch.cat((prefix, suffix), dim=1) for prefix in (plain, cued))
                row = ResponseRow(
                    neutral=n.cpu(),
                    positive=p.cpu(),
                    negative=None,
                    latent=suffix.cpu(),
                )
                rows.append(
                    PreparedResponse(
                        row, host.response(p).cpu(), host.response(n).cpu()
                    )
                )
    return rows


def load_source(source, selection):
    saved = read_json(source / "fit-complete.json")
    binding = saved["binding"]
    if binding["model"] != identity() or binding["max_tokens"] != 4096:
        raise ValueError("Expected a full Muse Glimmer 1.5 fit")
    record = load_completed_fit(
        source, saved["vibe"], binding, evaluation_plan(MODEL, 4096)
    )
    teachers = read_json(source / "teachers.json")
    pairs = teachers["qualified"]
    if len(pairs) != TEACHER_TARGET or teachers["vibe"] != record["vibe"]:
        raise ValueError("Incomplete or mismatched teacher collection")
    used = reserved_prompt_keys(complete_replies=True) | {
        prompt_key(p["prompt"]) for p in [*teachers["attempts"], *pairs]
    }
    keys = {prompt_key(s) for s in selection}
    if len(keys) != 4 or len(selection) != 4 or "" in keys or keys & used:
        raise ValueError("Need four distinct selection questions outside the fit")
    meta = record["fit"]
    params = {
        "steps": meta["updates"],
        "horizon": meta["schedule_horizon"],
        "seed": meta["seed"],
        "generator_lr": meta["rates"]["g"],
        "critic_lr": meta["rates"]["d"],
        "formulation": meta["formulation"],
    }
    return record, pairs, params


def run(host, source, root, plan):
    record, pairs, params = load_source(source, plan["selection"])
    binding = {
        "fit": digest(record),
        "parameters": params,
        "judge": JEV,
        "plan": plan,
        "histories": digest([histories(pair) for pair in pairs]),
    }
    bind(root / "binding.json", binding)
    judge = StudyJudge(root, record["vibe"])
    off = baseline(host, plan, "selection", root, judge)
    refit = root / "onset" / "trained.safetensors"
    results = []
    for label, raw in (("original", source / "trained.safetensors"), ("onset", refit)):
        clear(host)
        if label == "onset" and not raw.exists():
            raw.parent.mkdir(exist_ok=True)
            log("preparing", label, len(pairs))
            rows = prepare(host, pairs)
            log("fit", len(rows), params)
            fit(
                host,
                rows,
                raw,
                **params,
                progress=lambda i, n: (
                    log("step", i, n) if i == 1 or i % 16 == 0 or i == n else None
                ),
            )
            clear(host)
        bind(root / label / "artifact.json", {"sha256": file_digest(raw)})
        host.load_adapter("probe", raw, calibrated=False)
        for alpha in plan["strengths"]:
            result = evaluate(host, "selection", off, judge, root / label, alpha)
            row = {"policy": label, "alpha": alpha, **result}
            log("screen", row)
            results.append(row)
            write_json(root / "screen.json", results)
    log("done", len(results), "trials")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plan = {
        "selection": read_json(Path(__file__).with_name("kvothe.json"))["selection"],
        "max_tokens": 384,
        "strengths": [0.875, 1.0, 1.25, 1.5, 2.0],
    }
    load_source(args.fit, plan["selection"])
    # Keep the diagnostic separate from the application run and all its receipts.
    if args.out.resolve().is_relative_to(args.fit.resolve()):
        p.error("Choose a separate output directory")
    with text_host(MODEL, args.snapshot, max_tokens=plan["max_tokens"]) as host:
        run(host, args.fit, args.out, plan)


if __name__ == "__main__":
    main()
