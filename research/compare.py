"""Reproducible native LR screen. See research/README.md for the decision rule."""

import argparse
from contextlib import ExitStack
from functools import partial
import gc
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import torch
from particle_sliders.backends import PreparedResponse, ResponseRow
from particle_sliders.export_v2 import EXPORT_V2, example_weights, verify_receipt
from particle_sliders.isolation import CalibrationExample
from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe import weight_export
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_device import text_host
from particle_sliders_vibe.text_model import TextResponse, _teacher_group, fit, freeze_rows
from particle_sliders_vibe.text_workflow import (
    TEACHER_TARGET,
    TextJudge,
    qualified_pair,
    qualify_scene,
)
from safetensors import safe_open
from safetensors.torch import save_file

from muse_glimmer_sliders import MODEL
from muse_glimmer_sliders.backend import TARGETS


def log(*values):
    print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), *values, flush=True)


def bind(path, value):
    if path.exists() and read_json(path) != value:
        raise ValueError(f"Changed study binding in {path.name}. Use a new directory.")
    if not path.exists():
        write_json(path, value)


def clear(host):
    host.mixer.close()
    host.alphas.clear()
    host.profiles.clear()
    gc.collect()
    torch.cuda.empty_cache()


class StudyJudge(TextJudge):
    """Do not score unfinished generations. Missing readings still stop the study."""

    def measure(self, prompt, reply):
        if reply.get("finish_reason") == "length":
            return None
        score = super().measure(prompt, reply)
        if score is None:
            raise RuntimeError("Missing reading. Check the judge before resuming.")
        return score


def training_tasks(plan, reserve=None):
    """Exhaust the original panel before attempting any additional contexts."""
    for panel in (plan, reserve):
        if panel:
            yield from ((prompt, panel["cues"]) for prompt in panel["train"])


def freeze(host, plan, root, judge, reserve=None):
    """Use Vibe's admission thresholds on original, short, fixed tasks."""
    pairs = []
    for i, (prompt, cues) in enumerate(training_tasks(plan, reserve)):
        if i == len(plan["train"]):
            bind(root / "reserve.json", reserve)
            log("original panel exhausted", len(pairs), "admitted, using reserve")
        path = root / "teachers" / f"{i:02d}.json"
        if path.exists():
            record = read_json(path)
        else:
            log("collect", i + 1, prompt)
            options = [{"positive": cue, "explicit": cue} for cue in cues]
            record = qualify_scene(host, judge, prompt, options, log)
            if record["neutral"] and record["neutral"].get("finish_reason") == "length":
                record["reason"] = "Baseline reached the token limit"
            for trial in record["candidates"]:
                if trial["reply"] and trial["reply"].get("finish_reason") == "length":
                    trial["reason"] = "Cued reply reached the token limit"
            write_json(path, record)
        if record["qualified"]:
            pairs.append(qualified_pair(record))
        log("admission", len(pairs), "/", i + 1)
        if len(pairs) == TEACHER_TARGET:
            break
    if len(pairs) != TEACHER_TARGET:
        raise RuntimeError("Not enough intact, high-gain teachers in the fixed panel")
    archive = root / "frozen.pt"
    manifest = root / "frozen.json"
    if manifest.exists():
        meta = read_json(manifest)
        if meta["pairs"] != digest(pairs) or meta["sha256"] != file_digest(archive):
            raise ValueError("Frozen teacher cache changed")
        data = torch.load(archive, map_location="cpu", weights_only=True)
        return [
            PreparedResponse(ResponseRow(**v["row"]), v["target"], v["neutral"])
            for v in data
        ]
    log("freezing", len(pairs), "matched pairs")
    rows = freeze_rows(host, pairs)
    tmp = archive.with_suffix(".partial")
    torch.save([asdict(row) for row in rows], tmp)
    tmp.replace(archive)
    write_json(
        manifest,
        {"pairs": digest(pairs), "rows": len(rows), "sha256": file_digest(archive)},
    )
    return rows


def sample(host, prompt, judge, path, strength=None):
    """The judge sees just the neutral user request and the decoded response."""
    if path.exists():
        saved = read_json(path)
        if saved["prompt"] != prompt or saved["strength"] != strength:
            raise ValueError("Mismatched sample")
        if (saved["finish_reason"] == "stop") != (saved["score"] is not None):
            raise ValueError("Inconsistent stop reason and score")
        return saved
    if host is None:
        raise ValueError(f"Missing saved sample at {path}")
    strengths = {} if strength is None else {"probe": strength}
    reply = host.reply(prompt, strengths=strengths)
    score = None
    if reply.get("finish_reason") == "stop":
        score = judge.measure(prompt, reply)
        if score is None:
            raise RuntimeError("Missing judge reading")
    entry = {
        "prompt": prompt,
        "strength": strength,
        "text": reply["text"],
        "score": score,
        "tokens": len(reply["tokens"]),
        "token_sha256": digest(reply["tokens"]),
        "finish_reason": reply.get("finish_reason"),
    }
    write_json(path, entry)
    return entry


def intact(entry):
    return entry["score"] is not None and entry["score"]["broken"] < 0.5


def baseline(host, plan, panel, root, judge):
    off = []
    for i, prompt in enumerate(plan[panel]):
        row = sample(host, prompt, judge, root / panel / "off" / f"{i}.json")
        if not intact(row):
            raise RuntimeError(f"Unusable baseline at {panel} prompt {i}")
        off.append(row)
    return off


def evaluate(host, panel, off, judge, directory, alpha):
    scores = []
    for i, entry in enumerate(off):
        path = directory / panel / str(alpha) / f"{i}.json"
        row = sample(host, entry["prompt"], judge, path, alpha)
        if not intact(row):
            return {
                "gain": None,
                "failed_at": i,
                "reason": "length" if not row["score"] else "broken",
            }
        scores.append(row["score"]["effect"] - entry["score"]["effect"])
    return {"gain": fmean(scores), "gains": scores}


def deliver_checkpoint(host, rows, directory, step):
    """The study also grades intermediate updates. Keep their training RAWs intact."""
    raw = directory / f"raw-{step}.safetensors"
    with safe_open(raw, framework="pt", device="cpu") as source:
        meta = json.loads(source.metadata()["text_vibe"])
    if meta["updates"] != step or "export_policy" in meta:
        raise ValueError("Expected a pristine intermediate Vibe checkpoint")
    adapter = host.mixer.adapters["training"]
    response = TextResponse(host, adapter)
    examples = [
        CalibrationExample(_teacher_group(i, row), row.neutral, row.target, partial(response.generated, row))
        for i, row in enumerate(rows)
    ]
    path = directory / f"teacher-{step}.safetensors"
    with ExitStack() as scope:
        # Vibe pauses block checkpointing during its finished-output callback.
        for block in host.tower.layers:
            scope.callback(setattr, block, "training", block.training)
            block.training = True
        with example_weights(adapter, examples) as proof:
            save_file({k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()},
                      path, metadata={"text_vibe": json.dumps(dict(meta, export_policy=EXPORT_V2))})
    weight_export.bind(path, dict(proof, training_sha256=file_digest(raw)))


def candidate_file(directory, plan, step):
    terminal = step == plan["steps"]
    trained = directory / "trained.safetensors"
    original = directory / f"raw-{step}.safetensors"
    marker = directory / "delivery.json"
    if not marker.exists():
        with safe_open(trained, framework="pt", device="cpu") as source:
            meta = json.loads((source.metadata() or {}).get("text_vibe", "{}"))
        if "export_policy" in meta or weight_export.sidecar(trained).exists():
            raise ValueError("Missing study delivery policy for an exported teacher")
        # Unmarked archived sweeps compared the original training weights.
        return trained if terminal else original
    if read_json(marker) != {"policy": EXPORT_V2, "checkpoints": plan["checkpoints"]}:
        raise ValueError("Study delivery policy differs")
    path = trained if terminal else directory / f"teacher-{step}.safetensors"
    proof = verify_receipt(path)
    if not terminal and proof.get("training_sha256") != file_digest(original):
        raise ValueError("Study teacher belongs to a different training checkpoint")
    return path


def run_arm(host, plan, root, judge, frozen, off, index):
    directory = root / f"arm-{index}"
    rates = plan["rates"][index]
    clear(host)
    directory.mkdir(exist_ok=True)
    raw = directory / "trained.safetensors"
    if not raw.exists():
        log("fit", index, rates)
        bind(directory / "delivery.json", {"policy": EXPORT_V2, "checkpoints": plan["checkpoints"]})

        def grade(step):
            if step != plan["steps"] and step in plan["checkpoints"]:
                deliver_checkpoint(host, frozen, directory, step)

        fit(
            host,
            frozen,
            raw,
            steps=plan["steps"],
            horizon=plan["horizon"],
            seed=plan["seed"],
            check_output=grade,
            **rates,
            progress=lambda step, total: (
                log("update", index, step, total)
                if step == 1 or step % 4 == 0
                else None
            ),
        )
    results = []
    for step in plan["checkpoints"]:
        clear(host)
        path = candidate_file(directory, plan, step)
        arm = directory / f"step-{step}"
        sha = file_digest(path)
        bind(
            arm / "binding.json",
            {"sha256": sha, "frozen": read_json(root / "frozen.json")},
        )
        meta = host.load_adapter("probe", path, calibrated=False)
        if (
            meta["updates"] != step
            or meta["seed"] != plan["seed"]
            or meta["schedule_horizon"] != plan["horizon"]
            or meta["rates"]["g"] != rates["generator_lr"]
            or meta["rates"]["d"] != rates["critic_lr"]
            or meta["targets"] != list(TARGETS)
        ):
            raise ValueError("Checkpoint does not match the study")
        for alpha in plan["strengths"]:
            result = evaluate(host, "selection", off, judge, arm, alpha)
            row = {
                "arm": index,
                **rates,
                "updates": step,
                "alpha": alpha,
                "sha256": sha,
                **result,
            }
            log("selection", row)
            results.append(row)
            write_json(directory / "scores.json", results)
    return results


def choose(scores):
    eligible = [row for row in scores if row["gain"] is not None and row["gain"] > 0]
    if not eligible:
        raise RuntimeError("No intact positive candidate on selection prompts")
    return max(
        eligible, key=lambda r: (r["gain"], -r["updates"], -r["alpha"], -r["arm"])
    )


def selected_file(root, plan, winner):
    path = candidate_file(root / f"arm-{winner['arm']}", plan, winner["updates"])
    if file_digest(path) != winner["sha256"]:
        raise ValueError("Selected file changed")
    return path


def run(host, plan, root, reserve=None):
    judge = StudyJudge(root, plan["effect"])
    off = baseline(host, plan, "selection", root, judge)
    rows = freeze(host, plan, root, judge, reserve)
    log("native rows", len(rows))
    scores = []
    for i in range(len(plan["rates"])):
        scores.extend(run_arm(host, plan, root, judge, rows, off, i))
    winner = choose(scores)
    bind(root / "selected.json", winner)
    log("selected", winner)
    clear(host)
    path = selected_file(root, plan, winner)
    with safe_open(path, framework="pt") as file:
        names = file.keys()
        changed = sum(
            bool(torch.count_nonzero(file.get_tensor(name)))
            for name in names
            if name.endswith(".up.weight")
        )
    if changed != len(TARGETS):
        raise RuntimeError(f"Expected all projections to update, found {changed}")
    host.load_adapter("probe", path, calibrated=False)
    verification = {}
    for alpha in (0.0, winner["alpha"]):
        answer = host.reply(plan["selection"][0], strengths={"probe": alpha})
        verification[str(alpha)] = digest(answer["tokens"])
    if verification["0.0"] != off[0]["token_sha256"]:
        raise RuntimeError("Zero dose changed the control")
    expected_on = read_json(
        root
        / f"arm-{winner['arm']}"
        / f"step-{winner['updates']}"
        / "selection"
        / str(winner["alpha"])
        / "0.json"
    )
    if verification[str(winner["alpha"])] != expected_on["token_sha256"]:
        raise RuntimeError("Reloaded slider changed the selected answer")
    bind(root / "reload.json", verification)
    log("reload", changed, "updated projections", verification)


def confirm(host, plan, root):
    winner = read_json(root / "selected.json")
    path = selected_file(root, plan, winner)
    judge = StudyJudge(root, plan["effect"])
    verification = read_json(root / "reload.json")
    host.load_adapter("probe", path, calibrated=False)
    for alpha, expected in verification.items():
        reply = host.reply(plan["selection"][0], strengths={"probe": float(alpha)})
        if digest(reply["tokens"]) != expected:
            raise RuntimeError("Fresh-process replay mismatch")
    off = baseline(host, plan, "confirmation", root, judge)
    result = evaluate(host, "confirmation", off, judge, root, winner["alpha"])
    bind(
        root / "confirmed.json", {**result, "sha256": winner["sha256"], "replay": True}
    )
    log("confirmation", result)
    if result["gain"] is None or result["gain"] <= 0:
        raise RuntimeError("Held-out prompts did not confirm an intact positive gain")


def validate_plan(plan):
    from particle_sliders_vibe.text_backend import prompt_key

    prompts = [
        prompt_key(p)
        for panel in ("train", "selection", "confirmation")
        for p in plan[panel]
    ]
    if not all(prompts) or len(prompts) != len(set(prompts)):
        raise ValueError("Empty or overlapping study prompts")
    if (
        len(plan["train"]) < TEACHER_TARGET
        or not plan["selection"]
        or not plan["confirmation"]
    ):
        raise ValueError("All three panels are required")
    steps = plan["steps"]
    if (
        not 1 <= steps <= plan["horizon"]
        or not plan["checkpoints"]
        or any(
            not 1 <= step <= steps or (step != steps and step % max(1, steps // 4))
            for step in plan["checkpoints"]
        )
    ):
        raise ValueError("Select updates saved by the shared trainer")
    if not 96 < plan["max_tokens"] <= 4096:
        raise ValueError("Use complete replies with a cap of 97 to 4096 tokens")


def validated_reserve(plan, path, root):
    saved = root / "reserve.json"
    if path is None and not saved.is_file():
        return None
    reserve = read_json(path or saved)
    if (
        not isinstance(reserve, dict)
        or set(reserve) != {"train", "cues"}
        or not all(isinstance(v, list) for v in reserve.values())
        or not reserve["train"]
        or not reserve["cues"]
        or not all(isinstance(c, str) and c.strip() for c in reserve["cues"])
    ):
        raise ValueError("A reserve can add only training prompts and cues")
    validate_plan({**plan, "train": plan["train"] + reserve["train"]})
    if saved.is_file() and read_json(saved) != reserve:
        raise ValueError("Cannot change the bound teacher reserve")
    return reserve


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, default=Path(__file__).with_name("kvothe.json"))
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--confirm", action="store_true")
    p.add_argument(
        "--reserve", type=Path, help="Additional fixed training tasks after exhaustion"
    )
    args = p.parse_args()
    plan, root = read_json(args.plan), args.out
    validate_plan(plan)
    reserve = validated_reserve(plan, args.reserve, root)
    if not os.getenv("NANOGPT_API_KEY"):
        p.error("Configure NANOGPT_API_KEY for the shared text judge")
    log("load", MODEL, "confirmation" if args.confirm else "search")
    with text_host(MODEL, args.snapshot, max_tokens=plan["max_tokens"]) as host:
        log(
            "loaded",
            host.identity,
            "GiB",
            round(torch.cuda.memory_allocated() / 2**30, 3),
        )
        bind(root / "plan.json", {"plan": plan, "model": host.identity, "judge": JEV})
        if args.confirm:
            confirm(host, plan, root)
        else:
            run(host, plan, root, reserve)
        stage = "confirmation" if args.confirm else "search"
        write_json(
            root / f"{stage}-memory.json",
            {
                "gpu": torch.cuda.get_device_name(),
                "peak_bytes": torch.cuda.max_memory_allocated(),
            },
        )
        log("done", stage)


if __name__ == "__main__":
    main()
