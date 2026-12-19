"""Compare Vibe fits on a single verified Studio teacher collection."""

import argparse
import json
from pathlib import Path

from particle_sliders import engine
from particle_sliders_vibe import file_digest, read_json, write_json
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_backend import prompt_key
from particle_sliders_vibe.text_device import text_host
from particle_sliders_vibe.text_model import PROFILE, geometry, require_formulation
from particle_sliders_vibe.text_workflow import TEACHER_TARGET, reserved_prompt_keys
from safetensors import safe_open

from muse_glimmer_sliders import MODEL, native
from muse_glimmer_sliders.backend import TARGETS, identity

if __package__:
    from . import compare, decisions, trajectory
else:
    import compare
    import decisions
    import trajectory


def plan_for(fit):
    here = Path(__file__).parent
    plan = read_json(here / "kvothe-road-rates.json")
    study = read_json(here / plan["source"])
    selected = read_json(here / plan["selection"])["selection"]
    teachers = read_json(fit / "teachers.json")
    pairs = teachers["qualified"]
    if len(pairs) != TEACHER_TARGET or teachers["vibe"] != study["effect"]:
        raise ValueError("Expected the completed Road teacher collection")
    seen = reserved_prompt_keys(complete_replies=True) | {
        prompt_key(x["prompt"]) for x in [*teachers["attempts"], *pairs]
    }
    keys = [prompt_key(s) for s in [*selected, *study["confirmation"]]]
    if len(keys) != 12 or len(set(keys)) != 12 or not all(keys) or set(keys) & seen:
        raise ValueError(
            "Keep selection and reserved questions separate from every teaching attempt"
        )
    return {**plan, "selection": selected, "effect": study["effect"]}, pairs


def check_runtime(plan):
    preset = engine.DEFAULT_PRESET
    recipe = engine.get_recipe(preset)
    if (
        require_formulation(fresh=True) != plan["release"]
        or engine.PG_VERSION != plan["release"]
        or preset != plan["preset"]
        or preset != recipe.effective_critic_formulation
        or recipe.name != preset
        or PROFILE != plan["formulation"]
        or geometry()["preset"] != preset
    ):
        raise ValueError("Install the pinned Joint2 training game")


def verify(path, plan, rates, step, archived=False):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["text_vibe"])
    pg, preset = (
        ("0.18.1", "unified_v20") if archived else (plan["release"], plan["preset"])
    )
    expected = {
        "identity": identity(),
        "targets": list(TARGETS),
        "formulation": plan["formulation"],
        "particlegan": pg,
        "preset": preset,
        "geometry": geometry(pg_version=pg),
        "weights": "raw",
        "ema_decay": None,
        "seed": plan["seed"],
        "updates": step,
        "schedule_horizon": plan["horizon"],
        "rates": {
            "g": rates["generator_lr"],
            "d": rates["critic_lr"],
            "particle": 0.03,
        },
    }
    if any(k not in meta or meta[k] != v for k, v in expected.items()):
        raise ValueError("Checkpoint does not match this engine, model and fit plan")
    return file_digest(path)


def candidate(scores):
    """Require breadth before maximizing mean gain. This is only a development screen."""
    eligible = [
        x
        for x in scores
        if x.get("gain") is not None
        and x["gain"] > 0
        and len(x["gains"]) == 4
        and sum(g >= 0.1 for g in x["gains"]) >= 2
    ]
    if not eligible:
        return None
    return max(
        eligible, key=lambda r: (r["gain"], min(r["gains"]), -r["alpha"], -r["updates"])
    )


def arm_weights(root, plan, i):
    arm = root / f"arm-{i}"
    raw = arm / "trained.safetensors"
    return {
        step: raw if step == plan["steps"] else arm / f"raw-{step}.safetensors"
        for step in plan["checkpoints"]
    }


def run(host, source, root, plan, pairs, rows, arm, fit_only):
    if arm == "studio":
        if fit_only:
            raise ValueError("The Studio arm is already trained")
        trajectory.load_source(source, plan["selection"])
        rates = plan["rates"][0]
        weights = {336: source / "trained.safetensors"}
    else:
        arm = int(arm)
        rates = plan["rates"][arm]
        weights = arm_weights(root, plan, arm)
        # Use the shared Vibe fitter. Its quarterly RAWs share one schedule.
        if not weights[plan["steps"]].exists():
            compare.run_arm(
                host, {**plan, "checkpoints": []}, root, None, rows, None, arm
            )
    path = root / f"arm-{arm}"
    for step, raw in weights.items():
        sha = verify(raw, plan, rates, step, archived=arm == "studio")
        compare.bind(
            path / f"step-{step}" / "engine.json",
            {"sha256": sha, "frozen": read_json(root / "frozen.json")},
        )
        compare.log("verified", arm, step, sha)
    compare.clear(host)
    if fit_only:
        return
    judge = compare.StudyJudge(root, plan["effect"])
    off = compare.baseline(host, plan, "selection", root, judge)
    scores = []
    for step, raw in weights.items():
        compare.clear(host)
        host.load_adapter("probe", raw, calibrated=False)
        directory = path / f"step-{step}"
        if step == 336 and not (directory / "decisions.json").exists():
            d = decisions.probe(host, pairs, "probe", 1.0, offsets=(0, 1, 2))
            write_json(directory / "decisions.json", d)
            compare.log("decisions", arm, d)
        for alpha in plan["strengths"]:
            result = compare.evaluate(host, "selection", off, judge, directory, alpha)
            row = {
                "arm": arm,
                **rates,
                "updates": step,
                "alpha": alpha,
                "sha256": file_digest(raw),
                **result,
            }
            compare.log("selection", row)
            scores.append(row)
            write_json(path / "scores.json", scores)
    compare.log("arm candidate", candidate(scores))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=["0", "1", "2", "studio"], required=True)
    p.add_argument("--fit-only", action="store_true")
    a = p.parse_args()
    if a.out.resolve().is_relative_to(a.fit.resolve()):
        p.error("Use a separate study directory")
    plan, pairs = plan_for(a.fit)
    check_runtime(plan)
    rows = native._rows({"frozen_source": a.fit, "vibe": plan["effect"]})
    compare.bind(a.out / "frozen.json", read_json(a.fit / "frozen-source.json"))
    compare.bind(
        a.out / "plan.json",
        {"plan": plan, "model": identity(), "judge": JEV, "rows": len(rows)},
    )
    with text_host(MODEL, a.snapshot, max_tokens=plan["max_tokens"]) as host:
        run(host, a.fit, a.out, plan, pairs, rows, a.arm, a.fit_only)


if __name__ == "__main__":
    main()
