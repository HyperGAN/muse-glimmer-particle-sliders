"""Prepare an independent longer fit using the original frozen teacher cohort."""

import argparse
from pathlib import Path
from shutil import copyfile

from particle_sliders_vibe import digest, file_digest, read_json, write_json
from particle_sliders_vibe.text_backend import prompt_key
from particle_sliders_vibe.text_workflow import TEACHER_TARGET, qualified_pair

if __package__:
    from .compare import validate_plan, validated_reserve
else:
    from compare import validate_plan, validated_reserve


def depth_plan(original, changes, reserve=None):
    if set(changes) != {
        "horizon",
        "steps",
        "checkpoints",
        "strengths",
        "rates",
        "max_tokens",
        "confirmation",
    }:
        raise ValueError(
            "A refit cannot change training prompts, cues, seed or evaluation criteria"
        )
    plan = {**original, **changes, "teacher_max_tokens": original["max_tokens"]}
    occupied = original["train"] + (reserve or {}).get("train", [])
    validate_plan({**plan, "train": occupied})
    seen = {prompt_key(p) for p in original["confirmation"]}
    if any(prompt_key(p) in seen for p in plan["confirmation"]):
        raise ValueError("Use fresh confirmation questions for the refit")
    return plan


def frozen_cohort(source, original, reserve):
    """Validate the fixed-panel history before giving it to another fit."""
    frozen = read_json(source / "frozen.json")
    if file_digest(source / "frozen.pt") != frozen["sha256"]:
        raise ValueError("Frozen teacher cache changed")
    pairs, paths = [], []
    tasks = original["train"] + (reserve or {}).get("train", [])
    for index, prompt in enumerate(tasks):
        path = source / "teachers" / f"{index:02d}.json"
        if not path.is_file():
            raise ValueError("Incomplete original cohort")
        record = read_json(path)
        if record["prompt"] != prompt:
            raise ValueError("Original teacher prompt changed")
        paths.append(path)
        if record["qualified"]:
            pairs.append(qualified_pair(record))
            if len(pairs) == TEACHER_TARGET:
                break
    if len(pairs) != TEACHER_TARGET or digest(pairs) != frozen["pairs"]:
        raise ValueError("Admitted pairs differ from the frozen cohort")
    return frozen, pairs, paths


def prepare(source, root, changes):
    binding = read_json(source / "plan.json")
    original = binding["plan"]
    reserve = validated_reserve(original, None, source)
    plan = depth_plan(original, changes, reserve)
    _, _, paths = frozen_cohort(source, original, reserve)
    # Keep the original model and judge bound. Do not copy checkpoints, scores
    # or previous winners into this study.
    root.mkdir(parents=True, exist_ok=False)
    (root / "teachers").mkdir()
    for name in ("frozen.json", "frozen.pt"):
        copyfile(source / name, root / name)
    for path in paths:
        copyfile(path, root / "teachers" / path.name)
    if reserve:
        write_json(root / "reserve.json", reserve)
    write_json(root / "plan.json", {**binding, "plan": plan})
    write_json(root / "refit.json", plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--changes", type=Path, default=Path(__file__).with_name("kvothe-depth.json")
    )
    args = parser.parse_args()
    prepare(args.source, args.out, read_json(args.changes))


if __name__ == "__main__":
    main()
