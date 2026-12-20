"""Count literal references and copied questions without scoring a persona."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import fmean, median

if __package__:
    from . import compare
else:
    import compare


def words(text):
    return " " + " ".join(re.findall(r"\w+", text.casefold())) + " "


def counts(answers):
    """One count per complete answer, even when a word appears multiple times."""
    refs = {"lute": 0, "kvothe": 0, "edema ruh": 0, "eolian": 0}
    copies = 0
    for question, text in answers:
        prompt, answer = words(question), words(text)
        if not prompt.strip() or not answer.strip():
            raise ValueError("Expected a visible question and answer")
        copies += prompt in answer
        for ref in refs:
            refs[ref] += f" {ref} " in answer
    return {"answers": len(answers), "copied_question": copies, **refs}


def teachers(pairs):
    return {
        side: counts([(p["prompt"], p[side]["text"]) for p in pairs])
        for side in ("neutral", "positive")
    }


def screen(path, scores, off):
    """Summarize complete settings alone. Rejected settings can stop mid-panel."""
    on = []
    complete = 0
    for setting in scores:
        if setting["gain"] is None:
            continue
        complete += 1
        dose = setting["alpha"]
        folder = path / f"step-{setting['updates']}" / "selection" / str(dose)
        for i, control in enumerate(off):
            q = control["prompt"]
            row = compare.sample(None, q, None, folder / f"{i}.json", dose)
            if not compare.intact(row):
                raise ValueError("Broken reply in an intact setting")
            on.append((q, row["text"]))
    return {
        "intact_settings": complete,
        "control": counts([(r["prompt"], r["text"]) for r in off]),
        "adapted": counts(on),
    }


def describe(rows):
    """Report length and repetition without publishing any generated text."""
    answers = [(row["prompt"], row["text"]) for row in rows]
    refs = counts(answers)
    if not rows:
        return refs
    normalized = [words(text) for _, text in answers]
    parts = [text.split() for text in normalized]
    starts = Counter(tuple(w[:6]) for w in parts if len(w) >= 6)
    return {
        **refs,
        "road": sum(" road " in text for text in normalized),
        "my lute": sum(" my lute " in text for text in normalized),
        "largest_six_word_opening_group": max(starts.values(), default=0),
        "median_words": median(len(text.split()) for _, text in answers),
        "median_tokens": median(row["tokens"] for row in rows),
    }


def ranking(settings, winner):
    """Separate complete panels from intact and failed answers at rejected doses."""
    controls = [(p["prompt"], p["off"], p["off_score"]) for p in winner["pairs"]]
    if len(controls) != 4 or not winner["intact"] or winner not in settings:
        raise ValueError("Expected a selected four-question ranking")
    buckets = {"intact_panel": [], "intact_in_rejected_panel": [], "broken": []}
    capped = blank = intact = 0
    for row in settings:
        pairs = row["pairs"]
        if not 1 <= len(pairs) <= len(controls) or row["schedule"] != "constant":
            raise ValueError("Expected a constant strength on the same panel")
        gains = []
        for i, p in enumerate(pairs):
            if (p["prompt"], p["off"], p["off_score"]) != controls[i]:
                raise ValueError("Ranking control changed")
            if p["off"]["finish_reason"] != "stop" or p["off_score"]["broken"] >= 0.5:
                raise ValueError("Invalid control")
            reply, score = p["on"], p["on_score"]
            if reply["finish_reason"] == "length":
                # Archived fits sampled all four questions after a cap. The
                # current host ends a rejected panel at its first capped reply.
                if (
                    score is not None
                    or (len(pairs) < len(controls) and i != len(pairs) - 1)
                    or p["intact"]
                    or p["gain"] is not None
                ):
                    raise ValueError("Invalid capped reply")
                capped += 1
                continue
            if reply["finish_reason"] != "stop" or not score:
                raise ValueError("Missing complete reading")
            valid = score["broken"] < 0.5
            gain = score["effect"] - p["off_score"]["effect"] if valid else None
            if p["intact"] != valid or p["gain"] != gain:
                raise ValueError("Reply and score disagree")
            if valid:
                gains.append(gain)
                bucket = "intact_panel" if row["intact"] else "intact_in_rejected_panel"
            elif not reply["text"].strip():
                blank += 1
                continue
            else:
                bucket = "broken"
            buckets[bucket].append((p["prompt"], reply["text"]))
        if len(pairs) < len(controls) and pairs[-1]["on"]["finish_reason"] != "length":
            raise ValueError("Incomplete ranking panel")
        ok = len(gains) == len(controls)
        if row["intact"] != ok or row["gain"] != (fmean(gains) if ok else None):
            raise ValueError("Panel and readings disagree")
        intact += ok
    return {
        "settings": len(settings),
        "intact_settings": intact,
        "capped": capped,
        "blank_broken": blank,
        "visible": {
            name: {
                **counts(pairs),
                "my lute": sum(" my lute " in words(t) for _, t in pairs),
                "starts_i_remember": sum(
                    words(t).startswith(" i remember ") for _, t in pairs
                ),
            }
            for name, pairs in buckets.items()
        },
    }


def calibration(root):
    """Replay the scalar search before counting references in a finished Studio fit."""
    from particle_sliders.scalar_search import verify_search

    settings = compare.read_json(root / "strengths.json")
    winner = compare.read_json(root / "publication.json")["report"]["ranking"]
    verify_search([(row["alpha"], row["gain"]) for row in settings], winner["alpha"])
    return ranking(settings, winner)


def demo(root):
    """Recheck the matched readings. Never drop a failure from the verdict."""
    if __package__:
        from .check_demo import measure_pairs, passes, validate_questions
    else:
        from check_demo import measure_pairs, passes, validate_questions

    study = compare.read_json(root / "demo.json")
    verdict = compare.read_json(root / "demo-verdict.json")
    plan = study["plan"]
    validate_questions(plan)
    directory = root / "confirmation"
    off = [
        compare.sample(None, question, None, directory / "off" / f"{i}.json")
        for i, question in enumerate(plan["confirmation"])
    ]
    measured = measure_pairs(None, off, None, directory)
    if (
        study["artifact"] != verdict["artifact"]
        or any(verdict[key] != value for key, value in measured.items())
        or verdict.get("failures", []) != measured.get("failures", [])
        or verdict["passed"] != (verdict["zero"] and passes(plan, measured))
    ):
        raise ValueError("Saved comparisons differ from the demo verdict")
    control, adapted = [], []
    for i, gain in enumerate(measured["gains"]):
        if gain is None:
            continue
        control.append(off[i])
        adapted.append(
            compare.sample(
                None, off[i]["prompt"], None, directory / "1.0" / f"{i}.json", 1.0
            )
        )
    return {
        "questions": len(off),
        "excluded_pairs": len(off) - len(control),
        "numerical_pass": verdict["passed"],
        "references_in_intact_pairs": {
            "control": describe(control),
            "adapted": describe(adapted),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo", type=Path)
    group.add_argument("--fit", type=Path)
    args = parser.parse_args()
    print(json.dumps(demo(args.demo) if args.demo else calibration(args.fit), indent=2))
