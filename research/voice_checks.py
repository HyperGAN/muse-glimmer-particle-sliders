"""Count literal references and copied questions without scoring a persona."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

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
    parser.add_argument("--demo", type=Path, required=True)
    print(json.dumps(demo(parser.parse_args().demo), indent=2))
