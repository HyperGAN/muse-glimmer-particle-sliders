"""Count literal references and copied questions without scoring a persona."""

import re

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
