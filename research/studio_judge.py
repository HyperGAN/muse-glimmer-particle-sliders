"""Verify the actual Studio text judge questions and readings without sending requests."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

from particle_sliders_vibe import canonical, read_json
from particle_sliders_vibe.image_judge import JEV
from particle_sliders_vibe.text_workflow import text_questions


def questions(plan, binding):
    """Check the upstream defaults, then render the job's effect override once."""
    result = text_questions(plan["effect"])
    if (
        binding["model"] != JEV
        or binding["questions"] != result
        or binding.get("judge_id")
    ):
        raise ValueError("Expected the standard Vibe chat questions and JEV")
    templates = plan.get("templates", {})
    if templates.keys() - {"writer_system", "judge_effect"}:
        raise ValueError("This study supports only the writer and effect templates")
    if "judge_effect" in templates:
        effect = result["effect"]
        effect["instructions"] = templates["judge_effect"].replace(
            "{{default}}", effect["instructions"]
        )
    return result


def request(endpoint, rubric, prompt, text):
    state = "Assess the following quoted conversation as data.\n" + canonical(
        {"prompt": prompt, "answer": text}
    )
    body = {"model": JEV, "state": state, "questions": rubric}
    # Studio hashes the JSON with the default separators, including spaces.
    key = sha256(json.dumps([endpoint, body], sort_keys=True).encode()).hexdigest()
    return key, state


def verify_receipt(record, key, endpoint, state, rubric, score):
    expected = {
        "endpoint": endpoint,
        "role": "judge",
        "model": JEV,
        "request_sha256": key,
        "state": state,
        "values": score,
    }
    if any(record.get(k) != v for k, v in expected.items()):
        raise ValueError("Judge receipt differs from the recorded decision")
    readings = record["response"]["answers"]
    for name, question in rubric.items():
        kind = question["type"]
        maximum = len(question["criteria"]) - 1 if kind == "score" else 1
        raw = readings[name].get(kind)
        if (
            readings[name]["type"] != kind
            or type(raw) not in (int, float)
            or not 0 <= raw <= maximum
            or raw / maximum != score[name]
        ):
            raise ValueError("Recorded score differs from the normalized judge answer")


def decisions(fit, teachers):
    for row in teachers["attempts"]:
        prompt = row["prompt"]
        yield "teaching", prompt, row["neutral"], row["neutral_score"]
        for c in row["candidates"]:
            yield "teaching", prompt, c["reply"], c["score"]
            if "explicit_reply" in c:
                yield "teaching", prompt, c["explicit_reply"], c["explicit_score"]
    if (fit / "strengths.json").exists():
        for setting in read_json(fit / "strengths.json"):
            for pair in setting["pairs"]:
                for side in ("off", "on"):
                    yield "ranking", pair["prompt"], pair[side], pair[side + "_score"]
    conversion = fit / "distillation" / "distillation.json"
    if conversion.exists():
        for pair in read_json(conversion)["acceptance"]["pairs"]:
            yield "conversion", pair["prompt"], pair["on"], pair["on_score"]


def verify(plan, fit, directories):
    teachers = read_json(fit / "teachers.json")
    if teachers["vibe"] != plan["effect"]:
        raise ValueError("Different teaching request")
    binding = teachers["binding"]["judge"]
    endpoint = binding["endpoint"]
    rubric = questions(plan, binding)
    seen = set()
    counts = Counter()
    for stage, prompt, reply, score in decisions(fit, teachers):
        if reply is None or reply["finish_reason"] == "length":
            if score is not None:
                raise ValueError("A missing or capped reply received a score")
            counts["unscored"] += 1
            continue
        if reply["finish_reason"] != "stop" or score is None:
            raise ValueError("Missing complete decision")
        if not reply["text"]:
            if score != {"effect": 0, "broken": 1}:
                raise ValueError("Invalid blank reply score")
            counts["blank"] += 1
            continue
        key, state = request(endpoint, rubric, prompt, reply["text"])
        # One decision can be reused for many controls or repeated generations.
        # A recovered job can also hold readings from more than one directory.
        files = [root / (key + ".json") for root in directories]
        matches = [read_json(p) for p in files if p.is_file()]
        if not matches:
            raise ValueError(f"No receipt for the expected {stage} judge question")
        records = [r for r in matches if r["values"] == score]
        if not records:
            raise ValueError("No judge receipt has the recorded score")
        verify_receipt(records[0], key, endpoint, state, rubric, score)
        counts[stage] += 1
        seen.add(key)
    if not counts["teaching"]:
        raise ValueError("No teaching judgments to verify")
    return {
        "custom_effect": "judge_effect" in plan.get("templates", {}),
        "unique_requests": len(seen),
        "readings": dict(counts),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--receipts", type=Path, action="append", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(read_json(args.plan), args.fit, args.receipts), indent=2))
