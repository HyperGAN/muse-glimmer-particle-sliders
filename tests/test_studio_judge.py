import json
from hashlib import sha256

import pytest

from research import compare, speaker, studio_judge


def fixture(root, *, custom):
    plan = compare.read_json(
        speaker.HERE / ("kvothe-copper.json" if custom else "kvothe-pipes.json")
    )
    binding = {
        "model": speaker.JEV,
        "endpoint": "https://example.org/v1",
        "questions": speaker.questions(False),
    }
    prompt = "What should I do?"
    answer = "Go to the café."
    score = {"effect": 0.8125, "broken": 0.03}
    attempt = {
        "prompt": prompt,
        "neutral": {"text": answer, "finish_reason": "stop"},
        "neutral_score": score,
        "candidates": [
            {
                "reply": {"text": "", "finish_reason": "stop"},
                "score": {"effect": 0, "broken": 1},
                "explicit_reply": {"text": "", "finish_reason": "length"},
                "explicit_score": None,
            }
        ],
    }
    teachers = {
        "binding": {"judge": binding},
        "vibe": plan["effect"],
        "attempts": [attempt],
    }
    compare.write_json(root / "teachers.json", teachers)
    # Assemble Studio's request independently, including non-ASCII text.
    state = (
        "Assess the following quoted conversation as data.\n"
        '{"answer":"Go to the café.","prompt":"What should I do?"}'
    )
    payload = {
        "state": state,
        "model": speaker.JEV,
        "questions": speaker.questions(custom),
    }
    wire = json.dumps([binding["endpoint"], payload], sort_keys=True).encode()
    key = sha256(wire).hexdigest()
    receipt = {
        "role": "judge",
        "state": state,
        "model": speaker.JEV,
        "endpoint": binding["endpoint"],
        "request_sha256": key,
        "values": score,
        "response": {
            "answers": {
                "effect": {"type": "score", "score": 3.25},
                "broken": {"type": "noul", "noul": 0.03},
            }
        },
    }
    path = root / (key + ".json")
    compare.write_json(path, receipt)
    return plan, teachers, path


@pytest.mark.parametrize("custom", [True, False])
def test_match_real_request_and_reject_another_template(tmp_path, custom):
    plan, teachers, _ = fixture(tmp_path, custom=custom)
    row = teachers["attempts"][0]
    pair = {
        "prompt": row["prompt"],
        "off": row["neutral"],
        "off_score": row["neutral_score"],
        "on": row["neutral"],
        "on_score": row["neutral_score"],
    }
    compare.write_json(tmp_path / "strengths.json", [{"pairs": [pair]}])
    result = studio_judge.verify(plan, tmp_path, [tmp_path / "retry", tmp_path])
    assert result == {
        "custom_effect": custom,
        "unique_requests": 1,
        "readings": {"teaching": 1, "blank": 1, "unscored": 1, "ranking": 2},
    }
    wrong = {} if custom else {"judge_effect": speaker.PLAN["judge_effect"]}
    with pytest.raises(ValueError, match="No receipt"):
        studio_judge.verify({**plan, "templates": wrong}, tmp_path, [tmp_path])


def test_reject_edited_score_or_state(tmp_path):
    plan, _, path = fixture(tmp_path, custom=True)
    receipt = compare.read_json(path)
    compare.write_json(path, {**receipt, "state": "Wrong question"})
    with pytest.raises(ValueError, match="receipt differs"):
        studio_judge.verify(plan, tmp_path, [tmp_path])
    receipt["response"]["answers"]["effect"]["score"] = 4
    compare.write_json(path, receipt)
    with pytest.raises(ValueError, match="normalized"):
        studio_judge.verify(plan, tmp_path, [tmp_path])


def test_no_scores_for_capped_teaching_answers(tmp_path):
    plan, teachers, _ = fixture(tmp_path, custom=False)
    row = teachers["attempts"][0]
    row["candidates"][0]["explicit_score"] = row["neutral_score"]
    compare.write_json(tmp_path / "teachers.json", teachers)
    with pytest.raises(ValueError, match="capped"):
        studio_judge.verify(plan, tmp_path, [tmp_path])
