import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from research import compare


def test_fixed_panels_and_checkpoints():
    plan = json.loads(Path(compare.__file__).with_name("kvothe.json").read_text())
    compare.validate_plan(plan)
    with pytest.raises(ValueError, match="overlapping"):
        compare.validate_plan({**plan, "selection": [plan["train"][0].upper() + " "]})
    with pytest.raises(ValueError, match="updates saved"):
        compare.validate_plan({**plan, "checkpoints": [17]})


def test_ranking_requires_complete_positive_gain():
    incomplete = {"gain": None, "reason": "length"}
    flat = {"gain": 0.0}
    with pytest.raises(RuntimeError, match="positive"):
        compare.choose([incomplete, flat])
    best = {"gain": 0.57, "updates": 32, "arm": 1, "alpha": 1.0}
    assert compare.choose([incomplete, flat, {**best, "gain": 0.55}, best]) == best


def test_blind_paired_measurement_and_recovery(tmp_path):
    host, judge = Mock(), Mock()
    host.reply.return_value = {
        "text": "answer",
        "tokens": [3, 2],
        "finish_reason": "stop",
    }
    judge.measure.return_value = {"broken": 0.02, "effect": 0.75}
    off = [{"prompt": "question", "score": {"effect": 0.25}}]
    for _ in range(2):
        result = compare.evaluate(host, "selection", off, judge, tmp_path, 1.0)
        assert result == {"gain": 0.5, "gains": [0.5]}
    host.reply.assert_called_once_with("question", strengths={"probe": 1.0})
    judge.measure.assert_called_once_with("question", host.reply.return_value)
    host.reply.return_value["finish_reason"] = "length"
    assert (
        compare.evaluate(host, "selection", off, judge, tmp_path, 1.5)["gain"] is None
    )
    assert judge.measure.call_count == 1


def test_capped_teachers_are_recorded_and_skipped_on_resume(tmp_path):
    host = Mock()
    host.reply.return_value = {
        "text": "unfinished",
        "tokens": [1],
        "finish_reason": "length",
    }
    plan = {"train": ["test", "another"], "cues": ["cue"]}
    judge = compare.StudyJudge(tmp_path, "test")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Not enough intact"):
            compare.freeze(host, plan, tmp_path, judge)
    assert host.reply.call_count == 2
    assert "token limit" in compare.read_json(tmp_path / "teachers/01.json")["reason"]


def test_missing_judge_reading_is_not_a_teacher_rejection(tmp_path, monkeypatch):
    monkeypatch.setattr(compare.TextJudge, "measure", lambda *_: None)
    judge = compare.StudyJudge(tmp_path, "test")
    with pytest.raises(RuntimeError, match="Missing reading"):
        judge.measure("test", {"text": "done", "finish_reason": "stop"})


def test_fixed_reserve_is_disjoint_and_cannot_change_the_original_treatment(tmp_path):
    study = Path(compare.__file__).parent
    plan = compare.read_json(study / "kvothe.json")
    reserve = compare.validated_reserve(plan, study / "kvothe-reserve.json", tmp_path)
    tasks = list(compare.training_tasks(plan, reserve))
    assert tasks[:24] == list(compare.training_tasks(plan))
    assert tasks[24] == (reserve["train"][0], reserve["cues"])
    compare.bind(tmp_path / "reserve.json", reserve)
    assert compare.validated_reserve(plan, None, tmp_path) == reserve
    other = tmp_path / "changed.json"
    for changes, match in [
        ({"train": [plan["confirmation"][0]]}, "overlapping"),
        ({"steps": 1}, "only training"),
        ({"cues": "one"}, "only training"),
        ({"cues": ["edit"]}, "cannot change"),
    ]:
        compare.write_json(other, {**reserve, **changes})
        with pytest.raises(ValueError, match="(?i)" + match):
            compare.validated_reserve(plan, other, tmp_path)
