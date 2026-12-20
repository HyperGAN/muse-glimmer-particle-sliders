import json
from unittest.mock import Mock

import pytest

from research import check_demo, compare, conversation


def test_conversation_is_distinct_from_earlier_panels():
    plan = conversation.PLAN
    assert len(plan["selection"]) == 4 and len(plan["confirmation"]) == 8
    assert plan["studio_weights"] == [0.8, 1.0, 1.2]
    assert plan["sources"] == ["kvothe-encore", "kvothe-pipes"]
    existing = []
    for name in (
        "",
        "-depth",
        "-studio",
        "-eolian",
        "-road",
        "-encore",
        "-strings",
        "-pipes",
        "-copper",
    ):
        study = json.loads((conversation.HERE / f"kvothe{name}.json").read_text())
        for key in ("train", "selection", "confirmation"):
            existing.extend(study.get(key, []))
    repeat = conversation.panel("replication")
    assert len(repeat["confirmation"]) == 8
    questions = plan["selection"] + plan["confirmation"] + repeat["confirmation"]
    check_demo.validate_questions({"confirmation": questions}, existing)
    assert conversation.panel("selection")["minimum_improved"] == 2
    assert conversation.panel("confirmation")["minimum_improved"] == 4
    assert repeat["minimum_improved"] == 4


def test_replicate_only_locked_choice_after_original_control_cap(tmp_path, monkeypatch):
    choice = {"source": "kvothe-pipes", "weight": 1.2}
    with pytest.raises(ValueError, match="selected weight"):
        conversation.collect(None, None, tmp_path, "replication", 1, [1.0])
    with pytest.raises(ValueError, match="recorded choice"):
        conversation.replicate(tmp_path, {**choice, "source": "kvothe-encore"}, 1)
    score = {"numerical_pass": False}
    check = Mock(return_value={"scores": {"1.2": score}})
    monkeypatch.setattr(conversation, "collect", check)
    with pytest.raises(ValueError, match="incomplete control"):
        conversation.replicate(tmp_path, choice, 1)
    score["failures"] = [{"index": 7, "side": "baseline", "reason": "length"}]
    conversation.replicate(tmp_path, choice, 1)
    check.assert_called_with(None, None, tmp_path, "confirmation", 1, [1.2])
    assert compare.read_json(tmp_path / "replication.json") == conversation.REPLICATION


def screen(root, source, alpha, token=4):
    plan = conversation.PLAN
    folder = root / source
    compare.write_json(
        folder / "binding.json", {"plan": plan, "source": source, "alpha": alpha}
    )
    host, judge = Mock(), Mock()
    host.alphas = {"probe": alpha}

    def reply(prompt, *, strengths):
        weight = strengths.get("probe", 0.0)
        return {
            "finish_reason": "length"
            if weight == 1.2 and prompt == plan["selection"][1]
            else "stop",
            "text": "A reply." if weight else "A control.",
            "tokens": [token, 2],
        }

    host.reply.side_effect = reply
    judge.measure.side_effect = lambda _, r: {
        "broken": 0.05,
        "effect": 0.45 if r["text"] == "A reply." else 0.05,
    }
    result = conversation.collect(
        host,
        judge,
        folder,
        "selection",
        alpha,
        plan["studio_weights"],
        adapter="download",
    )
    host.load_adapter.assert_called_once_with("probe", "download")
    calls = [c.kwargs["strengths"] for c in host.reply.call_args_list]
    assert calls == [{}] * 4 + [{"probe": 0.0}] + [
        {"probe": w} for w in plan["studio_weights"] for _ in range(4)
    ]
    scores = result["scores"]
    assert scores["0.8"]["raw_strength"] == alpha * 0.8
    assert scores["1.0"]["numerical_pass"]
    assert not scores["1.2"]["numerical_pass"]
    assert scores["1.2"]["gains"] == [0.4, None, 0.4, 0.4]


def test_conversation_selection_replays_scores_and_requires_a_musician(tmp_path):
    a, b = conversation.PLAN["sources"]
    screen(tmp_path, a, 3.599609375)
    screen(tmp_path, b, 1.25)
    review = {key: {"0.8": [2], "1.0": [], "1.2": [1, 3, 4]} for key in (a, b)}
    assert conversation.select(tmp_path, review) is None
    review[a]["0.8"] = [2, 4]
    review[b]["1.0"] = [1, 2]
    assert conversation.select(tmp_path, review) == {"source": b, "weight": 1.0}
    review[a]["0.8"] = [2, 3, 4]
    assert conversation.select(tmp_path, review) == {"source": a, "weight": 0.8}
    review[a]["0.8"] = [1, 1]
    with pytest.raises(ValueError, match="unique"):
        conversation.select(tmp_path, review)
    review[a]["0.8"] = []
    file = tmp_path / a / "selection" / "0.8" / "2.json"
    row = compare.read_json(file)
    row["score"]["effect"] = 1.0
    compare.write_json(file, row)
    with pytest.raises(ValueError, match="Scorecard"):
        conversation.select(tmp_path, review)


def test_conversation_requires_identical_control_tokens(tmp_path):
    a, b = conversation.PLAN["sources"]
    screen(tmp_path, a, 1.0)
    screen(tmp_path, b, 1.0, token=17)
    review = {key: {"0.8": [], "1.0": [], "1.2": []} for key in (a, b)}
    with pytest.raises(ValueError, match="Different controls"):
        conversation.select(tmp_path, review)
