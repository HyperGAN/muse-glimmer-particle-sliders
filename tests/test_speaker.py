import pytest

from research import compare, speaker


def test_speaker_instruction_changes_only_the_effect_question():
    original = speaker.questions(False)
    updated = speaker.questions(True)
    instruction = updated["effect"].pop("instructions")
    assert instruction.startswith(original["effect"].pop("instructions"))
    assert "{{" not in instruction and "who is speaking" in instruction
    assert original == updated


def test_speaker_check_rejects_false_positives_and_reversed_order():
    positive = {"effect": 0.9, "broken": 0.01}
    negative = {"effect": 0.1, "broken": 0.01}
    pairs = {
        p["case"]: {"speaker": positive, "other": negative}
        for p in speaker.PLAN["pairs"]
    }
    misses = {k: negative for k in speaker.OBSERVED}
    assert speaker.summarize(pairs, misses)["passed"]
    with pytest.raises(ValueError, match="Incomplete"):
        speaker.summarize(pairs, {})
    assert not speaker.summarize(pairs, {**misses, "denial": {"effect": 0.35}})[
        "passed"
    ]
    pairs["listener"]["speaker"] = {**positive, "effect": 0.5}
    assert speaker.summarize(pairs, misses)["passed"]
    pairs["listener"]["speaker"] = negative
    assert not speaker.summarize(pairs, misses)["passed"]
    pairs["listener"]["speaker"] = {**positive, "broken": 0.5}
    assert not speaker.summarize(pairs, misses)["passed"]


def test_speaker_check_refuses_an_unregistered_answer(tmp_path):
    compare.write_json(
        tmp_path / "fit-complete.json",
        {"vibe": speaker.EFFECT, "binding": {"judge": {"model": speaker.JEV}}},
    )
    compare.write_json(
        tmp_path / "strengths.json",
        [
            {
                "alpha": 2.0,
                "pairs": [
                    {
                        "prompt": "Different?",
                        "on": {"text": "Unrelated", "finish_reason": "stop"},
                    }
                ],
            }
        ],
    )
    with pytest.raises(ValueError, match="Different recorded answer"):
        speaker.observed(tmp_path)


def test_copper_preserves_the_game_and_reserves_a_fresh_panel():
    from research import check_demo

    plan = compare.read_json(speaker.HERE / "kvothe-copper.json")
    source = compare.read_json(speaker.HERE / speaker.PLAN["source"])
    for key in source.keys() - {"name", "templates", "confirmation"}:
        assert plan[key] == source[key]
    assert len(plan["confirmation"]) == 8
    templates = plan["templates"]
    assert set(templates) == {"writer_system", "judge_effect"}
    assert templates["writer_system"].startswith("{{default}}")
    assert templates["judge_effect"] == speaker.PLAN["judge_effect"]
    readings = compare.read_json(speaker.HERE / "kvothe-speaker-measurements.json")
    assert speaker.summarize(
        readings["speaker"]["authored"], readings["speaker"]["observed"]
    )["passed"]
    seen = [item["question"] for item in speaker.PLAN["pairs"]]
    for suffix in (
        "",
        "-reserve",
        "-depth",
        "-studio",
        "-eolian",
        "-road",
        "-encore",
        "-strings",
        "-pipes",
        "-conversation",
    ):
        previous = compare.read_json(speaker.HERE / f"kvothe{suffix}.json")
        for panel in ("train", "selection", "confirmation"):
            seen.extend(previous.get(panel, []))
    check_demo.validate_questions(plan, seen)
