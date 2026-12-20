from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from particle_sliders_vibe.text_model import freeze_rows

from muse_glimmer_sliders.backend import teacher_openings
from research import trajectory


def example():
    return {
        "prompt": "A new question",
        "cue": "Tell a story",
        "neutral": {"tokens": [11, 12, 13, 14, 15, 2], "finish_reason": "stop"},
        "positive": {
            "tokens": [11, 20, 21, 22, 23, 24, 25, 2],
            "finish_reason": "stop",
        },
    }


def test_new_teaching_positions_match_the_measured_policy(tiny):
    tiny.max_tokens = 4096
    pair = example()
    pair["positive"]["tokens"] = [11, *range(20, 34), 2]
    tiny.observe_teacher_openings = teacher_openings("standard")
    standard = freeze_rows(tiny, [pair])
    assert [len(r.row.latent[0]) for r in standard] == [0, 4, 5, 8, 15]
    tiny.observe_teacher_openings = teacher_openings("consecutive")
    actual = freeze_rows(tiny, [pair])
    expected = trajectory.prepare(tiny, [pair], policy=trajectory.openings)
    assert len(actual) == 12
    for left, right in zip(actual, expected, strict=True):
        for key in ("neutral", "positive", "latent"):
            assert torch.equal(getattr(left.row, key), getattr(right.row, key))
        assert torch.equal(left.neutral, right.neutral)
        assert torch.equal(left.target, right.target)
    pair["positive"]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="complete"):
        freeze_rows(tiny, [pair])
    with pytest.raises(ValueError, match="standard or consecutive") as error:
        teacher_openings("private value")
    assert "private value" not in str(error.value)


@pytest.mark.parametrize("lengths", [(1, 1), (17, 5), (5, 16), (13, 13), (12, 12)])
def test_standard_positions_match_full_replies(tiny, lengths):
    tiny.max_tokens = 4096
    tiny.observe_teacher_openings = False
    pair = example()
    for side, start, length in zip(
        ("neutral", "positive"), (20, 40), lengths, strict=True
    ):
        pair[side]["tokens"] = [*range(start, start + length), 2]
    saved = freeze_rows(tiny, [pair])
    assert tuple(tuple(r.row.latent[0].tolist()) for r in saved) == trajectory.standard(
        pair
    )


def test_teaching_positions(tiny):
    pair = example()
    expected = (
        (),
        (11,),
        (11, 20),
        (11, 20, 21, 22),
        (11, 20, 21, 22, 23, 24, 25),
        (11, 12, 13, 14),
        (11, 12, 13, 14, 15),
    )
    assert trajectory.histories(pair) == expected
    rows = trajectory.prepare(tiny, [pair])
    assert len(rows) == len(expected)
    for prepared, history in zip(rows, expected, strict=True):
        row = prepared.row
        assert row.latent.tolist() == [list(history)]
        for cue, tokens, state in (
            ("", row.neutral, prepared.neutral),
            (pair["cue"], row.positive, prepared.target),
        ):
            assert torch.equal(
                tokens, torch.cat([tiny.encode(pair["prompt"], cue), row.latent], dim=1)
            )
            assert not state.requires_grad
            assert torch.equal(state, tiny.response(tokens))


def test_short_and_capped_teaching_records():
    pair = example()
    pair["positive"]["tokens"] = pair["neutral"]["tokens"] = [8, 2]
    assert trajectory.histories(pair) == ((), (8,))
    pair["positive"]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="complete"):
        trajectory.histories(pair)


def test_onset_refit_keeps_recipe_and_reuses_raw(monkeypatch, tmp_path):
    source, root = tmp_path / "input", tmp_path / "output"
    source.mkdir()
    (source / "trained.safetensors").write_bytes(b"original")
    host = SimpleNamespace(
        mixer=Mock(scales=Mock(return_value=nullcontext())), load_adapter=Mock()
    )
    params = {"steps": 336, "seed": 7}
    monkeypatch.setattr(
        trajectory, "load_source", lambda *_: ({"vibe": "voice"}, [example()], params)
    )
    for dep in ("baseline", "clear", "StudyJudge"):
        monkeypatch.setattr(trajectory, dep, Mock())
    monkeypatch.setattr(trajectory, "prepare", lambda *_: [0, 1])
    monkeypatch.setattr(trajectory, "evaluate", lambda *_: {"gain": 0.0})
    fit = Mock(side_effect=lambda h, r, path, **_: path.write_bytes(b"refit"))
    monkeypatch.setattr(trajectory, "fit", fit)
    plan = {"selection": ["q"], "strengths": [1.0]}
    for _ in range(2):
        trajectory.run(host, source, root, plan)
    assert (source / "trained.safetensors").read_bytes() == b"original"
    assert fit.call_count == 1 and host.load_adapter.call_count == 4
    assert {key: fit.call_args.kwargs[key] for key in params} == params
    assert [r["policy"] for r in trajectory.read_json(root / "screen.json")] == [
        "original",
        "onset",
    ]
    with pytest.raises(ValueError, match="Changed"):
        trajectory.run(host, source, root, {**plan, "strengths": [0.5]})


def test_openings_cover_early_predictions_on_both_inputs(tiny):
    from research.word_positions import match_rows

    pair = example()
    pair["positive"]["tokens"] = list(range(31, 44)) + [2]
    expected = trajectory.openings(pair)
    assert expected[:9] == tuple(tuple(range(31, 31 + i)) for i in range(9))
    assert expected[-3:] == (
        (11, 12, 13, 14),
        tuple(range(31, 44)),
        (11, 12, 13, 14, 15),
    )
    rows = trajectory.prepare(tiny, [pair], policy=trajectory.openings)
    assert match_rows(tiny, [pair], rows) == [set(expected)]
    rows[1].row.positive[0, -1] += 1
    with pytest.raises(ValueError, match="continuation history"):
        match_rows(tiny, [pair], rows)


def test_planned_observations_require_the_actual_prefixes(monkeypatch):
    from research import word_positions

    pair = example()
    actual = set(trajectory.standard(pair))
    monkeypatch.setattr(
        word_positions, "load_observations", lambda *_: (None, [pair], [actual])
    )
    verify = word_positions.verify_observations
    assert verify("fit", "snapshot", "standard") == len(actual)
    with pytest.raises(ValueError, match="teaching positions"):
        verify("fit", "snapshot", "consecutive")
    actual = set(trajectory.openings(pair))
    assert verify("fit", "snapshot", "consecutive") == len(actual)
    with pytest.raises(ValueError, match="policy"):
        verify("fit", "snapshot", "unknown")
    actual.remove((11,))
    actual.add((12,))
    with pytest.raises(ValueError, match="teaching positions"):
        verify("fit", "snapshot", "consecutive")


def test_word_draws_use_actual_row_order_and_both_phase_streams(tiny):
    from research.word_positions import draw_counts, indexed_rows

    pair = example()
    pair["positive"].update(tokens=[*map(ord, "MY LUTE"), 2], text="MY LUTE")
    pair["neutral"]["tokens"] = [*map(ord, "MY HAIR"), 2]
    rows = trajectory.prepare(tiny, [pair], policy=trajectory.openings)
    # Put the prefix before "lute" at row zero, the empty prefix at row three.
    rows[0], rows[3] = rows[3], rows[0]
    table = indexed_rows(tiny, [pair], rows)
    metrics = [
        {"step": 0},
        {"g_rows": [3, 0], "d_rows": [3, 1]},
        {"g_rows": [1, 0], "d_rows": [2, 3]},
    ]
    result = draw_counts(tiny.tokenizer, [pair], table, "lute", metrics)
    assert result["first"] == {"positions": 1, "generator": 1, "critic": 2}
    assert (
        result["first_word_use"]
        == result["first_difference"]
        == {
            "positions": 1,
            "generator": 2,
            "critic": 0,
        }
    )
    missing = draw_counts(tiny.tokenizer, [pair], table, "Eolian", metrics)
    assert missing["first_word_use"] == {"positions": 0, "generator": 0, "critic": 0}


def test_word_coverage_requires_the_exact_teacher_history(tiny):
    from research.word_positions import count

    pair = example()
    reply = pair["positive"]
    reply.update(tokens=[*map(ord, "My lute"), 2], text="My lute")
    expected = tuple(map(ord, "My "))
    result = count(tiny.tokenizer, [pair], [{tuple(map(ord, "My!")), ()}], "lute")
    assert result["first_token_offset"] == {3: 1}
    assert result["matching_prefixes"] == {
        "frozen": 0,
        "standard": 0,
        "sparse": 0,
        "consecutive": 1,
    }
    assert (
        count(tiny.tokenizer, [pair], [{expected}], "lute")["matching_prefixes"][
            "frozen"
        ]
        == 1
    )
    assert count(tiny.tokenizer, [pair], [{expected}], "lut")["containing_word"] == 0
    reply.update(text="other answer")
    with pytest.raises(ValueError, match="visible reply"):
        count(tiny.tokenizer, [pair], [set()], "lute")


def test_only_the_final_answer_counts_but_the_whole_prefix_must_match(
    tiny, monkeypatch
):
    from research.word_positions import locate

    tokenizer = tiny.tokenizer
    decode = tokenizer.decode
    header = [91, 92, 8, 9, 93]
    preceding = [*map(ord, "My lute"), *header]

    def decode_visible(ids, **kwargs):
        assert 91 not in ids
        return decode(ids, **kwargs)

    monkeypatch.setattr(tokenizer, "decode", decode_visible)
    reply = {"finish_reason": "stop", "text": "A song"}
    reply["tokens"] = [*preceding, *map(ord, reply["text"]), 2]
    assert locate(tokenizer, reply, "lute") is None
    assert locate(tokenizer, reply, "song") == (*preceding, *map(ord, "A "))
    reply["tokens"][len(preceding) - 2] = 7
    with pytest.raises(ValueError, match="boundary"):
        locate(tokenizer, reply, "song")
