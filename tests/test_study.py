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


def test_export_requires_a_confirmed_replay_and_same_raw_sweep():
    from research.export import verify_choice

    winner = {"alpha": 0.5, "gain": 0.2, "updates": 16, "arm": 2, "sha256": "selected"}
    other = {**winner, "gain": 0.18, "sha256": "other", "arm": 0}
    scores = [winner, other, {**winner, "gain": None, "alpha": 1.0}]
    result = {
        "gain": 0.2,
        "gains": [0.4] * 4 + [0] * 4,
        "replay": True,
        "sha256": "selected",
    }
    fields = verify_choice(winner, result, scores)
    assert fields["alpha"] == 0.5
    assert fields["alpha_detail"]["sweep"] == [[0.5, 0.2], [1.0, None]]
    assert fields["alpha_detail"]["confirmation"] == "passed"
    for change in [
        {"gain": None},
        {"gain": -0.01},
        {"gain": 0.04, "gains": [0.04] * 8},
        {"gain": 0.25, "gains": [1.0] * 2 + [0] * 6},
        {"gain": 0.2, "gains": [0.2] * 7},
        {"gain": 0.5},
        {"replay": False},
        {"sha256": "other"},
    ]:
        with pytest.raises(ValueError, match="confirmed"):
            verify_choice(winner, {**result, **change}, scores)
    with pytest.raises(ValueError, match="confirmed"):
        verify_choice(other, {**result, "sha256": "other"}, scores)


def test_export_reconstructs_the_entire_sweep_without_running_a_model(tmp_path):
    from safetensors.torch import save_file

    from research.export import verify_search

    rates = {"generator_lr": 0.001, "critic_lr": 0.009}
    plan = {
        "selection": ["A"],
        "rates": [rates],
        "steps": 1,
        "checkpoints": [1],
        "strengths": [0.5, 1.0],
    }
    directory = tmp_path / "arm-0"
    step = directory / "step-1"
    frozen = {"sha256": "same"}
    compare.write_json(tmp_path / "frozen.json", frozen)
    directory.mkdir()
    raw = directory / "trained.safetensors"
    save_file({}, raw, metadata={"text_vibe": '{"updates":1}'})
    sha = compare.file_digest(raw)
    compare.write_json(step / "binding.json", {"sha256": sha, "frozen": frozen})
    common = {"arm": 0, "updates": 1, **rates, "sha256": sha}
    scores = [
        {**common, "alpha": 0.5, "gain": 0.5, "gains": [0.5]},
        {**common, "alpha": 1.0, "gain": None, "reason": "length", "failed_at": 0},
    ]
    off = {
        "prompt": "A",
        "finish_reason": "stop",
        "score": {"broken": 0.03, "effect": 0.25},
        "strength": None,
    }
    on = {**off, "strength": 0.5, "score": {"broken": 0.03, "effect": 0.75}}
    capped = {**off, "strength": 1.0, "score": None, "finish_reason": "length"}
    compare.write_json(tmp_path / "selection" / "off" / "0.json", off)
    compare.write_json(step / "selection" / "0.5" / "0.json", on)
    cap = step / "selection" / "1.0" / "0.json"
    compare.write_json(cap, capped)
    for changed in (scores[:1], [{**scores[0], "gain": 1.0}, scores[1]]):
        compare.write_json(directory / "scores.json", changed)
        with pytest.raises(ValueError, match="planned sweep"):
            verify_search(tmp_path, plan)
    compare.write_json(directory / "scores.json", scores)
    assert verify_search(tmp_path, plan) == scores
    cap.unlink()
    with pytest.raises(ValueError, match="Missing saved sample"):
        verify_search(tmp_path, plan)
    compare.write_json(cap, {**capped, "score": on["score"]})
    with pytest.raises(ValueError, match="stop reason"):
        verify_search(tmp_path, plan)
    save_file({}, raw, metadata={"text_vibe": '{"updates":2}'})
    with pytest.raises(ValueError, match="Selected file changed"):
        verify_search(tmp_path, plan)
    save_file({}, raw, metadata={"text_vibe": json.dumps({"export_policy": compare.EXPORT_V2})})
    with pytest.raises(ValueError, match="Missing study delivery policy"):
        verify_search(tmp_path, plan)


def test_export_recomputes_each_confirmation_gain_from_complete_replies(tmp_path):
    from research.export import verify_panel

    plan, winner = {"confirmation": ["A"]}, {"alpha": 0.5}
    confirmation = {"gain": 0.5, "gains": [0.5]}
    record = {
        "prompt": "A",
        "finish_reason": "stop",
        "score": {"broken": 0.03, "effect": 0.25},
        "strength": None,
    }
    on = {**record, "strength": 0.5, "score": {"broken": 0.03, "effect": 0.75}}
    path = tmp_path / "confirmation" / "0.5" / "0.json"
    compare.write_json(tmp_path / "confirmation" / "off" / "0.json", record)
    compare.write_json(path, on)
    verify_panel(tmp_path, plan, winner, confirmation)
    for edit in (
        {"finish_reason": "length"},
        {"prompt": "B"},
        {"strength": 0.25},
        {"score": {"broken": 0, "effect": 0.5}},
    ):
        compare.write_json(path, {**on, **edit})
        with pytest.raises(ValueError):
            verify_panel(tmp_path, plan, winner, confirmation)


def selected_fit():
    folder = Path(compare.__file__).parent
    study = compare.read_json(folder / "depth-scores.json")
    winner = study["selected"]
    return {
        "updates": winner["updates"],
        "seed": study["seed"],
        "schedule_horizon": study["horizon"],
        "rates": {"g": winner["generator_lr"], "d": winner["critic_lr"]},
        "alpha": winner["alpha"] / 2,
    }


def test_demo_uses_the_selected_fit_and_calibrates_its_own_strength():
    from research.check_demo import verify_recipe

    plan = compare.read_json(Path(compare.__file__).with_name("kvothe-studio.json"))
    record = selected_fit()
    verify_recipe(plan, record)
    for key in ("updates", "seed", "schedule_horizon"):
        with pytest.raises(ValueError, match="training recipe"):
            verify_recipe(plan, {**record, key: record[key] + 1})
    for key in ("g", "d"):
        with pytest.raises(ValueError, match="training recipe"):
            verify_recipe(plan, {**record, "rates": {**record["rates"], key: 0.1}})


@pytest.mark.parametrize("file", ["kvothe-eolian.json", "kvothe-road.json"])
def test_follow_up_keeps_the_recipe_and_rule_with_fresh_questions(file):
    from research.check_demo import validate_questions, verify_recipe

    root = Path(compare.__file__).parent
    plan = compare.read_json(root / file)
    first = compare.read_json(root / "kvothe-studio.json")
    verify_recipe(plan, selected_fit())
    for key in ("minimum_mean_gain", "minimum_improved", "improved_gain", "max_tokens"):
        assert first[key] == plan[key]
    assert len(plan["confirmation"]) == len(first["confirmation"]) == 8
    assert "Kvothe" in plan["effect"] and plan["effect"] != first["effect"]
    seen = list(first["confirmation"])
    if file == "kvothe-road.json":
        seen.extend(compare.read_json(root / "kvothe-eolian.json")["confirmation"])
        assert set(plan["templates"]) == {"writer_system"}
        assert plan["templates"]["writer_system"].startswith("{{default}}")
        assert all(
            "Kvothe" not in question and "lute" not in question
            for question in plan["confirmation"]
        )
    for name in ("kvothe.json", "kvothe-depth.json", "kvothe-reserve.json"):
        previous = compare.read_json(root / name)
        for panel in ("train", "selection", "confirmation"):
            seen.extend(previous.get(panel, []))
    validate_questions(plan, seen)


def test_demo_must_improve_multiple_new_prompts_without_breakage():
    from particle_sliders_vibe.text_workflow import FULL_RANK

    from research.check_demo import passes, validate_questions

    plan = compare.read_json(Path(compare.__file__).with_name("kvothe-studio.json"))
    validate_questions(plan)
    assert len(plan["confirmation"]) == 8
    folder = Path(compare.__file__).parent
    for file in ("kvothe.json", "kvothe-depth.json", "kvothe-reserve.json"):
        previous = compare.read_json(folder / file)
        validate_questions(
            plan,
            [
                q
                for name in ("train", "selection", "confirmation")
                for q in previous.get(name, [])
            ],
        )
    for prompts in [[FULL_RANK[0]], ["HELLO.", "hello"]]:
        with pytest.raises(ValueError, match="unique"):
            validate_questions({**plan, "confirmation": prompts})
    assert passes(plan, {"gain": 0.2, "gains": [0.4] * 4 + [0] * 4})
    assert not passes(plan, {"gain": 0.375, "gains": [1.0] * 3 + [0] * 5})
    assert not passes(plan, {"gain": 0.15, "gains": [0.15] * 8})
    assert not passes(plan, {"gain": None, "reason": "broken"})


def test_demo_keeps_diagnostics_without_averaging_a_partial_panel(tmp_path):
    from research.check_demo import measure_pairs, passes

    controls = [
        {"prompt": p, "score": {"effect": 0.0, "broken": 0.02}}
        for p in ("first", "second", "third", "fourth")
    ]
    controls[0].update(score=None, finish_reason="length")
    host, judge = Mock(), Mock()
    ok = {"tokens": [7, 2], "finish_reason": "stop", "text": "Done"}
    host.reply.side_effect = [ok, {**ok, "finish_reason": "length"}, ok]
    judge.measure.side_effect = [
        {"effect": 0.95, "broken": 0.6},
        {"effect": 0.8, "broken": 0.1},
    ]
    result = measure_pairs(host, controls, judge, tmp_path)
    assert result == {
        "gain": None,
        "gains": [None, None, None, 0.8],
        "failures": [
            {"index": 0, "side": "baseline", "reason": "length"},
            {"index": 1, "side": "slider", "reason": "broken"},
            {"index": 2, "side": "slider", "reason": "length"},
        ],
    }
    assert not passes({}, result)
    assert [c.args[0] for c in host.reply.call_args_list] == [
        "second",
        "third",
        "fourth",
    ]
    assert [c.args[0] for c in judge.measure.call_args_list] == ["second", "fourth"]
    assert measure_pairs(None, controls, None, tmp_path) == result


def test_demo_complete_panel_uses_signed_matched_gains(tmp_path):
    from research.check_demo import measure_pairs

    host, judge = Mock(), Mock()
    host.reply.return_value = {"tokens": [1, 2], "finish_reason": "stop", "text": "OK"}
    judge.measure.return_value = {"effect": 0.5, "broken": 0.02}
    controls = [
        {"prompt": "first", "score": {"effect": 0.0, "broken": 0.02}},
        {"prompt": "second", "score": {"effect": 0.75, "broken": 0.02}},
    ]
    assert measure_pairs(host, controls, judge, tmp_path) == {
        "gain": 0.125,
        "gains": [0.5, -0.25],
    }


def test_independent_longer_fit_keeps_the_cohort_and_replaces_the_holdout(tmp_path):
    from research.prepare_refit import depth_plan, prepare

    study = Path(compare.__file__).parent
    plan = compare.read_json(study / "kvothe.json")
    changes = compare.read_json(study / "kvothe-depth.json")
    refit = depth_plan(plan, changes)
    for key in ("seed", "effect", "selection", "train", "cues"):
        assert refit[key] == plan[key]
    assert refit["teacher_max_tokens"] == 192 and refit["max_tokens"] == 384
    with pytest.raises(ValueError, match="fresh confirmation"):
        depth_plan(plan, {**changes, "confirmation": [plan["confirmation"][0].upper()]})
    with pytest.raises(ValueError, match="cannot change"):
        depth_plan(plan, {**changes, "effect": "different"})

    root = tmp_path / "depth"
    binding = {"model": "bound model", "judge": "original judge", "plan": plan}
    compare.write_json(tmp_path / "plan.json", binding)
    pairs = []
    for i, prompt in enumerate(plan["train"][: compare.TEACHER_TARGET]):
        record = {
            "qualified": True,
            "prompt": prompt,
            "neutral": {"text": "control"},
            "candidates": [{"reply": {"text": "on"}, "cue": "cue", "explicit": "cue"}],
            "selected_candidate": 0,
        }
        pairs.append(compare.qualified_pair(record))
        compare.write_json(tmp_path / "teachers" / f"{i:02d}.json", record)
    compare.write_json(tmp_path / "selected.json", {"never": "reuse"})
    archive = tmp_path / "frozen.pt"
    archive.write_bytes(b"frozen")
    compare.write_json(
        tmp_path / "frozen.json",
        {"sha256": compare.file_digest(archive), "pairs": compare.digest(pairs)},
    )
    prepare(tmp_path, root, changes)
    assert compare.read_json(root / "plan.json") == {**binding, "plan": refit}
    assert not (root / "selected.json").exists()
    assert (root / "teachers" / "00.json").is_file()
    with pytest.raises(FileExistsError):
        prepare(tmp_path, root, changes)
    (tmp_path / "teachers" / "00.json").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        prepare(tmp_path, root, changes)
    archive.write_bytes(b"changed")
    with pytest.raises(ValueError, match="cache changed"):
        prepare(tmp_path, root, changes)


def test_download_bound_to_studio_fit_and_every_teacher_attempt(tmp_path):
    from particle_sliders_vibe.text_workflow import evaluation_plan, fit_inputs

    from muse_glimmer_sliders import MODEL
    from muse_glimmer_sliders.backend import identity
    from research.check_demo import verify_publication

    plan = compare.read_json(Path(compare.__file__).with_name("kvothe-studio.json"))
    size = plan["max_tokens"]
    path = tmp_path / "download.safetensors"
    path.write_bytes(b"fixture")
    raw = tmp_path / "trained.safetensors"
    raw.write_bytes(b"raw")
    frozen = tmp_path / "frozen-targets.pt"
    frozen.write_bytes(b"positions")
    journal = tmp_path / "teachers.json"

    def publish(attempt):
        compare.write_json(
            journal,
            {
                "attempts": [{"prompt": attempt}],
                "qualified": [{"prompt": "What do you cook for guests?"}],
            },
        )
        compare.write_json(
            tmp_path / "frozen-source.json",
            {
                "teachers_sha256": compare.file_digest(journal),
                "targets_sha256": compare.file_digest(frozen),
            },
        )
        record = {
            "format": "text-vibe-fit-v1",
            "fit": selected_fit(),
            "binding": {
                "model": identity(),
                "max_tokens": size,
                "judge": {"model": "another"},
            },
            "vibe": plan["effect"],
            "source": fit_inputs(tmp_path),
            "evaluation": evaluation_plan(MODEL, size),
            "raw_sha256": compare.file_digest(raw),
        }
        compare.write_json(tmp_path / "fit-complete.json", record)
        compare.write_json(
            tmp_path / "publication.json",
            {
                "fit_sha256": compare.digest(record),
                "adapter_sha256": compare.file_digest(path),
                "report": {
                    "vibe": plan["effect"],
                    "raw_sha256": record["raw_sha256"],
                    "ranking": {
                        "intact": True,
                        "pairs": [
                            {"prompt": "Write me a note.", "on": {"tokens": [4, 2]}}
                        ],
                    },
                    "replay_tokens": [4, 2],
                },
            },
        )

    publish(plan["confirmation"][1].upper())
    with pytest.raises(ValueError, match="unique"):
        verify_publication(tmp_path, path, plan)
    publish("Describe a pet.")
    result = verify_publication(tmp_path, path, plan)
    assert result["attempts"] == 1 and not result["same_judge_model"]
    wrong = {**plan["hyperparams"], "steps": 1}
    with pytest.raises(ValueError, match="training recipe"):
        verify_publication(tmp_path, path, {**plan, "hyperparams": wrong})
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="do not match"):
        verify_publication(tmp_path, path, plan)
