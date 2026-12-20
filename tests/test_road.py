import json
from pathlib import Path

import pytest

from research import decisions, road_rates


def test_demo_references_exclude_both_sides_of_failed_pairs(tmp_path):
    from research import compare, voice_checks

    questions = ["A new pair?", "What else?", "What last?"]
    plan = {
        "confirmation": questions,
        "minimum_mean_gain": 0.2,
        "minimum_improved": 1,
        "improved_gain": 0.1,
    }
    compare.write_json(tmp_path / "demo.json", {"plan": plan, "artifact": "same"})
    readings = tmp_path / "confirmation"
    for i, prompt in enumerate(questions):
        for name, strength in (("off", None), ("1.0", 1.0)):
            (readings / name).mkdir(parents=True, exist_ok=True)
            answer = {
                "prompt": prompt,
                "strength": strength,
                "finish_reason": "stop",
                "tokens": 8 + i,
                "text": "Good advice."
                if not strength
                else "I played my lute in a tavern.",
                "score": {"broken": 0.0, "effect": 0.5 if strength else 0.0},
            }
            if i == 1:
                answer["text"] = "Kvothe."
                if strength:
                    answer.update(finish_reason="length", score=None)
            if i == 2 and strength:
                answer["text"] = "I played MY lute in a field."
            compare.write_json(readings / name / f"{i}.json", answer)
    verdict = {
        "artifact": "same",
        "passed": False,
        "zero": True,
        "gain": None,
        "gains": [0.5, None, 0.5],
        "failures": [{"index": 1, "side": "slider", "reason": "length"}],
    }
    path = tmp_path / "demo-verdict.json"
    compare.write_json(path, verdict)
    result = voice_checks.demo(tmp_path)
    assert not result["numerical_pass"] and result["excluded_pairs"] == 1
    summary = result["references_in_intact_pairs"]
    assert summary["control"]["kvothe"] == summary["adapted"]["kvothe"] == 0
    assert summary["control"]["largest_six_word_opening_group"] == 0
    assert summary["adapted"]["largest_six_word_opening_group"] == 2
    assert summary["adapted"]["my lute"] == summary["adapted"]["answers"] == 2
    assert summary["adapted"]["median_tokens"] == 9
    assert "tavern" not in json.dumps(result)
    compare.write_json(path, {**verdict, "gain": 0.5, "passed": True})
    with pytest.raises(ValueError, match="verdict"):
        voice_checks.demo(tmp_path)


def test_ranked_references_keep_broken_and_incomplete_replies_separate():
    from research.voice_checks import ranking

    def pair(i):
        return {
            "prompt": f"Question {i}",
            "off": {"text": "A response", "finish_reason": "stop"},
            "off_score": {"broken": 0, "effect": 0.25},
            "on": {"text": "A useful answer.", "finish_reason": "stop"},
            "on_score": {"broken": 0.1, "effect": 0.5},
            "gain": 0.25,
            "intact": True,
        }

    winner = {
        "pairs": [pair(i) for i in range(4)],
        "gain": 0.25,
        "intact": True,
        "schedule": "constant",
    }
    broken = [pair(i) for i in range(4)]
    broken[2].update(gain=None, intact=False)
    broken[2]["on_score"]["broken"] = 0.5
    broken[2]["on"]["text"] = "I remember my lute."
    capped = pair(0)
    capped.update(gain=None, intact=False, on_score=None)
    capped["on"] = {"text": "Kvothe at the Eolian", "finish_reason": "length"}
    fail = {"pairs": broken, "gain": None, "intact": False, "schedule": "constant"}
    short = {**fail, "pairs": [capped]}
    report = ranking([winner, fail, short], winner)
    assert report["intact_settings"] == report["capped"] == 1
    groups = report["visible"]
    assert groups["intact_panel"]["answers"] == 4
    assert groups["intact_in_rejected_panel"]["answers"] == 3
    assert groups["broken"]["my lute"] == groups["broken"]["starts_i_remember"] == 1
    assert all(v["kvothe"] == 0 for v in groups.values())
    assert "useful answer" not in json.dumps(report)
    archive = {**fail, "pairs": [capped, pair(1), pair(2), pair(3)]}
    old = ranking([winner, archive], winner)
    assert old["capped"] == 1 and old["intact_settings"] == 1
    assert old["visible"]["intact_in_rejected_panel"]["answers"] == 3
    with pytest.raises(ValueError, match="Incomplete"):
        ranking([winner, {**fail, "pairs": broken[:3]}], winner)
    with pytest.raises(ValueError, match="Panel"):
        ranking([winner, {**fail, "gain": 0.25}], winner)
    capped["on_score"] = {"broken": 0.5}
    with pytest.raises(ValueError, match="capped"):
        ranking([winner, short], winner)
    broken[1]["prompt"] = "Other"
    with pytest.raises(ValueError, match="control"):
        ranking([winner, fail], winner)


def test_probe_verifies_teaching_positions_before_loading_model(tmp_path, monkeypatch):
    from research import check_demo

    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"observations": "consecutive"}))
    argv = ["decisions.py"]
    for arg in ("plan", "fit", "adapter", "snapshot", "out"):
        argv.extend(["--" + arg, str(plan if arg == "plan" else tmp_path / arg)])
    monkeypatch.setattr("sys.argv", argv)

    def check(fit, adapter, study, *, snapshot):
        assert snapshot == tmp_path / "snapshot"
        assert study["observations"] == "consecutive"
        raise ValueError("Invalid histories")

    monkeypatch.setattr(check_demo, "verify_publication", check)
    with pytest.raises(ValueError, match="Invalid histories"):
        decisions.main()


def test_opening_comparison_uses_same_prefix_without_next_token(tiny):
    pair = {
        "prompt": "Where?",
        "cue": "Sing",
        "positive": {"tokens": [4, 6, 2], "finish_reason": "stop"},
    }
    tiny.new_adapter("probe")
    result = decisions.probe(tiny, [pair], "probe", 0, offsets=(0, 1, 2))
    assert [v["observations"] for v in result["positions"].values()] == [1, 1, 0]
    assert all(
        not v["moved_to_cued"] and not v["other"] and not v["left_agreement"]
        for v in result["positions"].values()
    )
    pair["positive"]["finish_reason"] = "length"
    with pytest.raises(ValueError, match="complete"):
        decisions.probe(tiny, [pair], "probe", 1)


@pytest.mark.parametrize(
    "alpha,weight,expected",
    [(3.599609375, 1, 3.599609375), (0.18359375, 0.5, 0.091796875), (1, 1, 1)],
)
def test_decisions_apply_calibration_once(tiny, monkeypatch, alpha, weight, expected):
    pair = {
        "prompt": "Where?",
        "cue": "Sing",
        "positive": {"tokens": [4, 2], "finish_reason": "stop"},
    }
    with pytest.raises(ValueError, match="Attach"):
        decisions.probe(tiny, [pair], "probe", weight)
    tiny.new_adapter("probe")
    tiny.alphas["probe"] = alpha
    responses = []
    forward = tiny.response

    def observe(ids):
        responses.append(tiny.mixer.strengths.copy())
        return forward(ids)

    monkeypatch.setattr(tiny, "response", observe)
    result = decisions.probe(tiny, [pair], "probe", weight, offsets=(0,))
    assert responses == [{}, {}, {"probe": expected}]
    assert result["strength"] == weight
    assert tiny.mixer.strengths == {"probe": 0.0}
    tiny.profiles["probe"] = "early"
    with pytest.raises(ValueError, match="constant"):
        decisions.probe(tiny, [pair], "probe", weight)


def test_observations_partition_choices():
    s = decisions.summary(
        [(0, 1, 1, 1), (0, 1, 0, 1), (0, 1, 2, 2), (0, 0, 2, 0), (0, 0, 0, 0)]
    )
    assert s == {
        "observations": 5,
        "cued_matches_saved": 4,
        "cued_differs": 3,
        "moved_to_cued": 1,
        "retained_plain": 1,
        "other": 1,
        "left_agreement": 1,
    }


def test_screen_excludes_single_question_gains():
    single = {"gain": 0.25, "gains": [1, 0, 0, 0], "updates": 224, "alpha": 1}
    valid = {**single, "gain": 0.1, "gains": [0.2, 0.2, 0, 0], "alpha": 1.5}
    low = {**valid, "alpha": 1}
    assert road_rates.candidate([single, {"gain": None}]) is None
    assert road_rates.candidate([single, valid, low]) == low


def test_rates_fix_data_and_reject_leakage(tmp_path):
    here = Path(road_rates.__file__).parent
    study = json.loads((here / "kvothe-road.json").read_text())
    prompts = [{"prompt": f"Study {i}"} for i in range(16)]
    teachers = {"qualified": prompts, "attempts": prompts[:], "vibe": study["effect"]}
    f = tmp_path / "teachers.json"
    f.write_text(json.dumps(teachers))
    plan, _ = road_rates.plan_for(tmp_path)
    assert plan["steps"] <= plan["horizon"]
    assert list(road_rates.arm_weights(tmp_path, plan, 0)) == [224, 336, 448]
    assert plan["rates"][0] == {
        k: study["hyperparams"][k] for k in ["generator_lr", "critic_lr"]
    }
    assert all(
        sum(a[k] != plan["rates"][0][k] for k in a) == 1 for a in plan["rates"][1:]
    )
    teachers["attempts"].append({"prompt": "  " + study["confirmation"][0].upper()})
    f.write_text(json.dumps(teachers))
    with pytest.raises(ValueError, match="reserved"):
        road_rates.plan_for(tmp_path)


def test_encore_panel_and_engine_are_distinct_from_the_original_study():
    from research import check_demo

    here = Path(road_rates.__file__).parent
    new = json.loads((here / "kvothe-encore.json").read_text())
    old = [
        json.loads((here / f"{name}.json").read_text())
        for name in (
            "kvothe",
            "kvothe-depth",
            "kvothe-road",
            "kvothe-studio",
            "kvothe-eolian",
        )
    ]
    assert new["effect"] == old[2]["effect"]
    assert len(new["confirmation"]) == 8
    seen = [
        p
        for study in old
        for key in ("confirmation", "train", "selection")
        for p in study.get(key, [])
    ]
    check_demo.validate_questions(new, seen)
    game = new["engine"]
    check_demo.verify_recipe({"engine": game}, game)
    with pytest.raises(ValueError, match="game"):
        check_demo.verify_recipe(new, {**game, "preset": "unified_v20"})


def test_report_checks_both_batches_and_the_active_formulation():
    from research.rate_report import draws

    m = {
        "step": 1,
        "g_rows": [4, 7],
        "d_rows": [7, 6],
        "unified_v21_step_scale": 0.5,
    }
    start = {"step": 0}
    assert draws([start, m], "unified_v21", 1) == [([4, 7], [7, 6])]
    with pytest.raises(ValueError, match="formulation"):
        draws([start, m], "unified_v20", 1)
    with pytest.raises(ValueError, match="sequence"):
        draws([start, m, m], "unified_v21", 2)
    for role in ("g_rows", "d_rows"):
        with pytest.raises(ValueError, match="examples"):
            draws([start, {**m, role: [4]}], "unified_v21", 1)


def test_encore_uses_only_the_winning_new_engine_recipe():
    here = Path(road_rates.__file__).parent
    read = lambda name: json.loads((here / f"kvothe-{name}.json").read_text())
    plan = read("road-rates")
    report = read("road-rate-measurements")
    encore = read("encore")
    runs = [r for r in report["runs"] if r["preset"] == plan["preset"]]
    assert len(runs) == len(plan["rates"]) == 3
    assert len({r["draws_sha256"] for r in runs}) == 1
    assert (
        report["inputs_sha256"]
        == read("road-opening-measurements")["original_inputs_sha256"]
    )
    scores = [row for r in runs for row in r["scores"]]
    assert len(scores) == 27
    selected = road_rates.candidate(scores)
    assert selected == report["selected"]
    assert encore["hyperparams"] == {
        "steps": selected["updates"],
        "horizon": plan["horizon"],
        "seed": plan["seed"],
        **plan["rates"][selected["arm"]],
    }


@pytest.mark.parametrize("name", ["strings", "pipes"])
def test_new_voice_studies_reserve_new_panels_and_only_customize_the_writer(name):
    from research import check_demo

    here = Path(road_rates.__file__).parent
    study = json.loads((here / f"kvothe-{name}.json").read_text())
    assert list(study["templates"]) == ["writer_system"]
    assert study["templates"]["writer_system"].startswith("{{default}}")
    assert len(study["confirmation"]) == 8
    existing = []
    for earlier_name in (
        "kvothe",
        "kvothe-depth",
        "kvothe-studio",
        "kvothe-eolian",
        "kvothe-road",
        "kvothe-encore",
        "kvothe-strings",
    ):
        if earlier_name == f"kvothe-{name}":
            continue
        earlier = json.loads((here / f"{earlier_name}.json").read_text())
        for key in ("train", "selection", "confirmation"):
            existing.extend(earlier.get(key, []))
    check_demo.validate_questions(study, existing)
    encore = json.loads((here / "kvothe-encore.json").read_text())
    assert study["engine"] == encore["engine"]
    for key in ("max_tokens", "minimum_mean_gain", "minimum_improved", "improved_gain"):
        assert study[key] == encore[key]
    if name == "pipes":
        assert study["observations"] == "standard"
        assert study["hyperparams"] == encore["hyperparams"]
        return
    assert study["observations"] == "consecutive"
    best = json.loads((here / "kvothe-road-opening-measurements.json").read_text())[
        "selected"
    ]
    assert study["hyperparams"] == {**encore["hyperparams"], "steps": best["updates"]}


def test_report_matches_actual_initial_tensors_and_condition_digests():
    from particle_sliders import engine

    from research.rate_report import inputs

    receipt = {
        "pg_version": engine.PG_VERSION,
        "pg_source_profile": engine.PG_SOURCE_PROFILE,
        "pg_release_wheel_sha256": engine.PG_WHEEL_SHA256,
        "pg_source_commit": engine.PG_SOURCE_COMMIT,
        "pg_sources_sha256": engine.PG_SOURCES_SHA256,
        "rows_sha256": "1" * 64,
        "conditions_sha256": "2" * 64,
    }
    init = {"components": {"trainables": "unchanged"}}
    m = {"particlegan": engine.PG_VERSION, "engine": receipt, "initialization": init}
    ref = inputs(m)
    assert inputs({**m, "initialization": {**init, "helper_source": "changed"}}) == ref
    assert inputs({**m, "initialization": {"components": {}}}) != ref
    for key in ("rows_sha256", "conditions_sha256"):
        assert inputs({**m, "engine": {**receipt, key: "3" * 64}}) != ref
    with pytest.raises(ValueError, match="build"):
        inputs({**m, "engine": {**receipt, "pg_source_commit": "other"}})


def test_counts_preserve_question_boundaries_and_count_each_reply_once():
    from research import voice_checks

    answers = [
        ("Who broke it?", "Who broke IT? Kvothe's lute. Not a cheap LUTE."),
        ("Are you near?", "Beware you nearly wandered into an absolute mess."),
        ("How long?", "I saw the Edema  Ruh while visiting the Eolian."),
    ]
    assert voice_checks.counts(answers) == {
        "answers": 3,
        "copied_question": 1,
        "lute": 1,
        "kvothe": 1,
        "edema ruh": 1,
        "eolian": 1,
    }
    with pytest.raises(ValueError, match="visible"):
        voice_checks.counts([("When?", "")])


def test_screen_omits_rejected_settings_and_checks_other_readings(tmp_path):
    from research import voice_checks

    q = "Who?"
    off = [{"prompt": q, "text": "A stranger."}]
    scores = [{"gain": None}, {"gain": 0.35, "updates": 224, "alpha": 1.5}]
    row = {
        "prompt": q,
        "text": "Kvothe.",
        "strength": 1.5,
        "finish_reason": "stop",
        "score": {"broken": 0.02, "effect": 0.35},
    }
    f = tmp_path / "step-224/selection/1.5/0.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps(row))
    result = voice_checks.screen(tmp_path, scores, off)
    assert result["intact_settings"] == result["adapted"]["answers"] == 1
    assert result["control"]["kvothe"] == 0 and result["adapted"]["kvothe"] == 1
    row["score"]["broken"] = 1
    f.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Broken"):
        voice_checks.screen(tmp_path, scores, off)


def test_report_requires_complete_partition_at_each_position():
    from research import rate_report

    offsets = {str(i): decisions.summary([(1, 2, 2, 2)] * 16) for i in range(3)}
    reading = {"pairs": 16, "strength": 1.0, "positions": offsets}
    assert rate_report.decisions(reading) == reading
    offsets["1"]["other"] = 1
    with pytest.raises(ValueError, match="counts"):
        rate_report.decisions(reading)
    offsets.pop("1")
    with pytest.raises(ValueError, match="probe"):
        rate_report.decisions(reading)


def test_opening_study_never_writes_inside_the_original_fit_or_screen(tmp_path):
    from research.road_openings import prepare_study

    fit, base = tmp_path / "fit", tmp_path / "rates"
    for root in (tmp_path, fit, fit / "other", base, base / "other"):
        with pytest.raises(ValueError, match="separate"):
            prepare_study(fit, base, root)


def test_exploratory_panel_reuses_saved_readings_and_checks_weights(
    tmp_path, monkeypatch
):
    from research import road_doses as study

    prompts = ["Paint", "Story", "Weather", "Silence"]
    off = [{"prompt": p, "text": p, "score": {"effect": 0}} for p in prompts]
    plan = {"steps": 448, "checkpoints": [224, 336, 448], "rates": [{}]}
    path = tmp_path / "original"
    opts = (None, None, path, tmp_path / "base", plan, "original", off)
    monkeypatch.setattr(study.road_rates, "verify", lambda *_: "first")
    for alpha in study.PANELS["original"][1]:
        for i, prompt in enumerate(prompts):
            row = {
                "prompt": prompt,
                "strength": alpha,
                "finish_reason": "stop",
                "text": "The lute.",
                "score": {"effect": 0.25, "broken": 0.0},
            }
            study.compare.bind(
                path / "step-336" / "selection" / str(alpha) / f"{i}.json", row
            )
    result = study.panel(*opts)
    assert study.panel(*opts, report=True) == result
    assert result["references"]["adapted"]["lute"] == 16
    assert result["selected"]["alpha"] == 2.25
    monkeypatch.setattr(study.road_rates, "verify", lambda *_: "different")
    with pytest.raises(ValueError, match="Mismatched"):
        study.panel(*opts, report=True)
    for p in (tmp_path, path, path / "duplicate"):
        with pytest.raises(ValueError, match="independent"):
            study.run(path, tmp_path / "base", tmp_path / "openings", p, None)


def test_opening_study_preserves_controls_and_rejects_changed_inputs(
    tmp_path, monkeypatch
):
    from research import road_openings as study

    fit, base, out = (tmp_path / k for k in ("fit", "rates", "openings"))
    plan = {"selection": ["demo"]}
    pair = {
        "neutral": {"tokens": [1, 3, 2], "finish_reason": "stop"},
        "positive": {"tokens": [4, 5, 6, 2], "finish_reason": "stop"},
    }
    record = {"binding": {"model": "test"}, "frozen_rows": 5, "fit": {}}
    control = {
        "prompt": "demo",
        "strength": None,
        "score": {"effect": 0.1, "broken": 0},
        "finish_reason": "stop",
    }
    study.compare.bind(fit / "frozen-source.json", {"data": "test"})
    study.compare.bind(base / "frozen.json", {"data": "test"})
    study.compare.bind(
        base / "plan.json",
        {"plan": plan, "model": "test", "judge": study.JEV, "rows": 5},
    )
    study.compare.bind(base / "selection" / "off" / "0.json", control)
    monkeypatch.setattr(study.road_rates, "plan_for", lambda _: (plan, [pair]))
    monkeypatch.setattr(study.road_rates, "check_runtime", lambda _: None)
    monkeypatch.setattr(
        study.trajectory, "load_source", lambda *_: (record, None, None)
    )
    monkeypatch.setattr(
        study.rate_report, "inputs", lambda _: ("rows", "conditions", "tensors")
    )
    monkeypatch.setattr(
        study.rate_report,
        "read_arm",
        lambda *a, **kw: ({"scores": [1]}, [], kw["reference"]),
    )
    _, _, count, _, _ = study.prepare_study(fit, base, out)
    assert count == len(study.trajectory.openings(pair))
    assert study.read_json(out / "selection" / "off" / "0.json") == control
    study.prepare_study(fit, base, out, read_only=True)
    (out / "selection" / "off" / "0.json").unlink()
    with pytest.raises(FileNotFoundError):
        study.prepare_study(fit, base, out, read_only=True)
    assert not (out / "selection" / "off" / "0.json").exists()
    pair["positive"]["tokens"][0] = 9
    with pytest.raises(ValueError, match="Changed"):
        study.prepare_study(fit, base, out)


def test_refit_checks_both_draw_streams_for_the_full_overlap():
    from research.retry_report import compare_traces

    initial = {"step": 0, "teacher_top1_pct": 50}
    step = {
        "step": 1,
        "g_rows": [1, 0],
        "d_rows": [0, 1],
        "unified_v21_step_scale": 1,
    }
    old = [initial, step]
    new = [*old, {**step, "step": 2}]
    assert compare_traces(old, new, "unified_v21", 2)["matched_updates"] == 1
    for key in ("g_rows", "d_rows"):
        changed = [initial, {**step, key: list(reversed(step[key]))}]
        with pytest.raises(ValueError, match="draws"):
            compare_traces(changed, new, "unified_v21", 2)
    with pytest.raises(ValueError, match="initial probe"):
        compare_traces([{"step": 0}, step], new, "unified_v21", 2)
    with pytest.raises(ValueError, match="partial fit"):
        compare_traces(new, new, "unified_v21", 2)


def test_refit_report_uses_all_weight_values_and_rejects_wrong_layouts():
    from types import SimpleNamespace

    import torch

    from research.refit_report import distances

    def reader(**tensors):
        return SimpleNamespace(keys=tensors.keys, get_tensor=tensors.__getitem__)

    left = reader(x=torch.tensor([3.0]), y=torch.tensor([0.0, 4.0]))
    right = reader(x=torch.tensor([3.0]), y=torch.tensor([3.0, 0.0]))
    assert distances(left, right) == {
        "tensors": 2,
        "values": 3,
        "equal_tensors": 1,
        "largest_absolute_difference": 4,
        "relative_l2": 1,
    }
    assert distances(left, left)["relative_l2"] == 0
    with pytest.raises(ValueError, match="names"):
        distances(left, reader(x=torch.tensor([3.0])))
    for value in (torch.tensor([[3.0]]), torch.tensor([3])):
        with pytest.raises(ValueError, match="layouts"):
            distances(left, reader(x=value, y=torch.tensor([0.0, 4.0])))
    with pytest.raises(ValueError, match="Nonfinite"):
        distances(left, reader(x=torch.tensor([float("nan")]), y=torch.ones(2)))


def test_refit_receipt_matches_the_registered_road_selection():
    here = Path(road_rates.__file__).parent
    refit = json.loads((here / "kvothe-encore-refit.json").read_text())
    winner = json.loads((here / refit["reference"]).read_text())
    plan = json.loads((here / refit["plan"]).read_text())
    assert refit["engine"] == plan["engine"]
    assert refit["fit"] == plan["hyperparams"]
    assert refit["verified_updates"] == winner["selected"]["updates"]
    assert refit["reference_sha256"] == winner["selected"]["sha256"]
    assert refit["inputs_sha256"] == winner["inputs_sha256"]
    assert refit["observations"] == winner["observations"]
