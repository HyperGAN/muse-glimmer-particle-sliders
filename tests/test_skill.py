import json
from pathlib import Path
from runpy import run_path

import pytest

from muse_glimmer_sliders import MODEL

SCRIPTS = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "add-particle-slider-model"
    / "scripts"
)


def test_installed_text_skill_checks_catalog_drift(tmp_path):
    inspect = run_path(str(SCRIPTS / "check_text_binding.py"))["inspect"]
    report = inspect(MODEL, sessions=True)
    assert report["projections"] == 208
    assert report["sessions"]["response_shape"] == (1, 6656)
    assert report["sessions"]["penalty_input_domain"] == "continuous"
    assert report["sessions"]["resolved_penalty_domain"] == "continuous"
    assert report["sessions"]["pg_version"] == report["runtime"]["particlegan"]
    assert (
        report["runtime"]["particlegan"] == report["runtime"]["particle-sliders-core"]
    )
    row = {
        "id": MODEL,
        "modality": "llm",
        "enabled": False,
        "native_text_vibe": report["recipe"],
    }
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"models": [row]}))
    assert not inspect(MODEL, path)["enabled"]
    row["native_text_vibe"]["steps"] += 1
    path.write_text(json.dumps({"models": [row]}))
    with pytest.raises(ValueError, match="steps"):
        inspect(MODEL, path)
    with pytest.raises(ValueError, match="provider"):
        inspect("no-such-model")


def test_skill_checks_shared_text_defaults_and_installed_sources(tmp_path, monkeypatch):
    from hypergan import backend
    from particle_sliders import engine

    script = run_path(str(SCRIPTS / "check_text_binding.py"))
    game = script["resolve_engine"]()
    path = tmp_path / "defaults.json"
    stamp = {
        "version": game["version"],
        "preset": game["preset"],
        "source_profile": engine.PG_SOURCE_PROFILE,
        "sources_sha256": "sha256:" + engine.PG_SOURCES_SHA256,
        "ema_decay": None,
    }

    def write(candidate=game["formulation"], selection=stamp):
        path.write_text(
            json.dumps(
                {
                    "schema": "psf-defaults-v1",
                    "modality_defaults": {
                        "text-generation": {"candidate_id": candidate}
                    },
                    "particlegan": selection,
                }
            )
        )

    write()
    assert script["inspect"](MODEL, defaults=path)["selection"] == stamp
    write(candidate="other")
    with pytest.raises(ValueError, match="formulation"):
        script["inspect"](MODEL, defaults=path)
    for field in stamp:
        write(selection={**stamp, field: "other"})
        with pytest.raises(ValueError, match=field):
            script["check_defaults"](path, game)
    write(selection={k: v for k, v in stamp.items() if k != "ema_decay"})
    with pytest.raises(ValueError, match="ema_decay"):
        script["check_defaults"](path, game)
    write()
    monkeypatch.setattr(backend, "sources_sha256", lambda: "changed")
    with pytest.raises(ValueError, match="Installed ParticleGAN"):
        script["check_defaults"](path, game)


def test_product_repo_uses_active_peer_convention_and_keeps_legacy_name(monkeypatch):
    from unittest.mock import Mock

    run = run_path(str(SCRIPTS / "product_repo.py"))["run"]

    def repo(name, **values):
        return dict({"name": name, "archived": False, "fork": False}, **values)

    peers = [
        [repo("anima-particle-sliders"), repo("ripple-particle-sliders")],
        [
            repo("old-particle-slider", archived=True),
            repo("fork-particle-slider", fork=True),
            repo("Mixed-Particle-Slider"),
        ],
    ]
    request = Mock(return_value=peers)
    monkeypatch.setitem(run.__globals__, "api", request)
    new = run("fresh-model")
    assert new["status"] == "planned" and new["name"] == "fresh-model-particle-sliders"
    assert new["peers"] == {"-particle-slider": 1, "-particle-sliders": 2}
    assert run("mixed", create=True)["name"] == "Mixed-Particle-Slider"
    assert run("old", create=True)["status"] == "archived"
    assert all("POST" not in c.args for c in request.call_args_list)
    request.side_effect = [peers, {"visibility": "public", "html_url": new["url"]}]
    assert run("fresh-model", create=True) == {**new, "status": "created"}
    assert (
        "POST" in request.call_args.args
        and "visibility=public" in request.call_args.args
    )
    assert "name=fresh-model-particle-sliders" in request.call_args.args


def test_repository_plan_rejects_ambiguous_and_invalid_names():
    plan = run_path(str(SCRIPTS / "product_repo.py"))["plan"]
    single = {"name": "demo-particle-slider", "archived": False, "fork": False}
    both = [single, {**single, "name": "demo-particle-sliders"}]
    with pytest.raises(ValueError, match="Both spellings"):
        plan("demo", both)
    with pytest.raises(ValueError, match="No prevailing"):
        plan("another", both)
    for slug in ("a/b", "demo-particle-sliders", "-foo", "foo--bar", "a" * 95):
        with pytest.raises(ValueError):
            plan(slug, [single])


def test_skill_checks_the_resolved_training_game(monkeypatch):
    from types import SimpleNamespace

    from particle_sliders import engine
    from particle_sliders_vibe.text_model import PROFILE

    script = run_path(str(SCRIPTS / "check_text_binding.py"))
    resolve = script["resolve_engine"]
    current = (engine.PG_VERSION, engine.DEFAULT_PRESET)
    assert resolve(PROFILE, current) == {
        "version": current[0],
        "preset": current[1],
        "formulation": PROFILE,
    }
    with pytest.raises(ValueError, match="Expected"):
        resolve(PROFILE, (current[0], "stale"))
    with pytest.raises(ValueError, match="formulation"):
        resolve("stale")
    with pytest.raises(ValueError, match="Supply an artifact"):
        script["inspect"](MODEL, fresh=True)
    monkeypatch.setattr(
        engine,
        "get_recipe",
        lambda preset: SimpleNamespace(
            name=preset, effective_critic_formulation="wrong"
        ),
    )
    with pytest.raises(ValueError, match="recipe"):
        resolve(PROFILE)


def test_skill_distinguishes_archived_raw_from_a_fresh_export(tmp_path):
    import torch
    from particle_sliders_vibe.text_model import PROFILE, PROFILE_FORMATS, geometry
    from safetensors.torch import save_file

    script = run_path(str(SCRIPTS / "check_text_binding.py"))
    game = script["resolve_engine"]()
    version = "0.18.0"
    archived = geometry(PROFILE, pg_version=version)
    meta = {
        "identity": {"model": MODEL},
        "targets": ["q"],
        "format": PROFILE_FORMATS[PROFILE],
        "formulation": PROFILE,
        "geometry": archived,
        "preset": archived["preset"],
        "particlegan": version,
        "weights": "raw",
        "ema_decay": None,
        "updates": 32,
        "rates": {},
    }
    path = tmp_path / "archived.safetensors"

    def write():
        save_file(
            {"tensor": torch.zeros(1)}, path, metadata={"text_vibe": json.dumps(meta)}
        )

    write()
    check = script["check_artifact"]
    assert check(path, MODEL, ["q"], PROFILE)["particlegan"] == version
    with pytest.raises(ValueError, match="fresh engine"):
        check(path, MODEL, ["q"], PROFILE, fresh=game)
    meta["preset"] = "wrong"
    write()
    with pytest.raises(ValueError, match="recorded geometry"):
        check(path, MODEL, ["q"], PROFILE)


def test_fresh_skill_verifies_the_nested_game_receipt():
    from particle_sliders import engine

    check = run_path(str(SCRIPTS / "check_text_binding.py"))["check_provenance"]
    receipt = {
        "pg_version": engine.PG_VERSION,
        "pg_source_profile": engine.PG_SOURCE_PROFILE,
        "pg_release_wheel_sha256": engine.PG_WHEEL_SHA256,
        "pg_source_commit": engine.PG_SOURCE_COMMIT,
        "pg_sources_sha256": engine.PG_SOURCES_SHA256,
        "rows_sha256": "a" * 64,
        "conditions_sha256": "b" * 64,
    }
    meta = {"particlegan": engine.PG_VERSION}
    check(meta, False)
    with pytest.raises(ValueError, match="receipt"):
        check(meta, True)
    check({**meta, "engine": receipt}, True)
    for field in receipt:
        with pytest.raises(ValueError, match="receipt"):
            check({**meta, "engine": {**receipt, field: "wrong"}}, True)
    with pytest.raises(ValueError, match="contradictory"):
        check({**meta, "engine": {**receipt, "pg_version": "wrong"}}, False)


def test_skill_only_uses_an_external_trace_for_identical_recovered_weights(tmp_path):
    script = run_path(str(SCRIPTS / "check_text_binding.py"))
    check = script["optimizer_log"]
    published = tmp_path / "published"
    trained = tmp_path / "trained"
    published.mkdir()
    trained.mkdir()
    with pytest.raises(ValueError, match="--optimizer-fit"):
        check(published, None)
    with pytest.raises(ValueError, match="metrics.jsonl"):
        check(published, trained)
    with pytest.raises(ValueError, match="with --fit"):
        script["inspect"](MODEL, optimizer_fit=trained)
    log = trained / "metrics.jsonl"
    log.write_text("{}")
    assert check(trained, None) == log
    with pytest.raises(ValueError, match="trace in --fit"):
        check(trained, published)
    inputs = (
        "fit-complete.json",
        "trained.safetensors",
        "teachers.json",
        "frozen-source.json",
        "frozen-targets.pt",
    )
    for name in inputs:
        for root in (published, trained):
            (root / name).write_bytes(name.encode())
    assert check(published, trained) == log
    for name in inputs:
        (trained / name).write_bytes(b"different")
        with pytest.raises(ValueError, match="differs from original"):
            check(published, trained)
        (trained / name).write_bytes(name.encode())


@pytest.mark.parametrize(
    ("release", "preset"),
    [
        ("0.19.0", "unified_v21"),
        ("0.19.1", "unified_v21"),
        ("0.20.0", "unified_v22"),
        ("0.20.1", "unified_v22"),
    ],
)
def test_skill_replays_both_row_streams_and_float32_objectives(release, preset):
    check = run_path(str(SCRIPTS / "check_text_binding.py"))["check_trace"]
    meta = {
        "particlegan": release,
        "preset": preset,
        "formulation": "particle-joint2-r16-v1",
        "seed": 7,
        "updates": 3,
        "schedule_horizon": 1024,
    }
    log = [{"step": 0}]
    angle = 0.0
    # Both phases start a new shuffle halfway through the second update.
    for step, (g, d) in enumerate(
        [([1, 2], [0, 2]), ([0, 1], [1, 2]), ([2, 0], [1, 0])], 1
    ):
        angle = (angle + 0.6180339887498949) % 1.0
        log.append(
            {
                "step": step,
                "g_rows": g,
                "d_rows": d,
                "g_row_exposures": step * 2,
                "d_row_exposures": step * 2,
                "g_unique_rows": min(3, step * 2),
                "d_unique_rows": min(3, step * 2),
                "g_adv": 1.0,
                "prior_regularization": 2**-26,
                "g_loss": 1.0,
                "d_adv": 0.625,
                "d_pen": 0.125,
                "d_loss": 0.75,
                f"{preset}_step_scale": 1.0,
                f"{preset}_chord_phase": angle,
                f"{preset}_d_amort_count": 0.0,
            }
        )
    report = check(log, meta, 3)
    assert report["penalty"] == {"full_probes": 3, "amortized": 0}
    assert report["g"]["min_visits"] == report["d"]["max_visits"] == 2
    assert (
        report["g"]["nonzero_prior_regularization"] == report["d"]["nonzero_d_pen"] == 3
    )
    for delta, message in [
        ({"unified_v20_step_scale": 1.0}, "formulation"),
        ({f"{preset}_chord_phase": 0.0}, "probe phase"),
        ({f"{preset}_d_amort_count": 2.0}, "amortization"),
        ({"g_rows": [0, 2]}, "g draws"),
        ({"d_row_exposures": 12}, "d draws"),
        ({"g_loss": 0.75}, "g loss"),
        ({"d_pen": 0.0}, "d loss"),
        ({"d_loss": float("nan")}, "finite"),
    ]:
        with pytest.raises(ValueError, match=message):
            check([*log[:-1], {**log[-1], **delta}], meta, 3)
    with pytest.raises(ValueError, match="sequence"):
        check(log[:-1], meta, 3)
    with pytest.raises(ValueError, match="Joint2"):
        check(log, {**meta, "preset": "unified_v20"}, 3)


def test_skill_binds_the_ordered_frozen_rows_and_critic_conditions(tmp_path):
    import torch
    from particle_sliders import engine
    from particle_sliders.anima_v2 import pair_condition

    check = run_path(str(SCRIPTS / "check_text_binding.py"))["check_conditions"]
    path = tmp_path / "frozen-targets.pt"
    targets = torch.tensor([[1.5, 2.25], [0.25, 0.5]])
    controls = torch.tensor([[0.5, 1.25], [2.5, 3.75]])
    rows = [
        {"row": {"latent": torch.tensor([i])}, "target": t[None], "neutral": n[None]}
        for i, (t, n) in enumerate(zip(targets, controls))
    ]
    receipt = {
        "rows_sha256": engine._hash(rows),
        "conditions_sha256": engine._hash(pair_condition(targets, controls)),
    }
    torch.save(rows, path)
    assert check(tmp_path, receipt, 2) == {
        "order": "target-neutral",
        "response_width": 2,
    }
    with pytest.raises(ValueError, match="count"):
        check(tmp_path, receipt, 1)
    for wrong in (
        pair_condition(controls, targets),
        pair_condition(targets - controls, controls),
    ):
        with pytest.raises(ValueError, match="target-neutral"):
            check(tmp_path, dict(receipt, conditions_sha256=engine._hash(wrong)), 2)
    torch.save(rows[::-1], path)
    with pytest.raises(ValueError, match="ordered"):
        check(tmp_path, receipt, 2)
    rows[0]["target"] = torch.ones(1, 3)
    torch.save(rows, path)
    with pytest.raises(ValueError, match="vectors"):
        check(tmp_path, dict(receipt, rows_sha256=engine._hash(rows)), 2)
    rows[0]["target"] = torch.tensor([[1.5, float("nan")]])
    torch.save(rows, path)
    with pytest.raises(ValueError, match="Nonfinite"):
        check(tmp_path, dict(receipt, rows_sha256=engine._hash(rows)), 2)


def test_skill_counts_legacy_amortized_critic_updates():
    check = run_path(str(SCRIPTS / "check_text_binding.py"))["penalty_trace"]
    first, second = 0.6180339887498949, 0.2360679774997898
    rows = [
        {"unified_v20_chord_phase": value, "unified_v20_d_amort_count": skipped}
        for value, skipped in [(first, 0), (first, 1), (first, 2), (second, 0)]
    ]
    assert check(rows, "unified_v20") == {"full_probes": 2, "amortized": 2}
    with pytest.raises(ValueError, match="amortization"):
        check(rows[1:], "unified_v20")
