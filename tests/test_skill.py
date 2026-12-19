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
