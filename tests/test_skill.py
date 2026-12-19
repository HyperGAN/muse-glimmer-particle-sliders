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
