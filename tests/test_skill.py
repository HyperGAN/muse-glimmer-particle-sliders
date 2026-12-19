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
    report = inspect(MODEL)
    assert report["projections"] == 208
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
