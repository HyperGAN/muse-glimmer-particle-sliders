"""Cross-check a text plugin with Studio and optional Vibe metadata without GPU allocation."""

import argparse
import json
import re
from dataclasses import asdict
from hashlib import file_digest
from importlib.metadata import entry_points, version
from pathlib import Path


def check_catalog(path, model, recipe):
    matches = [
        row for row in json.loads(path.read_text())["models"] if row["id"] == model
    ]
    if len(matches) != 1 or matches[0]["modality"] != "llm":
        raise ValueError(f"Expected one text catalog entry for {model}")
    row = matches[0]
    settings = row["native_text_vibe"]
    wrong = [name for name, value in recipe.items() if settings.get(name) != value]
    if wrong:
        raise ValueError("Catalog and plugin disagree on " + ", ".join(wrong))
    return row


def resolve_engine(formulation=None, expected=None):
    """Check what the installed trainer will actually select for a fresh fit."""
    from particle_sliders import engine
    from particle_sliders_vibe.text_model import PROFILE, PROFILES, geometry

    pg, preset = engine.PG_VERSION, engine.DEFAULT_PRESET
    if expected and tuple(expected) != (pg, preset):
        raise ValueError(f"Expected {' '.join(expected)}, found {pg} {preset}")
    if version("particlegan") != pg:
        raise ValueError("ParticleGAN distribution and imported core disagree")
    recipe = engine.get_recipe(preset)
    if recipe.name != preset or recipe.effective_critic_formulation != preset:
        raise ValueError("Resolved ParticleGAN recipe differs from core preset")
    chosen = formulation or PROFILE
    if chosen not in PROFILES or geometry(chosen, pg_version=pg)["preset"] != preset:
        raise ValueError("Text formulation and ParticleGAN preset disagree")
    return {"version": pg, "preset": preset, "formulation": chosen}


def check_defaults(path, game):
    """Check a pinned Particle Sliders selection against the loaded trainer."""
    from hypergan import backend
    from particle_sliders import engine

    defaults = json.loads(path.read_text())
    if defaults.get("schema") != "psf-defaults-v1":
        raise ValueError("Unexpected Particle Sliders defaults schema")
    text = defaults.get("modality_defaults", {}).get("text-generation", {})
    if text.get("candidate_id") != game["formulation"]:
        raise ValueError("Text generation defaults and training formulation differ")
    installed = backend.sources_sha256()
    if installed != engine.PG_SOURCES_SHA256:
        raise ValueError("Installed ParticleGAN sources differ from the pinned core")
    expected = {
        "version": game["version"],
        "preset": game["preset"],
        "sources_sha256": f"sha256:{installed}",
        "source_profile": engine.PG_SOURCE_PROFILE,
        "ema_decay": None,
    }
    selected = defaults.get("particlegan", {})
    for key, value in expected.items():
        if key not in selected or selected[key] != value:
            raise ValueError(f"ParticleGAN selection disagrees on {key}")
    recipe = engine.get_recipe(game["preset"])
    if recipe.ema_decay != 0.0 or recipe.reg_every != 1:
        raise ValueError("Expected live weights and regularization at every update")
    return expected


def check_provenance(meta, fresh):
    """Cross-check the game signature inside a paired Vibe RAW export."""
    from particle_sliders import engine

    receipt = meta.get("engine")
    if receipt is None and not fresh:
        return
    if (
        not isinstance(receipt, dict)
        or receipt.get("pg_version") != meta["particlegan"]
    ):
        raise ValueError("Missing or contradictory ParticleGAN training receipt")
    if not fresh:
        return
    release = {
        "pg_version": engine.PG_VERSION,
        "pg_source_profile": engine.PG_SOURCE_PROFILE,
        "pg_release_wheel_sha256": engine.PG_WHEEL_SHA256,
        "pg_source_commit": engine.PG_SOURCE_COMMIT,
        "pg_sources_sha256": engine.PG_SOURCES_SHA256,
    }
    for key, expected in release.items():
        if receipt.get(key) != expected:
            raise ValueError(f"Training receipt differs from the pinned core on {key}")
    for key in ("rows_sha256", "conditions_sha256"):
        value = receipt.get(key)
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError(f"Missing or malformed training receipt field {key}")


def check_artifact(path, model, targets, formulation, *, fresh=None):
    from particle_sliders.calibration import read_calibration, read_record
    from particle_sliders_vibe.text_model import raw_text_format, raw_weight_policy

    _, meta = read_record(path, "text_vibe")
    if (
        meta["identity"]["model"] != model
        or meta["targets"] != list(targets)
        or (formulation and meta.get("formulation") != formulation)
        or not raw_weight_policy(meta)
        or not raw_text_format(meta)
    ):
        raise ValueError("Wrong base model, target layout or RAW formulation")
    if meta.get("formulation") and meta.get("preset") != meta["geometry"]["preset"]:
        raise ValueError("Artifact preset differs from its recorded geometry")
    if fresh and (
        meta.get("particlegan"),
        meta.get("preset"),
        meta.get("formulation"),
    ) != (fresh["version"], fresh["preset"], fresh["formulation"]):
        raise ValueError(
            "Artifact was not trained with this fresh engine and formulation"
        )
    if meta.get("formulation"):
        check_provenance(meta, fresh)
    cal = read_calibration(meta, warn=False)
    with path.open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
    return {
        "sha256": sha,
        "calibrated": cal.calibrated,
        "alpha": cal.alpha if cal.calibrated else None,
        "confirmation": cal.confirmation,
        "particlegan": meta["particlegan"],
        "preset": meta.get("preset"),
        "formulation": meta.get("formulation"),
        "updates": meta["updates"],
        "rates": meta["rates"],
    }


def check_sessions(model):
    from particle_sliders import engine
    from particle_sliders.inference import inference_backend
    from particle_sliders.response import response_backend

    trainer = response_backend(model).capabilities
    reader = inference_backend(model)
    for operation in ("train", "resume", "evaluate", "export", "response"):
        trainer.check(operation)
    reader.capabilities.check("response")
    if not reader.response:
        raise ValueError("The standalone backend has no response callback")
    fields = (
        "generator_arm",
        "response_kind",
        "response_domain",
        "response_shape",
        "pg_version",
        "pg_source_profile",
        "penalty_input_domain",
    )
    if any(
        getattr(trainer, k) != getattr(reader.capabilities, k, None) for k in fields
    ):
        raise ValueError("Training and inference response contracts differ")
    if trainer.pg_source_profile != engine.PG_SOURCE_PROFILE:
        raise ValueError("Response session uses a different source profile")
    domain = engine.validate_engine_domain(
        trainer.response_shape,
        response_domain=trainer.response_domain,
        pg_source_profile=trainer.pg_source_profile,
        penalty_input_domain=trainer.penalty_input_domain,
    )
    result = {key: getattr(trainer, key) for key in fields}
    result["resolved_penalty_domain"] = domain["resolved_penalty_domain"]
    return result


def inspect(
    model,
    catalog=None,
    artifact=None,
    *,
    sessions=False,
    expect_engine=None,
    defaults=None,
    fresh=False,
):
    from particle_sliders_vibe.text_backend import text_backend

    backend = text_backend(model)
    merge = tuple(entry_points(group="particle_sliders.merge_backends", name=model))
    if backend is None or len(merge) != 1 or not callable(merge[0].load()):
        raise ValueError(
            f"Missing or ambiguous native text or merge provider for {model}"
        )
    targets = backend.formulation_targets or backend.targets
    if not targets or len(set(targets)) != len(targets):
        raise ValueError("Missing or duplicated attention projections")
    recipe = asdict(backend.recipe)
    result = {
        "model": model,
        "projections": len(targets),
        "recipe": recipe,
        "runtime": {
            package: version(package)
            for package in (
                "particle-sliders-core",
                "particle-sliders-vibe",
                "particlegan",
                "hypergan",
            )
        },
    }
    formulation = None
    if catalog:
        spec = check_catalog(catalog, model, recipe)
        formulation = spec.get("fresh_training_formulation")
        result.update(enabled=spec["enabled"], formulation=formulation)
    result["engine"] = resolve_engine(formulation, expect_engine)
    if defaults:
        if catalog and not formulation:
            raise ValueError("The catalog lacks an explicit fresh training formulation")
        result["selection"] = check_defaults(defaults, result["engine"])
    if fresh and not artifact:
        raise ValueError("Supply an artifact for a fresh fit check")
    if artifact:
        result["artifact"] = check_artifact(
            artifact,
            model,
            targets,
            formulation,
            fresh=result["engine"] if fresh else None,
        )
    if sessions:
        result["sessions"] = check_sessions(model)
        if result["sessions"]["pg_version"] != result["engine"]["version"]:
            raise ValueError("Response sessions and fresh training engine disagree")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--catalog", type=Path, help="Studio models.json")
    parser.add_argument(
        "--defaults",
        type=Path,
        help="Particle Sliders research/selections/defaults.json",
    )
    parser.add_argument(
        "--artifact", type=Path, help="Native RAW or calibrated Vibe file"
    )
    parser.add_argument(
        "--sessions",
        action="store_true",
        help="Require matching response and standalone inference backends",
    )
    parser.add_argument(
        "--expect-engine",
        nargs=2,
        metavar=("VERSION", "PRESET"),
        help="Require this ParticleGAN release and resolved critic preset",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Require the artifact to match the fresh training engine and formulation",
    )
    args = parser.parse_args()
    report = inspect(
        args.model,
        args.catalog,
        args.artifact,
        sessions=args.sessions,
        expect_engine=args.expect_engine,
        defaults=args.defaults,
        fresh=args.fresh,
    )
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
