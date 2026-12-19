"""Cross-check a text plugin with Studio and optional Vibe metadata without GPU allocation."""

import argparse
import json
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


def check_artifact(path, model, targets, formulation):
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
        "updates": meta["updates"],
        "rates": meta["rates"],
    }


def inspect(model, catalog=None, artifact=None):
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
    if artifact:
        result["artifact"] = check_artifact(artifact, model, targets, formulation)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--catalog", type=Path, help="Studio models.json")
    parser.add_argument(
        "--artifact", type=Path, help="Native RAW or calibrated Vibe file"
    )
    args = parser.parse_args()
    report = inspect(args.model, args.catalog, args.artifact)
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
