"""Cross-check a text plugin with Studio and optional Vibe metadata without GPU allocation."""

import argparse
import json
import math
import re
import struct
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


def penalty_trace(updates, preset):
    """Cross-check the paired critic's recorded probe phases and skip counts."""
    phase, skipped, advances = 0.0, 0, 0
    for m in updates:
        count = m.get(preset + "_d_amort_count")
        angle = m.get(preset + "_chord_phase")
        # Both releases advance this phase only on full penalty probes.
        # An amortized step still has a logit penalty and a critic update.
        if (
            type(count) not in (int, float)
            or count not in (0, skipped + 1)
            or count > 3
            or (count and not advances)
        ):
            raise ValueError("Invalid critic amortization count")
        skipped = count
        if not skipped:
            phase = (phase + (math.sqrt(5) - 1) / 2) % 1.0
            advances += 1
        if angle != phase:
            raise ValueError("Inconsistent critic probe phase")
    return {"full_probes": advances, "amortized": len(updates) - advances}


def check_trace(metrics, meta, rows):
    """Replay the balanced row streams and check logged float32 loss identities."""
    import torch

    preset = meta["preset"]
    if (meta["particlegan"], preset) not in {
        ("0.18.1", "unified_v20"),
        ("0.19.0", "unified_v21"),
        ("0.19.1", "unified_v21"),
        ("0.20.0", "unified_v22"),
        ("0.20.1", "unified_v22"),
    } or meta.get("formulation") != "particle-joint2-r16-v1":
        raise ValueError("This trace check requires a supported Joint2 text fit")
    steps = meta["updates"]
    if (
        type(rows) is not int
        or rows < 1
        or not 1 <= steps <= meta["schedule_horizon"]
        or [m["step"] for m in metrics] != list(range(steps + 1))
    ):
        raise ValueError("Invalid text fit size or update sequence")
    for m in metrics[1:]:
        scales = [
            k for k in m if k.startswith("unified_") and k.endswith("_step_scale")
        ]
        if scales != [preset + "_step_scale"] or not math.isfinite(m[scales[0]]):
            raise ValueError("Unexpected critic formulation in the update trace")

    result = {"updates": steps, "rows": rows, "batch_size": 2}
    result["penalty"] = penalty_trace(metrics[1:], preset)
    # Independent CPU permutations mirror ConditionalParticleGAN._sample_ids.
    # Vibe always requests two rows per phase, including at epoch boundaries.
    for phase, offset, term in (("g", 30, "prior_regularization"), ("d", 10, "d_pen")):
        stream = torch.Generator(device="cpu").manual_seed(meta["seed"] + offset)
        draws = (
            i
            for _ in range((2 * steps + rows - 1) // rows)
            for i in torch.randperm(rows, generator=stream).tolist()
        )
        exposures = [0] * rows
        unique = nonzero = 0
        for m in metrics[1:]:
            batch = [next(draws), next(draws)]
            for i in batch:
                unique += exposures[i] == 0
                exposures[i] += 1
            if (
                m[phase + "_rows"] != batch
                or m[phase + "_row_exposures"] != m["step"] * 2
                or m[phase + "_unique_rows"] != unique
            ):
                raise ValueError(f"Unexpected {phase} draws at update {m['step']}")
            adv, reg, loss = m[phase + "_adv"], m[term], m[phase + "_loss"]
            if not all(
                type(v) in (int, float) and math.isfinite(v) for v in (adv, reg, loss)
            ):
                raise ValueError("Expected finite loss terms")
            total = struct.unpack("f", struct.pack("f", adv + reg))[0]
            if total != loss:
                raise ValueError(f"Inconsistent {phase} loss at update {m['step']}")
            nonzero += reg != 0
        result[phase] = {
            "draws": 2 * steps,
            "unique_rows": unique,
            "min_visits": min(exposures),
            "max_visits": max(exposures),
            "nonzero_" + term: nonzero,
        }
    return result


def check_conditions(root, receipt, count):
    """Rebuild the ordered Joint2 conditions independent of the trainer's packer."""
    import torch
    from particle_sliders import engine

    rows = torch.load(root / "frozen-targets.pt", map_location="cpu", weights_only=True)
    if not isinstance(rows, list) or not rows or len(rows) != count:
        raise ValueError("Frozen response count differs from the text fit")
    # Core hashes a dataclass by its fields. Vibe stores the same fields as dicts.
    if engine._hash(rows) != receipt.get("rows_sha256"):
        raise ValueError("Frozen rows differ from the ordered training inputs")
    width = None
    parts = []
    for row in rows:
        for side in ("target", "neutral"):
            vector = row.get(side) if isinstance(row, dict) else None
            if (
                not isinstance(vector, torch.Tensor)
                or not vector.is_floating_point()
                or vector.ndim != 2
                or vector.size(0) != 1
                or not vector.size(1)
                or (width is not None and vector.size(1) != width)
            ):
                raise ValueError("Expected matched native final-token vectors")
            width = vector.size(1)
            parts.append(vector)
    # Joint2 conditions hold absolute [target, neutral] pairs, in row order.
    conditions = torch.cat(parts).float().reshape(count, 2 * width)
    if not torch.isfinite(conditions).all():
        raise ValueError("Nonfinite critic conditions")
    if engine._hash(conditions) != receipt.get("conditions_sha256"):
        raise ValueError("Critic conditions differ from frozen target-neutral pairs")
    return {"order": "target-neutral", "response_width": width}


def optimizer_log(root, optimizer_fit):
    """Bind a recovered calibration to the exact Studio fit that ran the optimizer."""
    from particle_sliders_vibe import file_digest

    local = root / "metrics.jsonl"
    if optimizer_fit is None:
        if not local.is_file():
            raise ValueError(
                "Missing training trace. For a recovery supply --optimizer-fit"
            )
        return local
    if local.exists():
        raise ValueError("Use the training trace in --fit when it exists")
    trace = optimizer_fit / "metrics.jsonl"
    if not trace.is_file():
        raise ValueError("The original optimizer fit must contain metrics.jsonl")
    for name in (
        "fit-complete.json",
        "trained.safetensors",
        "teachers.json",
        "frozen-source.json",
        "frozen-targets.pt",
    ):
        if file_digest(root / name) != file_digest(optimizer_fit / name):
            raise ValueError(
                f"Recovered fit differs from original optimizer fit on {name}"
            )
    return trace


def check_fit(root, meta, checksum, *, optimizer_fit=None):
    """Verify the publication and use only its matching optimizer trace."""
    from particle_sliders.calibration import read_record
    from particle_sliders_vibe import digest, read_json
    from particle_sliders_vibe.text_workflow import evaluation_plan, load_completed_fit

    teachers = read_json(root / "teachers.json")
    binding = teachers["binding"]
    record = load_completed_fit(
        root,
        teachers["vibe"],
        binding,
        evaluation_plan(meta["identity"]["model"], binding["max_tokens"]),
    )
    _, raw = read_record(root / "trained.safetensors", "text_vibe")
    if raw != record["fit"] or any(meta.get(k) != v for k, v in raw.items()):
        raise ValueError("Export differs from the recorded training recipe")
    if checksum != record["raw_sha256"]:
        export = read_json(root / "publication.json")
        if (
            export["fit_sha256"] != digest(record)
            or export["adapter_sha256"] != checksum
        ):
            raise ValueError("Artifact does not match this fit's publication")
    log = optimizer_log(root, optimizer_fit)
    metrics = [json.loads(line) for line in log.read_text().splitlines()]
    count = record["frozen_rows"]
    trace = check_trace(metrics, raw, count)
    trace["conditions"] = check_conditions(root, raw.get("engine") or {}, count)
    if optimizer_fit is not None:
        trace["verified_recovery"] = True
    return trace


def check_artifact(
    path, model, targets, formulation, *, fresh=None, fit=None, optimizer_fit=None
):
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
    result = {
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
    if fit:
        result["trace"] = check_fit(fit, meta, sha, optimizer_fit=optimizer_fit)
    return result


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
    fit=None,
    optimizer_fit=None,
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
    if fit and not artifact:
        raise ValueError("Supply an artifact to verify the fit trace")
    if optimizer_fit and not fit:
        raise ValueError("Use --optimizer-fit with --fit and --artifact for a recovery")
    if artifact:
        result["artifact"] = check_artifact(
            artifact,
            model,
            targets,
            formulation,
            fresh=result["engine"] if fresh else None,
            fit=fit,
            optimizer_fit=optimizer_fit,
        )
    if sessions:
        result["sessions"] = check_sessions(model)
        if result["sessions"]["pg_version"] != result["engine"]["version"]:
            raise ValueError("Response sessions and fresh training engine disagree")
        if fit:
            width = result["artifact"]["trace"]["conditions"]["response_width"]
            if tuple(result["sessions"]["response_shape"]) != (1, width):
                raise ValueError("Frozen vectors differ from the native response shape")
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
        "--fit", type=Path, help="Joint2 text fit containing the RAW or publication"
    )
    parser.add_argument(
        "--optimizer-fit",
        type=Path,
        help="For a recovered fit only, the original training directory with metrics.jsonl",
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
        fit=args.fit,
        optimizer_fit=args.optimizer_fit,
    )
    print(json.dumps(report, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
