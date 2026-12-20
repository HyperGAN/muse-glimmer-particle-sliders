"""Recompute the first Studio losses on CPU from the native frozen vectors.

Only the first step has zero adapter outputs. The critic takes one actual step.
We differentiate at the adapted response, without loading or updating the LLM.
"""

import argparse
import json
import math
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import torch
from hypergan import backend
from particle_sliders import engine, joint2
from particle_sliders_vibe import digest, read_json
from particle_sliders_vibe.text_model import TextAdapter
from particlegan import scale_learning_rates

from muse_glimmer_sliders import MODEL
from muse_glimmer_sliders.backend import TARGETS, identity

WIDTH = 6656
TOLERANCE = 1e-4
CHECKS = run_path(
    str(
        Path(__file__).resolve().parents[1]
        / "skills/add-particle-slider-model/scripts/check_text_binding.py"
    )
)


class ProjectionLayout:
    """Only the four projection sizes are needed to reproduce initialization."""

    def get_submodule(self, name):
        sizes = {
            "q_proj": (WIDTH, 4096),
            "k_proj": (WIDTH, 256),
            "v_proj": (WIDTH, 256),
            "o_proj": (4096, WIDTH),
        }
        inputs, outputs = sizes[name.rsplit(".", 1)[-1]]
        return SimpleNamespace(in_features=inputs, out_features=outputs)


def batch(rows, seed, first, phase):
    """The first batch of each phase, using separate permutation and noise seeds."""
    offset = {"d": 10, "g": 30}[phase]
    order = torch.Generator().manual_seed(seed + offset)
    ids = torch.randperm(len(rows), generator=order)[:2].tolist()
    if ids != first[phase + "_rows"] or len(ids) != 2:
        raise ValueError("First batch does not match the saved row draw")
    target, neutral = [
        torch.cat([rows[i][name] for i in ids]).float()
        for name in ("target", "neutral")
    ]
    stream = torch.Generator().manual_seed(seed + offset + 10)
    noise = torch.randn(target.shape, generator=stream) * 0.15
    # Every up projection is initially zero. The adapted vector equals neutral.
    fake = noise + (neutral - target)
    return noise, fake.requires_grad_(phase == "g"), torch.cat((target, neutral), dim=1)


def create_game(meta):
    seed = meta["seed"]
    torch.manual_seed(seed)
    adapter = TextAdapter(ProjectionLayout(), names=TARGETS)
    critic = joint2.JointComparatorCritic(WIDTH)
    initial = joint2.initialize_fresh(
        adapter,
        critic,
        seed=seed,
        cohort_id="text-vibe",
        source_identity=identity(),
        particles=adapter.particles,
    )
    if initial != meta["initialization"]:
        raise ValueError("Could not reproduce the recorded initialization")
    rates = meta["rates"]
    recipe = engine.get_recipe(
        meta["preset"],
        total_steps=meta["schedule_horizon"],
        num_particles=256,
        z_dim=4,
        batch_size=2,
        lr=rates["g"],
        d_lr_mult=rates["d"] / rates["g"],
        prior_lr_mult=rates["particle"] / rates["g"],
        ema_decay=0.0,
    )
    prior = torch.nn.Module()
    prior.register_parameter("z", adapter.particles)
    components = backend.training_components(
        recipe,
        adapter,
        critic,
        prior,
        penalty_input_domain="continuous",
        bind_records=True,
    )
    return recipe, critic, prior, components


def check_rates(optimizers, prior, rates):
    """Identify the three optimizer groups by their actual parameter ownership."""
    generator, critic = optimizers
    groups = generator.param_groups
    if (
        len(groups) != 2
        or len(critic.param_groups) != 1
        or any(
            p is prior.z for p in groups[0]["params"] + critic.param_groups[0]["params"]
        )
        or len(groups[1]["params"]) != 1
        or groups[1]["params"][0] is not prior.z
    ):
        raise ValueError("Unexpected particle bank or network optimizer groups")
    actual = [[g["lr"] for g in opt.param_groups] for opt in optimizers]
    # ParticleGAN accepts the two extra rates as multiples of the generator
    # rate. Reproduce that round trip, including its single rounding step.
    base = rates["g"]
    bank = base * (rates["particle"] / base)
    critic_rate = base * (rates["d"] / base)
    expected = [[base, bank], [critic_rate]]
    if actual != expected:
        raise ValueError("Optimizer group rates differ from the saved recipe")
    return actual


def compare(first, terms):
    result = {}
    for name, value in terms.items():
        observed = float(value.detach())
        recorded = first[name]
        if not math.isclose(observed, recorded, rel_tol=TOLERANCE, abs_tol=1e-9):
            raise ValueError(f"First {name} differs from the training trace")
        result[name] = {"recorded": recorded, "cpu": observed}
    return result


def replay(meta, rows, first):
    """Evaluate the installed loss without calling the production training loop."""
    recipe, critic, prior, components = create_game(meta)
    opt_g, opt_d, loss, penalty, spread = components
    optimizers = (opt_g, opt_d)
    base = check_rates(optimizers, prior, meta["rates"])
    scale_learning_rates(0, recipe, optimizers, base, prior)
    check_rates(optimizers, prior, meta["rates"])
    seed = meta["seed"]
    torch.manual_seed(seed + 80)
    real, fake, pair = batch(rows, seed, first, "d")
    record = opt_d.record
    try:
        if hasattr(record, "prepare_step_etc"):
            record.prepare_step_etc(real)
        d_adv = loss.d_loss(critic(real, pair), critic(fake, pair))
    finally:
        if hasattr(record, "clear_step_etc"):
            record.clear_step_etc()
    d_pen = penalty(critic, real, fake, pair)
    d_loss = d_adv + d_pen
    d_loss.backward()
    opt_d.step()
    opt_d.zero_grad(set_to_none=True)
    critic.requires_grad_(False)

    real, fake, pair = batch(rows, seed, first, "g")
    if hasattr(opt_g, "bind_origin_sample"):
        opt_g.bind_origin_sample(fake)
    f, r = critic(fake, pair), critic(real, pair)
    g_adv = loss.g_loss(f, r)
    regularization = spread(prior.z)
    values = compare(
        first,
        {
            "d_adv": d_adv,
            "d_pen": d_pen,
            "d_loss": d_loss,
            "g_adv": g_adv,
            "prior_regularization": regularization,
            "g_loss": g_adv + regularization,
        },
    )
    # For these two pinned recipes the continuous conditional objective consists
    # of the paired softplus and a weighted transport term. Differentiate both.
    if (
        loss.conditional_fibre != "slack"
        or loss.cond_ot_weight <= 0
        or float(record._thermal_scale) != 1.0
    ):
        raise ValueError("Unexpected conditional objective")
    relative = loss.t1c.weight * torch.nn.functional.softplus(r.detach() - f).mean()
    conditional = g_adv - relative
    gradient = torch.autograd.grad(g_adv, fake, retain_graph=True)[0]
    extra = torch.autograd.grad(conditional, fake)[0]
    for tensor in (gradient, extra):
        if not torch.isfinite(tensor).all() or tensor.norm() == 0:
            raise ValueError("Missing finite response gradient")

    # Check the declared schedule, without advancing either optimizer again.
    for step in range(1, recipe.total_steps):
        scale_learning_rates(step, recipe, optimizers, base, prior)
        check_rates(optimizers, prior, meta["rates"])
    return {
        "preset": meta["preset"],
        "version": meta["particlegan"],
        "initialization_parameters": len(meta["initialization"]["parameter_names"]),
        "rates": meta["rates"],
        "constant_schedule_steps": recipe.total_steps,
        "terms": values,
        "pair": float(relative.detach()),
        "conditional": float(conditional.detach()),
        "gradient_norm": float(gradient.norm()),
        "conditional_gradient_norm": float(extra.norm()),
    }


def verify(fit):
    task = CHECKS["resolve_engine"]()
    if backend.sources_sha256() != engine.PG_SOURCES_SHA256:
        raise ValueError("Installed ParticleGAN source differs from the pinned core")
    raw = CHECKS["check_artifact"](
        fit / "trained.safetensors", MODEL, TARGETS, joint2.PROFILE, fresh=task, fit=fit
    )
    meta = read_json(fit / "fit-complete.json")["fit"]
    if (
        meta["identity"] != identity()
        or meta["geometry"] != joint2.geometry()
        or raw["trace"]["conditions"]["response_width"] != WIDTH
    ):
        raise ValueError("Expected the native Glimmer 1.5 Joint2 geometry")
    rows = torch.load(fit / "frozen-targets.pt", map_location="cpu", weights_only=True)
    first = json.loads((fit / "metrics.jsonl").read_text().splitlines()[1])
    with torch.random.fork_rng(devices=[]):
        result = replay(meta, rows, first)
    return {
        "raw_sha256": raw["sha256"],
        "penalty": raw["trace"]["penalty"],
        "rows_sha256": meta["engine"]["rows_sha256"],
        "initial_values_sha256": digest(
            {
                meta["initialization"]["parameter_names"][k]: v["after_sha256"]
                for k, v in meta["initialization"]["components"]["trainables"][
                    "parameters"
                ].items()
            }
        ),
        **result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(verify(args.fit), indent=2, allow_nan=False))
