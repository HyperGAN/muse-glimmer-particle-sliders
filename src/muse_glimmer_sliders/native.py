"""Model-side factories for the shared numerical response and inference APIs.

Studio uses the text Vibe workflow. The numerical API reuses a Vibe collection
for controlled fits, then exports a standalone final-token response adapter.
"""

import math
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from weakref import ref

import torch
from particle_sliders import joint2
from particle_sliders.anima_v2 import pair_condition
from particle_sliders.inference import (
    InferenceBackend,
    InferenceBinding,
    native_identity,
)
from particle_sliders.joint2_game import Joint2Game
from particle_sliders.lifecycle import Binding, SessionConfig
from particle_sliders.response import ResponseBackend, ResponseCapabilities
from particle_sliders_vibe.text_device import check_resources, text_host
from particle_sliders_vibe.text_model import TextAdapter, TextResponse
from particle_sliders_vibe.text_workflow import load_frozen

from . import MODEL
from .backend import BACKEND, PROTOCOL, TARGETS, identity
from .snapshot import verify_snapshot

DEVICE = "cuda:0"
PRECISION = "nf4-bf16"
WIDTH = 6656
VOCAB = 202048
CAPS = ResponseCapabilities(
    "routed_particle_gan",
    "text",
    "last_token_hidden",
    "continuous_vector",
    (1, WIDTH),
    joint2.PG_VERSION,
    joint2.PG_SOURCE_PROFILE,
    penalty_input_domain="continuous",
    base_precisions=(PRECISION,),
    strength_min=-2.0,
    strength_max=2.0,
    qualification="Raw numerical response at the last text position. Use text Vibe for chat.",
)


def runtime(snapshot):
    return {
        "snapshot": str(Path(snapshot).resolve()),
        "device": DEVICE,
        "base_precision": PRECISION,
    }


def response_config(snapshot, frozen_source, *, cohort, vibe, recipe=None):
    """Set the full optimizer horizon. Pass stop_after=recipe.steps to train."""
    recipe = recipe or BACKEND.recipe
    return SessionConfig(
        MODEL,
        cohort,
        **runtime(snapshot),
        frozen_source=str(Path(frozen_source).resolve()),
        vibe=vibe,
        batch=2,
        steps=recipe.horizon,
        seed=recipe.seed,
        generator_lr=recipe.generator_lr,
        critic_lr=recipe.critic_lr,
    )


def _validate(options, *, training):
    fields = {"device", "snapshot", "base_precision"}
    if training:
        fields.update(
            {
                "batch",
                "steps",
                "seed",
                "generator_lr",
                "critic_lr",
                "vibe",
                "frozen_source",
                "ema_decay",
            }
        )
    if set(options) != fields:
        raise ValueError("Expected the product runtime options or response_config")
    if options["device"] != DEVICE or options["base_precision"] != PRECISION:
        raise ValueError("Select one CUDA GPU with NF4 and BF16 compute")
    verify_snapshot(options["snapshot"])


def validate(options):
    _validate(options, training=True)
    if (
        options["batch"] != 2
        or not isinstance(options["vibe"], str)
        or not options["vibe"].strip()
    ):
        raise ValueError("A batch of two and the original vibe are required")
    for name in ("generator_lr", "critic_lr"):
        value = options[name]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid {name}")


def _rows(options):
    with TemporaryDirectory() as folder:
        _, rows = load_frozen(
            Path(options["frozen_source"]), Path(folder), identity(), options["vibe"]
        )
    for row in rows:
        for vector in (row.target, row.neutral):
            if (
                vector.shape != (1, WIDTH)
                or vector.dtype != torch.float32
                or not torch.isfinite(vector).all()
            ):
                raise ValueError("Expected finite native final-token vectors")
        for ids in (row.row.neutral, row.row.positive):
            if (
                ids.dtype != torch.long
                or ids.ndim != 2
                or ids.size(0) != 1
                or not 1 <= ids.size(1) <= 2048 + 4096
                or ids.min() < 0
                or ids.max() >= VOCAB
            ):
                raise ValueError("Invalid frozen Glimmer input IDs")
    return rows


class _ResponseAdapter(TextAdapter):
    """Expose the Vibe mixer scope that core holds through loss and backward."""

    def __init__(self, host):
        super().__init__(host.tower, formulation=joint2.PROFILE)
        self._mixer = ref(host.mixer)

    def scaled(self, strength):
        check_resources()
        return self._mixer().scales({"training": strength})


def _native(stack, options):
    host = stack.enter_context(text_host(MODEL, options["snapshot"]))
    if host.identity != identity():
        raise ValueError("Loaded snapshot has a different model identity")
    if "seed" in options:
        torch.manual_seed(options["seed"])
    adapter = _ResponseAdapter(host).to(host.device)
    host.mixer.add("training", adapter)
    if tuple(adapter.names) != TARGETS:
        raise ValueError("Unexpected adapter layout")
    return TextResponse(host, adapter)


def _observe(host, ids, strength):
    check_resources()
    with host.mixer.scales({"training": strength}):
        return host.response(ids.to(host.device))


def prepare(options):
    rows = _rows(options)
    with ExitStack() as stack:
        native = _native(stack, options)
        host, adapter = native.host, native.network
        seed = options["seed"]
        conditions = pair_condition(
            torch.cat([r.target for r in rows]), torch.cat([r.neutral for r in rows])
        )
        critic = joint2.JointComparatorCritic(WIDTH).to(host.device)
        joint2.initialize_fresh(
            adapter,
            critic,
            particles=adapter.particles,
            seed=seed,
            cohort_id="text-vibe",
            source_identity=host.identity,
        )
        lr = options["generator_lr"]
        game = Joint2Game(
            native,
            rows,
            critic,
            conditions=conditions,
            particles=adapter.particles,
            batch_size=2,
            total_steps=options["steps"],
            seed=seed,
            response_domain="continuous_vector",
            penalty_input_domain="continuous",
            optimizer_dense_profile="recipe",
            recipe_overrides={
                "lr": lr,
                "d_lr_mult": options["critic_lr"] / lr,
                "prior_lr_mult": 0.03 / lr,
            },
        )
        spec = INFERENCE.specification(
            native, model_identity=host.identity, protocol=PROTOCOL
        )
        host.tower.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        stack.callback(host.tower.gradient_checkpointing_disable)
        for block in host.tower.layers:
            stack.callback(setattr, block, "training", block.training)
            block.training = True

        def evaluate(*, index, split, strength, seed):
            if split != "train" or not 0 <= index < len(rows):
                raise ValueError("Unknown frozen training row")
            return _observe(host, rows[index].row.neutral, strength)

        return Binding(
            game,
            stack.pop_all().close,
            inference=spec,
            response=evaluate,
        )


def validate_inference(options, spec):
    if (
        spec.configuration
        or spec.identity["model"] != identity()
        or spec.identity["protocol"] != PROTOCOL
    ):
        raise ValueError(
            "Inference artifact belongs to a different snapshot or protocol"
        )
    _validate(options, training=False)


def preflight(options, request, spec):
    native = request["native"]
    if native and (
        set(native) != {"prompt"}
        or not isinstance(native["prompt"], str)
        or not native["prompt"].strip()
    ):
        raise ValueError("Supply only a nonempty prompt")


def prepare_inference(options, spec):
    with ExitStack() as stack:
        native = _native(stack, options)
        host = native.host
        binding_id = native_identity(
            native, model_identity=host.identity, protocol=PROTOCOL
        )

        def respond(*, prompt, strength, seed):
            return _observe(host, host.encode(prompt), strength)

        return InferenceBinding(
            native.network, binding_id, stack.pop_all().close, response=respond
        )


RESPONSE = ResponseBackend(MODEL, CAPS, prepare, validate)
INFERENCE = InferenceBackend(
    MODEL, CAPS, prepare_inference, validate_inference, preflight=preflight
)
