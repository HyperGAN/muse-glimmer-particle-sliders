"""Use the Vibe training scale and matched histories in numerical exports."""
from dataclasses import replace
from functools import partial

from particle_sliders_vibe.text_model import _teacher_group

from . import native


def prepare(options):
    binding = native.prepare(options)
    # Core holds this scope through backward. TextResponse.generated relies
    # on the mixer being active even when checkpointed layers recompute.
    binding.observation = partial(binding.game.network.scaled, 1.0)
    binding.export_groups = _teacher_group
    return binding


RESPONSE = replace(native.RESPONSE, prepare=prepare)
