"""Text-only, answer-channel binding for the frozen Muse Glimmer 1.5 tower."""

import os

import torch
from particle_sliders_vibe.text_backend import TextBackend, TextGpuLimits, TextRecipe
from particle_sliders_vibe.text_model import PROJECTIONS, TextModel

from . import MODEL
from .snapshot import INDEX, LOCK, REVISION, verify_snapshot

TARGETS = tuple(
    f"layers.{i}.self_attn.{projection}"
    for i in range(52)
    for projection in PROJECTIONS
)
# Keep prompt token IDs and teacher histories stable across days and replays.
TEMPLATE_DATE = "2026-12-18"
PROTOCOL = "muse-glimmer-1.5-answer-low-20261218-v1"
ANSWER_HEADER = "<|start|>assistant to=user<|message|>"


def identity():
    return {
        "model": MODEL,
        "revision": REVISION,
        "config_sha256": LOCK["files"]["config.json"]["sha256"],
        "weights_index_sha256": LOCK["files"][INDEX]["sha256"],
        "protocol": PROTOCOL,
        "precision": "nf4-bf16",
    }


def teacher_openings(policy):
    """Choose observation positions when Vibe freezes a new teaching set."""
    if policy not in ("standard", "consecutive"):
        raise ValueError("MUSE_GLIMMER_15_HISTORIES must be standard or consecutive")
    return policy == "consecutive"


class MuseGlimmer(TextModel):
    keep_gpu_during_prompt_writing = True
    # Vibe can try another teaching cue or a reserve control without scoring a prefix.
    skip_capped_candidates = True
    observe_teacher_openings = teacher_openings(
        os.environ.get("MUSE_GLIMMER_15_HISTORIES", "standard")
    )

    def accepts_raw_identity(self, meta):
        # A portable v20 RAW can be replayed by v21. Require the recorded
        # preset to match its own geometry, never the reader's new default.
        # The shared reader checks the complete versioned geometry and the
        # weight policy as well. A signed union has no top-level game stamp.
        from particle_sliders_vibe.text_merge import UNION_FORMAT
        from particle_sliders_vibe.text_model import PROFILE

        if not super().accepts_raw_identity(meta) or meta.get("formulation") != PROFILE:
            return False
        if meta.get("format") == UNION_FORMAT:
            return True
        geometry = meta.get("geometry")
        return (
            isinstance(geometry, dict)
            and bool(meta.get("preset"))
            and meta["preset"] == geometry.get("preset")
        )

    def encode(self, prompt, cue=""):
        content = f"{cue}\n\n{prompt}" if cue else prompt
        prefix = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            current_date=TEMPLATE_DATE,
            reasoning_effort="low",
        )
        if not prefix.endswith("<|start|>assistant"):
            raise ValueError("Unexpected Muse Glimmer 1.5 generation prompt")
        # Prefill the final-answer recipient. The model can still emit a
        # second message, so validate the recipient after generation too.
        ids = self.tokenizer(
            prefix + " to=user<|message|>",
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"]
        if ids.shape[1] > 2048:
            raise ValueError("Text prompt exceeds the 2048-token input budget")
        return ids.to(self.device)

    def reply(self, prompt, **options):
        reply = super().reply(prompt, **options)
        # Keep the original tokens for native replay and matched histories.
        # Decoding with skip_special_tokens alone joins internal messages to
        # the answer, including their "assistant to=..." recipient headers.
        tokens = reply["tokens"]
        stops = self.model.generation_config.eos_token_id
        stops = stops if isinstance(stops, (tuple, list)) else [stops]
        if not tokens or tokens[-1] not in stops:
            # A length-limited prefix could still be followed by a recipient
            # change. Leave the raw IDs and stop reason for budget accounting.
            reply["text"] = ""
            return reply
        body = tokens[:-1]
        special = set(self.tokenizer.all_special_ids)
        end = next((i for i in reversed(range(len(body))) if body[i] in special), None)
        if end is not None:
            header = self.tokenizer.encode(
                "<|eom|>" + ANSWER_HEADER, add_special_tokens=False
            )
            first = end + 1 - len(header)
            # Reject unterminated internal channels and malformed transitions.
            # Vibe treats an empty answer as broken and Studio drops it.
            if first < 0 or body[first : end + 1] != header:
                reply["text"] = ""
            else:
                reply["text"] = self.tokenizer.decode(
                    body[end + 1 :], skip_special_tokens=True
                ).strip()
        return reply


def load_model(snapshot):
    from transformers import (
        AutoTokenizer,
        BitsAndBytesConfig,
        MuseGlimmerForConditionalGeneration,
    )

    snapshot = verify_snapshot(snapshot)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise ValueError("Select one BF16-capable CUDA GPU for Muse Glimmer 1.5")
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model, loading = MuseGlimmerForConditionalGeneration.from_pretrained(
        snapshot,
        local_files_only=True,
        use_safetensors=True,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_storage=torch.bfloat16,
        ),
        output_loading_info=True,
    )
    if any(
        loading.get(name)
        for name in ("missing_keys", "mismatched_keys", "error_msgs", "unexpected_keys")
    ):
        raise ValueError("Incompatible native Muse Glimmer 1.5 weights")
    if any(p.device != torch.device("cuda:0") for p in model.parameters()):
        raise ValueError("Muse Glimmer 1.5 must fit on the admitted GPU")
    tower = model.model.language_model
    if len(tower.layers) != 52 or tower.config.hidden_size != 6656:
        raise ValueError("Unexpected Muse Glimmer 1.5 text tower")
    for path in TARGETS:
        projection = tower.get_submodule(path)
        if not hasattr(projection, "in_features") or not hasattr(
            projection, "out_features"
        ):
            raise ValueError(f"Missing native attention projection {path}")
    return MuseGlimmer(model, tokenizer, tower, identity())


def gpu_limits(profile):
    """Budget the CUDA allocator. Vibe reserves another 5 GiB on the card."""
    if profile == "standard":
        minimum, maximum = 26, 35
    elif profile == "bounded":
        minimum = maximum = 23
    else:
        raise ValueError("MUSE_GLIMMER_15_GPU_PROFILE must be standard or bounded")
    return TextGpuLimits(
        max_gpu_gib=maximum, min_gpu_gib=minimum, max_rss_gib=78, load_headroom_gib=18
    )


BACKEND = TextBackend(
    load=load_model,
    recipe=TextRecipe(
        steps=336, horizon=1024, seed=7, generator_lr=0.00075, critic_lr=0.009
    ),
    gpu_limits=gpu_limits(os.environ.get("MUSE_GLIMMER_15_GPU_PROFILE", "standard")),
    targets=TARGETS,
    formulation_targets=TARGETS,
    writer_target="Meta Muse Glimmer 1.5 30B",
    writer_model_env="MUSE_GLIMMER_15_PROMPT_MODEL",
)
