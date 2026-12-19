import pytest
import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from muse_glimmer_sliders.backend import MuseGlimmer, identity


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2
    all_special_ids = (0, 1, 2, 91, 92, 93)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        assert text == "<|eom|><|start|>assistant to=user<|message|>"
        return [91, 92, 8, 9, 93]

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        self.options = kwargs
        return messages[0]["content"] + "<|start|>assistant"

    def __call__(self, text, *, add_special_tokens, return_tensors):
        assert not add_special_tokens and return_tensors == "pt"
        self.prefix = text
        return {"input_ids": torch.tensor([[ord(c) % 90 + 3 for c in text]])}


@pytest.fixture
def tiny(request):
    torch.manual_seed(123)
    layers = getattr(request, "param", 2)
    config = MuseGlimmerConfig(
        text_config={
            "num_hidden_layers": layers,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "hidden_size": 32,
            "intermediate_size": 64,
            "vocab_size": 96,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "layer_types": ["sliding_attention", "full_attention"] * (layers // 2),
            "layer_rope_theta": [500000.0, 0.0] * (layers // 2),
        },
        vision_config={
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
        },
        projector_hidden_size=32,
        out_hidden_size=32,
    )
    model = MuseGlimmerForConditionalGeneration(config)
    host = MuseGlimmer(
        model,
        Tokenizer(),
        model.model.language_model,
        dict(identity(), revision="fixture"),
    )
    yield host
    host.mixer.close()
