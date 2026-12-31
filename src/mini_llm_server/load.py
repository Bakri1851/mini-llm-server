"""Load the pretrained Qwen3-0.6B weights into my own model."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from mini_llm_server.model import Qwen3

MODEL_ID = "Qwen/Qwen3-0.6B"
# Pinned so the weights cannot change between runs.
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def load_qwen3(device: str = "cuda", dtype: torch.dtype = torch.float32) -> Qwen3:
    config_path = hf_hub_download(MODEL_ID, "config.json", revision=REVISION)
    weights_path = hf_hub_download(MODEL_ID, "model.safetensors", revision=REVISION)

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if not config["tie_word_embeddings"]:
        raise ValueError("Qwen3 here reuses the embedding table for its output scores")

    # "meta" builds the model without memory, because every weight is replaced.
    with torch.device("meta"):
        model = Qwen3(
            vocab_size=config["vocab_size"],
            size=config["hidden_size"],
            hidden_size=config["intermediate_size"],
            layers=config["num_hidden_layers"],
            heads=config["num_attention_heads"],
            kv_heads=config["num_key_value_heads"],
            head_dim=config["head_dim"],
            theta=config["rope_theta"],
        )

    weights = load_file(weights_path)
    weights.pop("lm_head.weight", None)  # a copy of the embedding table
    weights = {name.removeprefix("model."): w for name, w in weights.items()}
    # strict: fail if any weight is missing, left over or the wrong shape.
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(device=device, dtype=dtype).eval()
