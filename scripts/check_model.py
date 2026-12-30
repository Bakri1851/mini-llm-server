"""Find out where the model's scores break: the weights, the CPU or the GPU.

Run from the project folder:  .venv\\Scripts\\python scripts\\check_model.py
"""

import subprocess

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
PROMPT = "The capital of France is"  # a working model should continue with Paris


def main():
    print("torch", torch.__version__, "| transformers", transformers.__version__)
    try:
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        )
    except FileNotFoundError:
        print("nvidia-smi not found")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids

    for device, attention in [("cpu", "sdpa"), ("cuda", "sdpa"), ("cuda", "eager")]:
        model, info = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            dtype=torch.float32,
            attn_implementation=attention,
            output_loading_info=True,
        )
        model = model.to(device).eval()
        bad = [
            name
            for name, p in model.named_parameters()
            if not torch.isfinite(p).all() or not p.any()
        ]
        with torch.no_grad():
            last = model(input_ids.to(device), use_cache=False).logits[0, -1].cpu()
        print(f"\n{device}, {attention} attention")
        print("  missing weights:       ", len(info["missing_keys"]))
        print("  broken or empty weights:", len(bad), bad[:3])
        print("  scores all finite:     ", torch.isfinite(last).all().item())
        print("  score range:           ", last.min().item(), "to", last.max().item())
        print("  next token:            ", repr(tokenizer.decode([last.argmax().item()])))
        del model


if __name__ == "__main__":
    main()
