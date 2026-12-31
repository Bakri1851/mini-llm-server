"""Stage 4 measurement: how does total speed grow with the batch size?

Run from the project folder:  .venv\\Scripts\\python scripts\\measure_batching.py

Every request has the same prompt and gets exactly 64 new tokens, so nobody
finishes early. This is the best case for static batching. End tokens are ignored.
Results are saved in results/static_batching.json.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from mini_llm_server.generate import batched_generate
from mini_llm_server.load import MODEL_ID, REVISION, load_qwen3

BATCH_SIZES = [1, 2, 4, 8, 16, 32]
NEW_TOKENS = 64
REPEATS = 5
PAD_ID = 151643
PROMPT = "Write a long story about a lighthouse keeper who finds a map."


def seconds(model, prompt, batch_size, new_tokens=NEW_TOKENS):
    torch.cuda.synchronize()
    start = time.perf_counter()
    replies = batched_generate(
        model, [prompt] * batch_size, [new_tokens] * batch_size, (), PAD_ID
    )
    torch.cuda.synchronize()
    taken = time.perf_counter() - start
    assert all(len(reply) == new_tokens for reply in replies)
    return taken


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt = tokenizer(text, return_tensors="pt").input_ids[0].to("cuda")
    model = load_qwen3()

    for size in BATCH_SIZES:  # warm up
        seconds(model, prompt, size, new_tokens=8)

    times = {size: [] for size in BATCH_SIZES}
    memory = {}
    for repeat in range(REPEATS):  # take turns, so heat affects every size alike
        print(f"round {repeat + 1} of {REPEATS}", flush=True)
        for size in BATCH_SIZES:
            torch.cuda.reset_peak_memory_stats()
            times[size].append(seconds(model, prompt, size))
            memory[size] = torch.cuda.max_memory_allocated() / 2**30

    print(f"\n{torch.cuda.get_device_name()}, float32, {len(prompt)}-token prompt, "
          f"{NEW_TOKENS} new tokens each, median of {REPEATS}\n")
    print("batch   total speed   vs batch 1   time per step (range)      memory")
    base = NEW_TOKENS / statistics.median(times[1])
    rows = []
    for size in BATCH_SIZES:
        taken = statistics.median(times[size])
        speed = size * NEW_TOKENS / taken
        step = [t / NEW_TOKENS * 1000 for t in (taken, min(times[size]), max(times[size]))]
        print(
            f"{size:>5}   {speed:>6.1f} tok/s   {speed / base:>8.1f}x   "
            f"{step[0]:>5.0f} ms ({step[1]:.0f} to {step[2]:.0f})   {memory[size]:>10.2f} GiB"
        )
        rows.append(
            {
                "batch_size": size,
                "seconds": times[size],
                "median_tokens_per_second": speed,
                "speedup": speed / base,
                "peak_memory_gib": memory[size],
            }
        )

    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dtype": "float32",
        "prompt_tokens": len(prompt),
        "new_tokens": NEW_TOKENS,
        "rows": rows,
    }
    path = Path("results/static_batching.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
