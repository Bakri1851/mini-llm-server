"""Stage 3 measurement: how much faster is generation with the KV cache?

Run from the project folder:  .venv\\Scripts\\python scripts\\measure_cache.py

Both versions use the same model, prompt and reply length. End tokens are
ignored so that every reply is exactly as long as asked. Both only score the last
position, because scoring all of them ran out of GPU memory. Results are saved in
results/kv_cache.json.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from mini_llm_server.generate import cached_generate
from mini_llm_server.load import MODEL_ID, REVISION, load_qwen3

REPLY_LENGTHS = [32, 128, 512]
REPEATS = 3
PROMPT = "Write a long story about a lighthouse keeper who finds a map."


@torch.no_grad()
def generate_without_cache(model, tokens, max_new_tokens, eos_token_ids):
    for _ in range(max_new_tokens):
        next_token = model(tokens, last_only=True)[:, -1:].argmax(-1)
        tokens = torch.cat([tokens, next_token], dim=1)
        if next_token.item() in eos_token_ids:
            break
    return tokens


def seconds(generate, model, prompt_ids, length):
    torch.cuda.synchronize()  # the GPU works in the background, so wait for it
    start = time.perf_counter()
    tokens = generate(model, prompt_ids, length, ())
    torch.cuda.synchronize()
    return time.perf_counter() - start, tokens


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": PROMPT}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")
    model = load_qwen3()

    for generate in (generate_without_cache, cached_generate):  # warm up
        seconds(generate, model, prompt_ids, 16)

    print(f"{torch.cuda.get_device_name()}, float32, {prompt_ids.shape[1]}-token prompt")
    print(f"median of {REPEATS} runs\n")
    print("reply   no cache    cache       speedup   tokens processed   same tokens")
    rows = []
    for length in REPLY_LENGTHS:
        slow, fast, same = [], [], True
        for _ in range(REPEATS):  # take turns, so heat affects both alike
            slow_time, expected = seconds(generate_without_cache, model, prompt_ids, length)
            fast_time, actual = seconds(cached_generate, model, prompt_ids, length)
            slow.append(slow_time)
            fast.append(fast_time)
            same = same and torch.equal(expected, actual)
        a, b = statistics.median(slow), statistics.median(fast)
        # How many tokens go through the model in total, over the whole reply.
        prompt = prompt_ids.shape[1]
        work = sum(prompt + step for step in range(length))
        cached_work = prompt + length - 1
        print(
            f"{length:>5}   {length / a:>5.1f} tok/s {length / b:>5.1f} tok/s"
            f"  {a / b:>5.1f}x   {work:>7} -> {cached_work:<5}   {'yes' if same else 'NO'}"
        )
        rows.append(
            {
                "reply_tokens": length,
                "no_cache_seconds": slow,
                "cache_seconds": fast,
                "speedup_of_medians": a / b,
                "no_cache_tokens_processed": work,
                "cache_tokens_processed": cached_work,
                "same_tokens": same,
            }
        )

    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "dtype": "float32",
        "prompt_tokens": prompt_ids.shape[1],
        "rows": rows,
    }
    path = Path("results/kv_cache.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nsaved to {path}")


if __name__ == "__main__":
    main()
