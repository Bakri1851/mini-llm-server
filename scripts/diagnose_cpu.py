"""Find out which part of handing work to the GPU is slow.

Run from the project folder:  .venv\\Scripts\\python scripts\\diagnose_cpu.py
"""

import os
import statistics
import time

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM

from mini_llm_server.load import MODEL_ID, REVISION, load_qwen3


def microseconds(work, repeats=300):
    """Average time for Python to hand over one piece of work."""
    times = []
    for _ in range(7):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            work()
        times.append((time.perf_counter() - start) / repeats * 1e6)
    return statistics.median(times)


def step_ms(work):
    for _ in range(5):  # warm up
        work()
    times = []
    for _ in range(20):
        torch.cuda.synchronize()
        start = time.perf_counter()
        work()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


@torch.no_grad()
def main():
    for name in sorted(os.environ):
        if name.startswith(("CUDA", "TORCH", "PYTORCH")):
            print(f"setting: {name}={os.environ[name]}")
    print(f"CPU threads: {torch.get_num_threads()} of {os.cpu_count()}")

    x = torch.ones(1, 1024, device="cuda")
    weight = torch.ones(1024, 1024, device="cuda")
    print("\ntime to hand over one operation (microseconds)")
    print(f"  view, no GPU work   {microseconds(lambda: x.view(1024)):>7.1f}")
    print(f"  add                 {microseconds(lambda: x + 1):>7.1f}")
    print(f"  matrix multiply     {microseconds(lambda: x @ weight):>7.1f}")

    tokens = torch.full((1, 1), 100, device="cuda")
    mine = load_qwen3()
    print("\none token through the model (ms)")
    print(f"  mine                {step_ms(lambda: mine(tokens)):>7.1f}")
    with profile(activities=[ProfilerActivity.CPU]) as result:
        for _ in range(5):
            mine(tokens)
    del mine

    theirs = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float32
    )
    theirs = theirs.to("cuda").eval()
    print(f"  Transformers        {step_ms(lambda: theirs(tokens, use_cache=False)):>7.1f}")

    print("\nwhere my model's CPU time goes (5 steps, with the profiler's own cost)")
    print(
        result.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=12, max_name_column_width=32
        )
    )


if __name__ == "__main__":
    main()
