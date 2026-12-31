"""Find out why generation is slow: the GPU, the CPU, or memory.

Run from the project folder:  .venv\\Scripts\\python scripts\\diagnose_speed.py
"""

import statistics
import subprocess
import time

import torch

from mini_llm_server.load import load_qwen3

FIELDS = "pstate,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,memory.used,memory.total"


def gpu_state(label):
    print(f"\nGPU {label}:")
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={FIELDS}", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        ).stdout.strip()
    except FileNotFoundError:
        print("  nvidia-smi not found")
        return
    for name, value in zip(FIELDS.split(","), out.split(", ")):
        print(f"  {name:<15} {value}")


@torch.no_grad()
def main():
    gpu_state("before loading the model")
    model = load_qwen3()

    def step(tokens, caches=None):
        """Return (time until Python is done, time until the GPU is done), in ms."""
        torch.cuda.synchronize()
        start = time.perf_counter()
        model(tokens, caches)
        sent = time.perf_counter()
        torch.cuda.synchronize()
        return (sent - start) * 1000, (time.perf_counter() - start) * 1000

    one = torch.full((1, 1), 100, device="cuda")
    for _ in range(20):  # warm up
        step(one)

    print("\ntokens   python done   GPU done    (median of 20, ms)")
    for count in (1, 32, 128, 512):
        tokens = torch.full((1, count), 100, device="cuda")
        times = [step(tokens) for _ in range(20)]
        sent, done = (statistics.median(t) for t in zip(*times))
        print(f"{count:>6}   {sent:>11.1f}   {done:>8.1f}")

    # Keep the GPU busy for 3 seconds, so its clocks have time to rise.
    end = time.perf_counter() + 3
    while time.perf_counter() < end:
        step(one)
    process = [step(one) for _ in range(20)]
    print(f"\n1 token after 3 s of work: {statistics.median(t[1] for t in process):.1f} ms")
    # Start work without waiting for it, then look at the GPU while it is busy.
    for _ in range(10):
        model(torch.full((1, 512), 100, device="cuda"))
    gpu_state("while working")
    torch.cuda.synchronize()
    print(f"\nPyTorch peak memory: {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB used, "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved")


if __name__ == "__main__":
    main()
