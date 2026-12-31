# mini-llm-server

A small LLM inference server written from scratch in PyTorch, for Bakri's
portfolio for ML engineering grad roles.

**Question:** how much does continuous batching raise throughput at a fixed p95
latency? **Baseline:** static batching with the same model, requests and hardware.

**Demo:** a web page showing many users' replies streaming at once, with live
throughput and latency.

Read `PROGRESS.md` at the start of every session. It holds the results so far,
the decisions and who wrote what.

## Who writes what

This is a learning project. Bakri must be able to defend every line in an interview.

**Bakri writes:** the generation loop, forward pass, KV cache, batching and
scheduler. That means the logic in `generate.py`, `model.py`, `cache.py` and the
batching and scheduler files still to come.

**Claude may write:** tests, the web page, Docker, CI, measurement scripts and
other setup, plus outlines of Bakri's parts with gaps for him to fill in.

- Do not write or fix Bakri's parts unless he explicitly asks. Record it in
  `PROGRESS.md` if you do.
- Do not edit his files to make a test pass. Tell him the line and the reason.

## How to work with him

1. Explain the idea in plain words with a small worked example.
2. Give an outline with gaps, and one hint per gap.
3. Let him try. Then review his code, saying what is right as well as wrong.
4. If he is stuck, make the hint more exact, one step at a time.
5. Before the next stage, ask him to explain it back, one short question at a time.
   If he asks to be told, tell him, and list it in `PROGRESS.md` to revisit.

Keep answers short, in plain British English. Work on one small piece at a time.

## Rules

- Pass each stage's check before starting the next.
- Test each new piece against a trusted reference. Check that the test also fails
  for likely mistakes.
- Fix the workload, pass marks and targets before seeing results. Record any
  change and why.
- Report results honestly, including noise and disappointing numbers.
- The model is pretrained by the Qwen team. Never say Bakri trained it.
- Check current library docs before relying on an API.
- No speculative decoding, quantisation or vLLM comparison until stage 7 passes.
- Only commit when the tests pass. Never push without being asked.
- Update `PROGRESS.md` after each step: stage, results, decisions, who wrote what.

## Stages

1. Greedy generation loop. **Passed.**
2. Own forward pass. **Passed.**
3. Own KV cache. **Passed.**
4. Static batching with padding and masks. Check: each request gives the same
   tokens as when run alone. **Before any code, agree how to handle floating-point
   ties.**
5. Continuous batching and a scheduler. Check: requests join and leave mid-run
   without changing other outputs, and memory stays under a set limit.
6. FastAPI streaming, metrics and Locust load tests. Fix the workload and p95
   target before seeing results. Use repeated runs.
7. Demo, pytest, Docker, GitHub Actions and README. Check: someone else can run it
   from the README.

## Commands

Windows, PowerShell. `python` is not on PATH, so always use the one in `.venv`.

```powershell
.venv\Scripts\python -m pytest tests/test_cache.py tests/test_model.py   # seconds, no GPU
.venv\Scripts\python -m pytest tests/test_pretrained.py -s               # about 3 min, GPU
.venv\Scripts\python -m pytest tests/test_generate.py                    # about 3 min, GPU
.venv\Scripts\python scripts\measure_cache.py                            # about 8 min, GPU
```

The GPU needs the laptop plugged in and the GPU switched on.

## Worth knowing

- Each model step has a fixed cost of roughly 70 to 100 ms on this laptop, because
  the CPU is slow to hand work to the GPU. Transformers has the same cost. It is
  paid once per step whatever the batch size, so batching shares it.
- `LayerCache` keeps one `length` for the whole batch, and `Qwen3.forward` uses one
  set of positions and one mask for every row. Batching will need these per request.
- If the model outputs only `!`, the weights are damaged. Run
  `scripts\check_model.py`.
