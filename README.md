# mini-llm-server

A small LLM inference server written from scratch in PyTorch. It serves
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), a model pretrained by the
Qwen team (Apache 2.0). No model is trained in this project.

**Question:** how much does continuous batching raise throughput at a fixed p95
latency, compared with static batching?

**Status:** stages 1 to 3 of 7 are done: generation, my own forward pass and a KV
cache. Batching is next, so the main question has no answer yet.

## Results so far

- **Forward pass:** no score differs from Hugging Face Transformers by more than
  8.9e-05, across 20 prompts in float32.
- **KV cache:** the same tokens as without it. For a 512-token reply, it cuts the
  tokens processed from 144,128 to 537. For one user on this laptop, that gave no
  clear speedup, because each step is limited by the CPU handing work to the GPU
  (`scripts/measure_cache.py`).

## Setup (Windows, NVIDIA GPU)

In PowerShell, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command should end in `True`.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

The first run downloads the model.
