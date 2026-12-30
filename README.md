# mini-llm-server

A small LLM inference server written from scratch in PyTorch. It serves
[Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), a model pretrained by the
Qwen team (Apache 2.0). No model is trained in this project.

**Question:** how much does continuous batching raise throughput at a fixed p95
latency, compared with static batching?

**Status:** stage 1 of 7, a greedy generation loop. No results yet.

## Setup (Windows, NVIDIA GPU)

In PowerShell, from this folder:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last command should end in `True`.

## Stage 1 check

```powershell
.venv\Scripts\python -m pytest
```

The first run downloads the model.
