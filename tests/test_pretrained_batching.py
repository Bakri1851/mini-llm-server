"""Stage 4 check on the real weights: batching does not change anyone's reply.

Needs the GPU and the downloaded model.

The tie rule, agreed before any stage 4 code was written: tokens must match those
from running alone. At the first difference, compare the run-alone scores of the
two tokens. If they are less than 0.002 apart, rounding decided it, and the rest
of that reply is not compared. Any bigger gap is a bug. Ties are always reported.
"""

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from mini_llm_server.batching import pad_left
from mini_llm_server.generate import batched_generate, cached_generate
from mini_llm_server.load import MODEL_ID, REVISION, load_qwen3

TIE_GAP = 0.002
MAX_DIFFERENCE = 1e-3  # for any one score, as in stage 2
MAX_NEW_TOKENS = 64
END_TOKENS = (151645, 151643)
PAD_ID = 151643
PROMPTS = json.loads(
    (Path(__file__).parent / "prompts.json").read_text(encoding="utf-8")
)


def first_difference(a, b):
    """Return the first index where two lists differ, or None if they are equal."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def test_first_difference():
    assert first_difference([1, 2, 3], [1, 2, 3]) is None
    assert first_difference([1, 2, 3], [1, 5, 3]) == 1
    assert first_difference([1, 2, 3], [1, 2]) == 2


@pytest.fixture(scope="module")
def model():
    if not torch.cuda.is_available():
        pytest.fail("No CUDA GPU found.")
    return load_qwen3()


@pytest.fixture(scope="module")
def prompts():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    encoded = []
    for prompt in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded.append(tokenizer(text, return_tensors="pt").input_ids[0].to("cuda"))
    return encoded


@pytest.fixture(scope="module")
def alone(model, prompts):
    return [
        cached_generate(model, p[None], MAX_NEW_TOKENS, END_TOKENS)[0, len(p) :].tolist()
        for p in prompts
    ]


@torch.no_grad()
def test_first_scores_match_running_alone(model, prompts):
    tokens, real = pad_left(prompts, PAD_ID)
    batched = model(tokens, last_only=True, real=real)[:, -1]
    worst = 0.0
    for row, prompt in enumerate(prompts):
        expected = model(prompt[None], last_only=True)[0, -1]
        worst = max(worst, (batched[row] - expected).abs().max().item())
    print(f"\nlargest difference in any first-token score: {worst:.2e}")
    assert worst <= MAX_DIFFERENCE  # NaN fails this too


@pytest.mark.parametrize("batch_size", [8, 20])
@torch.no_grad()
def test_batched_replies_match_running_alone(batch_size, model, prompts, alone):
    batched = []
    for i in range(0, len(prompts), batch_size):
        group = prompts[i : i + batch_size]
        limits = [MAX_NEW_TOKENS] * len(group)
        batched += batched_generate(model, group, limits, END_TOKENS, PAD_ID)

    ties, bugs = [], []
    for n, (prompt, expected, actual) in enumerate(zip(prompts, alone, batched)):
        i = first_difference(expected, actual)
        if i is None:
            continue
        if i == min(len(expected), len(actual)):
            bugs.append(f"prompt {n}: one reply stops early, at token {i}")
            continue
        so_far = torch.cat([prompt, prompt.new_tensor(expected[:i])])
        scores = model(so_far[None], last_only=True)[0, -1]
        gap = (scores[expected[i]] - scores[actual[i]]).abs().item()
        note = f"prompt {n}, token {i}: scores {gap:.5f} apart"
        (ties if gap < TIE_GAP else bugs).append(note)

    exact = len(prompts) - len(ties) - len(bugs)
    print(f"\nbatch of {batch_size}: {exact} of {len(prompts)} replies identical, "
          f"{len(ties)} ties, {len(bugs)} bugs")
    for note in ties + bugs:
        print(" ", note)
    assert not bugs, bugs
