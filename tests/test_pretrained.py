"""Stage 2 and 3 checks on the real weights.

Stage 2: my model gives the same scores as Transformers.
Stage 3: the cache does not change which tokens it generates.

Needs the GPU and the downloaded model.
"""

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_llm_server.generate import cached_generate
from mini_llm_server.load import MODEL_ID, REVISION, load_qwen3

# Fixed before the first run. The scores themselves reach about 17.
MAX_DIFFERENCE = 1e-3
PROMPTS = json.loads(
    (Path(__file__).parent / "prompts.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)


@pytest.fixture(scope="module")
def mine():
    if not torch.cuda.is_available():
        pytest.fail("No CUDA GPU found.")
    return load_qwen3()


@torch.no_grad()
def test_my_model_knows_paris(tokenizer, mine):
    tokens = tokenizer("The capital of France is", return_tensors="pt").input_ids
    next_token = mine(tokens.to("cuda"))[0, -1].argmax().item()
    assert tokenizer.decode([next_token]) == " Paris"


@torch.no_grad()
def test_logits_match_transformers(tokenizer, mine):
    reference = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float32
    )
    reference = reference.to("cuda").eval()

    worst = 0.0
    for prompt in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        tokens = tokenizer(text, return_tensors="pt").input_ids.to("cuda")
        actual, expected = mine(tokens), reference(tokens, use_cache=False).logits
        assert torch.isfinite(expected).all() and expected.std() > 0
        assert torch.equal(actual[0, -1].argmax(), expected[0, -1].argmax())
        worst = max(worst, (actual - expected).abs().max().item())

    print(f"\nlargest difference in any score: {worst:.2e}")
    assert worst <= MAX_DIFFERENCE


@torch.no_grad()
def test_cache_gives_the_same_tokens(tokenizer, mine):
    end_tokens = (151645, 151643)
    for prompt in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_ids = tokenizer(text, return_tensors="pt").input_ids.to("cuda")

        expected = prompt_ids
        for _ in range(64):
            next_token = mine(expected)[:, -1:].argmax(-1)
            expected = torch.cat([expected, next_token], dim=1)
            if next_token.item() in end_tokens:
                break

        actual = cached_generate(mine, prompt_ids, 64, end_tokens)
        assert actual.tolist() == expected.tolist(), prompt
