"""Stage 1 check: greedy_generate gives the same tokens as Transformers."""

import json
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from mini_llm_server.generate import greedy_generate

MODEL_ID = "Qwen/Qwen3-0.6B"
# Pinned so the weights and tokenizer cannot change between runs.
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
EOS_TOKEN_IDS = (151645, 151643)
MAX_NEW_TOKENS = 64
PROMPTS = json.loads(
    (Path(__file__).parent / "prompts.json").read_text(encoding="utf-8")
)


@pytest.fixture(scope="module")
def model():
    if not torch.cuda.is_available():
        pytest.fail("No CUDA GPU found. Check that the CUDA build of torch is installed.")
    # float32 leaves less room for rounding to change which token wins.
    loaded = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, dtype=torch.float32
    )
    loaded = loaded.to("cuda").eval()
    # Broken scores make argmax return token 0 every time. Both sides would then
    # agree on nonsense and the check would pass, so stop here instead.
    with torch.no_grad():
        logits = loaded(torch.arange(100, 110, device="cuda")[None]).logits
    if not torch.isfinite(logits).all() or logits.std() == 0:
        pytest.fail("The model gives broken scores. Run scripts/check_model.py.")
    return loaded


@pytest.fixture(scope="module")
def encoded_prompts(model):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    encoded = []
    for prompt in PROMPTS:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        encoded.append(tokenizer(text, return_tensors="pt").input_ids.to(model.device))
    return encoded


@pytest.fixture(scope="module")
def references(model, encoded_prompts):
    """The expected tokens for each prompt, from Transformers."""
    return [
        model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            do_sample=False,  # the model's saved settings turn sampling on
            use_cache=False,  # same calculation as a loop with no cache
            max_new_tokens=MAX_NEW_TOKENS,
            eos_token_id=list(EOS_TOKEN_IDS),
        )
        for input_ids in encoded_prompts
    ]


def test_prompts_cover_both_ways_of_stopping(encoded_prompts, references):
    assert len(PROMPTS) == 20
    stopped_on_eos = [ref[0, -1].item() in EOS_TOKEN_IDS for ref in references]
    reached_limit = [
        ref.shape[1] - ids.shape[1] == MAX_NEW_TOKENS
        for ids, ref in zip(encoded_prompts, references)
    ]
    assert any(stopped_on_eos), "no prompt stopped on an end token"
    assert any(
        limit and not eos for limit, eos in zip(reached_limit, stopped_on_eos)
    ), "no prompt was cut off by the token limit"


@pytest.mark.parametrize("index", range(len(PROMPTS)))
def test_tokens_match_transformers(index, model, encoded_prompts, references):
    actual = greedy_generate(
        model, encoded_prompts[index], MAX_NEW_TOKENS, EOS_TOKEN_IDS
    )
    # Lists, so a different length is a failure and pytest shows the first difference.
    assert actual.tolist() == references[index].tolist()
