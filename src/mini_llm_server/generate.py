"""Greedy generation: without a cache, with one, then for several prompts at once."""

from collections.abc import Collection

import torch

from mini_llm_server.batching import pad_left
from mini_llm_server.model import Qwen3

@torch.no_grad() #  
def greedy_generate(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_ids: Collection[int],
) -> torch.Tensor:
    """Extend one prompt by repeatedly choosing the most likely next token.

    Args:
        model: a Transformers causal language model, used for its forward pass.
        input_ids: prompt token IDs, shape [1, prompt_length].
        max_new_tokens: the most tokens to add to the prompt.
        eos_token_ids: stop after producing any of these. Keep it in the output.

    Returns:
        The prompt followed by the new tokens, shape [1, total_length].
    """

    tokens = input_ids

    for _ in range(max_new_tokens):
        logits = model(tokens, use_cache=False).logits # 1. run model on all tokens so far
        last_row = logits[0, -1, :] #2. scores for next token
        next_token = last_row.argmax(dim=-1, keepdim=True) # 3. pick the most likely next token
        tokens = torch.cat([tokens, next_token.unsqueeze(0)], dim=-1) #
        if next_token.item() in eos_token_ids: # 4. stop if we generated an EOS token
            break

    return tokens


@torch.no_grad()
def cached_generate(
    model: Qwen3,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_ids: Collection[int],
) -> torch.Tensor:
    """Do the same as greedy_generate, but only process each token once.

    This uses my own model. It returns the logits directly, with no .logits.
    """
    caches = model.new_caches(1, input_ids.shape[1] + max_new_tokens)
    tokens = input_ids
    new = input_ids

    for _ in range(max_new_tokens):
        logits = model(new, caches=caches, last_only=True) 
        next_token = logits[0, -1].argmax().reshape(1, 1) 
        tokens = torch.cat([tokens, next_token], dim= 1) 
        if next_token.item() in eos_token_ids: 
            break
        new = next_token
    return tokens


@torch.no_grad()
def batched_generate(
    model: Qwen3,
    prompts: list[torch.Tensor],
    max_new_tokens: list[int],
    eos_token_ids: Collection[int],
    pad_id: int,
) -> list[list[int]]:
    """Static batching: start all the prompts together, and end when all are done.

    Args:
        prompts: token IDs for each request, each of shape [length].
        max_new_tokens: the limit for each request.
        eos_token_ids: a request stops after producing any of these, and keeps it.
        pad_id: the token ID used as filler.

    Returns:
        Only the new tokens, as one list for each request.
    """
    tokens, real = pad_left(prompts, pad_id)
    caches = model.new_caches(len(prompts), tokens.shape[1] + max(max_new_tokens))
    replies = [[] for _ in prompts]
    finished = [False] * len(prompts)
    new = tokens

    while not all(finished):
        logits = model(new, caches=caches, last_only=True, real=real)
        next_tokens = logits[:, -1].argmax(dim=-1)

        for row, token in enumerate(next_tokens.tolist()):
            if finished[row]:
                continue

            replies[row].append(token)
            if token in eos_token_ids or len(replies[row]) >= max_new_tokens[row]:
                finished[row] = True

        new = next_tokens[:, None]
        real = torch.cat([real, torch.ones_like(new, dtype=torch.bool)], dim=1)

    return replies

