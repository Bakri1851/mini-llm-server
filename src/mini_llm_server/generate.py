"""Stage 1: greedy generation, one prompt at a time, with no cache."""

from collections.abc import Collection

import torch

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