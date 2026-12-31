"""Stage 4: static batching. Several prompts start together and run together."""

import torch


def pad_left(
    prompts: list[torch.Tensor], pad_id: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Put prompts of different lengths into one table.

    Shorter prompts are filled up on the left, so that every prompt ends in the
    last column. That is where the next token goes, for every row.

    Args:
        prompts: token IDs for each prompt, each of shape [length].
        pad_id: the token ID used as filler.

    Returns:
        tokens: shape [batch, longest].
        real: True for real tokens and False for filler, same shape.
    """

    longest = max(len(p) for p in prompts)
    device = prompts[0].device
    tokens = torch.full((len(prompts), longest), pad_id, device=device)
    real = torch.zeros((len(prompts), longest), dtype=torch.bool, device=device)

    for row, prompt in enumerate(prompts):
        start = longest - len(prompt)
        tokens[row, start:] = prompt
        real[row, start:] = True

    return tokens, real
