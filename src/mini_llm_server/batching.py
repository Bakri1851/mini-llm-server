"""Stage 4: static batching. Several prompts start together and run together."""

from itertools import count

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


def row_positions(real: torch.Tensor, count: int) -> torch.Tensor:
    """Give each row's real tokens the positions 0, 1, 2 and so on.

    Args:
        real: True for real tokens, shape [batch, tokens so far].
        count: how many tokens are new.

    Returns:
        Positions of the new tokens, shape [batch, count].
    """
    positions = real.cumsum(dim=1) - 1
    positions = positions.clamp(min = 0)
    return positions[:, -count:]


def row_mask(real: torch.Tensor, count: int) -> torch.Tensor:
    """Say which tokens each new token may look at: earlier, real ones and itself.

    Args:
        real: True for real tokens, shape [batch, tokens so far].
        count: how many tokens are new.

    Returns:
        True where a token may look, shape [batch, count, tokens so far].
    """
    total = real.shape[1]
    start = total - count
    not_later = torch.ones(count, total, dtype=torch.bool, device=real.device).tril(diagonal=start)
    mask = not_later & real[:, None, :]
    itself = not_later.triu(diagonal=start)
    return mask | itself