"""Stage 2: my own forward pass for Qwen3, built one piece at a time.

It loads the pretrained weights published by the Qwen team. Nothing is trained.
"""

import torch
from torch import nn


class RMSNorm(nn.Module):
    """Rescale each token's vector to a steady size, then apply learned weights."""

    def __init__(self, size: int, eps: float = 1e-6):
        super().__init__()
        # One learned number per feature. The name "weight" matches the
        # pretrained file, so the real values can be loaded into it later.
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Take and return a tensor of shape [batch, tokens, size]."""
        # Compute the root mean square of each token's vector.
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        # Normalize each token's vector to have a steady size.
        x_normed = x / rms
        # Rescale each token's vector by the learned weights.
        return x_normed * self.weight
