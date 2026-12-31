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


class MLP(nn.Module):
    """Process each token's vector on its own: widen it, gate it, shrink it back."""

    def __init__(self, size: int, hidden_size: int):
        super().__init__()
        # These names match the pretrained file too.
        self.gate_proj = nn.Linear(size, hidden_size, bias=False)
        self.up_proj = nn.Linear(size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Take and return a tensor of shape [batch, tokens, size]."""
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


def rotary_angles(
    positions: torch.Tensor, head_dim: int, theta: float = 1_000_000.0
) -> torch.Tensor:
    """How far to rotate each pair of numbers, for a token at each position.

    Pair i turns by position * theta ** (-2 * i / head_dim), so the first pair
    turns fastest and the last turns slowest.

    Args:
        positions: where each token is, such as [0, 1, 2]. Shape [tokens].

    Returns:
        Angles in radians, shape [tokens, head_dim / 2].
    """
    two_i = torch.arange(0, head_dim, 2, device=positions.device)
    speeds = theta ** (- two_i / head_dim)
    angles = positions.unsqueeze(-1) * speeds.unsqueeze(0)
    return angles


def apply_rotary(x: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotate each pair of numbers in x by its angle.

    Pair i is x[..., i] and x[..., i + head_dim / 2]. In other words, the first
    half of each vector is paired with the second half.

    Args:
        x: shape [batch, heads, tokens, head_dim].
        angles: from rotary_angles, shape [tokens, head_dim / 2].

    Returns:
        The rotated values, in the same shape as x.
    """
    half = x.shape[-1] // 2
    a = x[..., :half]
    b = x[..., half:]
    cos, sin = angles.cos(), angles.sin()

    new_a = a * cos - b * sin
    new_b = a * sin + b * cos
    return torch.cat([new_a, new_b], dim=-1)
