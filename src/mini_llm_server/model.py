"""Stage 2: my own forward pass for Qwen3, built one piece at a time.

It loads the pretrained weights published by the Qwen team. Nothing is trained.
"""

from itertools import count

import torch
from torch import nn

from mini_llm_server.batching import row_mask, row_positions
from mini_llm_server.cache import LayerCache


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


def attend(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Let each token gather information from the tokens it may look at.

    Args:
        q: what each token is looking for, [batch, heads, q_tokens, head_dim].
        k: what each token offers, [batch, heads, k_tokens, head_dim].
        v: the information each token passes on, same shape as k.
        mask: True where a token may look, shape [q_tokens, k_tokens].

    Returns:
        A weighted mix of v for each token, same shape as q.
    """
    head_dim = q.shape[-1]
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / head_dim**0.5
    scores = scores.masked_fill(~mask, float("-inf"))
    weights = torch.nn.functional.softmax(scores, dim=-1)
    return torch.einsum("bhqk,bhkd->bhqd", weights, v)


class Attention(nn.Module):
    """Make q, k and v for every head, let tokens look at each other, then merge."""

    def __init__(self, size: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads  # fewer than heads, to save memory
        self.head_dim = head_dim
        self.q_proj = nn.Linear(size, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(size, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(size, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, size, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        mask: torch.Tensor,
        cache: LayerCache | None = None,
    ) -> torch.Tensor:
        """Take and return a tensor of shape [batch, tokens, size]."""
        # 1. Make q, k and v, split into heads
        batch, tokens, _ = x.shape
        q = self.q_proj(x).view(batch, tokens, self.heads, self.head_dim)
        k = self.k_proj(x).view(batch, tokens, self.kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch, tokens, self.kv_heads, self.head_dim)


        # 2. Normalise q and k, but not v
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 3. Move heads before tokens, the order attend expects
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


        # 4. Add positions to q and k, but not v
        q = apply_rotary(q, angles)
        k = apply_rotary(k, angles)

        # Stage 3, change 1: with a cache, save k and v and get all of them back
        if cache is not None:
            k, v = cache.update(k, v)


        # 5. Copy each k and v head so there's one per query head
        repeat = self.heads // self.kv_heads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)

        # 6. Attend, then join the heads back together
        out = attend(q, k, v, mask)
        out = out.transpose(1, 2).reshape(batch, tokens, -1)
        return self.o_proj(out)


class Block(nn.Module):
    """One layer of the model: attention, then the MLP, each added to its input."""

    def __init__(
        self, size: int, hidden_size: int, heads: int, kv_heads: int, head_dim: int
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(size)
        self.self_attn = Attention(size, heads, kv_heads, head_dim)
        self.post_attention_layernorm = RMSNorm(size)
        self.mlp = MLP(size, hidden_size)

    def forward(
        self,
        x: torch.Tensor,
        angles: torch.Tensor,
        mask: torch.Tensor,
        cache: LayerCache | None = None,
    ) -> torch.Tensor:
        """Take and return a tensor of shape [batch, tokens, size]."""
        x = x + self.self_attn(self.input_layernorm(x), angles, mask, cache)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3(nn.Module):
    """The whole model: token IDs in, a score for every possible next token out."""

    def __init__(
        self,
        vocab_size: int,
        size: int,
        hidden_size: int,
        layers: int,
        heads: int,
        kv_heads: int,
        head_dim: int,
        theta: float = 1_000_000.0,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        self.embed_tokens = nn.Embedding(vocab_size, size)
        self.layers = nn.ModuleList(
            Block(size, hidden_size, heads, kv_heads, head_dim) for _ in range(layers)
        )
        self.norm = RMSNorm(size)

    def new_caches(self, batch: int, max_tokens: int) -> list[LayerCache]:
        """Make an empty cache for every layer, on the same device as the model."""
        weight = self.embed_tokens.weight
        kv_heads = self.layers[0].self_attn.kv_heads
        return [
            LayerCache(
                batch, kv_heads, max_tokens, self.head_dim, weight.device, weight.dtype
            )
            for _ in self.layers
        ]

    def forward(
        self,
        tokens: torch.Tensor,
        caches: list[LayerCache] | None = None,
        last_only: bool = False,
        real: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Take token IDs [batch, tokens] and return logits [batch, tokens, vocab].

        With caches, pass only the new tokens. The earlier ones are remembered.
        With padding, pass real: True for each real token so far, including the
        remembered ones, and False for filler. Shape [batch, tokens so far].
        """
        count = tokens.shape[1]
        # How many tokens came before these ones.
        start = 0 if caches is None else caches[0].length
        if real is None:
            # Every row is the same length, so they share positions and a mask.
            positions = torch.arange(start, start + count, device=tokens.device)
            angles = rotary_angles(positions, self.head_dim, self.theta)
            mask = torch.ones(count, count + start, dtype=torch.bool, device=tokens.device).tril(diagonal = start)
        else:
            # Each row has its own. [:, None] makes room for the heads.
            angles = rotary_angles(
                row_positions(real, count), self.head_dim, self.theta
            )[:, None]
            mask = row_mask(real, count)[:, None]

        x = self.embed_tokens(tokens)
        for i, layer in enumerate(self.layers):
            x = layer(x, angles, mask, None if caches is None else caches[i])
        x = self.norm(x)
        if last_only:
            x = x[:, -1:, :]
        return x @ self.embed_tokens.weight.T
