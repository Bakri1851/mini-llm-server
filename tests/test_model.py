"""Stage 2 checks: each piece gives the same numbers as Transformers' version.

These use small random inputs on the CPU, so they need no download and no GPU.
"""

import pytest
import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)

from mini_llm_server.model import MLP, RMSNorm, apply_rotary, rotary_angles


# The smallest size is there because eps only matters when the numbers are tiny.
@pytest.mark.parametrize("scale", [0.001, 1.0, 100.0])
def test_rms_norm_matches_transformers(scale):
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16) * scale
    weight = torch.rand(16) + 0.5

    mine, reference = RMSNorm(16, eps=1e-6), Qwen3RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        mine.weight.copy_(weight)
        reference.weight.copy_(weight)
        actual, expected = mine(x), reference(x)

    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_rms_norm_handles_all_zeros():
    x = torch.zeros(1, 1, 16)
    assert torch.equal(RMSNorm(16)(x), x)


def test_mlp_matches_transformers():
    torch.manual_seed(0)
    config = Qwen3Config(hidden_size=16, intermediate_size=48)
    mine, reference = MLP(16, 48), Qwen3MLP(config)
    # strict loading also checks that the weight names and shapes match.
    mine.load_state_dict(reference.state_dict(), strict=True)

    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        actual, expected = mine(x), reference(x)

    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def reference_rotary(head_dim):
    return Qwen3RotaryEmbedding(
        Qwen3Config(
            head_dim=head_dim,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        )
    )


def test_rotary_angles_match_transformers():
    positions = torch.tensor([0, 1, 2, 7, 500])
    # Transformers repeats every angle twice, so compare with the first half.
    cos, sin = reference_rotary(8)(torch.zeros(1), positions[None])

    angles = rotary_angles(positions, head_dim=8)

    assert angles.shape == (5, 4)
    torch.testing.assert_close(angles.cos(), cos[0, :, :4], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(angles.sin(), sin[0, :, :4], rtol=1e-5, atol=1e-5)


def test_apply_rotary_matches_transformers():
    torch.manual_seed(0)
    x = torch.randn(2, 3, 5, 8)
    # Made here, not with rotary_angles, so each function is tested separately.
    angles = torch.rand(5, 4) * 6
    doubled = torch.cat([angles, angles], dim=-1)[None]
    expected, _ = apply_rotary_pos_emb(x, x, doubled.cos(), doubled.sin())

    actual = apply_rotary(x, angles)

    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
