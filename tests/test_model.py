"""Stage 2 checks: each piece gives the same numbers as Transformers' version.

These use small random inputs on the CPU, so they need no download and no GPU.
"""

import pytest
import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm

from mini_llm_server.model import MLP, RMSNorm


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
