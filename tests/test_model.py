"""Stage 2 checks: each piece gives the same numbers as Transformers' version.

These use small random inputs on the CPU, so they need no download and no GPU.
"""

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
)

from mini_llm_server.model import (
    MLP,
    Attention,
    Block,
    Qwen3,
    RMSNorm,
    apply_rotary,
    attend,
    rotary_angles,
)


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


# q_tokens is 1 in the second case because the stage 3 cache will need that.
@pytest.mark.parametrize("q_tokens", [5, 1])
def test_attend_matches_pytorch(q_tokens):
    torch.manual_seed(0)
    q = torch.randn(2, 3, q_tokens, 8)
    k, v = torch.randn(2, 3, 5, 8), torch.randn(2, 3, 5, 8)
    mask = torch.ones(5, 5, dtype=torch.bool).tril()[-q_tokens:]
    expected = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)

    actual = attend(q, k, v, mask)

    assert actual.shape == q.shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_attend_never_looks_ahead():
    torch.manual_seed(0)
    q, k, v = torch.randn(3, 1, 2, 5, 8)
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    before = attend(q, k, v, mask)

    k, v = k.clone(), v.clone()
    k[:, :, -1], v[:, :, -1] = 100.0, 100.0  # change only the last token
    after = attend(q, k, v, mask)

    assert torch.equal(before[:, :, :-1], after[:, :, :-1])
    assert not torch.equal(before[:, :, -1], after[:, :, -1])


def test_attention_layer_matches_transformers():
    torch.manual_seed(0)
    # head_dim is not size / heads, which is also true of the real model.
    config = Qwen3Config(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=1,
        attn_implementation="eager",
    )
    mine, reference = Attention(32, 4, 2, 16), Qwen3Attention(config, layer_idx=0)
    with torch.no_grad():
        # The norms start as all ones, which would hide a missing or swapped norm.
        reference.q_norm.weight.uniform_(0.5, 1.5)
        reference.k_norm.weight.uniform_(0.5, 1.5)
    mine.load_state_dict(reference.state_dict(), strict=True)

    x = torch.randn(2, 5, 32)
    angles = torch.rand(5, 8) * 6
    doubled = torch.cat([angles, angles], dim=-1)[None]
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    # Transformers adds its mask to the scores: 0 to allow, -inf to hide.
    added_mask = torch.zeros(5, 5).masked_fill(~mask, float("-inf"))
    with torch.no_grad():
        actual = mine(x, angles, mask)
        expected, _ = reference(x, (doubled.cos(), doubled.sin()), added_mask)

    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_block_matches_transformers():
    torch.manual_seed(0)
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=1,
        attn_implementation="eager",
    )
    mine, reference = Block(32, 48, 4, 2, 16), Qwen3DecoderLayer(config, layer_idx=0)
    with torch.no_grad():
        for name, weight in reference.named_parameters():
            if "norm" in name:  # all ones by default, which would hide a mix-up
                weight.uniform_(0.5, 1.5)
    mine.load_state_dict(reference.state_dict(), strict=True)

    x = torch.randn(2, 5, 32)
    angles = torch.rand(5, 8) * 6
    doubled = torch.cat([angles, angles], dim=-1)[None]
    mask = torch.ones(5, 5, dtype=torch.bool).tril()
    added_mask = torch.zeros(5, 5).masked_fill(~mask, float("-inf"))
    with torch.no_grad():
        actual = mine(x, angles, mask)
        expected = reference(
            x,
            attention_mask=added_mask,
            position_embeddings=(doubled.cos(), doubled.sin()),
        )

    assert actual.shape == x.shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_full_model_matches_transformers():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=50,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        tie_word_embeddings=True,
    )
    mine, reference = Qwen3(50, 32, 48, 3, 4, 2, 16), Qwen3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, weight in reference.named_parameters():
            if "norm" in name:
                weight.uniform_(0.5, 1.5)
    mine.load_state_dict(reference.model.state_dict(), strict=True)

    tokens = torch.randint(0, 50, (2, 7))
    with torch.no_grad():
        actual, expected = mine(tokens), reference(tokens).logits

    assert actual.shape == (2, 7, 50)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
