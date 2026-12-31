"""Stage 3: the cache keeps what it is given, and does not change the results."""

import pytest
import torch

from mini_llm_server.cache import LayerCache
from mini_llm_server.generate import cached_generate
from mini_llm_server.model import Qwen3


def test_adding_in_pieces_gives_everything_back():
    torch.manual_seed(0)
    k, v = torch.randn(2, 1, 2, 6, 4)  # 6 tokens
    cache = LayerCache(batch=1, kv_heads=2, max_tokens=10, head_dim=4)

    # A 3-token prompt, then one token at a time, as in real generation.
    for start, end in [(0, 3), (3, 4), (4, 5), (5, 6)]:
        all_k, all_v = cache.update(k[:, :, start:end], v[:, :, start:end])
        assert cache.length == end
        assert torch.equal(all_k, k[:, :, :end])
        assert torch.equal(all_v, v[:, :, :end])


def test_cache_can_be_filled_completely():
    k, v = torch.randn(2, 1, 2, 5, 4)
    cache = LayerCache(batch=1, kv_heads=2, max_tokens=5, head_dim=4)
    all_k, all_v = cache.update(k, v)
    assert torch.equal(all_k, k) and torch.equal(all_v, v)


def test_new_tokens_use_the_space_set_aside():
    cache = LayerCache(batch=1, kv_heads=2, max_tokens=10, head_dim=4)
    before = cache.keys.data_ptr()
    cache.update(*torch.randn(2, 1, 2, 3, 4))
    cache.update(*torch.randn(2, 1, 2, 1, 4))
    assert cache.keys.data_ptr() == before, "the cache was copied to new memory"


# Each list says how many tokens to give the model at a time. The first is how
# generation works: the whole prompt, then one new token per step.
@pytest.mark.parametrize("pieces", [[4, 1, 1, 1], [7], [2, 3, 2]])
def test_model_gives_the_same_scores_with_a_cache(pieces):
    torch.manual_seed(0)
    model = Qwen3(50, 32, 48, 3, 4, 2, 16)
    tokens = torch.randint(0, 50, (2, 7))
    with torch.no_grad():
        expected = model(tokens)
        caches = model.new_caches(batch=2, max_tokens=7)
        actual = torch.cat([model(p, caches) for p in tokens.split(pieces, 1)], dim=1)

    assert all(cache.length == 7 for cache in caches)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def generate_without_cache(model, tokens, max_new_tokens, eos_token_ids):
    for _ in range(max_new_tokens):
        with torch.no_grad():
            next_token = model(tokens)[:, -1:].argmax(-1)
        tokens = torch.cat([tokens, next_token], dim=1)
        if next_token.item() in eos_token_ids:
            break
    return tokens


def test_cached_generate_gives_the_same_tokens():
    torch.manual_seed(0)
    model = Qwen3(50, 32, 48, 3, 4, 2, 16)
    prompt = torch.randint(0, 50, (1, 5))
    expected = generate_without_cache(model, prompt, 12, ())
    assert torch.equal(cached_generate(model, prompt, 12, ()), expected)

    # Pick a token it is known to produce, and check that it stops there.
    end = expected[0, 5 + 3].item()
    stopped = generate_without_cache(model, prompt, 12, (end,))
    assert torch.equal(cached_generate(model, prompt, 12, (end,)), stopped)


def test_cached_generate_processes_each_token_once():
    torch.manual_seed(0)
    model = Qwen3(50, 32, 48, 3, 4, 2, 16)
    sizes = []
    model.embed_tokens.register_forward_hook(
        lambda module, args, output: sizes.append(args[0].shape[1])
    )
    cached_generate(model, torch.randint(0, 50, (1, 5)), 4, ())
    assert sizes == [5, 1, 1, 1]  # the whole prompt, then one new token per step


def test_last_only_scores_just_the_last_token():
    torch.manual_seed(0)
    model = Qwen3(50, 32, 48, 3, 4, 2, 16)
    tokens = torch.randint(0, 50, (2, 7))
    with torch.no_grad():
        everything, last = model(tokens), model(tokens, last_only=True)
    assert last.shape == (2, 1, 50)
    torch.testing.assert_close(last, everything[:, -1:], rtol=1e-5, atol=1e-5)
