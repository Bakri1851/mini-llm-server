"""Stage 3, step 1: the cache keeps everything it is given, in order."""

import torch

from mini_llm_server.cache import LayerCache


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
