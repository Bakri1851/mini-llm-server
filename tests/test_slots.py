"""Stage 5: people can join and leave without changing anyone else's reply."""

import torch

from mini_llm_server.slots import SlotCache, Slots


def make_cache():
    """Three slots that already hold 2, 0 and 4 tokens, with recognisable values."""
    slots = Slots(3)
    cache = SlotCache(slots, kv_heads=2, max_tokens=8, head_dim=4)
    cache.keys.fill_(-1.0)
    cache.values.fill_(-2.0)
    slots.lengths = [2, 0, 4]
    slots.start_step()
    return slots, cache


def test_update_writes_each_token_in_its_own_slots_next_space():
    torch.manual_seed(0)
    slots, cache = make_cache()
    k, v = torch.randn(2, 3, 2, 1, 4)
    all_k, all_v = cache.update(k, v)

    # Column 4 is the longest slot's new token, so 5 columns come back.
    assert all_k.shape == all_v.shape == (3, 2, 5, 4)
    for slot, column in enumerate([2, 0, 4]):
        assert torch.equal(all_k[slot, :, column], k[slot, :, 0])
        assert torch.equal(all_v[slot, :, column], v[slot, :, 0])
    # Exactly one column in each slot changed.
    assert (cache.keys != -1.0).any(dim=(1, 3)).sum(dim=1).tolist() == [1, 1, 1]
    assert (cache.values != -2.0).any(dim=(1, 3)).sum(dim=1).tolist() == [1, 1, 1]


def test_update_leaves_the_lengths_alone():
    # Every layer shares them, so they must only move once all layers are done.
    slots, cache = make_cache()
    cache.update(*torch.randn(2, 3, 2, 1, 4))
    assert slots.lengths == [2, 0, 4]


def test_mask_hides_what_the_last_person_left_behind():
    slots, _ = make_cache()
    mask = slots.mask()
    assert mask.shape == (3, 1, 5)
    assert mask[:, 0].tolist() == [
        [True, True, True, False, False],  # 2 saved, then its new token
        [True, False, False, False, False],  # someone who has just started
        [True, True, True, True, True],
    ]
