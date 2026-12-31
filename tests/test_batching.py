"""Stage 4: batching does not change what each request gets."""

import torch

from mini_llm_server.batching import pad_left


def test_pad_left_lines_up_the_ends():
    prompts = [torch.tensor([5, 6, 7]), torch.tensor([8]), torch.tensor([3, 4])]
    tokens, real = pad_left(prompts, pad_id=0)

    assert tokens.tolist() == [[5, 6, 7], [0, 0, 8], [0, 3, 4]]
    assert real.tolist() == [
        [True, True, True],
        [False, False, True],
        [False, True, True],
    ]


def test_pad_left_does_not_confuse_filler_with_a_real_token():
    # A prompt may contain the same ID that is used as filler.
    tokens, real = pad_left([torch.tensor([0, 9]), torch.tensor([7, 7, 7])], pad_id=0)
    assert tokens.tolist() == [[0, 0, 9], [7, 7, 7]]
    assert real.tolist() == [[False, True, True], [True, True, True]]


def test_pad_left_changes_nothing_when_lengths_match():
    prompts = [torch.tensor([1, 2]), torch.tensor([3, 4])]
    tokens, real = pad_left(prompts, pad_id=0)
    assert tokens.tolist() == [[1, 2], [3, 4]]
    assert real.all()
