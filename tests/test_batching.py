"""Stage 4: batching does not change what each request gets."""

import torch

from mini_llm_server.batching import pad_left, row_mask, row_positions
from mini_llm_server.generate import batched_generate, cached_generate
from mini_llm_server.model import Qwen3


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


REAL = torch.tensor([[True, True, True], [False, True, True], [False, False, True]])


def test_row_positions_start_at_each_rows_first_real_token():
    # Filler gets 0. It does not matter, because nothing looks at it.
    assert row_positions(REAL, 3).tolist() == [[0, 1, 2], [0, 0, 1], [0, 0, 0]]
    # With a cache, only the newest token is needed.
    assert row_positions(REAL, 1).tolist() == [[2], [1], [0]]


def test_row_mask_hides_filler_and_later_tokens():
    mask = row_mask(REAL, 3)
    assert mask.shape == (3, 3, 3)
    assert mask[0].tolist() == [[1, 0, 0], [1, 1, 0], [1, 1, 1]]  # no filler
    assert mask[1].tolist() == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]  # one filler
    assert mask[2].tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # two fillers
    # With a cache, only the newest token's row is needed.
    assert torch.equal(row_mask(REAL, 1), mask[:, -1:])


def test_padded_batch_gives_the_same_scores_as_running_alone():
    torch.manual_seed(0)
    model = Qwen3(50, 32, 48, 3, 4, 2, 16)
    prompts = [torch.randint(0, 50, (n,)) for n in (6, 3, 1)]
    new = torch.randint(0, 50, (3, 4))  # four more tokens for each prompt
    tokens, real = pad_left(prompts, pad_id=0)

    with torch.no_grad():
        caches = model.new_caches(batch=3, max_tokens=10)
        batched = [model(tokens, caches, last_only=True, real=real)]
        for step in range(4):
            real = torch.cat([real, torch.ones(3, 1, dtype=torch.bool)], dim=1)
            batched.append(model(new[:, step : step + 1], caches, real=real))
        batched = torch.cat(batched, dim=1)

        for row, prompt in enumerate(prompts):
            alone = model(torch.cat([prompt, new[row]])[None])[0, -5:]
            torch.testing.assert_close(batched[row], alone, rtol=1e-4, atol=1e-5)


def make_requests():
    torch.manual_seed(0)
    model = Qwen3(50, 32, 48, 3, 4, 2, 16)
    with torch.no_grad():
        # Make attention count for more. Otherwise a random model mostly repeats
        # its last token, and mistakes in what it can see would go unnoticed.
        for layer in model.layers:
            layer.self_attn.o_proj.weight *= 20
    prompts = [torch.randint(0, 50, (n,)) for n in (6, 3, 1)]
    return model, prompts


def alone(model, prompt, limit, eos_token_ids):
    tokens = cached_generate(model, prompt[None], limit, eos_token_ids)
    return tokens[0, len(prompt) :].tolist()


def test_batched_generate_gives_the_same_tokens_as_running_alone():
    model, prompts = make_requests()
    limits = [4, 12, 7]  # each request has its own limit
    replies = batched_generate(model, prompts, limits, (), pad_id=0)
    assert [len(reply) for reply in replies] == limits
    for prompt, limit, reply in zip(prompts, limits, replies):
        assert reply == alone(model, prompt, limit, ())


def test_batched_generate_stops_each_request_at_its_own_end_token():
    model, prompts = make_requests()
    # Use the third token of the first reply as the end token.
    end = (alone(model, prompts[0], 12, ())[2],)
    replies = batched_generate(model, prompts, [12, 12, 12], end, pad_id=0)
    assert replies == [alone(model, prompt, 12, end) for prompt in prompts]
    assert replies[0][-1] == end[0]
    assert len({len(reply) for reply in replies}) > 1  # they stop at different times


def test_static_batch_runs_until_the_longest_reply_is_done():
    model, prompts = make_requests()
    sizes = []
    model.embed_tokens.register_forward_hook(
        lambda module, args, output: sizes.append(tuple(args[0].shape))
    )
    batched_generate(model, prompts, [2, 5, 1], (), pad_id=0)
    # The padded prompts, then one token for every row, even the finished ones.
    assert sizes == [(3, 6)] + [(3, 1)] * 4
