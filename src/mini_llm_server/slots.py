"""Stage 5: a cache where each slot fills up at its own pace.

In static batching everyone starts together, so one length is enough. Here people
join and leave at different times, so every slot needs its own length.
"""

import torch


class Slots:
    """How many tokens each slot has saved. Every layer shares this."""

    def __init__(self, count: int, device: torch.device | str = "cpu"):
        self.lengths = [0] * count
        self.device = device

    def start_step(self) -> None:
        """Call once before each step, so that the layers know where to write."""
        # Where each slot's next token goes, which is also its position.
        self.next = torch.tensor(self.lengths, device=self.device)
        # Enough columns for the longest slot, including its new token.
        self.columns = max(self.lengths) + 1

    def mask(self) -> torch.Tensor:
        """Say which saved tokens each slot's new token may look at.

        Anything after a slot's own new token was left by someone else.

        Returns:
            True where it may look, shape [slots, 1, columns].
        """
        columns = torch.arange(self.columns, device=self.device)    # 0, 1, 2, 3, 4
        allowed = columns <= self.next[:, None]
        return allowed[:, None]

    
class SlotCache:
    """The saved keys and values for one layer, with a row for each slot."""

    def __init__(
        self,
        slots: Slots,
        kv_heads: int,
        max_tokens: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
    ):
        self.slots = slots
        shape = (len(slots.lengths), kv_heads, max_tokens, head_dim)
        self.keys = torch.zeros(shape, device=slots.device, dtype=dtype)
        self.values = torch.zeros(shape, device=slots.device, dtype=dtype)

    def update(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Save one new token for every slot, each in its own next space.

        Args:
            k, v: one token per slot, shape [slots, kv_heads, 1, head_dim].

        Returns:
            The saved keys and values, shape [slots, kv_heads, columns, head_dim].
        """
        rows = torch.arange(k.shape[0], device = k.device)
        where = self.slots.next
        self.keys[rows, :, where] = k[:, :, 0]
        self.values[rows, :, where] = v[:, :, 0]

        columns = self.slots.columns
        return self.keys[:, :, :columns], self.values[:, :, :columns]