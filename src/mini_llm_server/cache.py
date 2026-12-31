"""Stage 3: remember earlier keys and values, so they are only worked out once."""

import torch


class LayerCache:
    """The saved keys and values for one layer of the model.

    The space is set aside at the start and filled from left to right. Growing a
    tensor at every step would copy everything saved so far each time.
    """

    def __init__(
        self,
        batch: int,
        kv_heads: int,
        max_tokens: int,
        head_dim: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ):
        shape = (batch, kv_heads, max_tokens, head_dim)
        self.keys = torch.zeros(shape, device=device, dtype=dtype)
        self.values = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0  # how many tokens are saved so far

    def update(
        self, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Save the keys and values of new tokens, then return all of them so far.

        Args:
            k, v: the new tokens only, shape [batch, kv_heads, new_tokens, head_dim].

        Returns:
            Every saved key and value, shape [batch, kv_heads, length, head_dim].
        """
        start = self.length
        end = start + k.shape[2]

        self.keys[:, :, start:end] = k
        self.values[:, :, start:end] = v

        self.length = end
        return self.keys[:, :, :end], self.values[:, :, :end]