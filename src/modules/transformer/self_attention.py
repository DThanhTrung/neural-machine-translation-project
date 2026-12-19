"""Self-attention cho encoder và decoder của Transformer."""

from __future__ import annotations

from torch import Tensor, nn

from .multi_head_attention import MultiHeadAttention


class SelfAttention(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        causal_masked: bool = False,
        num_heads: int = 1,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()

        if hidden_dim != input_dim:
            raise ValueError(
                f"hidden_dim={hidden_dim} phải bằng input_dim={input_dim}"
            )

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.causal_masked = causal_masked
        self.num_heads = num_heads
        self.mha = MultiHeadAttention(input_dim, num_heads, dropout_p)

    def forward(
        self,
        query_vectors: Tensor,
        key_vectors: Tensor,
        value_vectors: Tensor,
        padding_mask: Tensor | None = None,
        *,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        return self.mha(
            query_vectors, key_vectors, value_vectors, padding_mask,
            causal=self.causal_masked,
            return_attention=return_attention,
        )
