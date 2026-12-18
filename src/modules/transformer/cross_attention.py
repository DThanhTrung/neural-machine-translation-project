"""Cross-attention giữa decoder và output của encoder."""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn

from .multi_head_attention import MultiHeadAttention


class CrossAttention(nn.Module):
    """Multi-head cross-attention dùng ``MultiHeadAttention``."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int = 1,
        dropout_p: float = 0.0,
    ) -> None:
        """Khởi tạo ``MultiHeadAttention`` cho cross-attention.

        Args:
            input_dim: Số chiều vector decoder và encoder.
            hidden_dim: Số chiều chiếu attention (phải bằng ``input_dim``).
            num_heads: Số head của multi-head attention.
            dropout_p: Xác suất dropout trên trọng số attention.
        """
        super().__init__()

        if hidden_dim != input_dim:
            raise ValueError(
                f"hidden_dim={hidden_dim} phải bằng input_dim={input_dim}"
            )

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.mha = MultiHeadAttention(input_dim, num_heads, dropout_p)

    def forward(
        self,
        query_vectors: Tensor,
        key_vectors: Tensor,
        value_vectors: Tensor,
        padding_mask: Optional[Tensor] = None,
        *,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Nhận query decoder và key/value encoder, trả output cùng chiều query.

        Args:
            query_vectors: Vector từ decoder ``(B, T, input_dim)``.
            key_vectors: Vector encoder ``(B, S, input_dim)``.
            value_vectors: Vector encoder ``(B, S, input_dim)``.
            padding_mask: Mask padding source ``(B, S)`` với ``True`` = bị che.
            return_attention: Nếu ``True``, trả thêm trọng số attention ``(B, T, S)``.
        """
        return self.mha(
            query_vectors, key_vectors, value_vectors, padding_mask,
            return_attention=return_attention,
        )
