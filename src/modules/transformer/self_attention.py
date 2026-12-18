"""Self-attention cho encoder và decoder của Transformer."""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn

from .multi_head_attention import MultiHeadAttention


class SelfAttention(nn.Module):
    """Multi-head self-attention dùng ``MultiHeadAttention``, hỗ trợ causal mask."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        causal_masked: bool = False,
        num_heads: int = 1,
        dropout_p: float = 0.0,
    ) -> None:
        """Khởi tạo ``MultiHeadAttention`` cho self-attention.

        Args:
            input_dim: Số chiều vector đầu vào và đầu ra.
            hidden_dim: Số chiều chiếu attention (phải bằng ``input_dim``).
            causal_masked: Nếu ``True``, che các token tương lai (decoder).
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
        self.causal_masked = causal_masked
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
        """Nhận các vector dạng ``(B, L, input_dim)`` và trả cùng kích thước.

        Args:
            query_vectors: Các vector query.
            key_vectors: Các vector key, thường giống query trong self-attention.
            value_vectors: Các vector value, thường giống query và key.
            padding_mask: Mask padding dạng ``(B, S)`` với ``True`` = bị che.
            return_attention: Nếu ``True``, trả thêm trọng số attention ``(B, L, S)``.
        """
        return self.mha(
            query_vectors, key_vectors, value_vectors, padding_mask,
            causal=self.causal_masked,
            return_attention=return_attention,
        )
