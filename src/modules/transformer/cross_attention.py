"""Module cross-attention giữa decoder và encoder."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn


class CrossAttention(nn.Module):
    """Tính attention giữa query của decoder và output của encoder."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int = 1,
        dropout_p: float = 0.0,
        use_out_proj: bool = False,
    ) -> None:
        """Khởi tạo Wq cho decoder và Wk, Wv cho encoder (kèm Wo khi bật multi-head / out_proj).

        Args:
            input_dim: Số chiều vector decoder và encoder.
            hidden_dim: Số chiều query và key sau phép chiếu.
            num_heads: Số head cho multi-head attention.
            dropout_p: Xác suất dropout trên trọng số attention.
            use_out_proj: Có dùng phép chiếu đầu ra Wo hay không.
        """
        super().__init__()

        if num_heads < 1 or hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} phải chia hết cho num_heads={num_heads}"
            )

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.use_out_proj = use_out_proj or num_heads > 1
        self.dropout = nn.Dropout(dropout_p)

        self.Wq = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.bq = nn.Parameter(torch.zeros(hidden_dim))

        self.Wk = nn.Parameter(torch.empty(input_dim, hidden_dim))
        self.bk = nn.Parameter(torch.zeros(hidden_dim))

        value_dim = hidden_dim if self.use_out_proj else input_dim
        self.Wv = nn.Parameter(torch.empty(input_dim, value_dim))
        self.bv = nn.Parameter(torch.zeros(value_dim))

        nn.init.xavier_uniform_(self.Wq)
        nn.init.xavier_uniform_(self.Wk)
        nn.init.xavier_uniform_(self.Wv)

        if self.use_out_proj:
            self.Wo = nn.Parameter(torch.empty(hidden_dim, input_dim))
            self.bo = nn.Parameter(torch.zeros(input_dim))
            nn.init.xavier_uniform_(self.Wo)
        else:
            self.Wo = None
            self.bo = None


    def forward(
        self,
        query_vectors: Tensor,
        key_vectors: Tensor,
        value_vectors: Tensor,
        padding_mask: Optional[Tensor] = None,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Nhận query decoder và key/value encoder, trả output cùng chiều query.

        Args:
            query_vectors: Vector từ decoder.
            key_vectors: Vector encoder dùng để tạo key.
            value_vectors: Vector encoder dùng để tạo value.
            padding_mask: Mask padding source của batch hiện tại (``True`` = bị che).
            return_weights: Nếu ``True``, trả thêm trọng số attention.
        """
        batch_size, query_length, _ = query_vectors.shape
        key_length = key_vectors.size(1)

        Q = query_vectors @ self.Wq + self.bq
        K = key_vectors @ self.Wk + self.bk
        V = value_vectors @ self.Wv + self.bv

        if self.use_out_proj:
            Q = Q.view(batch_size, query_length, self.num_heads, self.head_dim).transpose(1, 2)
            K = K.view(batch_size, key_length, self.num_heads, self.head_dim).transpose(1, 2)
            V = V.view(batch_size, key_length, self.num_heads, self.head_dim).transpose(1, 2)

            scores = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)

            if padding_mask is not None:
                mask = padding_mask.bool()
                if mask.ndim == 2:
                    mask = mask[:, None, None, :]
                elif mask.ndim == 3:
                    mask = mask[:, None, :, :]
                scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

            attn_weights = torch.softmax(scores, dim=-1)
            context = self.dropout(attn_weights) @ V
            context = context.transpose(1, 2).contiguous().view(batch_size, query_length, self.hidden_dim)
            output = context @ self.Wo + self.bo
            return (output, attn_weights) if return_weights else output

        scores = Q @ K.transpose(-2, -1)
        scores = scores / (self.hidden_dim ** 0.5)

        if padding_mask is not None :
            if 2 == padding_mask.ndim :
                padding_mask = padding_mask[:, None , :]

            scores = scores.masked_fill(
                padding_mask.bool(),
                torch.finfo(scores.dtype).min
            )

        attn_weights = torch.softmax(
            scores,
            dim=-1
        )

        output = self.dropout(attn_weights) @ V
        return (output, attn_weights) if return_weights else output