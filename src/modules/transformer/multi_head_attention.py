"""Multi-head attention theo Vaswani et al. (2017), mục 3.2."""

import math

import torch
from torch import Tensor, nn


class MultiHeadAttention(nn.Module):
    """Tính attention trên các head song song với đầu vào (batch, length, dim)."""

    def __init__(self, input_dim: int, num_heads: int, dropout_p: float) -> None:
        super().__init__()
        if num_heads < 1 or input_dim % num_heads != 0:
            raise ValueError(f"input_dim={input_dim} phải chia hết cho num_heads={num_heads}")

        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        # Ghép Q, K, V theo hàng để giữ định dạng checkpoint cũ và Marian.
        self.in_proj_weight = nn.Parameter(torch.empty(3 * input_dim, input_dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * input_dim))
        self.out_proj = nn.Linear(input_dim, input_dim)
        self.dropout = nn.Dropout(dropout_p)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def _project(self, x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
        # (B, L, D) -> (B, H, L, D/H)
        projected = x @ weight.T + bias
        return projected.view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        padding_mask: Tensor | None = None,
        *,
        causal: bool = False,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        wq, wk, wv = self.in_proj_weight.chunk(3)
        bq, bk, bv = self.in_proj_bias.chunk(3)
        q = self._project(query, wq, bq)
        k = self._project(key, wk, bk)
        v = self._project(value, wv, bv)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = None
        if padding_mask is not None:
            mask = padding_mask.bool()[:, None, None, :]
        if causal:
            future = torch.ones(scores.shape[-2:], dtype=torch.bool, device=scores.device).triu(1)
            mask = future if mask is None else mask | future
        scores = scores.float()
        if mask is not None:
            # Giá trị hữu hạn tránh NaN khi cả hàng bị che.
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1).to(v.dtype)
        if mask is not None:
            weights = weights.masked_fill(mask, 0.0)
        weights = self.dropout(weights)

        context = weights @ v
        merged = context.transpose(1, 2).reshape_as(query)
        output = self.out_proj(merged)
        if return_attention:
            return output, weights.mean(dim=1)
        return output
