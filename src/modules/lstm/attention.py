"""Additive (Bahdanau) attention over valid encoder positions."""

import torch
from torch import nn


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.query_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.score_projection = nn.Linear(hidden_dim, 1, bias=False)

    def forward(
        self, query: torch.Tensor, encoder_outputs: torch.Tensor,
        source_padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accept one query [B,H] or a teacher-forced sequence [B,T,H]."""
        if source_padding_mask.dtype != torch.bool or source_padding_mask.shape != encoder_outputs.shape[:2]:
            raise ValueError("source_padding_mask must be bool with shape [batch, source_length].")
        if source_padding_mask.all(dim=1).any():
            raise ValueError("Attention requires at least one valid source token per sample.")
        single = query.ndim == 2
        queries = self.query_projection(query.unsqueeze(1) if single else query)
        keys = self.key_projection(encoder_outputs).unsqueeze(1)
        # Bound the temporary [B, steps, S, H] tensor for long sentences.
        steps = max(1, 16_777_216 // encoder_outputs.numel())
        parts = []
        for chunk in queries.split(steps, dim=1):
            energy = torch.tanh(chunk.unsqueeze(2) + keys)
            scores = self.score_projection(energy).squeeze(-1)
            parts.append(scores.masked_fill(source_padding_mask[:, None], -torch.inf).softmax(-1))
        weights = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        context = torch.bmm(weights, encoder_outputs)
        if single:
            return context[:, 0], weights[:, 0]
        return context, weights
