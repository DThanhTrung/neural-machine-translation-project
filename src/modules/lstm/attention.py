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
        """Return context [B,H] and weights [B,S]; True masks a PAD position."""
        if source_padding_mask.dtype != torch.bool or source_padding_mask.shape != encoder_outputs.shape[:2]:
            raise ValueError("source_padding_mask must be bool with shape [batch, source_length].")
        if source_padding_mask.all(dim=1).any():
            raise ValueError("Attention requires at least one valid source token per sample.")
        energy = torch.tanh(
            self.query_projection(query).unsqueeze(1) + self.key_projection(encoder_outputs)
        )
        scores = self.score_projection(energy).squeeze(-1)
        weights = scores.masked_fill(source_padding_mask, float("-inf")).softmax(dim=-1)
        context = torch.bmm(weights.unsqueeze(1), encoder_outputs).squeeze(1)
        return context, weights
