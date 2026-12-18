"""Teacher-forced and single-step LSTM decoding with source attention."""

import torch
from torch import nn

from .attention import BahdanauAttention


class LSTMDecoder(nn.Module):
    def __init__(self, vocab_size: int, pad_id: int, embedding_dim: int,
                 hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            embedding_dim, hidden_dim, num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = BahdanauAttention(hidden_dim)
        self.projection = nn.Linear(2 * hidden_dim, vocab_size)

    def forward(self, tokens, state, encoder_outputs, source_padding_mask):
        """Teacher forcing supplies all decoder inputs before the recurrent pass."""
        queries, _ = self.lstm(self.dropout(self.embedding(tokens)), state)
        context, _ = self.attention(queries, encoder_outputs, source_padding_mask)
        return self.projection(self.dropout(torch.cat((queries, context), dim=-1)))

    def forward_step(
        self, token: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor],
        encoder_outputs: torch.Tensor, source_padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Consume one token [B]; return logits [B,V], recurrent state, attention."""
        embedded = self.dropout(self.embedding(token)).unsqueeze(1)
        outputs, state = self.lstm(embedded, state)
        query = outputs[:, 0]
        context, weights = self.attention(query, encoder_outputs, source_padding_mask)
        logits = self.projection(self.dropout(torch.cat((query, context), dim=-1)))
        return logits, state, weights
