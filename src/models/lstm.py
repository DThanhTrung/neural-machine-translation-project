"""Seq2seq LSTM with additive attention and batched greedy decoding."""

import torch
from torch import nn

from src.modules.lstm import LSTMDecoder, LSTMEncoder

from .lstm_config import LSTMConfig


class Seq2SeqLSTM(nn.Module):
    def __init__(self, config: LSTMConfig):
        super().__init__()
        self.config = config
        self.encoder = LSTMEncoder(
            config.src_vocab_size, config.src_pad_id, config.embedding_dim,
            config.hidden_dim, config.num_layers, config.dropout,
        )
        self.decoder = LSTMDecoder(
            config.tgt_vocab_size, config.tgt_pad_id, config.embedding_dim,
            config.hidden_dim, config.num_layers, config.dropout,
        )

    @staticmethod
    def _validate_ids(ids: torch.Tensor, vocab_size: int, name: str) -> None:
        if ids.ndim != 2 or ids.dtype != torch.long or min(ids.shape) == 0:
            raise ValueError(f"{name} must be a nonempty torch.long tensor [batch, length].")
        if ((ids < 0) | (ids >= vocab_size)).any():
            raise ValueError(f"{name} contains IDs outside its vocabulary.")

    def _encode(self, src: torch.Tensor, src_lengths: torch.Tensor | None):
        self._validate_ids(src, self.config.src_vocab_size, "src")
        padding_mask = src.eq(self.config.src_pad_id)
        actual_lengths = (~padding_mask).sum(dim=1)
        if (actual_lengths == 0).any():
            raise ValueError("Each source sentence needs at least one content token.")
        if (padding_mask[:, :-1] & ~padding_mask[:, 1:]).any():
            raise ValueError("Source padding must be on the right.")
        if src_lengths is not None:
            if src_lengths.dtype != torch.long or src_lengths.shape != actual_lengths.shape:
                raise ValueError("src_lengths must be torch.long with shape [batch].")
            if not torch.equal(src_lengths.to(actual_lengths.device), actual_lengths):
                raise ValueError("src_lengths do not match the unpadded source IDs.")
        outputs, state = self.encoder(src, actual_lengths)
        return outputs, state, padding_mask

    def forward(
        self, src: torch.Tensor, decoder_input: torch.Tensor,
        src_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return raw logits [B,T,V] using full teacher forcing.

        Trainer supplies tgt[:, :-1]; labels are tgt[:, 1:]. No target shifting
        or softmax is performed here. Encoder and decoder have matching states.
        """
        self._validate_ids(decoder_input, self.config.tgt_vocab_size, "decoder_input")
        outputs, state, padding_mask = self._encode(src, src_lengths)
        if src.size(0) != decoder_input.size(0) or src.device != decoder_input.device:
            raise ValueError("Source and target must have the same batch size and device.")
        logits = []
        for token in decoder_input.unbind(dim=1):
            step_logits, state, _ = self.decoder.forward_step(token, state, outputs, padding_mask)
            logits.append(step_logits)
        return torch.stack(logits, dim=1)

    @torch.no_grad()
    def generate(
        self, src: torch.Tensor, max_len: int | None = None,
        src_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return IDs [B,L] (no BOS) and attention [B,L,S], including EOS rows.

        Each sample stops independently at EOS. Subsequent IDs are PAD and
        attention rows zero. Truncation at max_len does not fabricate an EOS.
        Temporarily use eval mode and restore the caller's training mode.
        """
        max_len = self.config.max_decode_length if max_len is None else max_len
        if type(max_len) is not int or max_len < 1:
            raise ValueError("max_len must be a positive integer.")
        was_training = self.training
        self.eval()
        try:
            outputs, state, padding_mask = self._encode(src, src_lengths)
            token = src.new_full((src.size(0),), self.config.bos_id)
            finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
            predictions, attentions = [], []
            forbidden = [self.config.tgt_pad_id, self.config.bos_id]
            if self.config.mask_id is not None:
                forbidden.append(self.config.mask_id)
            for _ in range(max_len):
                logits, state, weights = self.decoder.forward_step(token, state, outputs, padding_mask)
                logits[:, forbidden] = float("-inf")
                token = logits.argmax(dim=-1)
                token = token.masked_fill(finished, self.config.tgt_pad_id)
                weights = weights.masked_fill(finished.unsqueeze(1), 0.0)
                predictions.append(token)
                attentions.append(weights)
                finished = finished | token.eq(self.config.eos_id)
                if finished.all():
                    break
            return torch.stack(predictions, dim=1), torch.stack(attentions, dim=1)
        finally:
            self.train(was_training)
