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

    def _forbidden_generation_ids(self) -> list[int]:
        forbidden = [self.config.tgt_pad_id, self.config.bos_id]
        if self.config.mask_id is not None:
            forbidden.append(self.config.mask_id)
        return forbidden

    @staticmethod
    def _mask_repeated_ngrams(scores: torch.Tensor, sequences: torch.Tensor, size: int) -> None:
        if 0 < size <= sequences.size(1):
            windows = sequences.unfold(1, size, 1)
            suffix = sequences[:, sequences.size(1) - size + 1:]
            matches = (windows[..., :-1] == suffix[:, None, :]).all(dim=-1)
            rows, positions = matches.nonzero(as_tuple=True)
            scores[rows, windows[rows, positions, -1]] = float("-inf")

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
            forbidden = self._forbidden_generation_ids()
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

    @torch.inference_mode()
    def sample_with_attention(
        self, src: torch.Tensor, max_len: int | None = None, *, top_p: float = 0.9,
        temperature: float = 0.7, no_repeat_ngram_size: int = 1, seed: int = 42,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample one translation and return its IDs and decoder-to-encoder attention."""
        if src.ndim != 2 or src.size(0) != 1:
            raise ValueError("Sampling expects one source sentence with shape [1, length].")
        max_len = self.config.max_decode_length if max_len is None else max_len
        if type(max_len) is not int or max_len < 1:
            raise ValueError("max_len must be a positive integer.")
        if not 0 < top_p <= 1 or not 0 < temperature < float("inf"):
            raise ValueError("Use 0 < top_p <= 1 and a positive, finite temperature.")
        if type(no_repeat_ngram_size) is not int or no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size must be a nonnegative integer.")

        generator = torch.Generator(device=src.device).manual_seed(seed)
        was_training = self.training
        self.eval()
        try:
            outputs, state, padding_mask = self._encode(src, None)
            token = src.new_full((1,), self.config.bos_id)
            sequence = src.new_empty((1, 0))
            attention = []
            forbidden = self._forbidden_generation_ids()
            for _ in range(max_len):
                logits, state, weights = self.decoder.forward_step(token, state, outputs, padding_mask)
                logits[:, forbidden] = float("-inf")
                self._mask_repeated_ngrams(logits, sequence, no_repeat_ngram_size)
                sorted_logits, sorted_ids = logits.sort(dim=-1, descending=True)
                probabilities = (sorted_logits / temperature).softmax(dim=-1)
                preceding_mass = probabilities.cumsum(dim=-1) - probabilities
                probabilities.masked_fill_(preceding_mass >= top_p, 0.0)
                sampled = torch.multinomial(probabilities, 1, generator=generator)
                token = sorted_ids.gather(1, sampled).squeeze(1)
                sequence = torch.cat((sequence, token[:, None]), dim=1)
                attention.append(weights)
                if token.item() == self.config.eos_id:
                    break
            return sequence, torch.stack(attention, dim=1)
        finally:
            self.train(was_training)

    def generate_beam(
        self, src: torch.Tensor, beam_size: int, max_len: int | None = None, length_penalty: float = 0.6,
        *, repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
    ) -> torch.Tensor:
        """Decode one source sentence with optional penalties for repeating tokens."""
        ids, _ = self._decode_beam(src, beam_size, max_len, length_penalty, repetition_penalty,
                                   no_repeat_ngram_size, collect_attention=False)
        return ids

    def generate_beam_with_attention(
        self, src: torch.Tensor, beam_size: int, max_len: int | None = None, length_penalty: float = 0.6,
        *, repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the best beam's IDs and attention rows, including EOS."""
        ids, attention = self._decode_beam(src, beam_size, max_len, length_penalty, repetition_penalty,
                                          no_repeat_ngram_size, collect_attention=True)
        assert attention is not None
        return ids, attention

    @torch.inference_mode()
    def _decode_beam(
        self, src: torch.Tensor, beam_size: int, max_len: int | None, length_penalty: float,
        repetition_penalty: float, no_repeat_ngram_size: int, *, collect_attention: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if src.ndim != 2 or src.size(0) != 1:
            raise ValueError("Beam search expects one source sentence with shape [1, length].")
        max_len = self.config.max_decode_length if max_len is None else max_len
        if type(max_len) is not int or max_len < 1 or not 0 <= length_penalty <= 1:
            raise ValueError("Use a positive max_len and a length penalty between zero and one.")
        if not 1.0 <= repetition_penalty < float("inf"):
            raise ValueError("Repetition penalty must be finite and at least 1.")
        if type(no_repeat_ngram_size) is not int or no_repeat_ngram_size < 0:
            raise ValueError("no_repeat_ngram_size must be a nonnegative integer.")
        config = self.config
        forbidden = self._forbidden_generation_ids()
        if type(beam_size) is not int or not 1 <= beam_size <= config.tgt_vocab_size - len(forbidden):
            raise ValueError("Beam size must be positive and fit the available target IDs.")
        if beam_size == 1 and repetition_penalty == 1.0 and no_repeat_ngram_size == 0:
            ids, attention = self.generate(src, max_len)
            return ids[0], attention[0] if collect_attention else None

        was_training = self.training
        self.eval()
        try:
            outputs, state, padding_mask = self._encode(src, None)
            tokens = src.new_full((1,), config.bos_id)
            sequences = src.new_empty((1, 0))
            attention = outputs.new_empty((1, 0, src.size(1))) if collect_attention else None
            scores = outputs.new_zeros(1)
            lengths = src.new_zeros(1)
            finished = torch.zeros(1, dtype=torch.bool, device=src.device)
            for _ in range(max_len):
                candidates = tokens.numel()
                logits, state, weights = self.decoder.forward_step(
                    tokens, state, outputs.expand(candidates, -1, -1), padding_mask.expand(candidates, -1),
                )
                logits[:, forbidden] = float("-inf")
                if repetition_penalty != 1.0 and sequences.size(1):
                    repeated = logits.gather(1, sequences)
                    penalized = torch.where(repeated < 0, repeated * repetition_penalty,
                                            repeated / repetition_penalty)
                    logits.scatter_(1, sequences, penalized)
                log_probs = logits.log_softmax(dim=-1)
                self._mask_repeated_ngrams(log_probs, sequences, no_repeat_ngram_size)
                log_probs = log_probs.masked_fill(finished[:, None], float("-inf"))
                log_probs[:, config.tgt_pad_id] = torch.where(finished, 0.0, float("-inf"))
                next_scores = scores[:, None] + log_probs
                next_lengths = lengths + (~finished)
                penalties = ((5.0 + next_lengths) / 6.0).pow(length_penalty)
                ranked = (next_scores / penalties[:, None]).flatten()
                chosen = ranked.topk(beam_size).indices
                parents = chosen // config.tgt_vocab_size
                tokens = chosen % config.tgt_vocab_size
                sequences = torch.cat((sequences[parents], tokens[:, None]), dim=1)
                if attention is not None:
                    # The next token and its attention come from the same parent hypothesis.
                    rows = weights[parents].masked_fill(finished[parents, None], 0.0)
                    attention = torch.cat((attention[parents], rows[:, None, :]), dim=1)
                scores = next_scores.flatten()[chosen]
                lengths = next_lengths[parents]
                finished = finished[parents] | tokens.eq(config.eos_id)
                state = tuple(value.index_select(1, parents) for value in state)
                if finished.all():
                    break
            return sequences[0], attention[0] if attention is not None else None
        finally:
            self.train(was_training)
