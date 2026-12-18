"""Bridge English text/tokenizers and an ID-based LSTM model."""

from collections.abc import Callable

import torch

from src import DEFAULT_SEED
from src.data import WordTokenizer
from src.models.lstm import Seq2SeqLSTM


class LSTMTranslator:
    def __init__(
        self, model: Seq2SeqLSTM, source_tokenizer: WordTokenizer,
        target_tokenizer: WordTokenizer, normalizer: Callable[[str], str] | None = None,
    ):
        config = model.config
        if (len(source_tokenizer), len(target_tokenizer)) != (config.src_vocab_size, config.tgt_vocab_size):
            raise ValueError("Tokenizer vocabulary sizes do not match the model.")
        if (source_tokenizer.pad_id, target_tokenizer.pad_id, target_tokenizer.bos_id,
            target_tokenizer.eos_id, target_tokenizer.mask_id) != (
            config.src_pad_id, config.tgt_pad_id, config.bos_id, config.eos_id, config.mask_id
        ):
            raise ValueError("Tokenizer special IDs do not match the model.")
        self.model = model
        self.source_tokenizer = source_tokenizer
        self.target_tokenizer = target_tokenizer
        self.normalizer = normalizer

    def generate(self, sentence: str, max_len: int | None = None) -> list[int]:
        """Meeting API: English sentence -> predicted Vietnamese token IDs."""
        ids, _ = self.generate_with_attention(sentence, max_len)
        return ids

    def generate_with_attention(
        self, sentence: str, max_len: int | None = None
    ) -> tuple[list[int], torch.Tensor]:
        """Return IDs and attention [predicted_steps, source_tokens], including EOS."""
        predicted, attention = self.model.generate(self._source_tensor(sentence), max_len=max_len)
        return predicted[0].cpu().tolist(), attention[0].cpu()

    def generate_beam(
        self, sentence: str, beam_size: int = 3, max_len: int | None = None,
        *, repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
    ) -> list[int]:
        """Translate an English sentence with beam search and optional repetition controls."""
        predicted = self.model.generate_beam(
            self._source_tensor(sentence), beam_size, max_len=max_len,
            repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
        )
        return predicted.cpu().tolist()

    def generate_beam_with_attention(
        self, sentence: str, beam_size: int = 3, max_len: int | None = None,
        *, repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
    ) -> tuple[list[int], torch.Tensor]:
        """Translate with beam search and keep the best hypothesis's attention."""
        ids, attention = self.model.generate_beam_with_attention(
            self._source_tensor(sentence), beam_size, max_len=max_len,
            repetition_penalty=repetition_penalty, no_repeat_ngram_size=no_repeat_ngram_size,
        )
        return ids.cpu().tolist(), attention.cpu()

    def sample_with_attention(
        self, sentence: str, max_len: int | None = None, *, top_p: float = 0.9,
        temperature: float = 0.7, no_repeat_ngram_size: int = 1, seed: int = DEFAULT_SEED,
    ) -> tuple[list[int], torch.Tensor]:
        """Sample an English sentence's translation and return the matching attention."""
        ids, attention = self.model.sample_with_attention(
            self._source_tensor(sentence), max_len=max_len, top_p=top_p, temperature=temperature,
            no_repeat_ngram_size=no_repeat_ngram_size, seed=seed,
        )
        return ids[0].cpu().tolist(), attention[0].cpu()

    def _source_tensor(self, sentence: str) -> torch.Tensor:
        sentence = self.normalizer(sentence) if self.normalizer else sentence
        ids = self.source_tokenizer.encode(sentence)
        if not ids:
            raise ValueError("Cannot translate an empty sentence.")
        device = next(self.model.parameters()).device
        return torch.tensor([ids], dtype=torch.long, device=device)
