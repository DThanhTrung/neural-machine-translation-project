"""Bridge English text/tokenizers and an ID-based LSTM model."""

from collections.abc import Callable

import torch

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
        sentence = self.normalizer(sentence) if self.normalizer else sentence
        ids = self.source_tokenizer.encode(sentence)
        if not ids:
            raise ValueError("Cannot translate an empty sentence.")
        device = next(self.model.parameters()).device
        source = torch.tensor([ids], dtype=torch.long, device=device)
        predicted, attention = self.model.generate(source, max_len=max_len)
        return predicted[0].cpu().tolist(), attention[0].cpu()
