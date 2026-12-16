"""Save LSTM weights together with the exact configuration and vocabularies."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from src.data import Vocabulary, WordTokenizer
from src.models.lstm import Seq2SeqLSTM
from src.models.lstm_config import LSTMConfig


@dataclass
class LoadedLSTMCheckpoint:
    model: Seq2SeqLSTM
    source_tokenizer: WordTokenizer
    target_tokenizer: WordTokenizer
    epoch: int
    optimizer_state: dict | None
    training_progress: dict | None = None


class LSTMCheckpoint:
    @staticmethod
    def save(
        path: str | Path, model: Seq2SeqLSTM,
        source_tokenizer: WordTokenizer, target_tokenizer: WordTokenizer,
        *, optimizer: torch.optim.Optimizer | None = None, epoch: int = 0,
        training_progress: dict | None = None,
    ) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": 1,
            "config": asdict(model.config),
            "model_state_dict": model.state_dict(),
            "source_tokens": list(source_tokenizer.vocabulary.tokens),
            "target_tokens": list(target_tokenizer.vocabulary.tokens),
            "source_min_freq": source_tokenizer.min_freq,
            "target_min_freq": target_tokenizer.min_freq,
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "epoch": epoch,
            "training_progress": training_progress,
        }, path)

    @staticmethod
    def load(path: str | Path, device: str | torch.device = "cpu") -> LoadedLSTMCheckpoint:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format_version") != 1:
            raise ValueError("Unsupported LSTM checkpoint version.")
        model = Seq2SeqLSTM(LSTMConfig(**payload["config"]))
        model.load_state_dict(payload["model_state_dict"])
        model.to(device).eval()
        source = WordTokenizer(Vocabulary(payload["source_tokens"]), min_freq=payload["source_min_freq"])
        target = WordTokenizer(Vocabulary(payload["target_tokens"]), min_freq=payload["target_min_freq"])
        # Validate mapping metadata before handing a loaded model to inference.
        from src.inference import LSTMTranslator
        LSTMTranslator(model, source, target)
        return LoadedLSTMCheckpoint(model, source, target, payload["epoch"], payload["optimizer_state_dict"],
                                    payload.get("training_progress"))
