"""Serializable configuration for the English–Vietnamese LSTM model."""

from dataclasses import dataclass


@dataclass(frozen=True)
class LSTMConfig:
    src_vocab_size: int
    tgt_vocab_size: int
    src_pad_id: int
    tgt_pad_id: int
    bos_id: int
    eos_id: int
    embedding_dim: int = 256
    hidden_dim: int = 256
    num_layers: int = 1
    dropout: float = 0.1
    max_decode_length: int = 100
    mask_id: int | None = None

    def __post_init__(self):
        for name in ("src_vocab_size", "tgt_vocab_size", "embedding_dim", "hidden_dim",
                     "num_layers", "max_decode_length"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        for name, size in (("src_pad_id", self.src_vocab_size), ("tgt_pad_id", self.tgt_vocab_size),
                           ("bos_id", self.tgt_vocab_size), ("eos_id", self.tgt_vocab_size),
                           ("mask_id", self.tgt_vocab_size)):
            value = getattr(self, name)
            if name == "mask_id" and value is None:
                continue
            if type(value) is not int or not 0 <= value < size:
                raise ValueError(f"{name} must be an integer in [0, {size}).")
        target_ids = [self.tgt_pad_id, self.bos_id, self.eos_id]
        if self.mask_id is not None:
            target_ids.append(self.mask_id)
        if len(target_ids) != len(set(target_ids)):
            raise ValueError("Target PAD/BOS/EOS/MASK IDs must be distinct.")
