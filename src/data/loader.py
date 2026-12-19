"""Compose the reader, dataset and collator into a PyTorch DataLoader."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src import DEFAULT_SEED
from .collator import TranslationCollator
from .dataset import TranslationDataset
from .readers import ParallelTextReader
from .tokenizer_protocol import TokenizerProtocol


def create_dataloader(
    source_path: str | Path,
    target_path: str | Path,
    source_tokenizer: TokenizerProtocol,
    target_tokenizer: TokenizerProtocol,
    *,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
    return_metadata: bool = False,
    return_tokens: bool = False,
) -> DataLoader:
    """Tạo DataLoader trả về batch CPU (src, tgt), giữ cả batch cuối nếu thiếu.

    Chỉ bật shuffle=True khi train. Đặt return_metadata=True để lấy thêm
    độ dài gốc; return_tokens=True trả thêm token gốc trước khi ánh xạ UNK.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if num_workers < 0:
        raise ValueError("num_workers must be nonnegative.")

    reader = ParallelTextReader(source_path, target_path)
    pairs = reader.read()
    if not pairs:
        raise ValueError("The parallel corpus contains no nonempty sentence pairs.")

    dataset = TranslationDataset(
        pairs, source_tokenizer, target_tokenizer,
        return_metadata=return_metadata, return_tokens=return_tokens,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=TranslationCollator(
            source_tokenizer.pad_id, target_tokenizer.pad_id,
            return_metadata=return_metadata, return_tokens=return_tokens,
        ),
        generator=torch.Generator().manual_seed(seed),
        drop_last=False,
    )
