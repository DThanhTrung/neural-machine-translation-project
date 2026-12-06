"""Train the Transformer on a small real corpus slice or the full IWSLT split."""

from __future__ import annotations

import random
from itertools import islice, zip_longest
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import trange

from src.data import (
    TokenizerStorage,
    TranslationCollator,
    TranslationDataset,
    WordTokenizer,
    VocabularyBuilder,
    create_dataloader,
)
from src.models import Transformers
from src.training import Trainer
from scripts.utils import evaluate_bleu_score


class LimitedBatches:
    """Lazily expose only the first N batches while retaining a usable length."""

    def __init__(self, dataloader, limit: int):
        self.dataloader = dataloader
        self.limit = min(len(dataloader), limit)

    def __iter__(self):
        return islice(iter(self.dataloader), self.limit)

    def __len__(self) -> int:
        return self.limit


def read_random_pairs(
    source_path: Path,
    target_path: Path,
    limit: int,
    *,
    seed: int | None = None,
) -> list[tuple[str, str]]:
    if limit < 1:
        raise ValueError("limit must be positive.")

    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    seen = 0
    with (
        source_path.open(encoding="utf-8-sig") as source_file,
        target_path.open(encoding="utf-8-sig") as target_file,
    ):
        for line_number, (source, target) in enumerate(
            zip_longest(source_file, target_file), start=1
        ):
            if source is None or target is None:
                raise ValueError(f"Parallel files have different line counts at line {line_number}.")
            source, target = source.strip(), target.strip()
            if source and target:
                seen += 1
                pair = (source, target)
                if len(pairs) < limit:
                    pairs.append(pair)
                else:
                    replacement_index = rng.randrange(seen)
                    if replacement_index < limit:
                        pairs[replacement_index] = pair
    if not pairs:
        raise ValueError("No nonempty parallel sentence pairs were found.")
    rng.shuffle(pairs)
    return pairs


def iter_aligned_sentences(
    source_path: Path,
    target_path: Path,
    side: str,
):
    if side not in {"source", "target"}:
        raise ValueError("side must be 'source' or 'target'.")

    with (
        source_path.open(encoding="utf-8-sig") as source_file,
        target_path.open(encoding="utf-8-sig") as target_file,
    ):
        for line_number, (source, target) in enumerate(
            zip_longest(source_file, target_file), start=1
        ):
            if source is None or target is None:
                raise ValueError(
                    f"Parallel files have different line counts at line {line_number}."
                )
            source, target = source.strip(), target.strip()
            if source and target:
                yield source if side == "source" else target


def build_full_corpus_tokenizers(
    source_path: Path,
    target_path: Path,
    min_freq: int = 2,
) -> tuple[WordTokenizer, WordTokenizer]:
    builder = VocabularyBuilder(min_freq=min_freq)
    source_tokenizer = WordTokenizer(
        builder.build(iter_aligned_sentences(source_path, target_path, "source")),
        min_freq=min_freq,
    )
    target_tokenizer = WordTokenizer(
        builder.build(iter_aligned_sentences(source_path, target_path, "target")),
        min_freq=min_freq,
    )
    return source_tokenizer, target_tokenizer


def make_smoke_data(
    source_path: Path,
    target_path: Path,
    sample_count: int,
    batch_size: int,
    source_tokenizer: WordTokenizer,
    target_tokenizer: WordTokenizer,
    *,
    seed: int = 42,
) -> DataLoader:
    pairs = read_random_pairs(source_path, target_path, sample_count, seed=seed)
    dataset = TranslationDataset(pairs, source_tokenizer, target_tokenizer)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=TranslationCollator(source_tokenizer.pad_id, target_tokenizer.pad_id),
        generator=torch.Generator().manual_seed(seed),
    )
    return loader


def main(
    train_data_dir: Path = Path("data/processed/IWSLT"),
    val_data_dir: Path = Path("data/processed/IWSLT"),
    epochs: int = 1,
    patience: int = 5,
    samples: int = 10,
    resample_every: int = 5,
    batch_size: int = 16,
    batches_per_epoch: int | None = None,
    full_data: bool = True,
    output_dir: Path = Path("checkpoints/transformer-smoke"),
    resume_checkpoint: Path | None = None,
) -> None:
    if (
        epochs < 1
        or patience < 1
        or batch_size < 1
        or samples < 1
        or resample_every < 0
        or (batches_per_epoch is not None and batches_per_epoch < 1)
    ):
        raise ValueError(
            "epochs, patience, batch_size, and samples must be positive; "
            "resample_every must be nonnegative and batches_per_epoch must be positive when set"
        )

    train_source = train_data_dir / "train/train.en.txt"
    train_target = train_data_dir / "train/train.vi.txt"
    validation_source = val_data_dir / "dev/dev.en.txt"
    validation_target = val_data_dir / "dev/dev.vi.txt"

    if resume_checkpoint is not None:
        if not resume_checkpoint.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint}")
        tokenizer_dir = resume_checkpoint.parent
        source_tokenizer_path = tokenizer_dir / "source.json"
        target_tokenizer_path = tokenizer_dir / "target.json"
        if not source_tokenizer_path.is_file() or not target_tokenizer_path.is_file():
            raise FileNotFoundError(
                "Resume requires source.json and target.json beside the checkpoint "
                "so token IDs match the saved model."
            )
        source_tokenizer = TokenizerStorage.load(source_tokenizer_path)
        target_tokenizer = TokenizerStorage.load(target_tokenizer_path)
    else:
        source_tokenizer, target_tokenizer = build_full_corpus_tokenizers(
            train_source, train_target, min_freq=2
        )

    if full_data:
        train_loader = create_dataloader(
            train_source, train_target, source_tokenizer, target_tokenizer,
            batch_size=batch_size, shuffle=True, seed=42,
        )
    else:
        train_loader = make_smoke_data(
            train_source,
            train_target,
            samples,
            batch_size,
            source_tokenizer,
            target_tokenizer,
        )

    validation_loader = create_dataloader(
        validation_source,
        validation_target,
        source_tokenizer,
        target_tokenizer,
        batch_size=batch_size,
        shuffle=False,
    )

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Transformers(
        input_dim=64,
        attention_hidden_dim=64,
        ffn_hidden_dim=128,
        num_layers=2,
        dropout_p=0.1,
        tgt_vocab_size=target_tokenizer.vocab_size,
        max_len=1024,
        src_pad_id=source_tokenizer.pad_id,
        tgt_pad_id=target_tokenizer.pad_id,
        src_vocab_size=source_tokenizer.vocab_size,
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=target_tokenizer.pad_id)
    trainer = Trainer(model, optimizer, criterion, device)

    start_epoch = 0
    best_bleu = -1.0
    best_epoch = 0
    best_model_state = None
    if resume_checkpoint is not None:
        checkpoint = torch.load(
            resume_checkpoint,
            map_location=device,
            weights_only=False,
        )
        required_keys = {"model_state_dict", "optimizer_state_dict", "cur_epoch"}
        if not required_keys.issubset(checkpoint):
            raise ValueError(
                "Checkpoint must contain model_state_dict, optimizer_state_dict, and cur_epoch."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["cur_epoch"])
        best_epoch = start_epoch
        best_bleu = float(checkpoint.get("val_bleu") or -1.0)
        best_model_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        print(
            f"Resumed from {resume_checkpoint} at epoch {start_epoch}; "
            f"checkpoint validation BLEU={best_bleu * 100:.2f}"
        )

    available_batches = len(train_loader)
    selected_batches = min(available_batches, batches_per_epoch or available_batches)
    print(
        f"device={device}; samples={len(train_loader.dataset)}; "
        f"batches/epoch={selected_batches} (available={available_batches}); "
        f"validation samples={len(validation_loader.dataset)}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    TokenizerStorage.save(source_tokenizer, output_dir / "source.json")
    TokenizerStorage.save(target_tokenizer, output_dir / "target.json")

    epochs_without_improvement = 0
    for epoch in trange(start_epoch, epochs, desc="Training"):
        if (
            not full_data
            and resample_every > 0
            and epoch > 0
            and epoch % resample_every == 0
        ):
            train_loader = make_smoke_data(
                train_source,
                train_target,
                samples,
                batch_size,
                source_tokenizer,
                target_tokenizer,
                seed=42 + epoch,
            )
            print(f"Resampled smoke training subset for epoch {epoch + 1}; tokenizer unchanged.")

        epoch_loader = (
            train_loader
            if batches_per_epoch is None
            else LimitedBatches(train_loader, batches_per_epoch)
        )
        train_loss = trainer.train_one_epoch(epoch_loader)
        validation_bleu = evaluate_bleu_score(
            model, validation_loader, target_tokenizer, device
        )
        print(
            f"epoch {epoch + 1}/{epochs} - train loss: {train_loss:.4f}; "
            f"validation BLEU: {validation_bleu * 100:.2f}"
        )

        if validation_bleu > best_bleu:
            best_bleu = validation_bleu
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            best_model_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            trainer.save_checkpoint(
                str(output_dir / "best.pt"),
                cur_epoch=best_epoch,
                train_loss=train_loss,
                val_bleu=best_bleu,
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping after {epoch + 1} epochs; validation BLEU did not "
            f"improve for {patience} consecutive epochs."
            )
            break

    if best_model_state is None:
        raise RuntimeError("Training finished without producing a best model checkpoint.")
    model.load_state_dict(best_model_state)
    print(f"Best epoch: {best_epoch}; best validation BLEU: {best_bleu * 100:.2f}")
    trainer.save_model_safetensors(str(output_dir / "model.safetensors"))


if __name__ == "__main__":
    IWSLT_PATH = Path("data/processed/IWSLT")
    PHOMT_PATH = Path("data/processed/PhoMT")

    main(
        train_data_dir=IWSLT_PATH,
        val_data_dir=IWSLT_PATH,
        epochs=10,
        patience=10,
        samples=100_000,
        batch_size=16,
        resample_every=0,
        batches_per_epoch=256,
        full_data=True,
        output_dir=Path("checkpoints/transformer-smoke"),
        resume_checkpoint=None,
    )
