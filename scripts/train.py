"""Train the Transformer on a small real corpus slice or the full merged split."""

from __future__ import annotations

import argparse
import random
import json
import time
from datetime import datetime, timezone
from itertools import islice, zip_longest
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import trange

from src import DEFAULT_SEED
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
from src.training.trainer import BatchProgress
from src.data.bucketing import bucket_training_loader
from scripts.utils import evaluate_bleu_score


def _warmup_step(optimizer, args, kwargs):
    # GradScaler skips optimizer.step on overflow. Store the counter alongside AdamW state.
    group = optimizer.param_groups[0]
    group["lr_step"] += 1
    ratio = group["lr_step"] / group["warmup_steps"]
    group["lr"] = group["peak_lr"] * min(ratio, ratio ** -0.5)


def configure_warmup(optimizer, warmup_steps, peak_lr, *, resume=False):
    group = optimizer.param_groups[0]
    if resume and (group.get("warmup_steps", 0) != warmup_steps or
                   (warmup_steps and group.get("peak_lr") != peak_lr)):
        raise ValueError("Resume requires the same warmup steps and peak learning rate.")
    if warmup_steps:
        if not resume:
            group.update(lr_step=0, warmup_steps=warmup_steps, peak_lr=peak_lr)
        optimizer.register_step_pre_hook(_warmup_step)


def write_training_history(path: Path, history: dict) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as history_file:
        json.dump(history, history_file, ensure_ascii=False, indent=2)
        history_file.write("\n")
    temporary_path.replace(path)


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
    seed: int | None = DEFAULT_SEED,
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
    seed: int = DEFAULT_SEED,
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
    train_data_dir: Path = Path("data/processed"),
    val_data_dir: Path = Path("data/processed"),
    epochs: int = 1,
    patience: int = 5,
    samples: int = 10,
    resample_every: int = 5,
    batch_size: int = 16,
    batches_per_epoch: int | None = None,
    full_data: bool = True,
    output_dir: Path = Path("checkpoints/transformer-smoke"),
    resume_checkpoint: Path | None = None,
    log_every: int = 0,
    save_every: int = 1000,
    multi_gpu: bool = False,
    d_model: int = 64,
    warmup_steps: int = 0,
    peak_lr: float = 0.0005,
) -> None:
    if warmup_steps < 0 or not 0 < peak_lr < float("inf"):
        raise ValueError("Warmup steps must be nonnegative and peak LR must be positive and finite.")
    if d_model not in (64, 256):
        raise ValueError("Supported Transformer sizes are 64 and 256.")
    if (
        save_every < 0
        or epochs < 1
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
            batch_size=batch_size, shuffle=True, seed=DEFAULT_SEED,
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

    if full_data:
        train_loader = bucket_training_loader(train_loader, DEFAULT_SEED)
    validation_loader = create_dataloader(
        validation_source,
        validation_target,
        source_tokenizer,
        target_tokenizer,
        batch_size=batch_size,
        shuffle=False,
        return_tokens=True,
    )

    torch.manual_seed(DEFAULT_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = None
    num_heads = 8 if d_model == 256 else 4
    if resume_checkpoint is not None:
        checkpoint = torch.load(
            resume_checkpoint,
            map_location="cpu",
            weights_only=True,
        )
        required_keys = {"model_state_dict", "optimizer_state_dict", "cur_epoch"}
        if not required_keys.issubset(checkpoint):
            raise ValueError(
                "Checkpoint must contain model_state_dict, optimizer_state_dict, and cur_epoch."
            )
        # Older training runs used one head with the same projection shapes.
        num_heads = checkpoint.get("num_heads", 1)
        if checkpoint["model_state_dict"]["encoder.embedding.weight"].size(1) != d_model:
            raise ValueError("Use the same --d-model as the saved run.")

    dimensions = dict(
        input_dim=d_model, attention_hidden_dim=d_model,
        ffn_hidden_dim=1024 if d_model == 256 else 128,
        num_layers=4 if d_model == 256 else 5, num_heads=num_heads,
    )
    model = Transformers(
        **dimensions,
        dropout_p=0.1,
        tgt_vocab_size=target_tokenizer.vocab_size,
        max_len=1024,
        src_pad_id=source_tokenizer.pad_id,
        tgt_pad_id=target_tokenizer.pad_id,
        src_vocab_size=source_tokenizer.vocab_size,
    ).to(device)
    initial_lr = peak_lr / warmup_steps if warmup_steps else 3e-4
    optimizer = AdamW(model.parameters(), lr=initial_lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss(ignore_index=target_tokenizer.pad_id)
    trainer = Trainer(model, optimizer, criterion, device, amp=True, multi_gpu=multi_gpu)
    progress = BatchProgress(0., 0, 0)
    layout = (DEFAULT_SEED, batch_size, len(train_loader.dataset), batches_per_epoch, full_data)

    start_epoch = 0
    best_bleu = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_model_state = None
    epochs_without_improvement = 0
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = int(checkpoint["cur_epoch"])
        if start_epoch > epochs:
            raise ValueError("Requested total epochs is below the saved epoch.")
        best_epoch = checkpoint.get("best_epoch", start_epoch)
        best_bleu = checkpoint.get("best_bleu", checkpoint.get("val_bleu"))
        best_bleu = -1.0 if best_bleu is None else float(best_bleu)
        best_model_state = checkpoint.get("best_model_state", checkpoint["model_state_dict"])
        if checkpoint.get("val_loss") is not None:
            best_val_loss = checkpoint.get("best_val_loss", checkpoint["val_loss"])
        if "batch_progress" in checkpoint:
            if checkpoint["layout"] != layout:
                raise ValueError("Use the same data, batch size and seed to resume.")
            progress = trainer.restore_progress(checkpoint)
            epochs_without_improvement = checkpoint["epochs_without_improvement"]
            best_val_loss = checkpoint["best_val_loss"]
        elif "loader_rng" in checkpoint:
            epochs_without_improvement = checkpoint["epochs_without_improvement"]
            train_loader.generator.set_state(checkpoint["loader_rng"])
            torch.set_rng_state(checkpoint["torch_rng"])
            if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
                torch.cuda.set_rng_state(checkpoint["cuda_rng"])
        del checkpoint
        print(
            f"Resumed from {resume_checkpoint} at epoch {start_epoch}; "
            f"best validation BLEU={best_bleu * 100:.2f}"
        )

    configure_warmup(optimizer, warmup_steps, peak_lr, resume=resume_checkpoint is not None)
    if warmup_steps:
        print(f"Warmup + inverse sqrt: steps={warmup_steps}, peak={peak_lr}, "
              f"completed updates={optimizer.param_groups[0]['lr_step']}")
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

    history_path = output_dir / "training_history.json"
    run_started_at = datetime.now(timezone.utc).isoformat()
    history = {"format_version": 1, "metadata": {}, "epochs": []}
    if resume_checkpoint is not None and history_path.is_file():
        with history_path.open(encoding="utf-8") as history_file:
            loaded_history = json.load(history_file)
        if (
            not isinstance(loaded_history, dict)
            or loaded_history.get("format_version") != 1
            or not isinstance(loaded_history.get("metadata"), dict)
            or not isinstance(loaded_history.get("epochs"), list)
        ):
            raise ValueError(f"Invalid training history format: {history_path}")
        history = loaded_history
        history["epochs"] = [
            record
            for record in history["epochs"]
            if int(record.get("epoch", 0)) <= start_epoch
        ]
        if (
            history["epochs"]
            and int(history["epochs"][-1].get("epoch", 0)) == start_epoch
            and history["epochs"][-1].get("best_validation_loss") is not None
        ):
            best_val_loss = float(history["epochs"][-1]["best_validation_loss"])

    elapsed_before_run = (
        float(history["epochs"][-1].get("elapsed_seconds", 0.0))
        if history["epochs"]
        else 0.0
    )
    history["metadata"].pop("finished_at", None)
    history["metadata"].update(
        {
            "created_at": history["metadata"].get("created_at", run_started_at),
            "last_run_started_at": run_started_at,
            "resumed_from": str(resume_checkpoint) if resume_checkpoint else None,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "model": "Transformers",
            "seed": DEFAULT_SEED,
            "precision": str(trainer.amp_dtype or torch.float32),
            "gpu_count": len(trainer.forward_model.device_ids) if isinstance(trainer.forward_model, nn.DataParallel) else int(device.type == "cuda"),
            "bucketed": full_data, "save_every": save_every,
            "model_dimensions": {
                **dimensions,
                "dropout": 0.1,
                "max_len": 1024,
                "source_vocab_size": source_tokenizer.vocab_size,
                "target_vocab_size": target_tokenizer.vocab_size,
            },
            "train_data_dir": str(train_data_dir),
            "validation_data_dir": str(val_data_dir),
            "train_samples": len(train_loader.dataset),
            "validation_samples": len(validation_loader.dataset),
            "batch_size": batch_size,
            "train_batches_per_epoch": selected_batches,
            "validation_batches": len(validation_loader),
            "configured_epochs": epochs,
            "patience": patience,
            "early_stopping_metric": "validation_loss",
            "checkpoint_selection_metric": "validation_bleu",
            "initial_learning_rate": initial_lr,
            "lr_schedule": "warmup_inverse_sqrt" if warmup_steps else "constant",
            "warmup_steps": warmup_steps,
            "peak_lr": peak_lr if warmup_steps else initial_lr,
            "weight_decay": 0.01,
            "gradient_clip_norm": 1.0,
            "train_loss_aggregation": "token-weighted mean",
            "validation_loss_aggregation": "token-weighted mean",
            "bleu_interval_epochs": 1,
            "dev_decoding": "greedy",
            "max_new_tokens": 128,
            "bleu_first_epoch": 1,
        }
    )
    write_training_history(history_path, history)
    history_records_before_run = len(history["epochs"])
    run_started_clock = time.perf_counter()

    def save_last(completed, current, loss, dev_loss=None, dev_bleu=None):
        temporary = output_dir / "last.pt.tmp"
        torch.save({
            **trainer.progress_state(current), "layout": layout,
            "cur_epoch": completed, "num_heads": num_heads, "d_model": d_model,
            "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": loss, "val_loss": dev_loss, "val_bleu": dev_bleu,
            "best_model_state": best_model_state, "best_epoch": best_epoch,
            "best_bleu": best_bleu, "best_val_loss": best_val_loss,
            "epochs_without_improvement": epochs_without_improvement,
        }, temporary)
        temporary.replace(output_dir / "last.pt")

    print(f"Training precision: {trainer.amp_dtype or torch.float32}; bucketed={full_data}; "
          f"GPUs={history['metadata']['gpu_count']}; {dimensions}")
    stopped_early = False
    for epoch in trange(start_epoch, epochs, desc="Training"):
        epoch_started_clock = time.perf_counter()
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
                seed=DEFAULT_SEED + epoch,
            )
            print(f"Resampled smoke training subset for epoch {epoch + 1}; tokenizer unchanged.")

        if full_data:
            train_loader.batch_sampler.set_epoch(epoch, progress.batches)
        offset = progress.batches
        epoch_loader = (
            train_loader
            if batches_per_epoch is None
            else LimitedBatches(train_loader, batches_per_epoch - offset)
        )
        print(f"Epoch {epoch + 1}/{epochs}", flush=True)
        train_loss = trainer.train_one_epoch(
            epoch_loader, log_every=log_every, initial=progress,
            save_every=save_every if full_data else 0,
            on_save=lambda state: save_last(epoch, state, state.mean_loss),
        )
        progress = BatchProgress(0., 0, 0)
        print("Validating loss and greedy BLEU...", flush=True)
        val_loss = trainer.evaluate(validation_loader)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            val_loss_improved = True
        else:
            epochs_without_improvement += 1
            val_loss_improved = False

        bleu_improved = False
        validation_bleu = evaluate_bleu_score(
            model, validation_loader, target_tokenizer, device,
            max_len=129,  # BOS plus 128 generated tokens, matching the LSTM evaluation.
            generate_kwargs={"bos_id": target_tokenizer.bos_id, "eos_id": target_tokenizer.eos_id,
                             "num_beams": 1},
        )
        print(
            f"epoch {epoch + 1}/{epochs} - train loss: {train_loss:.4f}; "
            f"validation loss: {val_loss:.4f}; "
            f"validation BLEU: {validation_bleu * 100:.2f}"
        )

        if validation_bleu > best_bleu:
            best_bleu = validation_bleu
            best_epoch = epoch + 1
            bleu_improved = True
            best_model_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            trainer.save_checkpoint(
                str(output_dir / "best.pt"),
                cur_epoch=best_epoch,
                num_heads=num_heads,
                train_loss=train_loss,
                val_loss=val_loss,
                val_bleu=best_bleu,
            )

        should_stop = epochs_without_improvement >= patience
        history["epochs"].append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "validation_bleu": validation_bleu,
                "bleu_evaluated": validation_bleu is not None,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "train_batches": len(epoch_loader) + offset,
                "validation_batches": len(validation_loader),
                "train_samples": len(train_loader.dataset),
                "validation_samples": len(validation_loader.dataset),
                "epoch_seconds": time.perf_counter() - epoch_started_clock,
                "elapsed_seconds": elapsed_before_run + time.perf_counter() - run_started_clock,
                "validation_loss_improved": val_loss_improved,
                "bleu_improved": bleu_improved,
                "best_validation_loss": best_val_loss,
                "best_validation_bleu": best_bleu if best_bleu >= 0 else None,
                "best_bleu_epoch": best_epoch if best_epoch > 0 else None,
                "epochs_without_validation_loss_improvement": epochs_without_improvement,
                "early_stopped": should_stop,
            }
        )
        history["metadata"]["last_updated_at"] = datetime.now(timezone.utc).isoformat()
        write_training_history(history_path, history)

        save_last(epoch + 1, progress, train_loss, val_loss, validation_bleu)
        print(f"Saved last.pt at epoch {epoch + 1}", flush=True)

        if should_stop:
            print(
                f"Early stopping after {epoch + 1} epochs; validation loss did not "
                f"decrease for {patience} consecutive epochs."
            )
            stopped_early = True
            break

    if best_model_state is None:
        raise RuntimeError("Training finished without producing a best model checkpoint.")
    model.load_state_dict(best_model_state)
    print(f"Best epoch: {best_epoch}; best validation BLEU: {best_bleu * 100:.2f}")
    trainer.save_model_safetensors(str(output_dir / "model.safetensors"))
    history["metadata"].update(
        {
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "epochs_completed_this_run": len(history["epochs"]) - history_records_before_run,
            "stopped_early": stopped_early,
            "best_bleu_epoch": best_epoch,
            "best_validation_bleu": best_bleu if best_bleu >= 0 else None,
            "best_validation_loss": best_val_loss,
        }
    )
    write_training_history(history_path, history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/transformer"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--d-model", type=int, choices=(64, 256), default=64,
                        help="64 for the original model or 256 for 4 layers, 8 heads and FFN 1024.")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Linear warmup then inverse sqrt decay. Zero keeps LR fixed.")
    parser.add_argument("--peak-lr", type=float, default=0.0005, help="Peak learning rate when warmup is enabled.")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-every", type=int, default=1000, help="Checkpoint interval in batches (0 disables).")
    parser.add_argument("--multi-gpu", action="store_true", help="Use DataParallel with multiple CUDA devices.")
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    main(train_data_dir=args.data_dir, val_data_dir=args.data_dir, epochs=args.epochs,
         patience=10, batch_size=args.batch_size, output_dir=args.output_dir,
         resume_checkpoint=args.resume, log_every=args.log_every,
         save_every=args.save_every, multi_gpu=args.multi_gpu, d_model=args.d_model,
         warmup_steps=args.warmup_steps, peak_lr=args.peak_lr)
