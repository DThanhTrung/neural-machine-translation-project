"""Measure scratch LSTM training for a fixed number of PhoMT batches per epoch."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset

from src import DEFAULT_SEED
from src.data import TokenizerStorage, create_dataloader
from src.training import Trainer
from src.training.lstm_checkpoint import LSTMCheckpoint

from .train_phomt_segments import new_model


def epoch_indices(order, epoch, pairs_per_epoch):
    """Take the next window of a shuffled pool, wrapping after a full pass."""
    first = (epoch - 1) * pairs_per_epoch % len(order)
    end = first + pairs_per_epoch
    if end > len(order):
        return order[first:].tolist() + order[:end - len(order)].tolist()
    return order[first:end].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batches-per-epoch", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.epochs, args.batches_per_epoch, args.batch_size, args.hidden_dim) < 1:
        parser.error("Epochs, batch settings and hidden size must be positive.")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    source, target = (
        TokenizerStorage.load(args.tokenizer_dir / f"{name}.json")
        for name in ("source", "target")
    )
    train_dir = args.data_dir / "train"
    loader = create_dataloader(
        train_dir / "train.en.txt", train_dir / "train.vi.txt", source, target,
        batch_size=args.batch_size,
    )
    pool_size = len(loader.dataset)
    pairs_per_epoch = args.batch_size * args.batches_per_epoch
    if pool_size < pairs_per_epoch:
        parser.error(f"Need at least {pairs_per_epoch} train pairs, got {pool_size}.")
    order = torch.randperm(pool_size, generator=torch.Generator().manual_seed(args.seed))

    model = new_model(args, source, target, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(ignore_index=target.pad_id), device)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "train_pairs_in_pool": pool_size,
        "batch_size": args.batch_size,
        "batches_per_epoch": args.batches_per_epoch,
        "pairs_per_epoch": pairs_per_epoch,
        "source_vocab_size": len(source),
        "target_vocab_size": len(target),
        "hidden_dim": args.hidden_dim,
        "seed": args.seed,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "epochs": [],
    }
    print(json.dumps(results), flush=True)
    for epoch in range(1, args.epochs + 1):
        indices = epoch_indices(order, epoch, pairs_per_epoch)
        batches = DataLoader(Subset(loader.dataset, indices), batch_size=args.batch_size,
                             collate_fn=loader.collate_fn, generator=loader.generator)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        print(f"Training epoch {epoch}/{args.epochs} for {len(batches):,} batches.", flush=True)
        started = perf_counter()
        progress = trainer.train_segment(batches, log_every=max(1, len(batches) // 8))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = perf_counter() - started
        record = {
            "epoch": epoch,
            "train_batches": progress.batches,
            "train_pairs": progress.batches * args.batch_size,
            "train_loss": progress.mean_loss,
            "train_seconds": round(seconds, 2),
            "train_pairs_per_second": round(pairs_per_epoch / seconds, 2),
            "train_finished_in_three_minutes": seconds <= 180,
        }
        if device.type == "cuda":
            record["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
            record["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 2**20, 1)
        results["epochs"].append(record)
        results["train_pair_visits"] = epoch * pairs_per_epoch
        results["distinct_train_rows_seen"] = min(pool_size, results["train_pair_visits"])
        pending_checkpoint = args.run_dir / ".last.pt.tmp"
        LSTMCheckpoint.save(pending_checkpoint, model, source, target, optimizer=optimizer, epoch=epoch)
        pending_checkpoint.replace(args.run_dir / "last.pt")
        (args.run_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2) + "\n",
                                                           encoding="utf-8")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
