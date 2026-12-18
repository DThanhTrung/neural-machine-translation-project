"""Train exactly one shuffled PhoMT epoch across time-limited sessions."""

import argparse
import json
import math
from hashlib import file_digest, sha256
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset

from src import DEFAULT_SEED
from src.data import TokenizerStorage
from src.models import LSTMConfig, Seq2SeqLSTM
from src.training import Trainer
from src.training.lstm_checkpoint import LSTMCheckpoint

from .train_lstm import _create_loader
from .utils import evaluate_bleu_score


def corpus_hashes(data_dir):
    hashes = {}
    for split in ("train", "dev", "test"):
        for language in ("en", "vi"):
            name = f"{split}/{split}.{language}.txt"
            with (data_dir / name).open("rb") as source:
                hashes[name] = file_digest(source, "sha256").hexdigest()
    return hashes


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def new_model(args, source, target, device):
    config = LSTMConfig(
        src_vocab_size=len(source), tgt_vocab_size=len(target), src_pad_id=source.pad_id,
        tgt_pad_id=target.pad_id, bos_id=target.bos_id, eos_id=target.eos_id,
        mask_id=target.mask_id, embedding_dim=args.hidden_dim, hidden_dim=args.hidden_dim,
        num_layers=1, dropout=0.1, max_decode_length=60,
    )
    return Seq2SeqLSTM(config).to(device)


def save_progress(run_dir, trainer, source, target, progress):
    rng = {"cpu": torch.get_rng_state()}
    if trainer.device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(trainer.device)
    path = run_dir / "last.pt"
    temporary = run_dir / ".last.pt.tmp"
    try:
        LSTMCheckpoint.save(
            temporary, trainer.model, source, target, optimizer=trainer.optimizer,
            epoch=int(progress["next_batch"] == progress["total_batches"]),
            training_progress={**progress, "rng": rng},
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    write_json(run_dir / "progress.json", progress)


def run_training(args, trainer, source, target, progress, writer):
    loader = _create_loader(args.data_dir, "train", source, target, args.batch_size, args.seed, None)
    total_batches = math.ceil(len(loader.dataset) / args.batch_size)
    if progress["total_batches"] not in (None, total_batches):
        raise ValueError("Number of batches changed since the previous session.")
    progress.update(total_batches=total_batches, train_pairs=len(loader.dataset))
    order = torch.randperm(len(loader.dataset), generator=torch.Generator().manual_seed(args.seed))
    order_sha256 = sha256(order.numpy().tobytes()).hexdigest()
    if progress.get("order_sha256", order_sha256) != order_sha256:
        raise ValueError("Shuffled order changed since the previous session. Use the same PyTorch environment.")
    progress["order_sha256"] = order_sha256
    # DataLoader construction and iteration must not consume the model's dropout RNG.
    loader_rng = torch.Generator().manual_seed(args.seed)
    deadline = perf_counter() + args.session_seconds
    initial_batch = progress["next_batch"]
    while progress["next_batch"] < total_batches and perf_counter() < deadline:
        first = progress["next_batch"]
        end = min(total_batches, first + args.checkpoint_batches)
        if args.max_batches is not None:
            end = min(end, initial_batch + args.max_batches)
        indices = order[first * args.batch_size : end * args.batch_size].tolist()
        segment = DataLoader(Subset(loader.dataset, indices), batch_size=args.batch_size,
                             collate_fn=loader.collate_fn, generator=loader_rng)
        print(f"Starting batches {first + 1:,}–{end:,} of {total_batches:,}.", flush=True)
        started = perf_counter()
        done = trainer.train_segment(segment, deadline=deadline, log_every=args.log_every)
        if not done.batches:
            break
        progress["next_batch"] += done.batches
        progress["loss_sum"] += done.loss_sum
        progress["tokens"] += done.tokens
        progress["training_seconds"] += perf_counter() - started
        progress["mean_train_loss"] = progress["loss_sum"] / progress["tokens"]
        print(f"Completed {progress['next_batch']:,}/{total_batches:,} total batches. Saving checkpoint.", flush=True)
        save_progress(args.run_dir, trainer, source, target, progress)
        if writer is not None:
            writer.add_scalar("loss/train_segment", done.mean_loss, progress["next_batch"])
            writer.flush()
        if args.max_batches is not None and progress["next_batch"] >= initial_batch + args.max_batches:
            break
    if progress["next_batch"] == initial_batch:
        raise RuntimeError("Session ended before any batch completed. The previous checkpoint is still valid.")
    print(json.dumps(progress), flush=True)


def run_evaluation(args, trainer, source, target, progress, writer):
    results = {"epoch": 1, "train_pairs": progress["train_pairs"],
               "train_loss": progress["mean_train_loss"], "bleu_reference": "original_target_tokens",
               "bleu_scale": "0-1", "training_seconds": progress["training_seconds"],
               "eval_pairs": {}}
    for split in ("dev", "test"):
        loader = _create_loader(args.data_dir, split, source, target, args.eval_batch_size, args.seed, None)
        print(f"Evaluating all {len(loader.dataset):,} {split} pairs.", flush=True)
        results["eval_pairs"][split] = len(loader.dataset)
        results[f"{split}_loss"] = trainer.evaluate(loader)
        results[f"{split}_bleu"] = evaluate_bleu_score(trainer.model, loader, target, trainer.device)
        if writer is not None:
            writer.add_scalar(f"loss/{split}", results[f"{split}_loss"], 1)
            writer.add_scalar(f"bleu/{split}", 100 * results[f"{split}_bleu"], 1)
    write_json(args.run_dir / "results.json", results)
    print(json.dumps(results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--tensorboard", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--checkpoint-batches", type=int, default=2500)
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--session-seconds", type=float, default=8 * 3600)
    parser.add_argument("--max-batches", type=int, help="Optional bound for testing a short session.")
    args = parser.parse_args()
    positive = (args.batch_size, args.eval_batch_size, args.hidden_dim, args.checkpoint_batches, args.session_seconds)
    if min(positive) <= 0 or args.log_every < 0 or (args.max_batches is not None and args.max_batches < 1):
        parser.error("Batch sizes, dimensions and time budget must be positive; log interval may be zero.")
    if (args.resume is None) == (args.tokenizer_dir is None) or (args.evaluate and args.resume is None):
        parser.error("Supply either --tokenizer-dir for the first session or --resume; evaluation requires --resume.")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    metadata = {"version": 1, "data_sha256": corpus_hashes(args.data_dir),
                "seed": args.seed, "batch_size": args.batch_size}
    optimizer_state = rng = None
    if args.resume is not None:
        saved = LSTMCheckpoint.load(args.resume, device)
        model, source, target = saved.model, saved.source_tokenizer, saved.target_tokenizer
        optimizer_state, progress = saved.optimizer_state, saved.training_progress
        if not optimizer_state or not progress or any(progress.get(k) != v for k, v in metadata.items()):
            parser.error("Checkpoint does not match the prepared corpus, batch size or seed.")
        rng = progress.pop("rng")
    else:
        source, target = [TokenizerStorage.load(args.tokenizer_dir / f"{tag}.json") for tag in ("source", "target")]
        model = new_model(args, source, target, device)
        progress = {**metadata, "next_batch": 0, "total_batches": None, "loss_sum": 0.0,
                    "tokens": 0, "training_seconds": 0.0}
    completed = progress["next_batch"] == progress["total_batches"]
    if args.evaluate != completed:
        parser.error("Evaluate only after the full epoch is complete; use --evaluate on a completed checkpoint.")
    optimizer = None
    if not args.evaluate:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)
            torch.set_rng_state(rng["cpu"])
            if device.type == "cuda" and "cuda" in rng:
                torch.cuda.set_rng_state(rng["cuda"], device)
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(ignore_index=target.pad_id), device)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    if any((args.run_dir / name).exists() for name in ("last.pt", "progress.json", "results.json")):
        parser.error("Choose a new --run-dir to keep the previous session outputs.")
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(str(args.run_dir / "tensorboard"))
    try:
        if args.evaluate:
            run_evaluation(args, trainer, source, target, progress, writer)
        else:
            run_training(args, trainer, source, target, progress, writer)
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
