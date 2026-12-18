"""Train/evaluate LSTM using the existing tokenizer, loader, Trainer and BLEU API."""

import argparse
import json
import random
import shutil
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.data import TokenizerStorage, create_dataloader
from src.models import LSTMConfig, Seq2SeqLSTM
from src.training import Trainer
from src.training.trainer import BatchProgress
from src.data.bucketing import bucket_training_loader
from src.training.lstm_checkpoint import LSTMCheckpoint

from .utils import evaluate_bleu_score


def _create_loader(data_dir, split, source_tokenizer, target_tokenizer, batch_size, seed, limit):
    loader = create_dataloader(
        data_dir / split / f"{split}.en.txt", data_dir / split / f"{split}.vi.txt",
        source_tokenizer, target_tokenizer, batch_size=batch_size, shuffle=split == "train", seed=seed,
        return_tokens=split != "train",
    )
    if limit is None:
        return loader
    if limit < 1:
        raise ValueError("Sample limits must be positive.")
    return DataLoader(
        Subset(loader.dataset, range(min(limit, len(loader.dataset)))),
        batch_size=batch_size, shuffle=split == "train", collate_fn=loader.collate_fn,
        generator=torch.Generator().manual_seed(seed),
    )


def _dev_record(trainer, loader, target, epoch, *, train_loss=None):
    dev_loss = trainer.evaluate(loader)
    dev_bleu = evaluate_bleu_score(trainer.model, loader, target, trainer.device)
    return {
        "epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss, "dev_bleu": dev_bleu,
        "phase": "resume_baseline" if train_loss is None else "train",
    }


def _selection_score(record, select_by):
    if select_by == "dev_bleu":
        return record["dev_bleu"], -record["dev_loss"]
    return (-record["dev_loss"],)


def _log_record(history, record, writer, learning_rate):
    history.write(json.dumps(record) + "\n")
    history.flush()
    print(record, flush=True)
    if writer is not None:
        epoch = record["epoch"]
        if record["train_loss"] is not None:
            writer.add_scalar("loss/train", record["train_loss"], epoch)
            writer.add_scalar("time/epoch_seconds", record["epoch_seconds"], epoch)
        writer.add_scalar("loss/dev", record["dev_loss"], epoch)
        writer.add_scalar("bleu/dev", record["dev_bleu"] * 100, epoch)
        writer.add_scalar("lr", learning_rate, epoch)
        writer.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lstm_config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("artifacts/tokenizers"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/lstm"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resume", type=Path, help="Continue from the saved batch or epoch.")
    parser.add_argument("--select-by", choices=("dev_loss", "dev_bleu"), default="dev_loss")
    parser.add_argument("--save-every", type=int, default=1000, help="Checkpoint interval in batches (0 disables).")
    parser.add_argument("--multi-gpu", action="store_true", help="Use DataParallel with multiple CUDA devices.")
    parser.add_argument("--log-every", type=int, default=0, help="Print progress every N training batches.")
    parser.add_argument("--skip-test", action="store_true", help="Reserve test for scripts.compare_models.")
    parser.add_argument("--tensorboard", action="store_true", help="Save TensorBoard events under the run directory.")
    parser.add_argument("--epochs", type=int, help="Total epoch number to reach, including saved epochs.")
    for name in ("batch-size", "embedding-dim", "hidden-dim", "max-decode-length",
                 "train-limit", "eval-limit"):
        parser.add_argument(f"--{name}", type=int)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    if args.save_every < 0:
        parser.error("--save-every must be nonnegative.")
    if args.log_every < 0:
        parser.error("--log-every must be nonnegative.")
    if args.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as exc:
            parser.error(f"--tensorboard requires the TensorBoard dependency: {exc}")
    torch.set_num_threads(args.threads)
    settings = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_settings, training = settings["model"].copy(), settings["training"].copy()
    for name in ("embedding_dim", "hidden_dim", "max_decode_length"):
        if getattr(args, name) is not None:
            model_settings[name] = getattr(args, name)
    for name in ("epochs", "batch_size"):
        if getattr(args, name) is not None:
            training[name] = getattr(args, name)
    if training["epochs"] < 1 or training["batch_size"] < 1:
        parser.error("epochs and batch_size must be positive.")
    random.seed(training["seed"])
    torch.manual_seed(training["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)

    resumed_epoch = 0
    resume = None
    state = None
    if args.resume is not None:
        output_files = ("last.pt", "best.pt", "history.jsonl", "run_config.json", "results.json")
        if any((args.run_dir / name).exists() for name in output_files):
            parser.error("--resume requires a new --run-dir to preserve prior results.")
        resume = LSTMCheckpoint.load(args.resume, device)
        if resume.training_progress and "batch_progress" in resume.training_progress:
            state = resume.training_progress
        if resume.optimizer_state is None or (not state and resume.epoch < 1):
            parser.error("--resume requires a checkpoint with an optimizer and a completed epoch.")
        resumed_epoch = resume.epoch
        if training["epochs"] <= resumed_epoch:
            parser.error(f"--epochs must exceed the saved epoch ({resumed_epoch}).")
        model = resume.model
        source, target = resume.source_tokenizer, resume.target_tokenizer
        for name in ("embedding_dim", "hidden_dim"):
            if getattr(args, name) not in (None, getattr(model.config, name)):
                parser.error(f"Cannot change {name} when using --resume.")
        if args.max_decode_length is not None:
            model.config = replace(model.config, max_decode_length=args.max_decode_length)
    else:
        source = TokenizerStorage.load(args.tokenizer_dir / "source.json")
        target = TokenizerStorage.load(args.tokenizer_dir / "target.json")
        config = LSTMConfig(
            src_vocab_size=len(source), tgt_vocab_size=len(target), src_pad_id=source.pad_id,
            tgt_pad_id=target.pad_id, bos_id=target.bos_id, eos_id=target.eos_id,
            mask_id=target.mask_id, **model_settings,
        )
        model = Seq2SeqLSTM(config).to(device)
    loaders = {
        split: _create_loader(args.data_dir, split, source, target, training["batch_size"],
                              training["seed"] + (resumed_epoch if split == "train" else 0),
                              args.train_limit if split == "train" else args.eval_limit)
        for split in ("train", "dev", "test") if split != "test" or not args.skip_test
    }
    loaders["train"] = bucket_training_loader(loaders["train"], training["seed"])
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    if resume is not None:
        optimizer.load_state_dict(resume.optimizer_state)
        group = optimizer.param_groups[0]
        training.update(learning_rate=group["lr"], weight_decay=group["weight_decay"])
        del resume
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(ignore_index=target.pad_id),
                      device, training["clip_grad_norm"], amp=True, multi_gpu=args.multi_gpu)
    layout = (training["seed"], training["batch_size"], len(loaders["train"].dataset), args.select_by)
    if state and state["layout"] != layout:
        parser.error("Use the same data, batch size, seed and selection metric to resume.")
    progress = trainer.restore_progress(state) if state else BatchProgress(0., 0, 0)
    training.update(precision=str(trainer.amp_dtype or torch.float32), bucketed=True, save_every=args.save_every)
    print(f"Training precision: {training['precision']}; bucketed=True")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    run_settings = {
        "model": asdict(model.config), "training": training,
        "data_dir": str(args.data_dir), "device": str(device),
        "train_limit": args.train_limit, "eval_limit": args.eval_limit,
        "resume_from": str(args.resume) if args.resume is not None else None,
        "resumed_epoch": resumed_epoch, "select_by": args.select_by,
        "bleu_reference": "original_target_tokens",
        "tensorboard_dir": str(args.run_dir / "tensorboard") if args.tensorboard else None,
        "samples": {split: len(loader.dataset) for split, loader in loaders.items()},
    }
    (args.run_dir / "run_config.json").write_text(json.dumps(run_settings, indent=2) + "\n", encoding="utf-8")
    print(f"Device: {device}; samples: {run_settings['samples']}", flush=True)
    if args.select_by == "dev_bleu" and args.eval_limit is not None:
        print("Pilot only: dev BLEU checkpoint selection uses a limited evaluation set.", flush=True)
    best_score = None
    def save_last(completed, current):
        temporary = args.run_dir / "last.pt.tmp"
        LSTMCheckpoint.save(temporary, model, source, target, optimizer=optimizer, epoch=completed,
                            training_progress={**trainer.progress_state(current), "layout": layout,
                                               "best_score": best_score})
        temporary.replace(args.run_dir / "last.pt")

    with ExitStack() as logs:
        history = logs.enter_context((args.run_dir / "history.jsonl").open("w", encoding="utf-8"))
        writer = None
        if args.tensorboard:
            writer = logs.enter_context(SummaryWriter(log_dir=str(args.run_dir / "tensorboard")))
        if state:
            best_score = state["best_score"]
            if best_score is not None:
                shutil.copyfile(args.resume.with_name("best.pt"), args.run_dir / "best.pt")
        elif args.resume is not None:
            print(f"Evaluating resumed epoch {resumed_epoch} on dev before training.", flush=True)
            baseline = _dev_record(trainer, loaders["dev"], target, resumed_epoch)
            _log_record(history, baseline, writer, optimizer.param_groups[0]["lr"])
            best_score = _selection_score(baseline, args.select_by)
            LSTMCheckpoint.save(args.run_dir / "best.pt", model, source, target,
                                optimizer=optimizer, epoch=resumed_epoch)
        for epoch in range(resumed_epoch + 1, training["epochs"] + 1):
            started = perf_counter()
            print(f"Training epoch {epoch}/{training['epochs']}", flush=True)
            loaders["train"].batch_sampler.set_epoch(epoch - 1, progress.batches)
            train_loss = trainer.train_one_epoch(
                loaders["train"], log_every=args.log_every, initial=progress,
                save_every=args.save_every, on_save=lambda current: save_last(epoch - 1, current),
            )
            progress = BatchProgress(0., 0, 0)
            print(f"Evaluating epoch {epoch} on dev.", flush=True)
            record = _dev_record(trainer, loaders["dev"], target, epoch, train_loss=train_loss)
            record["epoch_seconds"] = round(perf_counter() - started, 2)
            _log_record(history, record, writer, optimizer.param_groups[0]["lr"])
            score = _selection_score(record, args.select_by)
            if best_score is None or score > best_score:
                best_score = score
                LSTMCheckpoint.save(args.run_dir / "best.pt", model, source, target,
                                    optimizer=optimizer, epoch=epoch)
            save_last(epoch, progress)
        if args.skip_test:
            return
        # Test only after model selection; test never selects an epoch or builds vocab.
        best = LSTMCheckpoint.load(args.run_dir / "best.pt", device)
        print(f"Evaluating selected epoch {best.epoch} on test.", flush=True)
        trainer.model = trainer.forward_model = best.model
        results = {
            "selected_epoch": best.epoch, "test_loss": trainer.evaluate(loaders["test"]),
            "test_bleu": evaluate_bleu_score(best.model, loaders["test"], target, device),
            "bleu_scale": "0-1 (project BLEU)", "bleu_reference": "original_target_tokens",
            "selected_by": args.select_by,
            "limited_run": args.train_limit is not None or args.eval_limit is not None,
        }
        (args.run_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        if writer is not None:
            writer.add_scalar("loss/test", results["test_loss"], best.epoch)
            writer.add_scalar("bleu/test", results["test_bleu"] * 100, best.epoch)
        print(results, flush=True)


if __name__ == "__main__":
    main()
