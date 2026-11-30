"""Train/evaluate LSTM using the existing tokenizer, loader, Trainer and BLEU API."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.data import TokenizerStorage, create_dataloader
from src.models import LSTMConfig, Seq2SeqLSTM
from src.training import Trainer
from src.training.lstm_checkpoint import LSTMCheckpoint

from .utils import evaluate_bleu_score


def _create_loader(data_dir, split, source_tokenizer, target_tokenizer, batch_size, seed, limit):
    loader = create_dataloader(
        data_dir / split / f"{split}.en.txt", data_dir / split / f"{split}.vi.txt",
        source_tokenizer, target_tokenizer, batch_size=batch_size, shuffle=split == "train", seed=seed,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/lstm_config.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--tokenizer-dir", type=Path, default=Path("artifacts/tokenizers"))
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/lstm"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=1)
    for name in ("epochs", "batch-size", "embedding-dim", "hidden-dim", "max-decode-length",
                 "train-limit", "eval-limit"):
        parser.add_argument(f"--{name}", type=int)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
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

    source = TokenizerStorage.load(args.tokenizer_dir / "source.json")
    target = TokenizerStorage.load(args.tokenizer_dir / "target.json")
    config = LSTMConfig(
        src_vocab_size=len(source), tgt_vocab_size=len(target), src_pad_id=source.pad_id,
        tgt_pad_id=target.pad_id, bos_id=target.bos_id, eos_id=target.eos_id,
        mask_id=target.mask_id, **model_settings,
    )
    loaders = {
        split: _create_loader(args.data_dir, split, source, target, training["batch_size"],
                              training["seed"], args.train_limit if split == "train" else args.eval_limit)
        for split in ("train", "dev", "test")
    }
    model = Seq2SeqLSTM(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"]
    )
    trainer = Trainer(model, optimizer, torch.nn.CrossEntropyLoss(ignore_index=target.pad_id),
                      device, training["clip_grad_norm"])
    args.run_dir.mkdir(parents=True, exist_ok=True)
    run_settings = {
        "model": asdict(config), "training": training,
        "data_dir": str(args.data_dir), "device": str(device),
        "train_limit": args.train_limit, "eval_limit": args.eval_limit,
        "samples": {split: len(loader.dataset) for split, loader in loaders.items()},
    }
    (args.run_dir / "run_config.json").write_text(json.dumps(run_settings, indent=2) + "\n", encoding="utf-8")
    print(f"Device: {device}; samples: {run_settings['samples']}", flush=True)
    best_loss = float("inf")
    with (args.run_dir / "history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, training["epochs"] + 1):
            train_loss = trainer.train_one_epoch(loaders["train"])
            dev_loss = trainer.evaluate(loaders["dev"])
            dev_bleu = evaluate_bleu_score(model, loaders["dev"], target, device)
            record = {"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss,
                      "dev_bleu": dev_bleu}
            history.write(json.dumps(record) + "\n")
            history.flush()
            print(record, flush=True)
            LSTMCheckpoint.save(args.run_dir / "last.pt", model, source, target,
                                optimizer=optimizer, epoch=epoch)
            if dev_loss < best_loss:
                best_loss = dev_loss
                LSTMCheckpoint.save(args.run_dir / "best.pt", model, source, target,
                                    optimizer=optimizer, epoch=epoch)
    # Test only after model selection; test never selects an epoch or builds vocab.
    best = LSTMCheckpoint.load(args.run_dir / "best.pt", device)
    trainer.model = best.model
    results = {
        "selected_epoch": best.epoch, "test_loss": trainer.evaluate(loaders["test"]),
        "test_bleu": evaluate_bleu_score(best.model, loaders["test"], target, device),
        "bleu_scale": "0-1 (existing project BLEU)",
        "limited_run": args.train_limit is not None or args.eval_limit is not None,
    }
    (args.run_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(results, flush=True)


if __name__ == "__main__":
    main()
