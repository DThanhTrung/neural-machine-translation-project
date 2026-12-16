"""Score the final checkpoint from a fixed-size PhoMT training run."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from src.training.lstm_checkpoint import LSTMCheckpoint

from .compare_phomt_decode_lengths import score_limits
from .train_lstm import _create_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-len", type=int, default=100)
    args = parser.parse_args()
    if args.max_len < 1:
        parser.error("--max-len must be positive.")

    torch.set_num_threads(2)
    started = perf_counter()
    device = torch.device(args.device)
    training = json.loads((args.run_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    final_epoch = training["epochs"][-1]["epoch"]
    checkpoint = LSTMCheckpoint.load(args.run_dir / "last.pt", device)
    if checkpoint.epoch != final_epoch:
        raise ValueError("Training summary and checkpoint refer to different epochs.")
    model = checkpoint.model
    source, target = checkpoint.source_tokenizer, checkpoint.target_tokenizer
    del checkpoint

    results = {
        "evaluated_epoch": final_epoch,
        "train_pairs_in_pool": training["train_pairs_in_pool"],
        "distinct_train_rows_seen": training["distinct_train_rows_seen"],
        "train_pair_visits": training["train_pair_visits"],
        "train_seconds": round(sum(epoch["train_seconds"] for epoch in training["epochs"]), 2),
        "decoding": "greedy",
        "max_decode_length": args.max_len,
        "bleu_reference": "original_target_tokens",
        "bleu_scale": "0-1",
        "eval_pairs": {},
    }
    for split in ("dev", "test"):
        loader = _create_loader(args.data_dir, split, source, target, 1, training["seed"], None)
        print(f"Evaluating all {len(loader.dataset):,} {split} pairs.", flush=True)
        scores = score_limits(model, loader, target, device, (args.max_len,))[args.max_len]
        results[f"{split}_bleu"] = scores["bleu"]
        results["eval_pairs"][split] = scores["pairs"]
    results["eval_seconds"] = round(perf_counter() - started, 2)
    payload = json.dumps(results, indent=2)
    (args.run_dir / "results.json").write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
