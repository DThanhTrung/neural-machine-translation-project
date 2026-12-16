"""Compare greedy decode limits on PhoMT dev and score the winner on test."""

import argparse
import json
from hashlib import file_digest
from pathlib import Path

import torch

from src.evaluation import calculate_bleu
from src.training.lstm_checkpoint import LSTMCheckpoint

from .train_lstm import _create_loader


def score_limits(model, loader, tokenizer, device, limits):
    """Score greedy prefixes against original target tokens at each limit."""
    predictions = {limit: [] for limit in limits}
    without_eos = dict.fromkeys(limits, 0)
    long_references = dict.fromkeys(limits, 0)
    references = []
    max_length = max(limits)
    model.eval()

    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            ids, _ = model.generate(batch["src"].to(device), max_len=max_length)
            for row, reference in zip(ids.tolist(), batch["tgt_tokens"], strict=True):
                references.append(reference)
                for limit in limits:
                    prefix = row[:limit]
                    without_eos[limit] += len(prefix) == limit and tokenizer.eos_id not in prefix
                    long_references[limit] += len(reference) > limit
                    predictions[limit].append(tokenizer.decode_tokens(prefix))
            if batch_index % 1000 == 0:
                print(f"Decoded {len(references):,}/{len(loader.dataset):,} pairs.", flush=True)

    return {
        limit: {
            "bleu": calculate_bleu(predictions[limit], references),
            "pairs": len(references),
            "hit_limit_without_eos": without_eos[limit],
            "reference_tokens_over_limit": long_references[limit],
        }
        for limit in limits
    }


def verify_eval_data(data_dir, progress):
    """Verify that both splits match the corpus used by the original run."""
    for split in ("dev", "test"):
        for language in ("en", "vi"):
            name = f"{split}/{split}.{language}.txt"
            with (data_dir / name).open("rb") as source:
                checksum = file_digest(source, "sha256").hexdigest()
            if checksum != progress["data_sha256"][name]:
                raise ValueError(f"Normalized PhoMT data does not match checkpoint: {name}.")


def write_results(path, results):
    payload = json.dumps(results, indent=2)
    path.write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device(args.device)
    checkpoint = LSTMCheckpoint.load(args.checkpoint, device)
    model = checkpoint.model
    source, target = checkpoint.source_tokenizer, checkpoint.target_tokenizer
    progress = checkpoint.training_progress
    if not progress or not progress["total_batches"] or progress["next_batch"] != progress["total_batches"]:
        parser.error("Use the PhoMT checkpoint with a completed train epoch.")
    verify_eval_data(args.data_dir, progress)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    limits = (60, 100)
    dev = _create_loader(args.data_dir, "dev", source, target, 1, progress["seed"], None)
    print(f"Comparing greedy limits {limits} on all {len(dev.dataset):,} dev pairs.", flush=True)
    dev_scores = score_limits(model, dev, target, device, limits)
    selected = max(limits, key=lambda limit: dev_scores[limit]["bleu"])
    results = {
        "epoch": checkpoint.epoch,
        "bleu_reference": "original_target_tokens",
        "bleu_scale": "0-1",
        "decoding": "greedy",
        "dev": dev_scores,
        "dev_delta_bleu_points_100_minus_60": 100 * (dev_scores[100]["bleu"] - dev_scores[60]["bleu"]),
        "selected_max_decode_length": selected,
    }
    write_results(args.run_dir / "decode_length_dev.json", results)

    test = _create_loader(args.data_dir, "test", source, target, 1, progress["seed"], None)
    print(f"Evaluating the selected limit {selected} on all {len(test.dataset):,} test pairs.", flush=True)
    results["test"] = score_limits(model, test, target, device, (selected,))[selected]
    write_results(args.run_dir / "decode_length_results.json", results)


if __name__ == "__main__":
    main()
