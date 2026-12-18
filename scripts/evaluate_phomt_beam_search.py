"""Compare greedy and beam search with a fixed PhoMT LSTM checkpoint."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader, Subset

from src import DEFAULT_SEED
from src.evaluation import calculate_bleu
from src.training.lstm_checkpoint import LSTMCheckpoint

from .train_lstm import _create_loader


@torch.inference_mode()
def score_configuration(checkpoint, loader, device, width, max_len):
    predictions, references = [], []
    started = perf_counter()
    for batch_index, batch in enumerate(loader, 1):
        src = batch["src"].to(device)
        if width == 1:
            ids = checkpoint.model.generate(src, max_len=max_len)[0][0]
        else:
            ids = checkpoint.model.generate_beam(src, width, max_len=max_len)
        predictions.append(checkpoint.target_tokenizer.decode_tokens(ids))
        references.append(batch["tgt_tokens"][0])
        if batch_index % 250 == 0:
            print(f"Beam {width}: {batch_index:,}/{len(loader.dataset):,} pairs.", flush=True)
    return {
        "bleu": calculate_bleu(predictions, references),
        "pairs": len(references),
        "mean_translation_length": sum(map(len, predictions)) / len(predictions),
        "seconds": round(perf_counter() - started, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dev-pairs", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--full-eval", action="store_true", help="Compare on full dev and test the winner.")
    args = parser.parse_args()
    if args.dev_pairs < 1:
        parser.error("--dev-pairs must be positive.")

    torch.set_num_threads(2)
    device = torch.device(args.device)
    saved = LSTMCheckpoint.load(args.checkpoint, device)
    saved.optimizer_state = None
    source, target = saved.source_tokenizer, saved.target_tokenizer
    dev = _create_loader(args.data_dir, "dev", source, target, 1, args.seed, None)
    if not args.full_eval:
        rng = torch.Generator().manual_seed(args.seed)
        indices = torch.randperm(len(dev.dataset), generator=rng)[:args.dev_pairs].sort().values.tolist()
        dev = DataLoader(Subset(dev.dataset, indices), batch_size=1, collate_fn=dev.collate_fn)
    widths = (1, 3, 5)
    max_len = 100
    results = {
        "checkpoint": str(args.checkpoint),
        "epoch": saved.epoch,
        "full_eval": args.full_eval,
        "dev_sample_seed": None if args.full_eval else args.seed,
        "max_decode_length": max_len,
        "beam_length_penalty": 0.6,
        "bleu_reference": "original_target_tokens",
        "bleu_scale": "0-1",
        "dev": {},
    }
    args.run_dir.mkdir(parents=True, exist_ok=True)
    for width in widths:
        print(f"Evaluating beam {width} on {len(dev.dataset):,} dev pairs.", flush=True)
        results["dev"][width] = score_configuration(saved, dev, device, width, max_len)
    winner = max(widths, key=lambda width: results["dev"][width]["bleu"])
    results["selected_beam_size"] = winner
    scores = results["dev"]
    results["dev_gain_over_greedy_bleu_points"] = 100 * (scores[winner]["bleu"] - scores[1]["bleu"])
    if args.full_eval:
        test = _create_loader(args.data_dir, "test", source, target, 1, args.seed, None)
        print(f"Evaluating selected beam {winner} on {len(test.dataset):,} test pairs.", flush=True)
        results["test"] = score_configuration(saved, test, device, winner, max_len)
    payload = json.dumps(results, indent=2)
    (args.run_dir / "beam_search_results.json").write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


if __name__ == "__main__":
    main()
