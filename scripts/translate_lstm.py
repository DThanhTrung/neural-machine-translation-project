"""Translate an English sentence with an LSTM checkpoint and optionally save attention."""

import argparse
import json
import sys
from pathlib import Path

import torch

from src.inference import LSTMTranslator
from src.preprocessing.normalize_data import normalize_english_text
from src.training.lstm_checkpoint import LSTMCheckpoint


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sentence", required=True)
    parser.add_argument("--max-len", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--attention-output", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive.")
    torch.set_num_threads(args.threads)
    loaded = LSTMCheckpoint.load(args.checkpoint, args.device)
    translator = LSTMTranslator(loaded.model, loaded.source_tokenizer, loaded.target_tokenizer,
                                normalizer=normalize_english_text)
    ids, attention = translator.generate_with_attention(args.sentence, args.max_len)
    print(json.dumps({"ids": ids, "translation": loaded.target_tokenizer.decode(ids)}, ensure_ascii=False))
    if args.attention_output:
        from src.evaluation import visualize_attention_matrix

        source_tokens = loaded.source_tokenizer.tokenize(normalize_english_text(args.sentence))
        target_tokens = loaded.target_tokenizer.decode_tokens(ids)
        # Generation forbids BOS/PAD/MASK before EOS; remove the EOS attention row.
        if not target_tokens:
            parser.error("Model generated no content tokens; no attention plot can be drawn.")
        figure, _ = visualize_attention_matrix(source_tokens, target_tokens,
                                                attention[:len(target_tokens), :len(source_tokens)])
        args.attention_output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(args.attention_output, bbox_inches="tight")


if __name__ == "__main__":
    main()
