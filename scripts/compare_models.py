"""Compare LSTM and Transformer on the same test pairs or translate one sentence."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from src.data import TokenizerStorage, create_dataloader
from src.evaluation import visualize_attention_matrix
from src.models import Transformers
from src.preprocessing.normalize_data import normalize_english_text
from src.training import Trainer
from src.training.lstm_checkpoint import LSTMCheckpoint

from .evaluate_phomt_beam_search import score_configuration
from .utils import evaluate_bleu_score


def load_transformer(folder, device):
    meta = json.loads((folder / "training_history.json").read_text(encoding="utf-8"))["metadata"]
    dims = meta["model_dimensions"]
    source = TokenizerStorage.load(folder / "source.json")
    target = TokenizerStorage.load(folder / "target.json")
    model = Transformers(
        input_dim=dims["input_dim"], attention_hidden_dim=dims["attention_hidden_dim"],
        ffn_hidden_dim=dims["ffn_hidden_dim"], num_layers=dims["num_layers"],
        num_heads=dims.get("num_heads", 1), dropout_p=dims["dropout"], max_len=dims["max_len"],
        src_pad_id=source.pad_id, tgt_pad_id=target.pad_id,
        src_vocab_size=len(source), tgt_vocab_size=len(target),
    )
    Trainer.load_model_safetensors(model, folder / "model.safetensors", device)
    return model, source, target, meta


@torch.inference_mode()
def translate(name, model, source, target, sentence, max_tokens, output):
    text = normalize_english_text(sentence)
    src = torch.tensor([source.encode(text)], device=next(model.parameters()).device)
    if isinstance(model, Transformers):
        if src.size(1) > model.max_len:
            raise ValueError(f"Source exceeds {model.max_len} tokens.")
        ids, maps = model.generate(src, target.bos_id, target.eos_id, num_beams=1,
                                   max_len=max_tokens + 1, return_attentions=True)
        attention = maps["cross_attention"]
        ids = ids[:, 1:]
    else:
        ids, attention = model.generate(src, max_len=max_tokens)

    tokens = ids[0].tolist()
    if target.eos_id in tokens:
        tokens = tokens[:tokens.index(target.eos_id)]
    rows = [i for i, token in enumerate(tokens) if target.decode_tokens([token])]
    labels = target.decode_tokens(tokens)
    print(name, " ".join(labels))
    path = output / f"{name}.png"
    if not rows:
        print(f"{name} generated no content. No attention map for this sentence.")
        return
    figure, _ = visualize_attention_matrix(source.tokenize(text), labels, attention[0, rows],
                                            title=name, cmap="viridis")
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lstm", type=Path, default=Path("artifacts/lstm/best.pt"))
    parser.add_argument("--transformer", type=Path, default=Path("checkpoints/transformer"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/outputs/comparison"))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128, help="Generated tokens excluding BOS.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--beam", action="store_true", help="Also evaluate beam search with width 4.")
    mode.add_argument("--sentence", help="Translate with greedy decoding and save maps instead of scoring.")
    args = parser.parse_args()
    if args.max_tokens < 1 or args.batch_size < 1:
        parser.error("Token limit and batch size must be positive.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lstm = LSTMCheckpoint.load(args.lstm, device)
    lstm.optimizer_state = None
    transformer, source, target, meta = load_transformer(args.transformer, device)
    if (source.vocabulary.tokens != lstm.source_tokenizer.vocabulary.tokens or
            target.vocabulary.tokens != lstm.target_tokenizer.vocabulary.tokens):
        parser.error("Different vocabularies. Use checkpoints trained on the same token mappings.")
    if args.max_tokens + 1 > transformer.max_len:
        parser.error("Token limit including BOS exceeds Transformer capacity.")
    models = {"LSTM": lstm.model, "Transformer": transformer}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.sentence is not None:
        if not normalize_english_text(args.sentence):
            parser.error("Provide a nonempty sentence.")
        for name, model in models.items():
            translate(name, model, source, target, args.sentence, args.max_tokens, args.output_dir)
        return

    test = args.data_dir / "test"
    loader = create_dataloader(test / "test.en.txt", test / "test.vi.txt", source, target,
                               batch_size=args.batch_size, return_tokens=True)
    rows = []
    for width in ([1, 4] if args.beam else [1]):
        for name, model in models.items():
            if model is transformer:
                score = evaluate_bleu_score(
                    model, loader, target, device, max_len=args.max_tokens + 1,
                    generate_kwargs=dict(bos_id=target.bos_id, eos_id=target.eos_id, num_beams=width),
                )
            elif width == 1:
                score = evaluate_bleu_score(model, loader, target, device, max_len=args.max_tokens)
            else:
                single = torch.utils.data.DataLoader(loader.dataset, batch_size=1, collate_fn=loader.collate_fn)
                score = score_configuration(lstm, single, device, width, args.max_tokens)["bleu"]
            row = dict(model=name, epoch=meta["best_bleu_epoch"] if model is transformer else lstm.epoch,
                       parameters=sum(p.numel() for p in model.parameters()), test_pairs=len(loader.dataset),
                       beam_size=width, max_tokens=args.max_tokens, bleu_4=round(100 * score, 4))
            print(row, flush=True)
            rows.append(row)
    with (args.output_dir / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
