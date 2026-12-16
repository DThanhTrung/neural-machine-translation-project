"""Score generated translations against original reference tokens."""

from collections.abc import Mapping

import torch

from src.evaluation import calculate_bleu


def evaluate_bleu_score(model, dataloader, tokenizer, device, max_len=None, *, generate_kwargs=None):
    """Score original target tokens, forwarding any model-specific generation arguments.

    Transformer callers supply ``bos_id`` and ``eos_id`` in ``generate_kwargs``.
    Generation can return an ID tensor or a pair of IDs and attention.
    """
    all_preds = []
    all_refs = []
    generation_args = dict(generate_kwargs or {})
    if max_len is not None:
        generation_args["max_len"] = max_len
    was_training = model.training
    model.eval()

    try:
        with torch.no_grad():
            for batch in dataloader:
                if not isinstance(batch, Mapping) or "tgt_tokens" not in batch:
                    raise ValueError("BLEU requires original tgt_tokens. Set return_tokens=True on the DataLoader.")
                src = batch["src"].to(device)
                generated = model.generate(src, **generation_args)
                pred_ids = generated[0] if isinstance(generated, tuple) else generated
                for pred_row, reference in zip(pred_ids.tolist(), batch["tgt_tokens"], strict=True):
                    all_preds.append(tokenizer.decode(pred_row).split())
                    all_refs.append(reference)
    finally:
        model.train(was_training)

    return calculate_bleu(all_preds, all_refs)
