from src.evaluation import calculate_bleu

import torch

def evaluate_bleu_score(model, dataloader, tokenizer, device):
    """Calculate corpus BLEU using autoregressive predictions on a dataset."""
    model.eval()
    all_preds = []
    all_refs = []

    with torch.no_grad():
        for src, tgt in dataloader:
            src = src.to(device)
            tgt = tgt.to(device)

            pred_ids = model.generate(
                src,
                bos_id=tokenizer.bos_id,
                eos_id=tokenizer.eos_id,
            )

            for prediction, reference in zip(pred_ids, tgt):
                all_preds.append(tokenizer.decode_tokens(prediction))
                all_refs.append(tokenizer.decode_tokens(reference))


    bleu_score = calculate_bleu(all_preds, all_refs)
    return bleu_score
