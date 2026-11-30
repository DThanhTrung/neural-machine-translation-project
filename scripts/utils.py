from src.evaluation import calculate_bleu

import torch

def evaluate_bleu_score(model, dataloader, tokenizer, device, max_len=None):
    """Hàm chạy riêng để tính BLEU trên toàn bộ tập dữ liệu"""
    model.eval()
    all_preds = []
    all_refs = []

    with torch.no_grad():
        for batch in dataloader :
            src, tgt = (batch["src"], batch["tgt"]) if isinstance(batch, dict) else batch
            src = src.to(device)
            tgt = tgt.to(device)

            # sinh câu dự đoán
            generation_args = {} if max_len is None else {"max_len": max_len}
            pred_ids, attn_matrix = model.generate(src, **generation_args)

            # decode từ ID sang text và split theo dấu cách
            for pred_ids, tgt_ids in zip(pred_ids, tgt):
                pred_text = tokenizer.decode(pred_ids)
                ref_text = tokenizer.decode(tgt_ids)

                all_preds.append(pred_text.split())
                all_refs.append(ref_text.split())


    bleu_score = calculate_bleu(all_preds, all_refs)
    return bleu_score
