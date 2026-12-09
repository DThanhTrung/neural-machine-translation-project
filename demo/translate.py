from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.transformer import Transformers

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "best_model"


def detokenize(text: str) -> str:
    """Gộp khoảng trắng thừa quanh dấu câu từ dữ liệu IWSLT/PhoMT đã tách token."""
    text = re.sub(r"\s+([.,!?;:)\]}%])", r"\1", text)
    text = re.sub(r"([(\[{])\s+", r"\1", text)
    text = re.sub(r'"\s+([^"]*?)\s+"', r'"\1"', text)
    return text.strip()


def load_model(model_dir: Path, device_arg: str = "auto"):
    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg

    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    model = Transformers.from_marian_dir(model_dir, device=device)

    special_ids = {
        "pad_id": int(cfg["pad_token_id"]),
        "eos_id": int(cfg["eos_token_id"]),
        "bos_id": int(cfg.get("decoder_start_token_id", cfg["pad_token_id"])),
    }
    return tokenizer, model, special_ids, device


def _decode_sequence(ids: list[int], tokenizer: Tokenizer, bos_id: int, eos_id: int, pad_id: int) -> str:

    if ids and ids[0] == bos_id:
        ids = ids[1:]
    content: list[int] = []
    for token_id in ids:
        if token_id == eos_id:
            break
        if token_id != pad_id:
            content.append(token_id)
    return tokenizer.decode(content, skip_special_tokens=True).strip()


def translate_batch(
    texts: list[str],
    tokenizer: Tokenizer,
    model: Transformers,
    special_ids: dict[str, int],
    device: str,
    num_beams: int = 5,
    max_new_tokens: int = 256,
    max_input_length: int = 128,
    do_detok: bool = True,
) -> list[str]:
    if not texts:
        return []

    non_empty_indices = [i for i, t in enumerate(texts) if t and t.strip()]
    if not non_empty_indices:
        return [""] * len(texts)

    pad_id = special_ids["pad_id"]
    eos_id = special_ids["eos_id"]
    bos_id = special_ids["bos_id"]
    max_src = min(max_input_length, model.max_len)

    encoded_list: list[list[int]] = []
    for i in non_empty_indices:
        ids = tokenizer.encode(texts[i].strip()).ids
        if len(ids) > max_src:
            ids = ids[: max_src - 1] + [eos_id]
        encoded_list.append(ids)

    batch_max_src = max(len(ids) for ids in encoded_list)
    src_tensor = torch.full(
        (len(encoded_list), batch_max_src),
        fill_value=pad_id,
        dtype=torch.long,
        device=device,
    )
    for row, ids in enumerate(encoded_list):
        src_tensor[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)

    max_len = min(max_new_tokens + 1, model.max_len)
    gen_ids = model.generate(
        src_tokens=src_tensor,
        bos_id=bos_id,
        eos_id=eos_id,
        max_len=max_len,
        num_beams=num_beams,
        length_penalty=1.0,
    )

    results = [""] * len(texts)
    for idx, seq in zip(non_empty_indices, gen_ids.tolist()):
        raw = _decode_sequence(seq, tokenizer, bos_id=bos_id, eos_id=eos_id, pad_id=pad_id)
        results[idx] = detokenize(raw) if do_detok else raw
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dịch Anh -> Việt bằng mô hình Transformers tự viết nạp trọng số local."
    )
    parser.add_argument("text", nargs="*", help="Câu tiếng Anh cần dịch (để trống để chạy chế độ nhập tương tác).")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Thư mục chứa best_model.")
    parser.add_argument("--input", "-i", type=Path, default=None, help="File text đầu vào (mỗi dòng 1 câu tiếng Anh).")
    parser.add_argument("--output", "-o", type=Path, default=None, help="File text đầu ra (mặc định in ra stdout).")
    parser.add_argument("--batch-size", type=int, default=32, help="Kích thước batch khi dịch file.")
    parser.add_argument("--beams", type=int, default=5, help="Số beam cho beam search (mặc định: 5).")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Số token tối đa sinh ra.")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Thiết bị chạy.")
    parser.add_argument("--no-detok", action="store_true", help="Giữ nguyên định dạng tách dấu câu gốc của model.")
    args = parser.parse_args()

    tokenizer, model, special_ids, device = load_model(args.model_dir, args.device)
    do_detok = not args.no_detok

    # Dịch từ file
    if args.input is not None:
        lines = args.input.read_text(encoding="utf-8").splitlines()
        results: list[str] = []
        for i in range(0, len(lines), args.batch_size):
            batch = lines[i : i + args.batch_size]
            results.extend(
                translate_batch(
                    batch,
                    tokenizer,
                    model,
                    special_ids,
                    device,
                    num_beams=args.beams,
                    max_new_tokens=args.max_new_tokens,
                    do_detok=do_detok,
                )
            )
        out_text = "\n".join(results) + ("\n" if results else "")
        if args.output is not None:
            args.output.write_text(out_text, encoding="utf-8")
            print(f"Đã dịch {len(results)} dòng -> {args.output}", file=sys.stderr)
        else:
            sys.stdout.write(out_text)
        return

    # Dịch câu truyền trực tiếp qua tham số dòng lệnh
    if args.text:
        src = " ".join(args.text).strip()
        vi = translate_batch(
            [src],
            tokenizer,
            model,
            special_ids,
            device,
            num_beams=args.beams,
            max_new_tokens=args.max_new_tokens,
            do_detok=do_detok,
        )[0]
        print(vi)
        return

    # Chế độ nhập tương tác (REPL)
    print(f"Model tự viết (Transformers) đã sẵn sàng ({device}). Nhập câu tiếng Anh rồi Enter (gõ 'q' để thoát).")
    while True:
        try:
            src = input("\nEN> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not src or src.lower() in {"q", "quit", "exit"}:
            break
        vi = translate_batch(
            [src],
            tokenizer,
            model,
            special_ids,
            device,
            num_beams=args.beams,
            max_new_tokens=args.max_new_tokens,
            do_detok=do_detok,
        )[0]
        print("VI>", vi)


if __name__ == "__main__":
    main()
