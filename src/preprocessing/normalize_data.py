import argparse
import html
import re
import unicodedata
from tempfile import TemporaryDirectory
from pathlib import Path

INPUT_DIR = Path("data/raw")
OUTPUT_DIR = Path("data/processed")
CORPORA = ("IWSLT_2015", "phomt_subset")

ENGLISH_SPLIT_RE = re.compile(
    r"(?<=[A-Za-z])\s+(n['’]t|['’](?:s|re|ve|ll|d|m|t))\b|\b(gon|wan|got)\s+(na|ta)\b",
    re.IGNORECASE,
)

VIETNAMESE_GLUED_RE = re.compile(
    r"(?<=[a-zàáảãạăắằẳẵặâấầẩẫậđèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵ])"
    r"(?=[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ])"
)

# Chuẩn hóa HTML, Unicode và khoảng trắng
def normalize_text(text: str) -> str:
    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace(",", " , ")
    return " ".join(text.split())


# Ghép lại dạng rút gọn tiếng Anh bị tách rời (vd: don 't -> don't)
def normalize_english_text(text: str) -> str:
    text = normalize_text(text)
    return ENGLISH_SPLIT_RE.sub(lambda m: "".join(g for g in m.groups() if g), text)


# Tách từ tiếng Việt bị dính chữ thường-hoa
def normalize_vietnamese_text(text: str) -> str:
    text = normalize_text(text)
    return VIETNAMESE_GLUED_RE.sub(" ", text)


def normalize_file(input_path: Path, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_lines = 0
    if input_path.name.endswith(".en.txt"):
        normalizer = normalize_english_text
    elif input_path.name.endswith(".vi.txt"):
        normalizer = normalize_vietnamese_text
    else:
        normalizer = normalize_text
    with (
        input_path.open("r", encoding="utf-8") as input_file,
        output_path.open("x", encoding="utf-8", newline="\n") as output_file,
    ):
        for total_lines, line in enumerate(input_file, start=1):
            output_file.write(normalizer(line) + "\n")

    print(f"[OK] {output_path}: {total_lines} lines")


def normalize_dataset(raw: Path, output: Path) -> None:
    """Ghép theo split, giữ nguyên thứ tự cặp và cả dòng trống của từng nguồn."""
    sources = [raw] if (raw / "train").is_dir() else [raw / name for name in CORPORA]
    if output.resolve().is_relative_to(raw.resolve()):
        raise ValueError("Thư mục kết quả phải nằm ngoài dữ liệu gốc.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp)
        for split in ("train", "dev", "test"):
            en = Path(split) / f"{split}.en.txt"
            vi = Path(split) / f"{split}.vi.txt"
            (staged / split).mkdir()
            with (
                (staged / en).open("w", encoding="utf-8", newline="\n") as dst_en,
                (staged / vi).open("w", encoding="utf-8", newline="\n") as dst_vi,
            ):
                for source in sources:
                    with (
                        (source / en).open(encoding="utf-8") as src_en,
                        (source / vi).open(encoding="utf-8") as src_vi,
                    ):
                        for x, y in zip(src_en, src_vi, strict=True):
                            dst_en.write(normalize_english_text(x) + "\n")
                            dst_vi.write(normalize_vietnamese_text(y) + "\n")
        for split in ("train", "dev", "test"):
            (output / split).mkdir(parents=True, exist_ok=True)
            for file in (staged / split).iterdir():
                file.replace(output / split / file.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize and merge aligned English–Vietnamese splits.")
    parser.add_argument("--corpus", choices=CORPORA, help="Process only one source.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    normalize_dataset(INPUT_DIR / args.corpus if args.corpus else INPUT_DIR, args.output_dir)
    print(f"Done: {args.output_dir}")


if __name__ == "__main__":
    main()
