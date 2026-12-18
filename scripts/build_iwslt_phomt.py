"""Chọn cặp PhoMT gốc theo split, so trùng sau khi chuẩn hóa với IWSLT 2015."""

import argparse
import json
import random
from array import array
from itertools import accumulate
from pathlib import Path

from src import DEFAULT_SEED
from src.preprocessing.normalize_data import normalize_english_text, normalize_vietnamese_text

ROOT = Path("data/raw")
PHOMT = Path("artifacts/outputs/data_before_merge/raw/PhoMT")
SPLITS = ("dev", "test", "train")


def files(folder, split):
    return [folder / split / f"{split}.{lang}.txt" for lang in ("en", "vi")]


def keys(x, y):
    en = normalize_english_text(x.decode("utf-8"))
    vi = normalize_vietnamese_text(y.decode("utf-8"))
    return " ".join(en.split()).casefold(), " ".join(vi.split()).casefold()


def offsets(stream):
    # Chỉ giữ vị trí đầu dòng thay vì nạp toàn bộ PhoMT vào RAM.
    return array("Q", accumulate(map(len, stream), initial=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phomt-dir", type=Path, default=PHOMT)
    args = parser.parse_args()
    iwslt = ROOT / "IWSLT_2015"
    subset = ROOT / "phomt_subset"
    if subset.exists():
        raise FileExistsError("Thư mục kết quả đã tồn tại. Hãy giữ riêng bản cũ trước khi tạo lại.")

    seen_en, seen_vi = set(), set()
    sizes = {}
    for split in SPLITS:
        en, vi = files(iwslt, split)
        with en.open("rb") as a, vi.open("rb") as b:
            sizes[split] = 0
            for x, y in zip(a, b, strict=True):
                u, v = keys(x, y)
                seen_en.add(u)
                seen_vi.add(v)
                sizes[split] += 1

    rng = random.Random(DEFAULT_SEED)
    report = {"seed": DEFAULT_SEED, "splits": {}}
    for split in SPLITS:
        en, vi = files(args.phomt_dir, split)
        with en.open("rb") as a, vi.open("rb") as b:
            starts_en, starts_vi = offsets(a), offsets(b)
            if len(starts_en) != len(starts_vi):
                raise ValueError(f"PhoMT {split} lệch số dòng Anh–Việt")
            n = len(starts_en) - 1
            target = round(n / 20) if split == "train" else {"dev": 15000, "test": 10000}[split] - sizes[split]
            order = list(range(n))
            rng.shuffle(order)
            selected = []
            for checked, i in enumerate(order, 1):
                a.seek(starts_en[i])
                b.seek(starts_vi[i])
                x, y = a.readline(), b.readline()
                u, v = keys(x, y)
                if not u or not v or u in seen_en or v in seen_vi:
                    continue
                seen_en.add(u)
                seen_vi.add(v)
                selected.append((x, y))
                if len(selected) == target:
                    break
            if len(selected) != target:
                raise ValueError(f"Không đủ cặp PhoMT hợp lệ cho {split}")

        (subset / split).mkdir(parents=True)
        for j, part in enumerate(files(subset, split)):
            with part.open("xb") as stream:
                for pair in selected:
                    stream.write(pair[j].rstrip(b"\r\n") + b"\n")
        report["splits"][split] = {"iwslt_rows": sizes[split], "phomt_added": target,
                                    "total_rows": sizes[split] + target, "rejected": checked - target}
        print(split, report["splits"][split])
    (subset / "sampling.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
