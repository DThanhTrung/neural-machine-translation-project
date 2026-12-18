import tempfile
import unittest
from pathlib import Path

from src.preprocessing.normalize_data import normalize_dataset


class MergeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.raw = Path(temp.name) / "raw"
        self.output = Path(temp.name) / "processed"
        for name in ("IWSLT_2015", "phomt_subset"):
            for split in ("train", "dev", "test"):
                folder = self.raw / name / split
                folder.mkdir(parents=True)
                for lang in ("en", "vi"):
                    (folder / f"{split}.{lang}.txt").write_text(
                        f"{name},{split} &amp; {lang}\n", encoding="utf-8"
                    )

    def test_merge_preserves_split_and_order_on_rerun(self):
        normalize_dataset(self.raw, self.output)
        normalize_dataset(self.raw, self.output)
        for split in ("train", "dev", "test"):
            for lang in ("en", "vi"):
                file = self.output / split / f"{split}.{lang}.txt"
                self.assertEqual(file.read_text(encoding="utf-8"),
                                 f"IWSLT_2015 , {split} & {lang}\nphomt_subset , {split} & {lang}\n")

    def test_misaligned_input_keeps_previous_output(self):
        normalize_dataset(self.raw, self.output)
        (self.raw / "phomt_subset/test/test.vi.txt").write_text("")
        with self.assertRaises(ValueError):
            normalize_dataset(self.raw, self.output)
        self.assertEqual(len((self.output / "test/test.vi.txt").read_text().splitlines()), 2)
