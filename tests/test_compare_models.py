"""Exercise the comparison CLI with two tiny checkpoints and deterministic logits."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from scripts.compare_models import main
from src.data import TokenizerStorage, Vocabulary, WordTokenizer
from src.data.vocabulary import SPECIAL_TOKENS
from src.models import LSTMConfig, Seq2SeqLSTM, Transformers
from src.training.lstm_checkpoint import LSTMCheckpoint


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        tok = WordTokenizer(Vocabulary(("word", "extra", *SPECIAL_TOKENS)))
        for language in ("source", "target"):
            TokenizerStorage.save(tok, self.root / f"{language}.json")
        lstm = Seq2SeqLSTM(LSTMConfig(len(tok), len(tok), tok.pad_id, tok.pad_id,
                                     tok.bos_id, tok.eos_id, 8, 8, mask_id=tok.mask_id))
        dims = dict(input_dim=8, attention_hidden_dim=8, ffn_hidden_dim=16,
                    num_layers=1, num_heads=2, max_len=8)
        transformer = Transformers(**dims, dropout_p=0, src_pad_id=tok.pad_id, tgt_pad_id=tok.pad_id,
                                   src_vocab_size=len(tok), tgt_vocab_size=len(tok))
        with torch.no_grad():
            for head in (lstm.decoder.projection, transformer.output_proj):
                head.weight.zero_()
                head.bias.zero_()
                head.bias[0] = 10
                head.bias[tok.eos_id] = -10
        LSTMCheckpoint.save(self.root / "best.pt", lstm, tok, tok, epoch=2)
        save_file(transformer.state_dict(), self.root / "model.safetensors")
        meta = {"model_dimensions": dict(dims, dropout=0), "best_bleu_epoch": 3}
        (self.root / "training_history.json").write_text(json.dumps({"metadata": meta}))
        (self.root / "test").mkdir()
        for lang in ("en", "vi"):
            (self.root / f"test/test.{lang}.txt").write_text("word word word word\n")

    def run_cli(self, *options):
        args = ["compare_models", "--lstm", str(self.root / "best.pt"), "--transformer",
                str(self.root), "--output-dir", str(self.root), "--data-dir", str(self.root),
                "--max-tokens", "4", *options]
        with patch("sys.argv", args), patch("torch.cuda.is_available", return_value=False):
            main()

    def test_identical_budget_includes_four_content_tokens_for_both_models(self):
        self.run_cli("--beam")
        with (self.root / "results.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([(r["model"], r["beam_size"]) for r in rows],
                         [("LSTM", "1"), ("Transformer", "1"), ("LSTM", "4"), ("Transformer", "4")])
        for row in rows:
            self.assertEqual(float(row["bleu_4"]), 100.0)

    def test_sentence_saves_both_attention_maps(self):
        self.run_cli("--sentence", "word word")
        for name in ("LSTM", "Transformer"):
            self.assertTrue((self.root / f"{name}.png").read_bytes().startswith(b"\x89PNG"))
