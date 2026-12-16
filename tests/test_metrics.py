import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts.utils import evaluate_bleu_score
from src.data import Vocabulary, WordTokenizer, create_dataloader
from src.data.vocabulary import SPECIAL_TOKENS
from src.evaluation import calculate_bleu


class BleuTests(unittest.TestCase):
    def test_identical_corpus_is_one(self):
        corpus = ["a b c d e".split(), "f g h i j".split()]
        self.assertEqual(calculate_bleu(corpus, corpus), 1.0)

    def test_brevity_penalty_and_empty_corpus(self):
        self.assertAlmostEqual(calculate_bleu(["a b c d".split()], ["a b c d e".split()]), math.exp(-0.25))
        self.assertEqual(calculate_bleu([[]], [["one"]]), 0.0)

    def test_matches_sacrebleu_with_whitespace_tokens_and_nonzero_precisions(self):
        from sacrebleu.metrics import BLEU

        refs = ["we like machine translation very much", "they learn deep learning quickly"]
        hyps = ["we like machine translation so much", "they learn deep learning"]
        scorer = BLEU(tokenize="none", smooth_method="none", effective_order=False)
        actual = 100 * calculate_bleu([x.split() for x in hyps], [x.split() for x in refs])
        self.assertAlmostEqual(actual, scorer.corpus_score(hyps, [refs]).score, places=8)


class ReferenceTests(unittest.TestCase):
    class FixedModel(torch.nn.Module):
        def __init__(self, ids):
            super().__init__()
            self.ids = torch.tensor([ids], dtype=torch.long)

        def generate(self, src):
            return self.ids.expand(src.size(0), -1), None

    def test_transformer_generation_receives_bounds_and_scores_original_tokens(self):
        known = ("one", "two", "three", "four")
        tokenizer = WordTokenizer(Vocabulary((*known, *SPECIAL_TOKENS)))

        class TransformerModel(torch.nn.Module):
            def generate(self, src, *, bos_id, eos_id, max_len):
                self.received = (bos_id, eos_id, max_len)
                return src.new_tensor([[bos_id, 0, 1, 2, 3, tokenizer.unk_id, eos_id]])

        model = TransformerModel()
        reference = [*known, "Alice"]
        loader = [{"src": torch.tensor([[0]]), "tgt_tokens": [reference]}]
        ids = {"bos_id": tokenizer.bos_id, "eos_id": tokenizer.eos_id}
        score = evaluate_bleu_score(model, loader, tokenizer, "cpu", max_len=60, generate_kwargs=ids)
        self.assertEqual(model.received, (tokenizer.bos_id, tokenizer.eos_id, 60))
        self.assertEqual(score, calculate_bleu([[*known, "<unk>"]], [reference]))
        self.assertTrue(model.training)

    def test_bleu_keeps_original_reference_oov_and_rejects_encoded_only_loader(self):
        known = ("toi", "rat", "thich", "ten", "nay")
        target = WordTokenizer(Vocabulary((*known, *SPECIAL_TOKENS)))
        source = WordTokenizer(Vocabulary(("I", "like", "this", "name", *SPECIAL_TOKENS)))
        reference = [*known, "Alice"]
        prediction = [*known, "<unk>"]
        model = self.FixedModel([*(target.vocabulary.token_to_id(token) for token in prediction), target.eos_id])

        with TemporaryDirectory() as directory:
            en = Path(directory) / "eval.en.txt"
            vi = Path(directory) / "eval.vi.txt"
            en.write_text("I like this name\n", encoding="utf-8")
            vi.write_text(" ".join(reference) + "\n", encoding="utf-8")
            loader = create_dataloader(en, vi, source, target, return_tokens=True)
            self.assertAlmostEqual(
                evaluate_bleu_score(model, loader, target, "cpu"), calculate_bleu([prediction], [reference])
            )
            self.assertTrue(model.training)

            encoded_only = create_dataloader(en, vi, source, target)
            with self.assertRaisesRegex(ValueError, "return_tokens=True"):
                evaluate_bleu_score(model, encoded_only, target, "cpu")
            self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
