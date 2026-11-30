"""Model, decoding and integration checks for the LSTM translation pipeline."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.data import TranslationCollator, TranslationDataset, VocabularyBuilder, WordTokenizer
from src.inference import LSTMTranslator
from src.models import LSTMConfig, Seq2SeqLSTM
from src.modules.lstm import BahdanauAttention
from src.training import Trainer
from src.training.lstm_checkpoint import LSTMCheckpoint


class LSTMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(7)
        self.config = LSTMConfig(
            12, 15, 8, 9, 10, 11, embedding_dim=8, hidden_dim=12,
            num_layers=2, dropout=0.0, max_decode_length=5, mask_id=12,
        )
        self.model = Seq2SeqLSTM(self.config)
        self.src = torch.tensor([[0, 1, 8], [2, 3, 4]])
        self.decoder_input = torch.tensor([[10, 2, 3], [10, 4, 5]])

    def test_forward_backward_reaches_encoder_attention_and_decoder(self):
        logits = self.model(self.src, self.decoder_input)
        self.assertEqual(logits.shape, (2, 3, 15))
        labels = torch.tensor([[2, 3, 11], [4, 5, 11]])
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 15), labels.reshape(-1))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for name in ("encoder.embedding.weight", "encoder.lstm.weight_hh_l0",
                     "decoder.lstm.weight_hh_l0", "decoder.attention.key_projection.weight",
                     "decoder.projection.weight"):
            gradient = dict(self.model.named_parameters())[name].grad
            self.assertIsNotNone(gradient, name)
            self.assertTrue(torch.isfinite(gradient).all(), name)
            self.assertGreater(gradient.abs().sum().item(), 0, name)

    def test_right_padding_does_not_change_logits(self):
        self.model.eval()
        src = self.src[:1, :2]
        short = self.model(src, self.decoder_input[:1])
        padded = self.model(torch.cat((src, src.new_full((1, 5), 8)), dim=1), self.decoder_input[:1])
        torch.testing.assert_close(short, padded, atol=1e-6, rtol=1e-6)
        explicit_lengths = self.model(self.src, self.decoder_input, torch.tensor([2, 3]))
        torch.testing.assert_close(explicit_lengths, self.model(self.src, self.decoder_input))

    def test_teacher_forcing_never_reads_future_tokens(self):
        self.model.eval()
        changed = self.decoder_input.clone()
        changed[:, -1] = 6
        first = self.model(self.src, self.decoder_input)
        second = self.model(self.src, changed)
        torch.testing.assert_close(first[:, :-1], second[:, :-1])

    def test_attention_masks_padding_and_normalizes_valid_positions(self):
        attention = BahdanauAttention(12)
        query, outputs = torch.randn(2, 12), torch.randn(2, 3, 12)
        mask = torch.tensor([[False, False, True], [False, True, True]])
        context, weights = attention(query, outputs, mask)
        self.assertTrue(torch.all(weights[mask] == 0))
        torch.testing.assert_close(weights.sum(1), torch.ones(2))
        altered = outputs.clone()
        altered[mask] = 10000
        other_context, other_weights = attention(query, altered, mask)
        torch.testing.assert_close(context, other_context)
        torch.testing.assert_close(weights, other_weights)
        with self.assertRaises(ValueError):
            attention(query, outputs, torch.ones_like(mask))

    def test_invalid_source_or_lengths_are_rejected(self):
        for source in (torch.tensor([[8, 8]]), torch.tensor([[0, 8, 1]]),
                       torch.tensor([[-1, 0]]), torch.tensor([[12, 0]])):
            with self.subTest(source=source), self.assertRaises(ValueError):
                self.model(source, self.decoder_input[:1])
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.model(self.src, self.decoder_input, torch.tensor([1, 3]))

    def test_generation_stops_each_sample_and_restores_training_mode(self):
        step = 0

        def decode(token, state, outputs, padding_mask):
            nonlocal step
            self.assertFalse(self.model.training)
            scores = outputs.new_full((2, 15), -10)
            scores[:, [9, 10, 12]] = 100  # Forbidden PAD/BOS/MASK must not be emitted.
            scores[0, 11] = 10
            scores[1, 1 if step == 0 else 11] = 10
            step += 1
            weights = (~padding_mask).float()
            weights /= weights.sum(1, keepdim=True)
            return scores, state, weights

        self.model.train()
        with patch.object(self.model.decoder, "forward_step", side_effect=decode):
            ids, attention = self.model.generate(self.src)
        self.assertEqual(ids.tolist(), [[11, 9], [1, 11]])
        self.assertEqual(attention.shape, (2, 2, 3))
        self.assertTrue(torch.all(attention[0, 1] == 0))
        self.assertTrue(self.model.training)
        self.assertFalse(attention.requires_grad)

    def test_generation_length_limit_does_not_invent_eos(self):
        def decode(token, state, outputs, padding_mask):
            scores = outputs.new_zeros((2, 15))
            scores[:, 2] = 10
            weights = (~padding_mask).float()
            return scores, state, weights / weights.sum(1, keepdim=True)

        with patch.object(self.model.decoder, "forward_step", side_effect=decode):
            ids, _ = self.model.generate(self.src, max_len=3)
        self.assertEqual(ids.tolist(), [[2, 2, 2], [2, 2, 2]])
        with self.assertRaises(ValueError):
            self.model.generate(self.src, max_len=0)

    def test_config_rejects_invalid_special_ids(self):
        with self.assertRaises(ValueError):
            LSTMConfig(5, 5, 0, 0, 0, 1)
        with self.assertRaises(ValueError):
            LSTMConfig(5, 5, 5, 0, 1, 2)


class LSTMIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(11)
        self.source = WordTokenizer(VocabularyBuilder(1).build(["a b"]))
        self.target = WordTokenizer(VocabularyBuilder(1).build(["x y"]))
        config = LSTMConfig(
            len(self.source), len(self.target), self.source.pad_id, self.target.pad_id,
            self.target.bos_id, self.target.eos_id, embedding_dim=8, hidden_dim=16,
            dropout=0.0, mask_id=self.target.mask_id, max_decode_length=5,
        )
        self.model = Seq2SeqLSTM(config)
        self.dataset = TranslationDataset([("a", "x"), ("a b", "y x")], self.source, self.target)
        self.collator = TranslationCollator(self.source.pad_id, self.target.pad_id)
        self.batch = self.collator([self.dataset[0], self.dataset[1]])
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.03, weight_decay=0)
        self.criterion = torch.nn.CrossEntropyLoss(ignore_index=self.target.pad_id)
        self.trainer = Trainer(self.model, self.optimizer, self.criterion, "cpu")

    def test_training_loss_and_predictions_improve_on_tiny_corpus(self):
        initial_loss = self.trainer.evaluate([self.batch])
        for _ in range(100):
            self.trainer.train_one_epoch([self.batch])
        final_loss = self.trainer.evaluate([self.batch])
        self.assertLess(final_loss, initial_loss / 5)
        ids, _ = self.model.generate(self.batch[0])
        self.assertEqual([self.target.decode(row) for row in ids], ["x", "y x"])

    def test_validation_loss_is_independent_of_batch_partition(self):
        whole = self.trainer.evaluate([self.batch])
        single = self.trainer.evaluate([self.collator([self.dataset[0]]), self.collator([self.dataset[1]])])
        self.assertAlmostEqual(whole, single, places=6)
        with self.assertRaises(ValueError):
            self.trainer.evaluate([])

    def test_extended_loader_batch_can_train(self):
        dataset = TranslationDataset([("a", "x"), ("a b", "y")], self.source, self.target,
                                     return_metadata=True)
        collator = TranslationCollator(self.source.pad_id, self.target.pad_id, return_metadata=True)
        loss = self.trainer.train_one_epoch([collator([dataset[0], dataset[1]])])
        self.assertTrue(torch.isfinite(torch.tensor(loss)))

    def test_checkpoint_restores_logits_generation_vocab_and_optimizer(self):
        self.trainer.train_one_epoch([self.batch])
        self.model.eval()
        logits = self.model(self.batch[0], self.batch[1][:, :-1])
        ids, attention = self.model.generate(self.batch[0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            LSTMCheckpoint.save(path, self.model, self.source, self.target,
                                optimizer=self.optimizer, epoch=2)
            loaded = LSTMCheckpoint.load(path)
        torch.testing.assert_close(logits, loaded.model(self.batch[0], self.batch[1][:, :-1]))
        loaded_ids, loaded_attention = loaded.model.generate(self.batch[0])
        torch.testing.assert_close(ids, loaded_ids)
        torch.testing.assert_close(attention, loaded_attention)
        self.assertEqual(loaded.epoch, 2)
        self.assertEqual(loaded.source_tokenizer.vocabulary.tokens, self.source.vocabulary.tokens)
        self.assertTrue(loaded.optimizer_state["state"])

    def test_text_wrapper_uses_normalizer_and_rejects_empty_text(self):
        translator = LSTMTranslator(self.model, self.source, self.target, normalizer=str.lower)
        ids = translator.generate("A")
        self.assertIsInstance(ids, list)
        self.assertTrue(all(type(token_id) is int for token_id in ids))
        with self.assertRaises(ValueError):
            translator.generate("  ")


if __name__ == "__main__":
    unittest.main()
