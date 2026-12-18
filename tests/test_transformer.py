"""Kiểm tra attention tự viết với trọng số và kết quả tham chiếu từ PyTorch."""

import unittest

import torch
from torch import nn

from src.modules.transformer import CrossAttention, SelfAttention


class TransformerAttentionTests(unittest.TestCase):
    def test_attention_matches_pytorch(self):
        for causal in (False, True):
            with self.subTest(causal=causal):
                layer = (SelfAttention(12, 12, causal_masked=True, num_heads=3)
                         if causal else CrossAttention(12, 12, num_heads=3))
                self.assertNotIsInstance(layer.mha, nn.MultiheadAttention)
                reference = nn.MultiheadAttention(12, 3, batch_first=True)
                layer.mha.load_state_dict(reference.state_dict())
                q = torch.randn(2, 3, 12, requires_grad=True)
                k = q if causal else torch.randn(2, 5, 12, requires_grad=True)
                padding = torch.zeros(2, k.size(1), dtype=torch.bool)
                padding[0, -1] = True
                mask = torch.ones(3, 3, dtype=torch.bool).triu(1) if causal else None
                expected, weights = reference(q, k, k, key_padding_mask=padding, attn_mask=mask)
                actual, attention = layer(q, k, k, padding, return_attention=True)
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(attention, weights)
                torch.testing.assert_close(layer(q, k, k, padding), actual)

                inputs = [q] if causal else [q, k]
                grads = torch.autograd.grad(actual.square().sum(), [*inputs, *layer.parameters()])
                ref_grads = torch.autograd.grad(expected.square().sum(), [*inputs, *reference.parameters()])
                for grad, ref_grad in zip(grads, ref_grads):
                    torch.testing.assert_close(grad, ref_grad)

    def test_fully_masked_rows_have_zero_attention(self):
        layer = SelfAttention(8, 8, causal_masked=True, num_heads=2)
        x = torch.randn(1, 3, 8, requires_grad=True)
        padding = torch.tensor([[True, False, False]])
        output, attention = layer(x, x, x, padding, return_attention=True)
        torch.testing.assert_close(attention[0, 0], torch.zeros(3))
        torch.testing.assert_close(attention[0, 1], torch.tensor([0., 1., 0.]))
        output.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())


class TransformerGenerationTests(unittest.TestCase):
    def test_attention_preserves_beam_choice_and_masks_finished_rows(self):
        from src.models import Transformers

        model = Transformers(8, 8, 16, 1, 0.0, 8, 12, 0, 0, 8, num_heads=2)
        src = torch.tensor([[3, 0], [4, 5]])

        def force_predictions(module, inputs, logits):
            # First sentence emits EOS immediately. The second reaches the length cap.
            logits.fill_(-20)
            logits[..., 3] = 10
            logits[:logits.size(0) // 2, 2] = 30
            return logits

        model.output_proj.register_forward_hook(force_predictions)
        for width in (1, 4):
            with self.subTest(width=width):
                args = dict(bos_id=1, eos_id=2, max_len=5, num_beams=width)
                plain = model.generate(src, **args)
                ids, maps = model.generate(src, return_attentions=True, **args)
                self.assertTrue(model.training)
                self.assertEqual(ids.tolist(), [[1, 2, 0, 0, 0], [1, 3, 3, 3, 3]])
                torch.testing.assert_close(ids, plain)
                cross = maps["cross_attention"]
                torch.testing.assert_close(cross[0, 0], torch.tensor([1., 0.]))
                torch.testing.assert_close(cross[0, 1:], torch.zeros(3, 2))
                torch.testing.assert_close(cross[1].sum(1), torch.ones(4))
                self.assertTrue(maps["target_self_attention"].triu(1).eq(0).all())
