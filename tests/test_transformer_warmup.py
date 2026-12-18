import unittest

import torch

from scripts.train import configure_warmup


class TransformerWarmupTests(unittest.TestCase):
    def test_schedule_and_resume(self):
        param = torch.nn.Parameter(torch.ones(1))
        optimizer = torch.optim.AdamW([param])
        configure_warmup(optimizer, 4, 0.0005)
        for step in range(1, 17):
            if step == 4:
                saved = optimizer.state_dict()
                optimizer = torch.optim.AdamW([param])
                optimizer.load_state_dict(saved)
                configure_warmup(optimizer, 4, 0.0005, resume=True)
            param.grad = torch.ones_like(param)
            optimizer.step()
            group = optimizer.param_groups[0]
            self.assertEqual(group["lr_step"], step)
            if step in (1, 4, 16):
                self.assertAlmostEqual(group["lr"], {1: 0.000125, 4: 0.0005, 16: 0.00025}[step])

    def test_reject_changed_schedule(self):
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
        configure_warmup(optimizer, 4000, 0.0005)
        for steps, peak in [(0, 0.0005), (2000, 0.0005), (4000, 0.001)]:
            with self.assertRaises(ValueError):
                configure_warmup(optimizer, steps, peak, resume=True)
