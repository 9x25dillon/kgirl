import unittest

import tests.tauls  # noqa: F401 (sys.path)

try:
    import numpy as np
    import torch
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


@unittest.skipUnless(HAVE_TORCH, "torch not installed")
class LGDLRTests(unittest.TestCase):
    def test_tauls_exposes_waist_aliases(self):
        from kgirl.tauls.model import TAULS, TAULSConfig

        model = TAULS(TAULSConfig(vocab_size=32, d_model=32, n_layers=2, n_heads=4, ctx=8))
        ids = torch.tensor([[1, 2, 3, 4]])
        hidden = model.lower(ids)
        self.assertTrue(torch.equal(hidden, model.features(ids)))
        self.assertTrue(torch.equal(model.upper(hidden), model.logits_of(hidden)))

    def test_corruption_is_addressable_and_repeatable(self):
        from kgirl.tauls.lgd_lr import LGDLRConfig, LevyGraftCorruptor

        cfg = LGDLRConfig(seq_len=8, span_max=4, max_draws=64)
        a = LevyGraftCorruptor(cfg, seed=0.5)
        b = LevyGraftCorruptor(cfg, seed=0.5)
        host = np.arange(8)
        donor = np.arange(100, 108)
        left = a.corrupt_pair(host, host + 1, donor, donor + 1, 3)
        right = b.corrupt_pair(host, host + 1, donor, donor + 1, 3)
        self.assertTrue(torch.equal(left.host_inputs, right.host_inputs))
        self.assertTrue(torch.equal(left.donor_inputs, right.donor_inputs))
        self.assertTrue(torch.equal(left.lambda_value, right.lambda_value))

    def test_chunked_loss_backpropagates_through_waist(self):
        from kgirl.tauls.lgd_lr import LGDLRConfig, PairBatch, forward_loss

        class Core:
            def __init__(self):
                self.lower_weight = torch.nn.Parameter(torch.tensor(1.0))
                self.upper_weight = torch.nn.Parameter(torch.tensor(0.5))

            def lower(self, ids):
                return ids.float().unsqueeze(-1) * self.lower_weight

            def upper(self, hidden):
                h = hidden[..., 0] * self.upper_weight
                return torch.stack((h, -h, h * 0.25), dim=-1)

        core = Core()
        pair = PairBatch(
            torch.tensor([[1, 2, 3, 4]]), torch.tensor([[4, 3, 2, 1]]),
            torch.tensor([[2, 1, 0, 2]]), torch.tensor([[1, 2, 0, 1]]),
            torch.tensor([0.25]),
        )
        parts = forward_loss(core, pair, step=10, config=LGDLRConfig(seq_len=4, lin_ramp=10), rows=2)
        parts.total.backward()
        self.assertTrue(torch.isfinite(parts.total))
        self.assertIsNotNone(core.lower_weight.grad)
        self.assertIsNotNone(core.upper_weight.grad)


if __name__ == "__main__":
    unittest.main()
