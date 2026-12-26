"""Evidence measurements, masks and held-fixed initialization."""

from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2"))
from evidence_fusion import EvidenceFusion, routing_evidence
from multi_agent import MultiAgentFusion


class EvidenceFusionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.base = MultiAgentFusion()
        self.a, self.b = torch.randn(7, 50), torch.randn(7, 50)
        self.logits = torch.randn(7, 2, 4, requires_grad=True)

    def test_initial_outputs_match_p2_and_rng_is_unchanged(self):
        rng_before = torch.random.get_rng_state()
        model = EvidenceFusion.from_base(self.base)
        torch.testing.assert_close(torch.random.get_rng_state(), rng_before)
        expected = self.base.head_input(self.a, self.b)
        actual = model.head_input(self.a, self.b, branch_logits=self.logits)
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, atol=0, rtol=0)

    def test_known_evidence_and_gradient(self):
        uniform = torch.zeros(1, 2, 4)
        mask = torch.ones(1, 2, dtype=torch.bool)
        torch.testing.assert_close(
            routing_evidence(uniform, mask),
            torch.tensor([[0.25, 0.25, 1, 1, 0]]),
            atol=1e-6,
            rtol=0,
        )
        opposed = torch.tensor([[[100., -100., -100., -100.],
                                 [-100., 100., -100., -100.]]])
        torch.testing.assert_close(
            routing_evidence(opposed, mask), torch.tensor([[1., 1., 0., 0., 1.]])
        )
        model = EvidenceFusion.from_base(self.base)
        out, _, _ = model.head_input(self.a, self.b, branch_logits=self.logits)
        out[:, 100:150].square().mean().backward()
        grad = model.evidence_projection.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.norm()), 0)
        self.assertIsNone(self.logits.grad)

    def test_masked_evidence_and_jump_connections(self):
        model = EvidenceFusion.from_base(self.base)
        with torch.no_grad():
            model.evidence_projection.weight.normal_(std=.2)
        mask = torch.tensor([[1, 0], [0, 1], [1, 1], [1, 0], [0, 1], [1, 1], [1, 1]],
                            dtype=torch.bool)
        a = self.a.masked_fill(~mask[:, :1], float("nan"))
        b = self.b.masked_fill(~mask[:, 1:], float("nan"))
        logits = self.logits.masked_fill(~mask[:, :, None], float("nan"))
        clean = model.head_input(self.a, self.b, mask, self.logits)
        dirty = model.head_input(a, b, mask, logits)
        for actual, expected in zip(dirty, clean):
            torch.testing.assert_close(actual, expected)
        out, weights, _ = dirty
        branch_is_zero = out.reshape(len(a), 2, 2, 50).transpose(1, 2)[~mask]
        self.assertEqual(int(branch_is_zero.count_nonzero()), 0)
        self.assertEqual(int(weights[~mask].count_nonzero()), 0)
        torch.testing.assert_close(weights.sum(dim=1), torch.ones(len(a)))
        self.assertEqual(int(routing_evidence(logits, mask)[~mask.all(dim=1), -1].count_nonzero()), 0)
        with self.assertRaisesRegex(ValueError, "Both modalities absent"):
            model.head_input(a, b, torch.zeros_like(mask), logits)

    def test_each_rows_output_is_batch_independent(self):
        model = EvidenceFusion.from_base(self.base)
        with torch.no_grad():
            model.evidence_projection.weight.normal_(std=.2)
        merged, weights, _ = model.head_input(self.a, self.b, branch_logits=self.logits)
        order = torch.randperm(len(self.a))
        pmerged, pweights, _ = model.head_input(
            self.a[order], self.b[order], branch_logits=self.logits[order]
        )
        torch.testing.assert_close(pmerged, merged[order])
        torch.testing.assert_close(pweights, weights[order])
        solo, solo_weights, _ = model.head_input(
            self.a[:1], self.b[:1], branch_logits=self.logits[:1]
        )
        torch.testing.assert_close(solo, merged[:1])
        torch.testing.assert_close(solo_weights, weights[:1])
        changed = self.logits.clone()
        changed[1:] *= 8
        _, changed_weights, _ = model.head_input(self.a, self.b, branch_logits=changed)
        torch.testing.assert_close(changed_weights[:1], weights[:1])
        self.assertGreater(float((changed_weights[1:] - weights[1:]).abs().max().detach()), 1e-5)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
