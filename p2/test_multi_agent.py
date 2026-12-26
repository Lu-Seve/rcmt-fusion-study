"""CPU tests for the coordination mechanism, independent of data access."""
import unittest
import torch
from multi_agent import MultiAgentFusion


class FusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = MultiAgentFusion()
        self.a, self.b = torch.randn(8, 50), torch.randn(8, 50)

    def test_gradients(self):
        head, weights, kl = self.model.head_input(self.a, self.b)
        self.assertEqual(head.shape, (8, 200))
        torch.testing.assert_close(weights.sum(1), torch.ones(8))
        (head.square().mean() + .01 * kl).backward()
        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.norm().item(), 0)

    def test_independence(self):
        whole = self.model.head_input(self.a, self.b)[0]
        single = torch.cat([self.model.head_input(a, b)[0] for a, b in zip(self.a.split(1), self.b.split(1))])
        torch.testing.assert_close(whole, single, atol=1e-6, rtol=1e-5)
        order = torch.randperm(8)
        torch.testing.assert_close(self.model.head_input(self.a[order], self.b[order])[0], whole[order])
        changed = self.b.clone()
        changed[1:] *= 100
        torch.testing.assert_close(self.model.head_input(self.a, changed)[0][0], whole[0])

    def test_missing_and_refusal(self):
        for missing in [0, 1]:
            mask = torch.ones(8, 2, dtype=torch.bool)
            mask[:, missing] = False
            head, weights, kl = self.model.head_input(self.a, self.b, mask)
            self.assertTrue((weights[:, missing] == 0).all())
            self.assertTrue((weights[:, 1-missing] == 1).all())
            self.assertTrue((head[:, missing*50:(missing+1)*50] == 0).all())
            self.assertTrue((head[:, 100+missing*50:150+missing*50] == 0).all())
            a, b = self.a.clone(), self.b.clone()
            (a if missing == 0 else b).fill_(float('nan'))
            torch.testing.assert_close(self.model.head_input(a, b, mask)[0], head)
            self.assertEqual(kl.item(), 0)
        with self.assertRaisesRegex(ValueError, 'refused'):
            self.model.head_input(self.a, self.b, torch.zeros(8, 2, dtype=torch.bool))

    def test_balance_direction(self):
        mask = torch.ones(8, 2, dtype=torch.bool)
        balanced = torch.full((8, 2), .5)
        collapsed = torch.tensor([[.99, .01]]).repeat(8, 1)
        self.assertAlmostEqual(self.model.balance_loss(balanced, mask).item(), 0)
        self.assertGreater(self.model.balance_loss(collapsed, mask).item(), .6)
        logits = torch.tensor([[3., 0.]], requires_grad=True)
        loss = self.model.balance_loss(logits.softmax(1), mask[:1])
        loss.backward()
        self.assertGreater(logits.grad[0, 0].item(), 0)
        self.assertLess(logits.grad[0, 1].item(), 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
