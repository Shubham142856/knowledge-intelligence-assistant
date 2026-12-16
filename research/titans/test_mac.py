import unittest

import torch
import torch.nn.functional as F

from model import MAC, read, surprise


class MemoryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.net = MAC(d=16, memory=8, segment=4)
        self.ids = torch.randint(256, (2, 11))

    def test_gradient(self):
        w = tuple(torch.randn(2, 8, 8, requires_grad=True) for _ in range(2))
        k, v = torch.randn(2, 1, 8), torch.randn(2, 1, 8)
        reference = torch.autograd.grad((read(k, w) - v).square().sum(), w)
        for got, ref in zip(surprise(k, v, w), reference):
            torch.testing.assert_close(got, ref)

    @torch.no_grad()
    def test_causal(self):
        original = self.net(self.ids)
        for t in (1, 3, 4, 6, 10):
            x = self.ids.clone()
            x[:, t:] = (x[:, t:] + 9) % 256
            torch.testing.assert_close(self.net(x)[:, :t], original[:, :t])

    @torch.no_grad()
    def test_isolation_and_reset(self):
        before = [p.clone() for p in self.net.parameters()]
        y = self.net(self.ids)
        torch.testing.assert_close(y[:1], self.net(self.ids[:1]))
        torch.testing.assert_close(y, self.net(self.ids))
        self.assertFalse(torch.allclose(y, self.net(self.ids, adapt=False)))
        for old, p in zip(before, self.net.parameters()):
            torch.testing.assert_close(old, p)

    def test_outer_gradients(self):
        y = self.net(self.ids)
        F.cross_entropy(y[:, -1], self.ids[:, 0]).backward()
        for name, p in self.net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
            self.assertGreater(p.grad.abs().sum().item(), 0, name)

    @torch.no_grad()
    def test_stream(self):
        state = self.net.start(2)
        outputs = []
        for x in self.ids.split(4, dim=1):
            y, state = self.net.step(x, state)
            outputs.append(y)
        torch.testing.assert_close(torch.cat(outputs, 1), self.net(self.ids))


if __name__ == "__main__":
    unittest.main()
