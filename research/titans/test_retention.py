import unittest

import torch
from multiscale import DualMAC
from pilot import exact
from retention import pairs


class RetentionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(9)
        self.net = DualMAC(d=16, memory=8, segment=4)
        self.x = torch.randint(256, (2, 11))

    def test_pairs(self):
        for gap in (0, 4, 8):
            for a, b, y, z in pairs(100, gap):
                self.assertEqual(sum(i != j for i, j in zip(a, b)), 1)
                self.assertNotEqual(y, z)
                self.assertEqual((exact(a), exact(b)), (y, z))

    def test_rates_and_parameters(self):
        control = DualMAC(d=16, memory=8, segment=4, equal=True)
        control.load_state_dict(self.net.state_dict())
        f, s = self.net.rates(self.net.embed(self.x).mean(1)).unbind(1)
        self.assertTrue((f >= .70).all() and (s <= .30).all())
        y = self.net(self.x)
        y[:, -1].square().mean().backward()
        for layer in (self.net.mix, self.net.consolidate):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_causal_and_reset(self):
        y = self.net(self.x)
        for i in (1, 3, 4, 7, 9):
            changed = self.x.clone()
            changed[:, i:] = 0
            torch.testing.assert_close(y[:, :i], self.net(changed)[:, :i])
        torch.testing.assert_close(y[:1], self.net(self.x[:1]))
        torch.testing.assert_close(y, self.net(self.x))
        self.assertFalse(torch.allclose(self.net(self.x, mode='fast'),
                                        self.net(self.x, mode='slow')))
