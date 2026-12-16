import random
import unittest
from dataclasses import replace
from datetime import date

import torch
from evidence import Record, Scope, resolve
from pilot import build, episode, exact


class PhaseTwo(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(31)
        self.ids = torch.randint(256, (2, 35))

    def test_reference(self):
        rng = random.Random(81)
        for gap in (0, 4):
            for _ in range(500):
                text, label = episode(rng, gap)
                self.assertEqual(len(text), (7+gap)*16)
                self.assertEqual(exact(text), label)

    def test_sliding(self):
        for variant in ('mag', 'mal'):
            model = build(variant)
            y = model(self.ids)
            changed = self.ids.clone()
            changed[:, 18:] = 0
            torch.testing.assert_close(y[:, :18], model(changed)[:, :18])
            y[:, -1].sum().backward()
            for name, param in model.named_parameters():
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(param.grad.isfinite().all(), name)

    def test_commit(self):
        model = build('selective')
        y, scores, gates = model.run(self.ids)
        full = model.run(self.ids, torch.ones_like(gates))[0]
        from model import MAC
        torch.testing.assert_close(full, MAC.forward(model, self.ids)[:, -1])
        changed = self.ids.clone()
        changed[:, 16:] = 0
        torch.testing.assert_close(scores[:, 0], model.run(changed)[1][:, 0])
        y.square().mean().backward()
        self.assertGreater(model.policy[-1].weight.grad.abs().sum().item(), 0)
        reward = model.utility(self.ids, self.ids[:, -1], 0)
        self.assertFalse(reward.requires_grad)
        self.assertTrue(reward.isfinite().all())

    def test_scope(self):
        day = date(2026, 1, 1)
        scope = Scope('a', frozenset({'staff'}))
        base = Record('a','staff','fee','100',1,day,'fees.pdf',1,True)
        new = replace(base, revision=2, value='200', page=2)
        other = replace(new, value='private', revision=3)
        result = resolve(scope,'fee',day,[new, base, replace(other, tenant='b'),
                         replace(other, group='admin'), replace(other, approved=False),
                         replace(other, effective=date(2027, 1, 1))])
        self.assertEqual(result['answer'],'200')
        self.assertEqual(result['citations'],['fees.pdf p.2'])
        for conflict in [replace(new, value='300'), replace(new, expires=day),
                         replace(new, revoked=True), replace(new, source='')]:
            result = resolve(scope,'fee',day,[base,new,conflict])
            self.assertTrue(result['uncertainty'])
            self.assertEqual(result['citations'],[])
            self.assertEqual(result['answer'],'')
