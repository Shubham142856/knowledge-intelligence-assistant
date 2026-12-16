import random
import unittest

import torch
from records import RecordMemory, old_pairs, sample, target, tensors, twins


class RecordTests(unittest.TestCase):
    def test_split(self):
        rng = random.Random(0)
        for held in (True, False):
            for _ in range(100):
                rows, q = sample(rng, 8, 3, held)
                self.assertTrue(all(((v-k)%10 < 2) == held for k, _, _, v in rows))
                self.assertEqual(rows[target(rows,q)][0], q)

    def test_counterfactual(self):
        for data in (twins(64,8,3,True,123), old_pairs(64,8)):
            for (r,q),(s,p) in data:
                self.assertEqual(p,q)
                self.assertEqual([i for i in range(len(r)) if r[i] != s[i]], [target(r,q)])
                self.assertEqual([a[:3] for a in r], [a[:3] for a in s])

    def test_permutation(self):
        net = RecordMemory()
        x,q,_,_ = tensors([sample(random.Random(i),4,3) for i in range(4)], 'cpu')
        a,b = net(x,q)
        c,d = net(x.flip(1),q)
        torch.testing.assert_close(a,c)
        torch.testing.assert_close(b,d.flip(1))

    def test_values_cannot_change_rank(self):
        net = RecordMemory()
        x,q,_,_ = tensors([sample(random.Random(i),4,3) for i in range(4)], 'cpu')
        a = net(x,q)[1]
        x[:,:,3] = 0
        torch.testing.assert_close(a,net(x,q)[1])
