import unittest
import pilot as p


class Pilot(unittest.TestCase):
    def test_twin(self):
        for gap in p.GAPS:
            key, old, ((a, x), (b, y)) = p.twins(42, gap, 0)
            self.assertEqual(sum(u != v for u, v in zip(a, b)), 1)
            self.assertEqual(len({x,y,old}), 3)
            self.assertEqual([v for k,v,c in a if c and k == key], [old, x])

    def test_reset(self):
        for method in p.METHODS:
            vectors = p.features(42)
            before = p.predict(method, [], 2, vectors)
            p.predict(method, [(2, 3, True)], 2, vectors)
            self.assertEqual(before, p.predict(method, [], 2, vectors))

    def test_gate(self):
        events = [(2, 3, True), (2, 0, False)]
        for method in ("delta", "fifo", "hybrid", "exact"):
            self.assertEqual(p.predict(method, events, 2, p.features(42))[0], 3)
        self.assertEqual(p.predict("ungated", events, 2, p.features(42))[0], 0)

    def test_controls(self):
        rows = list(p.evaluate(3))
        self.assertEqual(len(rows), 3*4*3*7)
        for r in rows:
            if r["method"] == "exact":
                self.assertEqual(r["both"], 1)
            if r["method"] == "fifo":
                self.assertEqual(r["both"], int(r["gap"] < 8))
            if r["method"] == "no_write":
                self.assertEqual(r["abstain"], 2)
        self.assertEqual(p.comparison(rows), p.comparison(list(p.evaluate(3))))
