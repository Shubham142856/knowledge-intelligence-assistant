import concurrent.futures
from pathlib import Path
import tempfile
import unittest

from memory import Exact, Memory, METHODS, feature, direction, dot
from replay import family, rows, paired
from session import Store, Conflict


class RecallTests(unittest.TestCase):
    def test_snapshots(self):
        for sparse in (True, False):
            m = Exact(32, 4, sparse)
            for k in range(32):
                m.observe(k, k % 4)
            blob = m.dump()
            self.assertEqual(len(blob), 96 if sparse else 12)
            m.reset()
            m.restore(blob)
            self.assertEqual([m.suggest(k) for k in range(32)], [k%4 for k in range(32)])
            with self.assertRaises(ValueError):
                m.restore(blob+b"x")
            self.assertEqual(m.dump(), blob)

    def test_projection(self):
        x = feature(1, 4, 8)
        z = feature(3, 1, 8)
        u = direction(x, [z, z])
        self.assertAlmostEqual(dot(x, u), 1)
        self.assertLessEqual(abs(dot(u, z)), abs(dot(x, z))+1e-10)

    def test_all_methods(self):
        for mode in METHODS:
            m = Memory(mode, 32, 4, 1)
            empty = m.dump()
            m.observe(1, 2, False)
            self.assertEqual(m.dump(), empty)
            m.observe(1, 3)
            self.assertEqual(m.suggest(1), 3)
            m.erase(1)
            self.assertIsNone(m.suggest(1))
            self.assertEqual(m.dump(), empty)

    def test_reject_freezes_trace(self):
        m = Memory("damage_defer", 32, 4, 1, threshold=0)
        m.observe(1, 2)
        k = next(k for k in range(2, 32) if abs(dot(feature(1, 1, 8), feature(1, k, 8))) > .1)
        before = repr(m.traces)
        m.observe(k, 1)
        self.assertEqual(before, repr(m.traces))
        self.assertEqual(m.suggest(k), 1)

    def test_history(self):
        a,b = family(32, 32, 4, 201, 16, 8, 0)
        self.assertNotEqual(a[1], b[1])
        self.assertEqual(a[2:], b[2:])
        self.assertEqual({k:v for k,v,_ in a[1]}, {k:v for k,v,_ in b[1]})
        self.assertEqual(sum(x != y for x,y in zip(*a[2])), 1)

    def test_bootstrap(self):
        data = list(rows("tiny", 2, [16], [1], [201], [701], 4))
        self.assertEqual(paired(data, draws=50), paired(data, draws=50))
        with self.assertRaises(ValueError):
            paired(data+data, draws=50)


class Sessions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"demo.db"
        self.s = Store(self.path)
        self.addCleanup(self.s.close)
        self.token = self.s.issue("a","v1","city","Pune",0)

    def test_freshness(self):
        for who, version, now in [("b","v1",5), ("a","v2",5), ("a","v1",120)]:
            with self.assertRaises(Conflict):
                self.s.confirm(who,version,self.token,"id",now,True)
        self.assertIsNone(self.s.read("a","city"))

    def test_idempotency(self):
        args = ("a","v1",self.token,"id",1,True)
        self.assertEqual(self.s.confirm(*args), "accepted")
        self.assertIsNone(self.s.read("b","city"))
        self.assertEqual(self.s.read("a","city"), "Pune")
        other = self.s.issue("a","v1","city","Mumbai",2)
        self.s.erase("a","city")
        self.assertEqual(self.s.confirm(*args), "duplicate")
        with self.assertRaises(Conflict):
            self.s.confirm("a","v1",other,"id2",3,True)
        self.assertIsNone(self.s.read("a","city"))

    def test_race(self):
        def confirm(request):
            s = Store(self.path)
            try:
                return s.confirm("a","v1",self.token,request,2,True)
            except Conflict:
                return "conflict"
            finally:
                s.close()
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            self.assertCountEqual(list(pool.map(confirm, ["1","2"])), ["accepted","conflict"])
