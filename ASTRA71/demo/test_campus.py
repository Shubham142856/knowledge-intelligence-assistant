import tempfile
from pathlib import Path
import unittest
from campus import Store, fixture, ask


class Campus(unittest.TestCase):
    def test_recheck(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = fixture(tmp)
            db = Store(Path(tmp)/"state.db")
            try:
                def choose(menu, hint):
                    self.assertIn("apply_by", menu)
                    self.assertIsNone(hint)
                    return "apply_by"

                answer = ask(db, path, "application deadline", choose, True)
                self.assertIn("30 June 2026", answer["answer"])
                def repeat(menu, hint):
                    self.assertEqual(hint, "apply_by")
                    return hint
                (path.parent/"notice-2.pdf").write_bytes(b"changed")
                result = ask(db, path, "application deadline", repeat)
                self.assertEqual(result["decision"], "review")
                self.assertEqual(result["citations"], [])
            finally:
                db.close()
