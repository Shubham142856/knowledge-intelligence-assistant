import json
import unittest
from datetime import date
from tempfile import TemporaryDirectory
from unittest.mock import patch

from astra import Scope, Turn, TOPICS
from pdf_demo import fixture, DATA
from questions import ALIASES


class TestTurn(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = fixture(folder.name)
        self.scope = Scope("demo", frozenset({"public"}))
        self.day = date(2026, 5, 1)
        self.turn = Turn("annual tuition fee", self.scope, self.day)

    def answer(self):
        return self.turn.confirm("tuition", self.path, self.scope, self.day)

    def change(self, **fields):
        rows = json.loads(self.path.read_text())
        rows.append(dict(rows[0], revision=2, **fields))
        self.path.write_text(json.dumps(rows))

    def test_all_topics_and_pages(self):
        self.assertEqual(set(ALIASES), set(TOPICS))
        for i, (key, quote) in enumerate(DATA):
            topic, = [t for t, k in TOPICS.items() if k == key]
            turn = Turn(ALIASES[topic][0], self.scope, self.day)
            out = turn.confirm(topic, self.path, self.scope, self.day)
            self.assertEqual(out["answer"], quote)
            self.assertEqual(out["citations"][0]["page"], 1 + i % 2)

    @patch("astra.verified")
    def test_no_read(self, lookup):
        for question, topic in [("annual tuition fee", "housing"),
                                ("tuition and housing", "tuition"),
                                ("application fee", "")]:
            turn = Turn(question, self.scope, self.day)
            self.assertEqual(turn.confirm(topic, self.path, self.scope, self.day)["decision"], "review")
        lookup.assert_not_called()

    def test_context_and_replay(self):
        other = Scope("other", self.scope.groups)
        self.assertEqual(self.turn.confirm("tuition", self.path, other, self.day)["reason"],
                         "invalid_confirmation")
        self.assertEqual(self.answer()["reason"], "spent")

    def test_wrong_day(self):
        out = self.turn.confirm("tuition", self.path, self.scope, date(2026, 5, 2))
        self.assertEqual(out["reason"], "invalid_confirmation")

    def test_isolation(self):
        self.scope = Scope("other", self.scope.groups)
        self.turn = Turn("annual tuition fee", self.scope, self.day)
        self.assertEqual(self.answer()["reason"], "no_evidence")

    def test_same_revision_disagreement(self):
        rows = json.loads(self.path.read_text())
        rows.append(dict(rows[1], key="tuition"))
        self.path.write_text(json.dumps(rows))
        self.assertEqual(self.answer()["reason"], "conflict")

    def test_withdrawal(self):
        self.change(revoked=True)
        self.assertEqual(self.answer()["reason"], "inactive")

    def test_expired(self):
        self.change(expires=self.day.isoformat())
        self.assertEqual(self.answer()["reason"], "inactive")

    def test_tamper(self):
        (self.path.parent / "notice-1.pdf").write_bytes(b"changed")
        out = self.answer()
        self.assertEqual((out["answer"], out["citations"], out["reason"]),
                         ("", [], "verification_failed"))
