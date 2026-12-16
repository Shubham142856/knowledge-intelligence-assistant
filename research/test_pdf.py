import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from pdf_demo import fixture
from pdf_search import Scope, Search, passages, verified


class PdfTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.manifest = fixture(tmp.name)
        self.rows = json.loads(self.manifest.read_text())

    def resolve(self):
        self.manifest.write_text(json.dumps(self.rows))
        return verified(self.manifest,Scope('demo',frozenset({'public'})),date(2026,5,1))

    def test_page(self):
        docs = list(passages(self.manifest.parent/'notice-1.pdf'))
        doc = Search(docs).rank('processing','lexical')[0][0]
        self.assertEqual(doc.page,2)
        self.assertIn('INR 500',doc.text)
        self.assertNotIn('85,000',doc.text)

    def test_scope_before_open(self):
        for attr in [dict(tenant='other'),dict(group='private'),dict(approved=False)]:
            self.rows.append(dict(self.rows[0],file='absent.pdf',revision=99,**attr))
        docs, held = self.resolve()
        self.assertEqual(len(docs),8)
        self.assertFalse(held)

    def test_bad_page_and_hash(self):
        self.rows[0]['page'] = 2
        with self.assertRaises(ValueError):
            self.resolve()
        self.rows[0]['page'] = 1
        self.rows[0]['sha256'] = '0'*64
        with self.assertRaises(ValueError):
            self.resolve()

    def test_conflict(self):
        self.rows.append(dict(self.rows[1],key='tuition'))
        docs, held = self.resolve()
        self.assertEqual(held['tuition'],'conflict')
        self.assertFalse(any(d.key=='tuition' for d in docs))

    def test_supersession_and_revocation(self):
        self.rows.append(dict(self.rows[1],key='tuition',revision=2))
        docs, _ = self.resolve()
        self.assertEqual([d.page for d in docs if d.key=='tuition'],[2])
        self.rows[-1]['revoked'] = True
        docs, held = self.resolve()
        self.assertEqual(held['tuition'],'inactive')
        self.assertFalse(any(d.key=='tuition' for d in docs))
