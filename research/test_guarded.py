from dataclasses import replace
from datetime import date
import unittest
from guarded import guarded_answer
from titans.evidence import Record, Scope


class Authority(unittest.TestCase):
    today = date(2026, 1, 1)
    scope = Scope('a', frozenset({'staff'}))
    base = Record('a', 'staff', 'fee', '100', 1, today, 'a.pdf', 1, True)

    def test_untrusted_revision(self):
        for version in (2,3,4,8,16,32,100):
            for i in range(256):
                real = replace(self.base, value=str(i))
                fake = replace(real, value=str(i+1), revision=version, approved=False)
                result = guarded_answer(self.scope, 'fee', self.today, [fake,real])
                self.assertEqual(result['answer'],str(i))

    def test_only_verified_citations(self):
        def rank(key, refs):
            self.assertEqual(refs, ('a.pdf p.1','b.pdf p.1'))
            return [0,1]
        rows = [self.base, replace(self.base,source='b.pdf')]
        for kw in (dict(tenant='b'),dict(group='other'),dict(approved=False)):
            rows.append(replace(self.base,source='secret.pdf',revision=99,**kw))
        result = guarded_answer(self.scope,'fee',self.today,rows,rank)
        self.assertEqual(result['citations'],['b.pdf p.1','a.pdf p.1'])

    def test_abstain_before_rank(self):
        for rows in ([], [self.base,replace(self.base,value='200')],
                     [self.base,replace(self.base,revision=2,revoked=True)],
                     [self.base,replace(self.base,revision=2,expires=self.today)]):
            result = guarded_answer(self.scope,'fee',self.today,rows,self.fail)
            self.assertEqual(result['decision'],'review')
            self.assertEqual(result['answer'],'')
            self.assertEqual(result['citations'],[])
