import unittest
from datetime import date
from questions import ALIASES, DEV, TEST
from router import ask, calibrate, examples, suggest
from titans.evidence import Record, Scope


class Routing(unittest.TestCase):
    scope = Scope('school', frozenset({'staff'}))
    day = date(2026,1,1)

    def test_disjoint(self):
        sets = [{t.casefold() for t,_ in examples(split)} for split in (ALIASES,DEV,TEST)]
        self.assertEqual(sum(map(len,sets)),len(set.union(*sets)))

    def test_no_lookup(self):
        for text in ('','refund and tuition', 'Where is the library?', 'fees '*200):
            result = ask(text,self.scope,self.day,self.fail)
            self.assertEqual(result['decision'],'review')
            self.assertFalse(result['citations'])

    def test_confirmation(self):
        for key in (None,'refund'):
            result = ask('annual tuition fee',self.scope,self.day,self.fail,key)
            self.assertEqual(result['decision'],'confirm')
            self.assertEqual(result['suggested_key'],'tuition')
            self.assertFalse(result['answer'])

    def test_verified(self):
        def fetch(scope,key):
            self.assertEqual(scope,self.scope)
            self.assertEqual(key,'tuition')
            return [Record(t,'staff',key,v,r,self.day,'notice',1,ok)
                    for t,v,r,ok in [('school','100',1,True),('school','999',100,False),
                                     ('different','800',4,True)]]
        result = ask('annual tuition fee',self.scope,self.day,fetch,'tuition')
        self.assertEqual(result['answer'],'100')
        self.assertEqual(result['citations'],['notice p.1'])

    def test_missing(self):
        r = ask('annual tuition fee', self.scope, self.day, lambda *_: [], 'tuition')
        self.assertEqual(r['decision'],'review')
        self.assertEqual(r['answer'],'')

    def test_mixed_and_menu(self):
        from router import choices
        from followup import PANEL
        self.assertEqual(choices('Is the application fee refundable?'), [])
        for text, _ in examples(PANEL):
            self.assertLessEqual(len(choices(text)),2)
            self.assertFalse(ask(text,self.scope,self.day,self.fail)['citations'])
