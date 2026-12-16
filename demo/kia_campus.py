# titans/evidence.py
"""Offline decision adapter for complete, authorized structured policy records."""
from dataclasses import dataclass
from datetime import date
from typing import FrozenSet, Optional


@dataclass(frozen=True)
class Scope:
    tenant: str
    groups: FrozenSet[str]


@dataclass(frozen=True)
class Record:
    tenant: str
    group: str
    key: str
    value: str
    revision: int
    effective: date
    source: str
    page: int
    approved: bool
    expires: Optional[date] = None
    revoked: bool = False


def resolve(scope, key, as_of, records):
    """Call on one policy series from an authoritative store, never top-k hits."""
    def review(reason):
        return dict(answer='', citations=[], uncertainty=True, decision='review', reason=reason)
    if not scope.tenant.strip() or not key.strip():
        return review('missing_scope')
    eligible = [r for r in records if r.tenant == scope.tenant and r.key == key
                and r.group and r.group in scope.groups and r.approved is True
                and r.effective <= as_of]
    if not eligible:
        return review('no_evidence')
    revision = max(r.revision for r in eligible)
    current = [r for r in eligible if r.revision == revision]
    # A withdrawn or expired current policy cannot resurrect a superseded rule.
    if any(r.revoked or (r.expires is not None and r.expires <= as_of) for r in current):
        return review('inactive')
    if any(not r.source.strip() or r.page < 1 or not r.value.strip() for r in current):
        return review('missing_provenance')
    if len({r.value.strip() for r in current}) != 1:
        return review('conflict')
    return dict(answer=current[0].value.strip(), uncertainty=False, decision='answer',
                revision=revision, citations=sorted({f'{r.source} p.{r.page}' for r in current}))


# guarded.py
"""Offline KIA adapter. Rank verified source references only, never policy authority."""


def guarded_answer(scope, key, as_of, records, rank=None):
    """Pass complete history from a trusted store. Rank returns citation scores."""
    result = resolve(scope, key, as_of, records)
    if result['decision'] != 'answer' or rank is None:
        return result
    citations = tuple(result['citations'])
    if len(citations) > 1:
        scores = tuple(rank(key, citations))
        if len(scores) != len(citations):
            raise ValueError('Expected one score per verified citation')
        result['citations'] = [citations[i] for i in sorted(
            range(len(scores)), key=scores.__getitem__, reverse=True)]
    return result


# questions.py
"""Synthetic English questions. Each line belongs to exactly one split."""
ALIASES = {
    'tuition': ['annual tuition fee', 'course fees', 'yearly tuition cost', 'cost of classes'],
    'application_fee': ['application fee', 'registration charge', 'cost to apply', 'application form price'],
    'apply_by': ['application deadline', 'last date to apply', 'admissions close', 'submit application by when'],
    'pay_by': ['tuition payment deadline', 'last date to pay fees', 'fees due', 'tuition due date'],
    'housing': ['hostel fees', 'dorm rent', 'campus accommodation charges', 'room cost'],
    'refund': ['refund policy', 'withdrawal refund', 'get money back', 'cancel admission reimbursement'],
    'documents': ['required documents', 'admission paperwork', 'certificates needed', 'documents to upload'],
    'eligibility': ['minimum marks', 'eligibility criteria', 'required percentage', 'grades needed to qualify'],
}

DEV = {
    'tuition': ['How much is tuition per year?', 'What are the course fees?'],
    'application_fee': ['Is there an application charge?', 'How much to apply?'],
    'apply_by': ['When do admissions close?', 'Deadline to submit the application?'],
    'pay_by': ['When is tuition due?', 'When must I pay my fees?'],
    'housing': ['Tell me the hostel charge', 'What is the dorm rent?'],
    'refund': ['Can I get a refund?', 'Money back if I withdraw?'],
    'documents': ['Which documents should I upload?', 'Which certificates are needed?'],
    'eligibility': ['Minimum percentage needed?', 'What makes me eligible?'],
    'review': ['What is the fee?', 'Is it open?', 'When is the deadline?', 'What is the cost?',
               'I need a scholarship', 'Where is the campus?', 'I need help', 'Which courses exist?',
               'Tuition and hostel price?', 'Refund and deadline?', 'Is hostel rent refundable?',
               'How do I pay fees online?', 'What is the hostel deadline?', 'Can I change my application?'],
}

TEST = {
    'tuition': ['What will classes cost me annually?', 'How much is yearly tuition?',
                'Tell me the course fee amount', 'How expensive is one year of study?'],
    'application_fee': ['Price of the application form?', 'Do you charge for registration?',
                        'What does applying cost?', 'How much do I pay just to submit my form?'],
    'apply_by': ['By what date must I apply?', 'When does the application window shut?',
                 'Last day for admissions?', 'When is the applicaton deadline?'],
    'pay_by': ['When is the last day to pay tuition?', 'Are course fees due soon?',
               'Deadline for fee payment?', 'By when must fees be paid?'],
    'housing': ['How expensive are the dorms?', 'What is the hostel fee per year?',
                'What would a room on campus cost?', 'How much for student accommodation?'],
    'refund': ['Do I get my money back after cancellation?', 'Rules on refunds after withdrawal?',
               'Can the institute reimburse me if I leave?', 'Will I be refunded if I cancel?'],
    'documents': ['List the admission documents please', 'What paperwork should I bring?',
                  'Which certificates must be submitted?', 'Which files do I need to attach?'],
    'eligibility': ['What marks are necessary to qualify?', 'How high should my grades be?',
                    'Can you explain admission eligibility?', 'What percentage do I need?'],
    'review': ['How much?', 'Fees please', 'What is the last day?', 'Can I still do it?',
               'When does it start?', 'Are there any charges?', 'What are the requirements?',
               'When will it close?', 'What time does the library open?', 'How do I reset my password?',
               'Who is the principal?', 'Do you offer bus service?', 'Can I pay in installments?',
               'Are meals included in hostel fees?', 'How do I edit uploaded documents?',
               'Has my refund arrived?', 'Is the application fee refundable?',
               'Tuition price and admission deadline?', 'Hostel fees and course fees please',
               'Minimum marks and required documents?', 'Do I qualify for a fee waiver?',
               'What was the tuition fee in 2021?', 'Can I get an extension on the payment deadline?',
               'What is the deadline for hostel applications?'],
}


# followup.py
"""Second synthetic panel. Kept separate from original calibration and regression data."""
PANEL = {
    'tuition': ['What do classes cost for a year?', 'Yearly course price please', 'Tuition amount?'],
    'housing': ['How much is dorm lodging?', 'Price of campus accommodation?', 'What does a hostel room cost?'],
    'refund': ['How does withdrawal reimbursement work?', 'Tell me about refunds', 'Can I get my money back if I quit?'],
    'eligibility': ['What grades qualify me?', 'Do I meet the marks requirement?', 'Academic eligibility rules?'],
    'documents': ['Which papers are needed for admission?', 'Document checklist?', 'What certificates do I upload?'],
    'application_fee': ['Amount charged to register?', 'Is the application form free?', 'Application processing charge?'],
    'pay_by': ['When does the tuition payment fall due?', 'Fee due date please', 'Final day for paying course fees?'],
    'apply_by': ['When will applications close?', 'What is the admission cutoff date?', 'Final day to apply?'],
    'review': ['Can the registration charge be refunded?', 'Are hostel payments refundable?',
               'Can I have more time to pay tuition?', 'Is this fee optional?', 'Tell me everything',
               'My refund is late', 'When is the first class?', 'Which programs offer scholarships?',
               'Where should I submit my certificates?', 'Do you have a phone number?',
               'Can I apply without paying?', 'When will the merit list be released?'],
}


# router.py
"""Offline wording-to-key suggestions. No document values are indexed."""
import math
import re
from collections import Counter
from functools import lru_cache


STOP = set("the a an how do did is it what to for will does i can you my me are should of per much there be have with please".split())
SPECIAL = re.compile(r"\b(and|or|waiver|extension|scholarship|installments?|online|meals?|edit|change|status|arrived|paid already|last year|previous|not|except|refund status|\d{4})\b|[&+]", re.I)


def words(text):
    return [w for w in re.findall('[a-z0-9]+', text.lower()) if w not in STOP]


def features(text):
    out = Counter()
    for word in words(text):
        out['word:' + word] += 2
        w = '^' + word + '$'
        for n in (3, 4):
            for i in range(len(w)-n+1):
                out[w[i:i+n]] += .45
    return out


class Index:
    def __init__(self, aliases):
        self.docs = [(key, phrase) for key, items in aliases.items() for phrase in items]
        df = Counter(f for _, p in self.docs for f in features(p))
        self.idf = {f: 1 + math.log((1+len(self.docs))/(1+n)) for f,n in df.items()}
        self.vectors = [(key, self.vector(p)) for key,p in self.docs]

    def vector(self, text):
        raw = {f: v*self.idf[f] for f,v in features(text).items() if f in self.idf}
        norm = math.sqrt(sum(v*v for v in raw.values())) or 1.
        return {f:v/norm for f,v in raw.items()}

    def rank(self, text):
        q = self.vector(text)
        best = {}
        for key, vec in self.vectors:
            score = sum(value*vec.get(f,0) for f,value in q.items())
            best[key] = max(best.get(key,0), score)
        return sorted(best.items(), key=lambda row: -row[1])


INDEX = Index(ALIASES)


def blocked(text):
    combined = (re.search('refund|reimburs|money back', text, re.I) and
                re.search('fee|charge|price|cost|payment|tuition|rent', text, re.I))
    return not text.strip() or len(text)>500 or SPECIAL.search(text) or combined


def choices(text):
    if blocked(text):
        return []
    top = suggest(text, calibrate())
    if top != 'review':
        return [top]
    return [k for k,s in INDEX.rank(text)[:2] if s >= .20]


def suggest(text, limits):
    if blocked(text):
        return 'review'
    (key, first), (_, second) = INDEX.rank(text)[:2]
    if first < limits[0] or first-second < limits[1]:
        return 'review'
    return key


def examples(split):
    return [(text,key) for key,items in split.items() for text in items]


@lru_cache(maxsize=1)
def calibrate():
    # Tune on DEV only. An incorrect route is costlier than requesting review.
    options = []
    for floor in (.2,.3,.4,.5,.6,.7,.8,.9,1.01):
        for margin in (.05,.1,.2,.3,.4):
            good = bad = 0
            for text, key in examples(DEV):
                pred = suggest(text, (floor,margin))
                if pred != 'review':
                    good += pred == key
                    bad += pred != key
            options.append((good - 5*bad, -bad, floor, margin))
    return max(options)[2:]


def ask(text, scope, as_of, history, confirmed_key=None):
    """history(scope, key) fetches complete authorized history after confirmation."""
    options = choices(text)
    if confirmed_key not in options:
        return dict(answer='', citations=[], uncertainty=True, choices=options,
                    decision='review' if not options else 'confirm',
                    suggested_key=options[0] if len(options)==1 else None)
    key = confirmed_key
    return guarded_answer(scope, key, as_of, history(scope, key))


# campus.py
"""Offline interactive demonstration. All values are fictional."""
from datetime import date
import json
import sys


LABELS = {'tuition':'Annual tuition amount', 'application_fee':'Application fee amount',
          'apply_by':'Application deadline', 'pay_by':'Tuition payment deadline',
          'housing':'Hostel price', 'refund':'General withdrawal policy',
          'documents':'Required documents', 'eligibility':'Minimum marks'}
VALUES = {'tuition':'INR 85,000', 'application_fee':'INR 500', 'apply_by':'30 June 2026',
          'pay_by':'15 July 2026', 'housing':'INR 4,000 per month',
          'refund':'Submit a withdrawal request to the registrar for review.',
          'documents':'Transcript and graduation certificate', 'eligibility':'60%'}
DAY = date(2026, 5, 1)
SCOPE = Scope('fictional', frozenset({'public'}))


def history(scope, key):
    page = list(LABELS).index(key)+1
    return [Record('fictional','public',key,VALUES[key],1,DAY,'Demo handbook',page,True),
            Record('fictional','public',key,'UNAPPROVED',100,DAY,'Draft',1,False)]


def metrics(panel):
    totals = dict(in_menu=0, answerable=0, single_correct=0, review=0, review_with_menu=0)
    for gold, examples in panel.items():
        for text in examples:
            menu = choices(text)
            if gold == 'review':
                totals['review'] += 1
                totals['review_with_menu'] += bool(menu)
            else:
                totals['answerable'] += 1
                totals['in_menu'] += gold in menu
                totals['single_correct'] += menu == [gold]
    return totals


def main():
    if '--evaluate' in sys.argv:
        for name, panel in [('original', TEST), ('followup', PANEL)]:
            print('MENU', name, json.dumps(metrics(panel)))
        return
    print('FICTIONAL CAMPUS | May 2026 | Type quit to exit')
    while True:
        text = input('Question: ').strip()
        if text.lower() in ('quit','exit'):
            return
        options = ask(text,SCOPE,DAY,history)['choices']
        for i,key in enumerate(options,1):
            print(i,LABELS[key])
        if not options:
            print('Staff review needed. Please rephrase or contact admissions.')
            continue
        choice = input('Choose the exact topic, or press Enter for staff review: ').strip()
        if choice not in [str(i+1) for i in range(len(options))]:
            print('Staff review needed.')
            continue
        key = options[int(choice)-1]
        result = ask(text,SCOPE,DAY,history,key)
        if result['decision']=='answer':
            print(LABELS[key], result['answer'], ' | '.join(result['citations']))
        else:
            print('Staff review needed.')


if __name__=='__main__':
    main()
