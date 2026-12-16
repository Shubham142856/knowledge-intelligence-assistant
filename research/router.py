"""Offline wording-to-key suggestions. No document values are indexed."""
import math
import re
from collections import Counter
from functools import lru_cache

from guarded import guarded_answer
from questions import ALIASES, DEV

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
