"""Measure suggestion quality before confirmation and document lookup."""
import json
from questions import ALIASES, TEST
from router import INDEX, calibrate, examples, suggest, words


def phrase(text):
    normalized = ' ' + ' '.join(words(text)) + ' '
    found = {k for k, phrases in ALIASES.items() for p in phrases
             if ' ' + ' '.join(words(p)) + ' ' in normalized}
    return found.pop() if len(found)==1 else 'review'


def evaluate(route):
    counts = dict(correct=0, wrong=0, missed=0, correctly_deferred=0, false_route=0)
    errors = []
    for text, gold in examples(TEST):
        result = route(text)
        if gold=='review':
            kind = 'correctly_deferred' if result=='review' else 'false_route'
        else:
            kind = 'correct' if result==gold else ('missed' if result=='review' else 'wrong')
        counts[kind] += 1
        if gold!=result:
            errors.append([text,gold,result])
    return dict(counts=counts, errors=errors)


if __name__=='__main__':
    limits = calibrate()
    print('LIMITS',limits)
    for name, fn in [('phrase',phrase),('always',lambda s: INDEX.rank(s)[0][0]),
                     ('guarded',lambda s: suggest(s,limits))]:
        report=evaluate(fn)
        print('SCORE',name,json.dumps(report['counts']))
        for row in report['errors']:
            print('MISS',name,json.dumps(row))
