"""Offline interactive demonstration. All values are fictional."""
from datetime import date
from router import ask, choices
from questions import TEST
from followup import PANEL
from titans.evidence import Record, Scope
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
