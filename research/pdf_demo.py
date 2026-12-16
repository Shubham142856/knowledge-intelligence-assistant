"""Fictional two-page notices and a reproducible page retrieval benchmark."""
from pathlib import Path
import hashlib
import json
from datetime import date
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit

from pdf_search import Encoder, Search, Scope, verified, prepare

DATA = [
    ('tuition','Annual tuition for the engineering programme is INR 85,000.'),
    ('application','The application processing charge is INR 500 per form.'),
    ('housing','Hostel accommodation costs INR 4,000 a month, excluding meals.'),
    ('deadline','The closing date for admissions is 30 June 2026.'),
    ('payment','Students must pay the first tuition instalment by 15 July 2026.'),
    ('documents','Submit your academic transcript and graduation certificate at enrolment.'),
    ('refund','After withdrawal, request reimbursement from the registrar in writing.'),
    ('eligibility','Applicants need a minimum aggregate score of 60 percent to qualify.'),
]


def fixture(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for j in range(0,len(DATA),2):
        name = f'notice-{j//2+1}.pdf'
        path = folder / name
        if path.exists() or (folder/'manifest.json').exists():
            raise FileExistsError('Choose an empty fixture folder')
        pdf = Canvas(str(path), pagesize=A4, invariant=1)
        for page,(key,quote) in enumerate(DATA[j:j+2],1):
            pdf.setFillColorRGB(.04,.19,.21)
            pdf.rect(0,720,596,122,fill=1,stroke=0)
            pdf.setFillColorRGB(1,1,1)
            pdf.setFont('Helvetica-Bold',18)
            pdf.drawString(48,768,'KIA   /   Fictional campus handbook')
            pdf.setFillColorRGB(.05,.18,.2)
            pdf.setFont('Helvetica-Bold',24)
            pdf.drawString(48,642,key.capitalize())
            pdf.setFont('Helvetica',15)
            for i,line in enumerate(simpleSplit(quote,'Helvetica',15,480)):
                pdf.drawString(48,585-22*i,line)
            pdf.setFont('Helvetica',11)
            pdf.drawString(48,60,f'Demonstration only     /     Notice {j//2+1}     /     Page {page}')
            pdf.showPage()
        pdf.save()
        for page,(key,quote) in enumerate(DATA[j:j+2],1):
            rows.append(dict(tenant='demo',group='public',key=key,quote=quote,page=page,
                             file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             effective='2025-01-01',revision=1,approved=True))
    manifest = folder/'manifest.json'
    manifest.write_text(json.dumps(rows,indent=2))
    return manifest


def benchmark(manifest, encoder, raw=False):
    from questions import TEST
    docs, held = verified(manifest,Scope('demo',frozenset({'public'})),date(2026,5,1))
    assert len(docs)==8 and not held
    if raw:
        from followup import PANEL
        from pdf_search import passages
        from dataclasses import replace
        page_keys = {(d.source, d.page): d.key for d in docs}
        docs = [replace(p, key=page_keys[p.source,p.page])
                for f in sorted(manifest.parent.glob('notice-*.pdf')) for p in passages(f)]
        TEST = PANEL
    engine = Search(docs,encoder)
    keys = dict(application_fee='application',apply_by='deadline',pay_by='payment')
    results = {}
    for method in ('lexical','semantic','hybrid'):
        top1 = top3 = n = 0
        misses = []
        for key, qs in TEST.items():
            if key=='review':
                continue
            expected = keys.get(key,key)
            for query in qs:
                n += 1
                hits = [d.key for d,_ in engine.rank(query,method)]
                top1 += expected in hits[:1]
                top3 += expected in hits[:3]
                if expected not in hits[:1]:
                    misses.append([query,expected,hits[:1]])
        results[method] = dict(n=n,top1=top1,top3=top3,misses=misses)
        print('SCORE',method,n,top1,top3)
    return results


if __name__=='__main__':
    import sys
    path = fixture('fictional-campus')
    if '--benchmark' in sys.argv:
        revision = prepare()
        encoder = Encoder(revision)
        report = dict(revision=revision,methods=benchmark(path,encoder),
                      raw_followup=benchmark(path,encoder,raw=True))
        Path('benchmark.json').write_text(json.dumps(report,indent=2))
        print('REPORT', json.dumps(report))
