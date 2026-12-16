"""CPU PDF retrieval. Only explicitly supplied local PDFs are read."""
import argparse
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader
from guarded import guarded_answer
from titans.evidence import Record, Scope


@dataclass(frozen=True)
class Passage:
    source: str
    page: int
    text: str
    digest: str
    key: str = ''


def normalize(text):
    return ' '.join(text.split())


def extract(path, digest=None):
    path = Path(path)
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if digest is not None and actual != digest:
        raise ValueError(f'Changed PDF: {path.name}. Recheck approval.')
    pdf = PdfReader(BytesIO(data))
    if pdf.is_encrypted:
        raise ValueError(f'Encrypted PDF: {path.name}')
    return [normalize(page.extract_text() or '') for page in pdf.pages], actual


def passages(path):
    pages, digest = extract(path)
    for page, text in enumerate(pages, 1):
        if not text:
            print(f'Skipped {path.name} p.{page}: no text layer. OCR needed.')
            continue
        words = text.split()
        for i in range(0, len(words), 84):
            yield Passage(path.name, page, ' '.join(words[i:i+108]), digest)
            if i+108 >= len(words):
                break


def verified(manifest, scope, day):
    """Use complete reviewed history, independent of similarity and ranking."""
    manifest = Path(manifest).resolve()
    root = manifest.parent
    rows = json.loads(manifest.read_text(encoding='utf-8-sig'))
    docs, history = {}, []
    for row in rows:
        if (row['tenant'] != scope.tenant or row['group'] not in scope.groups
                or row['approved'] is not True):
            continue
        effective = date.fromisoformat(row['effective'])
        if effective > day:
            continue
        name = row['file']
        path = (root / name).resolve()
        if path.parent != root or name != path.name or path.suffix.lower() != '.pdf':
            raise ValueError('Expected a PDF filename in the manifest directory')
        if not re.fullmatch('[a-f0-9]{64}', row['sha256']):
            raise ValueError('Missing SHA-256')
        if name not in docs:
            docs[name] = extract(path, row['sha256'])
        pages, digest = docs[name]
        page, quote = row['page'], normalize(row['quote'])
        if (digest != row['sha256'] or type(page) is not int or not 1 <= page <= len(pages)
                or not quote or quote not in pages[page-1]):
            raise ValueError(f'Unverified quotation in {name}')
        if type(row['revision']) is not int or type(row.get('revoked', False)) is not bool:
            raise ValueError('Invalid revision or revocation status')
        history.append(Record(scope.tenant, row['group'], row['key'], quote,
                              row['revision'], effective, name, page, True,
                              date.fromisoformat(row['expires']) if row.get('expires') else None,
                              row.get('revoked', False)))
    allowed, deferred = [], {}
    for key in sorted({r.key for r in history}):
        answer = guarded_answer(scope, key, day, history)
        if answer['decision'] != 'answer':
            deferred[key] = answer['reason']
            continue
        for r in history:
            if r.key == key and r.revision == answer['revision']:
                allowed.append(Passage(r.source, r.page, r.value, docs[r.source][1], key))
    return allowed, deferred


def prepare():
    from huggingface_hub import hf_hub_download
    repo = 'sentence-transformers/all-MiniLM-L6-v2'
    revision = '1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
    hf_hub_download(repo, 'onnx/model.onnx', revision=revision)
    hf_hub_download(repo, 'tokenizer.json', revision=revision)
    print('Cached MiniLM', revision)
    return revision


class Encoder:
    def __init__(self, revision):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        def cached(file):
            return hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', file,
                                   revision=revision, local_files_only=True)
        self.tokenizer = Tokenizer.from_file(cached('tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(cached('onnx/model.onnx'), opts,
                                            providers=['CPUExecutionProvider'])

    def __call__(self, texts):
        import numpy as np
        result = []
        for i in range(0, len(texts), 8):
            enc = self.tokenizer.encode_batch(texts[i:i+8])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            inputs = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
            hidden = self.session.run(None, {x.name:inputs[x.name] for x in self.session.get_inputs()})[0]
            pooled = (hidden * mask[:,:,None]).sum(1) / mask.sum(1, keepdims=True)
            result.append(pooled / np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True), 1e-9))
        return np.vstack(result)


def terms(text):
    return re.findall(r'\w+', text.casefold())


class Search:
    def __init__(self, docs, encoder=None):
        self.docs = list(docs)
        if not self.docs:
            raise ValueError('No eligible text passages')
        self.encoder = encoder
        self.counts = [Counter(terms(p.text)) for p in self.docs]
        self.df = Counter(t for c in self.counts for t in c)
        self.avg = max(1, sum(c.total() for c in self.counts)/len(self.docs))
        if encoder:
            self.emb = encoder([p.text for p in self.docs])

    def rank(self, query, method='semantic'):
        if not terms(query):
            return []
        n = len(self.docs)
        def bm25(c):
            return sum(math.log(1+(n-self.df[t]+.5)/(self.df[t]+.5)) * c[t]*2.2 /
                       (c[t]+1.2*(.25+.75*c.total()/self.avg)) for t in set(terms(query)) if t in c)
        lexical = [bm25(c) for c in self.counts]
        if method == 'lexical':
            scores = lexical
        else:
            semantic = self.emb @ self.encoder([query])[0]
            if method == 'semantic':
                scores = semantic
            else:
                peak = max(lexical) or 1
                scores = [.7*float(d)+.3*l/peak for d,l in zip(semantic, lexical)]
        return [(self.docs[i],float(scores[i])) for i in
                sorted(range(n), key=lambda j: -scores[j]) if scores[i] > 0]


CACHE = Path.home() / '.kia-minilm-revision'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('pdf', nargs='*', type=Path)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--manifest', type=Path)
    p.add_argument('--method', choices=['hybrid','semantic','lexical'], default='semantic')
    p.add_argument('--query')
    a = p.parse_args()
    if a.prepare:
        CACHE.write_text(prepare())
        return
    if bool(a.pdf) == bool(a.manifest):
        p.error('Choose either local PDF files or a reviewed manifest')
    if a.manifest:
        docs, held = verified(a.manifest, Scope('demo',frozenset({'public'})),date.today())
        print('Withheld for review:', held)
    else:
        if len({f.name.casefold() for f in a.pdf}) != len(a.pdf):
            p.error('Use distinct filenames for unambiguous citations')
        docs = [part for file in a.pdf for part in passages(file)]
        print('UNVERIFIED documents. Check versions and authority yourself.')
    if not docs:
        p.error('No searchable approved text or text layer')
    if a.method != 'lexical' and not CACHE.exists():
        p.error('Run --prepare once, or use --method lexical')
    engine = Search(docs, None if a.method == 'lexical' else Encoder(CACHE.read_text().strip()))
    print('Search excerpts only. Relevance scores are not probabilities.')
    while True:
        query = a.query if a.query is not None else input('Question (empty to exit): ')
        if not query.strip():
            break
        hits = engine.rank(query,a.method)[:3]
        if not hits:
            print('No match. Request staff review.')
        for doc,score in hits:
            print(f'[{doc.source} p.{doc.page}] {doc.key} ({score:.3f})\n{doc.text}\n')
        if a.query is not None:
            break


if __name__ == '__main__':
    main()
