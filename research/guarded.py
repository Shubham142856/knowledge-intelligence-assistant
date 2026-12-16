"""Offline KIA adapter. Rank verified source references only, never policy authority."""
from titans.evidence import resolve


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
