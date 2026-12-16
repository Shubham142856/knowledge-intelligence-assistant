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
