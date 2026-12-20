# System design • evidence first

## Running slice

```mermaid
flowchart TD
 Q[Question] --> R[router.choices]
 R -->|blocked or empty| H[Human review]
 R --> M[Up to two topics]
 M -->|decline or context changed| H
 M -->|confirmed once| K[Canonical key]
 K --> V[verified: authorized manifest and PDF pages]
 V --> G[guarded_answer and evidence.resolve]
 G -->|latest inactive or conflicting| H
 G -->|one supported value| A[Exact quotation + file + page + SHA-256]
```

[Turn](../research/astra.py) owns one interaction. [Router](../research/router.py) combines word and character features. The menu is advisory. A person can pick an incorrect topic, so display the selected meaning above the answer. The adapter translates application_fee → application, apply_by → deadline and pay_by → payment. The benchmark already translated these names locally. The new path makes that translation explicit at confirmation and tests every topic. Consolidate both mappings into one registry before adding a ninth key.

[Verification](../research/pdf_search.py) reads the trusted manifest again at confirmation. It checks authorized, approved, effective rows against file bytes and normalized page text. [Resolution](../research/titans/evidence.py) selects the greatest eligible revision. Expiry is exclusive. Revocation or disagreement at that revision sends the question to review. Retain withdrawn revisions as tombstones. Deleting them or changing approved to false may expose an old answer. A digest proves byte identity relative to a trusted manifest. An editor controlling both files can still introduce false policy.

Today a corrupt authorized document can block other topics. For eight topics this conservative failure is acceptable. A production importer should quarantine an affected series using a trusted catalog of document dependencies. If dependencies are unknown, suspend the collection.

## Next implementation • one Python service and one isolated importer

| Proposed module | Responsibility | Acceptance test |
|---|---|---|
| kia/catalog.py | SQLite transactions, immutable revisions, active snapshot pointer | Kill importer before commit. Readers see the previous complete snapshot or review |
| kia/ingest.py | Parse bounded local inputs in isolated worker, record page text and digest | Empty scans and mismatched pages enter review queue |
| kia/sessions.py | Bind one-use opaque ID to actor, tenant, group set, menu, snapshot, day, expiry | Two concurrent confirms yield at most one answer |
| kia/service.py | Authorize, confirm, resolve complete history, render excerpt | A tenant switch yields no title, matching hint or quote |
| kia/api.py | Validate requests and map internal reasons to safe responses | Client-supplied scope and file path are rejected |
| kia/eval.py | Replay frozen episodes and emit paired per-case records | Same snapshot and configuration reproduce decisions |

Keep the local CLI as an independent fallback for fictional data. Move to PostgreSQL if independent writers contend or multiple service replicas need shared transactions. Start with exact search over eight topic descriptions. Only add a vector database after measuring a latency or capacity failure.

### Data and authority

Use a series ID for each tenant, audience, programme, intake, campus, currency/unit and topic combination. Ask for missing dimensions before resolving. Never compare revision numbers across series. Store dates in the institution's timezone with an explicit evaluation day.

```sql
CREATE TABLE policies (
  series TEXT NOT NULL, revision INTEGER NOT NULL CHECK(revision > 0),
  evidence_id TEXT NOT NULL, effective TEXT NOT NULL, expires TEXT,
  disposition TEXT NOT NULL CHECK(disposition IN ('approved','withdrawn')),
  digest TEXT NOT NULL CHECK(length(digest)=64), page INTEGER NOT NULL CHECK(page>0),
  quote TEXT NOT NULL, reviewer TEXT NOT NULL,
  PRIMARY KEY(series,revision,evidence_id)
);
CREATE INDEX current_series ON policies(series,revision DESC);
```

This is a schema fragment. Add a tenant-owned series table, snapshot membership, reviewer audit trail, immutable document store and foreign keys before use. Stage drafts separately. Validate types, ISO dates, digest format and page span before approval. Preserve conflicting rows and detect disagreement explicitly. Never filter withdrawals or expired rows before selecting the current revision.

### Proposed HTTP contract

1. POST /v1/turns with {"question":"When must I apply?"}. Derive scope from the authenticated principal. Return {"decision":"choose","turn":"opaque-id","topics":["apply_by"]} or review. A suggestion contains no policy values. Use aliases or public topic descriptions only.
2. POST /v1/turns/{id}/confirm with {"topic":"apply_by"}. Reauthorize inside the transaction, consume by conditional update where used=false and expires_at>now, check snapshot and selected topic. Reject stale context and request a new turn. Make an unchanged retry return spent without disclosing previous output. Serialize against revocations.
3. Return the CLI answer shape plus snapshot, series and revision. Review always has an empty answer and citations. Use generic public reasons for unavailable evidence. Log detailed reasons only in authorized operations telemetry. Deny unauthorized callers before revealing turn existence.

The CLI lacks transactional consumption, a session store, per-user identity, a snapshot lock and a hardened parser. Its mutable in-process object is unsuitable for network use. Restrict uploads to reviewed sources. Bound bytes, pages, CPU time and memory. Keep PDF content out of tool instructions. Recheck authorization on every document preview. Avoid logging free text, paths or student identifiers. Track request ID, duration, decision, build and snapshot under a retention policy agreed with the operator.

## Dynamic routing and memory • proposed

* First apply scope and unsupported-intent checks. For clear requests show one topic. If scores are close, offer two distinct meanings with a decline option. If evidence is weak, review. Fit minimum score and margin using development data only. Recalibrate separately per language.
* Try semantic ranking over approved topic descriptions on uncertain requests. If unavailable, keep the alias menu. Compare added coverage against latency and wrong selections. For verified duplicate citations, rank only within the authorized equal-value set.
* Store conversational choices in volatile per-session state. Use them to preselect a programme for confirmation. Clear on scope change or expiry. Keep neural updates confined to isolated, resettable experiments. No cross-user learning from admissions queries.
* Keep the exact quotation as the default output. A later paraphrase layer must cite the same span and preserve amounts, units, dates, exceptions and negations. On any mismatch discard it. Defer this feature until comprehension testing shows an advantage.
