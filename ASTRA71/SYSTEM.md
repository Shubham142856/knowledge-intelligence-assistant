# Architecture and contracts

## Execution paths

```mermaid
flowchart LR
  UI[Web or CLI] --> P[Identity and request validation]
  P --> T[Topic and missing dimensions]
  T --> M[Scoped suggestion service]
  M --> C[Explicit confirmation or decline]
  C --> V[Reauthorize and check snapshot]
  V --> R[Complete policy history]
  R --> Q[Quote and page or review]
  D[Isolated PDF extraction] --> A[Reviewer approval]
  A --> R
  C --> E[Accepted preference event]
  E --> X[Exact state]
  E --> H[Shadow memory]
  X --> M
  H -. evaluation only .-> B[Paired comparator]
  X --> B
```

Use a modular Python process plus isolated document worker first. Keep the suggestion service optional. If unavailable, present a blank selector. If identity or evidence is unavailable, return review. The ingestion service owns document revisions. The session service owns user choices. Evaluation sees synthetic streams by default.

## State inventory

| Component | Key and value | Mutations | Disposal |
|---|---|---|---|
| Working | scope and turn → menu, missing fields, expiry, catalog generation | create then single atomic consume | expire, logout, snapshot change |
| Episodic | scope and sequence → accepted choice and operation ID | append subject to consent | TTL, erase or compaction |
| Exact projection | scope and slot → current choice and sequence | compare and swap | invalidate before rebuild |
| Semantic | tenant, approved snapshot, encoder, language → descriptors and page IDs | immutable staged builds | retire only after readers drain |
| Neural | scope, generation, method, version → tensors and confidence metadata | shadow updates from accepted choices | reset, expiry, deletion, incompatible schema |
| Authority | tenant, series, revision, evidence ID → quote, source, digest, effective window and disposition | reviewed append plus withdrawal records | governed retention independent of user sessions |

Scope includes authenticated tenant, actor, session and permissions generation. Derive it server-side. A key names one typed slot such as preferred campus. Policy series additionally include campus, programme, intake, audience, topic and applicable units. Use unambiguous canonical IDs. Never resolve by matching free-text names across tenants.

## Service contracts

* POST /v1/turns accepts question and optional locale. Authenticate, enforce limits, resolve explicit dimensions first. Return choose with opaque turn ID, labeled options and missing fields, or review. Never expose unapproved filenames. Sensitive or ambiguous requests bypass memory.
* POST /v1/turns/{id}/confirm accepts one offered option plus a request ID. Within one transaction reauthorize, verify unspent state, expiry, actor, catalog generation and revision window. Reject stale context with a fresh selection prompt. Load complete authorized history. Recheck authority before issuing a page link.
* PUT /v1/preferences/{slot} accepts selected value, consent, expected projection version and idempotency ID. Validate against the active catalog. Commit event, projection and outbox together. Reuse of the same ID with different content is a conflict. Duplicate identical requests do not train twice.
* DELETE /v1/preferences/{slot} increments state generation and denies reads from older generations immediately. Evict derived tensors, local caches and pending events. Rebuild only from permitted surviving events. Do not claim deletion from backups until retention and restore handling are verified.
* GET /v1/evidence/{id} independently checks current visibility, revision and digest before serving the approved page. Return a generic unavailable result across inaccessible and nonexistent IDs.

Use 400 for malformed inputs, 401 for unauthenticated requests, 409 for stale versions, 429 for load limits and 503 for dependency failures. A valid but unanswerable question returns a review decision with empty answer and citations. Log reason codes internally. Do not put raw questions or user IDs in metric labels.

## Concurrency and lifecycle

1. Maintain an ordered sequence per scope. Apply each outbox record once logically using generation and sequence. Ignore duplicates. On gaps suspend shadow reads and replay a verified snapshot. Reject stale generations even after restoring a backup.
2. On contradictory user input, invalidate the old suggestion, request confirmation, and replace the exact choice only after acceptance. A document update never implies a preference update.
3. Import to a staging snapshot. Check parse limits, language, page spans, table units, revisions and reviewer identity. Verify a sample against rendered pages. Empty scans require review. Promote the manifest and index pointer atomically. Invalidate outstanding turns. On emergency withdrawal block the series immediately even if rebuilding fails.
4. Select the highest approved effective revision before testing expiry, withdrawal and disagreement. A superseded value cannot become valid solely because the current revision expired. Compare complete series, never just ranked results. Cite exact excerpts. Treat PDFs as untrusted data.
5. Keep SQLite for a local single writer. Measure lock wait, queue age, p95 latency, resident memory and rebuild duration. Move shared writes to PostgreSQL when multiple replicas or sustained lock waits require it. Use tenant partitions before adding distributed search. Compare exact vector scan with approximate retrieval under identical permission filters before switching.

## Extension contract

Every adapter exports describe, initialize, observe, suggest, reset, export_state and restore_state. Describe returns schema version, modality, capabilities, dependencies and maximum state bytes. Suggest returns candidate IDs, confidence, abstain reason and state generation. It receives no service credentials or policy values. Observe takes typed confirmed events only. The evaluator owns labels and future queries. Reject unknown schemas and nonfinite outputs. Version all artifacts together.

Register new adapters using reviewed static configuration. Never execute arbitrary plugin paths from input. Require round-trip equivalence, empty-state rejection, bounded state, isolation, interruption and deletion tests. Use additive fields with defaults within a major version. For breaking changes run dual reads on fictional traffic, compare decisions, migrate with reversible snapshots and disable old readers. A model rollback must preserve current withdrawals and deletion generations.
