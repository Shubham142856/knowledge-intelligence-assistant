# Evaluation protocol • freeze before running

Use [study.json](study.json). It is a proposed protocol, not a result. Freeze dataset, controller thresholds and baseline selection before unlocking test labels. Keep the 7.0 replay separate.

## Generate a family

1. Draw a deterministic stream seed from the panel, data seed, gap, cycle count and family index using a stable byte encoding and SHA-256. Record the digest. Draw feature vectors from independent feature seeds. Pair every method on the same visible stream. Never seed from the process-specific Python hash.
2. Uniformly sample the active keys without replacement. Give each a starting value. Reserve a target, unrelated edit key and untouched probe. Draw two alternative target values different from each other and the original. Twin streams differ only at that accepted target correction. Keep unconfirmed distractors identical.
3. Before that correction, perform the requested cycles of edit and revert on the unrelated key. Compare to a stream with the same number of accepted repeated unchanged values at the same positions. Both end with identical active dictionaries. Probe the untouched key after cycles and before target correction.
4. Apply the twin correction. Append g accepted edits to distinct other keys where possible, excluding the target and probe. Cycle through shuffled allowed keys when the gap exceeds the available set. Insert an unconfirmed old target value at a seeded random position. Query the target and probe. Record actual cache presence. Gap alone does not prove eviction for every policy.
5. Independently branch from the terminal snapshot to test deletion, previously unseen IDs, an account switch and an out-of-order duplicate. For the tiny full domain, use an out-of-domain ID and a deleted ID as separate tests. For sparse, sample held-out in-domain IDs. An unknown or invalidated query should abstain. Keep deletion tests separate from known-key accuracy.
6. Add a secondary stress panel with 4,096 active sparse IDs after the primary protocol. Report separately. Include hot-key skew, delayed correction, synonym remapping and high-collision feature sets one factor at a time.

The primary sparse cell uses 512 active IDs. A compact exact map can fit 4,096 bytes. This is intentional. It tests practical necessity and can yield a hard ceiling. If an exact control fits and is perfect, stop the superiority claim. The larger stress panel asks a different question. Never replace the primary endpoint after seeing it.

## Controls and accounting

Use the full exact store as a correctness oracle outside every method. Include it in competitive ranking only where measured bytes fit. Implement direct bit-packed and sparse sorted representations. Use best feasible exact variant, LRU, FIFO and cache-only methods, plain delta, protected-direction and cached-difference controls. Compare dual traces with and without damage filtering. Add a one-trace matched-width control, no momentum, no slow update, no cache, random write deferral and disabled writes. Keep architecture and training budgets visible.

Measure serialized uncompressed state after every accepted write in reference mode. Include IDs, validity bits, recency order, counters, velocities, covariance, exception markers, pending writes, old values, and any per-session encoder state. Meter peak transient workspace and process RSS separately. Publish static weight bytes, shared feature tables and CPU time. Require common preprocessing or price its differences. A server lookup is an external read with history access and latency. It must be listed as a separate method.

Float32 dual traces at 16 classes × 16 dimensions with velocities alone consume 4,096 bytes. Before running, choose the widest feasible width from 16, 8, 4, 2 with identical cache rules and measured metadata. Mark infeasible arms explicitly. Never drop metadata or count a projection seed as the whole encoder when a table is resident. Do not train a width chosen from test outcomes.

## Analysis contract

One row per method × family × feature seed × history condition. Persist study hash, code commit, generator version, seed IDs, panel, budget, gap, cycles, twin predictions, truth, rejection reasons, cache hits, stale count, probe correctness, edit count, update count, peak bytes and latency. Store timings separately from deterministic checksums.

* Primary endpoint is mean of I[both target answers correct] on edit/revert histories over the sparse primary cells in study.json. Abstentions count as failures. Average over feature seeds within each family and weight each gap × cycle × data-seed stratum equally. Five data seeds × two gaps × two cycle levels × 32 families = 640 independent generation units before feature reuse.
* Pick one strongest feasible baseline on development using the same state budget, then lock its identity. Report all baselines on test. Compute paired differences versus that locked control. Bootstrap 5,000 times within strata, resampling complete families and preserving twin, method, feature and history pairing. Report 2.5th and 97.5th percentiles and individual seed estimates. This interval is conditional on sampled seeds.
* Secondary endpoints include stale guesses per known query, correct answers per issued answer, coverage, unknown acceptance, change in untouched accuracy versus matched unchanged histories, and mean squared score drift. Undefined ratios stay undefined. Separate deterministic authorization failures from statistical model errors.
* Warm up 100 requests. Time at least 1,000 reads and writes separately on the same host, reporting p50 and p95, cold start, payload and memory. Synchronize GPU timing. Repeat in reversed method order. Separate Python overhead from batch throughput.

## Decision

Advance the experimental controller only with a paired gain of at least five percentage points, positive interval lower bound, no worse stale rate or untouched accuracy, at least 90% known coverage, at most 1% unknown acceptance, and a measured latency or memory improvement at comparable coverage. Require zero forbidden disclosures, cross-session carryover or resurrection of deleted entries in the invariant suite. A passing sample does not guarantee future safety. Record failure on any gate and preserve the simpler path.

## Failure drills

| Fault | Expected behavior | Diagnostic control |
|---|---|---|
| Old-value cache miss | No privileged prior | Deny store access and compare event logs |
| Revert collateral damage | Quantify probe decay | Identical final map and matched event count |
| Process killed mid-write | No double update on replay | Compare with uninterrupted state digest |
| Stale tensor after erase | Old generation never serves | Restore an older snapshot against current deletion ledger |
| Scope or intake changes at confirm | No stale answer | Replay request against two simultaneous revisions |
| OCR or page mismatch | Review without prose answer | Verify exact quote and digest against independent fixture |
| Metrics improve while coverage falls | Fail coverage gate | Plot risk and coverage over frozen thresholds |
| Cost exceeds state cap | Arm marked infeasible | Compare serialized state and process peak |
