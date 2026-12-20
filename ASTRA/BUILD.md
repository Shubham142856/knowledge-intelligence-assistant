# Build sequence and incident drills

## First seven working days

| Day | Deliverable | Done when |
|---|---|---|
| 1 | Reproduce [first run](START.md) and record package versions | All 23 tests pass. Verify both deadline pages manually |
| 2 | Extract a shared topic registry with human-readable labels | Benchmark and Turn use the same mapping. Every label round-trips |
| 3 | Add two programmes and two intakes to a second synthetic campus | An underspecified fee request asks which programme. An unauthorized campus never appears |
| 4 | Implement immutable SQLite snapshots and reviewer decisions | Revoke revision 2 and ensure revision 1 stays hidden. Interrupt import before commit |
| 5 | Add session storage and atomic confirmation | Race two clients, switch accounts, expire a turn and change a snapshot. Only the valid first request can answer |
| 6 | Add a local HTTP adapter and a two-screen interface | Keyboard-only user can select, decline, open cited page and start over. Invalid requests reveal no file detail |
| 7 | Run regression suite, review ten failures, rehearse rollback | Save environment, traces without personal data, decisions and remaining risks. Keep the service local |

Time estimates assume focused development. If storage or authorization fails, postpone the interface. In week two build the independent evaluation panel and run [experiment A](REPORT.md). In week three trial the importer with authorized public documents and manual review. Run experiment B separately as time permits.

## Failure isolation

Work on disposable copies of fictional fixtures. Record expected and actual outputs, versions and the smallest failing example. Change one variable, keep a passing control and add a regression test before broadening the fix.

| Symptom | Discriminating check | First repair and fallback |
|---|---|---|
| Python imports fail | Compare sys.executable and python -m pip --version in the same shell | Use the explicit venv interpreter. If pip is absent try its ensurepip --upgrade. Rebuild a fresh venv if mixed paths persist |
| Kaggle reports access denied | Compare authenticated owner and exact notebook URL with successful push output | Correct the slug or account. Keep private visibility. Never paste tokens into logs |
| No summary downloaded | Check status for the exact submitted version and list outputs | Wait for completion, inspect failure logs, download into a new folder. Avoid resubmitting until status is known |
| Wrong deadline | Inspect menu, confirmed key, mapped key, resolved series and cited page separately | Correct the earliest mismatch. If amount or date dimensions are unclear, request clarification |
| Relevant page ranks low | Hold question fixed and compare headings, body, excerpt and exact label | Repair extraction or add a reviewed synonym on dev. Preserve the missed case as a regression |
| New PDF fails verification | Compare approved digest and quote against the displayed page | Quarantine changed bytes. Reapprove a new version after manual review. Never replace the digest silently |
| Missing scan text | Inspect the rendered page against extracted words | Route to human transcription. Stage OCR and verify tables cell by cell |
| Model predicts one value | Count unique outputs and compare twins after a one-field edit | Check labels, masking, reset and gradient flow. Overfit 16 examples. Use the symbolic baseline if still insensitive |
| Write gate always open | Compare gate distribution, actual parameter deltas and writes-disabled predictions | Check threshold and loss scale on development. Keep the fixed baseline if updates add no value |
| Out of memory | Measure peak after load and after each batch | Reduce batch, sequence or workers separately. Use CPU aliases or stream batches. Record any changed comparison budget |
| Wrong tenant or stale policy | Reproduce with identical topics across two tenants and a withdrawal | Disable answering for the affected collection, invalidate sessions and caches, audit scope before restoring |

## Recovery and launch criteria

Roll back application code independently of policy history. Keep revocations active during recovery. If the newest policy state cannot be established, stay in review mode. On restart discard partial imports, verify committed snapshot membership and run canaries for allowed, forbidden and revoked evidence. Do not reuse pre-restart confirmations.

Before an external trial require an accountable policy reviewer, authenticated scope, isolated PDF processing, reviewed accessibility, a documented data-retention decision, incident owner and rollback drill. Count unsupported answers over all issued answers and coverage over eligible questions. Report zero denominators as undefined. A system that declines every request cannot pass the coverage gate.

## Example engineering receipt

Goal — distinguish two nearby deadlines. Observation — the router uses apply_by and pay_by while the manifest uses deadline and payment. Alternative explanation — poor retrieval. Check — bypass ranking and exercise the eight canonical phrases against known pages. Decision — use a closed translation table with explicit confirmation. Result — [CI](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/50580797712) passed the fixture suite. Remaining risk — wording outside the aliases and incorrect human choices. Rollback — use the earlier demo entry point while keeping new fixtures isolated.
