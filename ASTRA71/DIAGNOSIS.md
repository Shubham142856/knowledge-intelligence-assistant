# Engineering notebook • how to isolate failures

## A worked example

Observed behavior — short-gap training improved four-event recall and reduced sixteen-event recall. Two explanations are plausible. A gate tuned for recent labels may forget older choices. The particular random features or test draws may simply favor one configuration.

Discriminating intervention — keep architecture, optimizer, number of steps, evaluation tensors and initialization paired. Vary the training gap range. Repeat on fresh training and data seeds. Record wins and losses against fixed gates within each test batch. This changes tokens processed as well as gap range, so a causal claim about training efficiency would require equal-token training. For the next check freeze gate activations, replace only the fast decay with zero and score against a no-learning control.

Decision rule — retain the simpler incumbent when the gain vanishes across seeds, when short and long horizons conflict, or when state and coverage were unequal. Use the replay scripts as falsification tools. A high prediction score cannot grant access to records.

## Fault isolation table

| Symptom | First discriminating check | Repair | Fallback |
|---|---|---|---|
| ZIP timeout | Check raw pinned file reachability | Download small verified files with Get-Lab.ps1 | Keep current checkout, avoid extracting partial ZIP |
| Windows launcher stops | Inspect resolved D interpreter, paths and active policy | Correct root or use an approved script host | Run standard-library commands from lab on D |
| Replay count differs | Compare manifest source digests, plan and non-timing fields | Reproduce pinned commit in clean directory | Preserve both results and report discrepancy |
| Near perfect tiny accuracy | Count hits versus cache misses and compare packed exact | Add forced eviction and held-out keys | Prefer exact lookup |
| Evaluation sees hidden labels | Inspect episode tuples and method arguments | Split generator and scorer from adapter | Discard contaminated scores |
| Gates stop updating | Track mask, norm of residual, gradient norm and accepted writes | Isolate one accepted unit-vector update | Disable learned gate |
| Slow trace stays empty | Count repeated same-key confirmations in cache | Add independent repeat cases to a new diagnostic panel | Use a single trace |
| Rejected writes clear state | Trace marker count, cache eviction and reset events | Instrument overflow and distinguish reset from real retention | Prefer explicit abstention |
| Unknown key gets an answer | Compare unobserved IDs and same-feature collisions | Add priced membership test and calibrate on dev | Return no suggestion on every neural miss |
| Neural score varies by run | Freeze data separately from feature initialization | Cross seeds and verify deterministic CPU reference | Report distributions, avoid best-seed claims |
| Memory looks implausibly small | Compare dump bytes, resident memory, shared feature cache and peak process size | Include every side channel in the cost ledger | Report serialized size only |
| SQLite busy or conflict | Check two-connection race, generation and expiry | Reissue a turn after reauthorization | Show blank selector |
| Wrong PDF or missing page | Verify scope, selected topic, snapshot, digest and page in order | Quarantine the affected evidence | Review with no cached answer |
| Training interruption | Look for complete checkpoint and environment manifest | Current training is short, restart from seed | Do not splice partial episodes into scores |
| GPU out of memory | Test the same batch on CPU, record peak allocations | Reduce batch then match effective batch before comparing | Keep CPU training and record changed budget |

## Extension protocol

Add a new method behind the existing adapter. Create an explicit mode, validate input types, state the exact information available, define reset and deletion semantics and expose byte accounting. Do not silently inherit experiment-specific behavior from Memory. Test identical empty states, unknown keys, swapped labels, correction followed by eviction, interruption during state changes and cancelled confirmations. Run historical and independent panels. Report a negative result when appropriate. A new service or data type must also have a resource limit, failure signal, owner and rollback.

## Research routes

Read [RESEARCH.md](RESEARCH.md) for recent literature and [ALGORITHM.md](ALGORITHM.md) for the mathematical design. The current protected-direction control uses the bounded recent key set. Its inverse is updated by rank-one corrections. The diagonal approximation would be uninformative on equal-magnitude sign features. Replacing the encoder and the write rule together confounds attribution. Cross both choices independently. Next compare exact prior access, bounded cache prior and no prior against the same untouched probes. Count prior lookups and bytes. The practical research gap is the cost of trustworthy corrections under incomplete old-value access.
