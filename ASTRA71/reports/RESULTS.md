# ASTRA 7.1 • experiment record

20 December 2026 • synthetic CPU experiments • [raw diagnostic metrics](ci.json) • [per-seed follow-up](replication.json)

**Decision.** Use exact preferences and the reviewed resolver for the campus example. Keep neural predictions outside the answer path. The results support testing a delay-aware gate. They do not establish novelty, lower inference cost or superiority to a published architecture.

## Verification

* [Lab and historical replay](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/50605552060) passed nine new unit tests and four 7.0 tests. Recomputed all 7.0 method counts and the paired comparison against the archived JSON excluding timing. Raw rows were uploaded as a temporary Actions artifact.
* [Campus evidence integration](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/50605715810) passed one new tamper test and 23 inherited tests. Even when a previously chosen topic is offered, a changed source is withheld.
* [Notebook CPU run](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/50605663123) executed the notebook code cells and checked scalar recurrence against Torch float64 at 1e-10 absolute tolerance on a short sequence with a rejected event.
* [Three-seed follow-up](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/50605800789) repeated the notebook and tested 6 additional fits. Changing the rejected final label left logits unchanged.

## 1 • Counterfactual corrections

Two histories per family, with and without reversion. Table reports edit/revert histories only. Each twin has to follow a different confirmed correction. A method gets one point only for two correct predictions. Repetitions across feature seeds share underlying events.

| Method | Tiny /32 | Sparse /8 | Sparse unknown accepts /16 | Sparse peak serialized bytes |
|---|---:|---:|---:|---:|
| cache_only | 16 | 4 | 0 | 50 |
| cached_diff | 16 | 4 | 13 | 1074 |
| damage_defer | 16 | 4 | 4 | 2114 |
| dense | 32 | 8 | 0 | 40960 |
| dual_trace | 16 | 4 | 12 | 2100 |
| fifo | 16 | 4 | 0 | 50 |
| lru | 16 | 4 | 0 | 50 |
| plain_delta | 16 | 4 | 13 | 1074 |
| protected_direction | 16 | 4 | 5 | 1074 |
| random_defer | 16 | 4 | 8 | 2114 |
| sparse | 32 | 8 | 0 | 1536 |

Exact storage won. The damage threshold reduced some erroneous unknown guesses but remained unacceptable. The two-trace and damage variants had identical paired success on these small fixtures. The sparse panel has only four distinct event families before feature replication. Its results are diagnostic. The paired bootstrap in the JSON compares these two methods only. A zero interval here is no guarantee of equivalence.

Reference configuration uses one development seed, two feature seeds, gaps 0 and 16, cycles 1 and 8, four-dimensional random features and float64 serialization. The dense tiny dictionary uses 12 bytes. Payload measurements exclude shared configuration, the feature cache, Python object overhead and transient workspace. Sparse serialization sorts records. Its timing includes this work. Do not interpret the timings as service latency. The tiny domain has no unseen IDs.

## 2 • Differentiable controller

A 166-parameter network produces learning, momentum and decay coefficients for two traces from their residuals and disagreement. 40 CPU steps, seed 71, eight twin pairs per batch, training gaps 0–4. Each test gap has 128 pairs.

| Gap | Fixed | Learned |
|---:|---:|---:|
| 0 | 128 | 128 |
| 4 | 91 | 100 |
| 8 | 46 | 36 |
| 16 | 24 | 13 |

A lower last-batch loss did not predict better long-delay performance. The Torch task has no cache or unknown-query class and uses a separate generator. Its counts cannot be pooled with the CPU adapter table.

## 3 • Follow-up after observing the first result

Compare 100 optimization steps with gaps cycling over 0–4 or 0–16. Pair initialization and training seed across horizons. Three training seeds 101–103 map to three fresh evaluation seeds 301–303. Both learners and fixed rates receive identical evaluation tensors. Each row pools 384 pairs. Wins and losses compare mixed against fixed on the same pair.

| Gap | Fixed | Short | Mixed | Mixed wins | Mixed losses |
|---:|---:|---:|---:|---:|---:|
| 0 | 384 | 384 | 384 | 0 | 0 |
| 4 | 258 | 269 | 241 | 25 | 42 |
| 8 | 137 | 107 | 145 | 25 | 17 |
| 16 | 42 | 19 | 61 | 29 | 10 |
| 32 | 15 | 11 | 19 | 10 | 6 |

At gap 16 the mixed learner gained 19 pairs (4.95 percentage points) over fixed, with improvements in all three seeds. At gap 4 it lost 17 pairs. The 32-event test remains weak. Varying delays also changes total training tokens. This exploratory follow-up does not meet the five-point target at gap 16 and is outside the preregistered sparse study.

## Next discriminating experiment

Match training token counts with gradient accumulation. Cross training and evaluation seeds independently. Compare a fixed schedule, a gate using elapsed events since the last confirmation, and an oracle that knows the future gap solely as a diagnostic upper bound. Do not expose future gap to deployable models. Keep a fresh evaluation panel, train a rejection head for unknowns, and report weighted performance over a distribution chosen before seeing results. Stop if exact storage fits and dominates.
