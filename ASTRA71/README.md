# KIA • ASTRA 7.1 design handoff

**Decision record • 20 December 2026 • specification only**

Give applicants the latest reviewed policy and let them correct remembered preferences. Measure whether a compressed learner can help when explicit storage becomes expensive. Prefer exact state whenever it fits. This design leaves the [7.0 implementation](../ASTRA7/pilot.py), [recorded results](../ASTRA7/results/reference.json) and [6.3 verification path](../research/astra.py) intact.

## One example defines the system

A student selects Pune, switches to Mumbai and later asks “When is payment due?” The assistant suggests Mumbai and payment deadline for confirmation. It resolves the appropriate intake and programme from current approved documents after confirmation. A change to a Pune policy cannot change the student's selection. A later withdrawal of the Mumbai notice must suppress the answer even if every memory module predicts it confidently. A new account must see no prior selection. For an application deadline the system must use a different series.

## Read and build

| Document | Implementation decision |
|---|---|
| [Architecture](SYSTEM.md) | Boundaries, state machines, data contracts, scaling and recovery |
| [Learning algorithm](ALGORITHM.md) | Equations, update sequence, alternatives, training and rejection |
| [Research and novelty](RESEARCH.md) | Recent primary sources, existing methods, competing explanations |
| [Evaluation protocol](EVALUATION.md) | Independent panels, statistics, resource accounting and failure drills |
| [Frozen draft configuration](study.json) | Machine-readable starting values for the first controlled experiment |
| [Codex work orders](IMPLEMENT.md) | Dependency order, acceptance tests, environments and continuing roadmap |

## What 7.0 established

[The reference run](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/50582360557) used 768 synthetic twin pairs per method. Exact storage solved 768. FIFO solved 384. Hybrid solved 457, including 73 of 384 after eviction. It made 154 stale individual predictions. The 19-point gain at long gaps came against guaranteed FIFO misses. A different storage budget, a known queried key, and a missing unknown-key test limit the result. This is the GitHub run. The local Windows CSV has not been independently reconciled here.

**First engineering investment.** Fit a packed dictionary before training a network. On 32 keys and four labels, three bits per key represent absent or any of four values. That is 12 bytes of payload for a direct table versus 128 bytes for just the 4 × 8 float32 weights. Scope, metadata and the feature map still cost space. Under this toy workload a neural solution has a substantial burden of proof.

## Release invariants

* No learned module approves a fact, assigns permissions, reconstructs erased state or silently changes a selected programme.
* Every new method gets a versioned adapter, a paired control, measured resource use, a deletion test and a rollback route.
* Keep one stable release and many independent experiments. A failed experiment becomes a registered negative result. Do not expand deployment merely because training completed.
* Expansion has no fixed final version. Promote each capability independently when its evidence warrants that decision.
