# Research register • sources checked 20 December 2026

Dates below are the submission dates displayed by arXiv. These are primary research reports. Their claims require independent testing in this setting.

| Prior work | What already exists | Implication for KIA |
|---|---|---|
| [Gated Delta Networks](https://arxiv.org/abs/2412.06464), 9 Dec 2024, revised 6 Mar 2025 | Combines gating with targeted delta updates | Compare gating alone, plain delta and their combination before crediting a controller |
| [Titans](https://arxiv.org/abs/2501.00663), 31 Dec 2024 | Neural long-term memory updated at test time alongside contextual processing | Isolate update, momentum and forgetting. The proposed linear pilot does not reproduce the language architecture |
| [Kronecker Delta Rule](https://arxiv.org/abs/2610.26834), 19 Oct 2026 | Structured keys support targeted memory revision in KronLSTM | Compare structured features to random signs. A random-sign result cannot establish superiority over KronLSTM |
| [Interference-Aware DeltaNet](https://arxiv.org/abs/2611.34985), 28 Oct 2026 | Decouples write direction from evaluation key using past-key covariance and a constrained solve | Include the protected-direction control and account for covariance storage |
| [Why Edits Erase Untouched Facts](https://arxiv.org/abs/2612.13272), 8 Dec 2026 | Studies retention under revision and reversion and an idealized correction using external old values | Price access to old values, test cache misses, and use identical final dictionaries with different edit histories |

## Proposed contribution to investigate

Can a controller that observes actual predicted damage on a bounded set of recent keys decide when to defer a latent write, while an exact correction cache covers the edited item, and still improve recall **after** the cache evicts that correction?

The potential contribution is the measured trade-off among update deferral, stale answers after eviction, deletion behavior and total state under partial old-value availability. Dual memory, delta updates, momentum, protected writes and exact differences each have prior art. This targeted review does not establish priority. Before a novelty claim repeat a literature and implementation search, document overlapping methods and reproduce the closest affordable competitor.

## Competing explanations to rule out

* Better results come from the cache alone. Freeze both matrices and give the control equal total bytes.
* Deferred writes merely reduce write volume. Compare random deferral matched to development write frequency and a fixed schedule.
* The learner sees old values unavailable to competitors. Log the prior-value source per write and run a no-old-value arm.
* Gains come from abstaining more. Evaluate matched coverage, both-twin correctness and stale rate over all requests.
* The method protects only sampled keys. Measure unseen untouched keys and report selection bias.
* An exact compressed table solves the use case. Publish the cost crossover, choose the table and close that deployment question.
* Repeated edits leave identical labels but different learned state. Compare final predictions and score drift after paired edit/revert cycles against no-op histories of equal length.

## Publication package

Release a versioned generator, split manifests, method specifications, resource-accounting code, environment lock, per-family scores, failures, uncertainty intervals and a limitations section. Use synthetic or explicitly licensed data. Distinguish a paper reproduction from a simplified control. Report every preregistered primary outcome including negative results. Freeze a new test panel after any test-informed redesign.
