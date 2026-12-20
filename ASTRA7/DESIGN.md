# ASTRA 7 • research specification

## What is being estimated?

When a confirmed choice has left an eight-event buffer, how often can an online linear memory recover both members of a counterfactual pair? Secondary outcomes measure stale guesses, abstentions and update cost. This pilot studies compressed context recall. It cannot establish lower compute or better factual reliability in a deployed assistant.

## Architecture and implementation status

| Layer | Representation | Lifecycle | Current implementation |
|---|---|---|---|
| Working | latest confirmed event | turn | last baseline |
| Episodic | bounded ordered events | session | eight-event FIFO, reverse lookup |
| Semantic | approved topic descriptions | catalog snapshot | [existing PDF search](../research/pdf_search.py), separate |
| Adaptive | 4 × 8 linear map | reset for each episode | online squared-loss updates |
| Authority | reviewed revision history | until superseded or withdrawn | [6.3 confirmation path](../research/astra.py), separate |

A family contains two episodes. Each begins with an old value and a confirmed replacement on the queried key. Only the replacement changes between twins. Insert one unconfirmed old value at a random position among g unrelated confirmations. Distinct replacement labels prevent a constant prediction from passing. Draw keys from 32 IDs and values from four classes. Generate 64 families for every combination of three seeds and four gaps. Feature vectors and episodes are fixed within comparisons. No offline training or model selection on this panel.

## Update rule

For key k use a fixed random sign vector x in eight dimensions scaled by 1/√8. Let e be the one-hot value, W initially zero and c the trusted confirmation bit. Use the loss L = ½‖Wx − e‖². The negative gradient is (e − Wx)xᵀ. With step size one,

    W_next = W + c (e − Wx)xᵀ
    prediction = argmax_j (W x_query)_j

An isolated confirmed write has W_next x = e because x has unit norm. At another key z the score shift equals (e − Wx) times the inner product xᵀz. That interference can corrupt earlier answers. A write costs O(classes × width). A cache lookup scans at most eight events. Hybrid writes to both memories and consults W only on a miss. Therefore its extra compute is paid even on cache hits.

The ungated ablation accepts unconfirmed writes. The disabled memory abstains throughout, so it measures availability rather than a chance classifier. The exact event log scans all confirmed records. A per-key dictionary would give the same answers in expected constant lookup time. Benchmark that implementation before making efficiency claims. Hybrid uses more state than FIFO. Compare at matched serialized byte budgets in the next study.

This linear update is a diagnostic simplification. [Titans](https://arxiv.org/abs/2501.00663) motivates test-time neural memory. Its full architecture, learned projections, momentum and language-model training are outside this pilot.

## Decision and follow-up protocol

Count a pair correct only when both outputs match. Report stale guesses and abstentions per individual response. For g ≥ 8 subtract FIFO paired success from hybrid within each family. Resample matched families 2,000 times inside each seed × gap block. The percentile interval describes episode sampling conditional on three feature maps. It excludes uncertainty over new domains. FIFO eviction is guaranteed at these gaps. A positive gap alone is insufficient for adoption.

1. Keep the exact dictionary for explicit choices. For unknown or reset keys return review. The pilot always queries a known key and its argmax can guess on an empty state. Never expose that path to applicants.
2. Build a fresh panel with returning keys, corrections, similar descriptions, unknowns and tenant switches. Freeze split by campus and paraphrase family. Use independent feature and data seeds. Compare dictionary, LRU, FIFO, semantic nearest neighbour and gated updates under measured state budgets. Include a calibrated reject threshold fitted on development only.
3. For the next neural study learn projections on synthetic sessions. Test momentum S_t = β S_prev + η(e − Wx)xᵀ and decay W_next = (1 − α)W + S_t on accepted events only. Skip both updates on rejected input. Compare β=0 and α=0 controls separately. Start with a 16-example overfit check before GPU work.
4. Require five percentage points paired improvement over the strongest feasible matched baseline for each seed, no higher stale rate, zero cross-session disclosures, and lower measured p95 latency or memory at equivalent coverage. Stop if the exact store meets the budget and wins.
5. Only then integrate a suggestion API. Bind state to authenticated actor, campus, intake and session. On a switch discard cache and W. Require explicit confirmation, then pass the selected topic through 6.3 verification using current scope and complete history. Never use W to answer policy questions or override revocation. Roll back by disabling suggestions.

## Failure drills

* Good short recall and poor delayed recall — hold the query fixed and vary the number of interfering writes. Compare orthogonal IDs with random signs.
* Stale answers — replay with the unconfirmed event removed. A remaining failure points to interference or a wrong key.
* Broad gains with many incorrect guesses — plot risk against coverage. Count abstentions separately and keep the exact fallback.
* Replay mismatch — check Python version, source digest, seed and gap. Compare predictions independently of wall-clock fields. Preserve partial output and rerun in a fresh directory.
