# KIA Phase 2 — selective memory for changing records

Use kaggle/phase2 as a self-contained private Kaggle submission. Each run trains
from scratch. The Phase 1 checkpoint and metrics are not used. For CPU checks
from research/titans with PyTorch installed:

    python -m unittest -v test_mac test_phase2
    python pilot.py --model selective --steps 2 --batch 2 --eval-batches 1 --teacher-every 2
    python pilot.py --model selective --steps 3 --batch 2 --eval-batches 1 --teacher-every 2 --resume phase2/selective-42/latest.pt

## Design boundaries

[Google Titans](https://arxiv.org/abs/2501.00663), equations 21–31, motivates
three small byte-level reference models. MAC uses prior-segment reads. MAG gates
window attention with parallel memory. MAL feeds memory into attention. The
sliding implementations use dense causal masks, local positions and residuals,
with a short causal convolution extending receptive fields. These are adaptations,
not a replication of pretraining scale, optimized kernels or reported results.

Selective MAC evaluates every candidate segment. At its boundary a small policy
uses mean token embeddings and changes in both fast weight matrices to decide
whether to carry forward fast weights and momentum. A rejected update restores
both. Outputs within the segment cannot see that decision. Every eighth step one
random boundary is replayed with and without the update, keeping other decisions
fixed. The teacher uses the difference in final prediction losses. Only training
uses the label. A straight-through estimator, soft 60% retention target and
bounded sampling probabilities enable exploration. Evaluation thresholds logits
at zero. Fewer commits do not imply fewer computed gradients or faster inference.

## Experiment

Each episode has two fields and randomized arrival order. Unapproved changes
must be ignored. Revision 2 can replace revision 1. A later query requests
one digit. Training adds 0–2 distractors. Evaluate 0 and 4 separately.
The exact symbolic parser is the reference for this simple grammar. Digits are
uniform (10% for a constant digit). Models predict among all 256 bytes.

Use summary.json in /kaggle/working/kia_phase2. Compare selective against
normal MAC, the same selective weights with all commits, and per-example
shuffled decisions preserving the number of commits. Shuffling is a diagnostic
using the realized mask, not an online policy. A collapsed policy (all or no
commits) is inconclusive. Report parameters, steps, GPU time, peak memory,
accuracy and loss. The default 300 steps and seed 42 are exploratory.
Before claiming an improvement, repeat with seeds 42–46, report paired differences
and intervals, and test fresh held-out templates with equal wall-clock budgets.
The current models are similar in size but not exactly parameter matched.
For natural text use the Phase 1 LM trainer. Do not interpret these scores as QA.

## Enterprise boundary

evidence.resolve is an offline structured-record adapter. A trusted backend
must derive tenant and groups from the authenticated principal, restrict retrieval
before ranking, and supply the complete authorized revision history for one
policy series including revocations. Never let a model assign authority, parse
access rights from user text, or use a top-k result as a complete history.
The highest approved effective revision wins. A missing citation, expired or
revoked latest version or conflicting top values causes review. Treat dates as
effective-inclusive and expiry-exclusive. The existing query API is unchanged.
Before deployment add authenticated storage, region and tenant-specific source
policies, audit logging, deletion tests and evaluation on approved QA examples.
