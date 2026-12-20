# Evidence report • 20 December 2026

**Decision.** Build the reviewed-answer workflow first. Test learned memory on a separate task where remembered context can genuinely help. The strongest failure found so far is a system that solved the training-style task and failed after a single version increment.

## What ran

| Stage | Observation | Interpretation |
|---|---|---|
| [Early MAC prototype](../research/titans/model.py) | Research implementation with separate private Kaggle runs | Keep private outputs local. Do not infer parity with Google's training |
| [3 • paired edits](../research/PHASE3.md) | CPU pilot, 100 steps. Three byte models each 34/384 individual and 0/192 paired. Privileged pointer 192/192 with approval | First check whether the prediction follows a changed fact. Structured access changes the task |
| [4 • structured records](../research/PHASE4.md) | Both treatments across three seeds solved 256/256 pairs each. Raising a distractor version from 3 to 4 drove approved selection from 256/256 to 0/256 | Keep approval outside learned scores. Reused fixtures across seeds are dependent |
| [5A • topic suggestions](../research/PHASE5A.md) | Correct option present on 32/32 then 21/24. Follow-up review cases still got menus on 7/12 | Measure wrong confirmations and review load |
| [5B • ranking](../research/results/phase5b.json) | BM25 / MiniLM / fixed blend top one = 13/32, 32/32, 25/32 on excerpts and 9/24, 23/24, 16/24 on the second full-page panel | Different questions and indexes. Review cases excluded. “Document checklist?” retrieved an application fee first |
| [5C • new CI](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/50580797712) | 23 tests passed including nine new tests. CLI emitted 30 June 2026 for confirmed application deadline | Linux Python 3.13, pypdf 7.4.2, reportlab 4.5.1. Functional checks only |

Existing reports summarize past work. Only 5C checks were rerun for this package. No new GPU training, production traffic, human study or comparison against a Google checkpoint. For private runs record notebook version, exact seed, steps, accelerator, dataset digest, per-example predictions and control in a private ledger. A RUNNING status or successful upload establishes no metric.

## Research translated into tests

The linked arXiv papers are research reports. Their results do not establish performance on KIA.

* [Titans, 31 December 2024](https://arxiv.org/abs/2501.00663) studies neural memory updated at test time. [Google's overview](https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/) explains surprise and forgetting. Compare writes enabled, the same checkpoint frozen, and a separately trained frozen control. Log write norm, proportion of nonzero updates and resets. Unexpected content alone cannot confer approval.
* [LongMemEval-V2, 12 May 2026](https://arxiv.org/abs/2605.12493) studies transfer of experience across tasks. [Complementary Curation and Consolidation, 29 October 2026](https://arxiv.org/abs/2610.39790) motivates separating episodes from consolidated memory. Test reuse of a previously confirmed programme across paraphrases and reset after a campus switch.
* [GDP.pdf, 13 July 2026](https://arxiv.org/abs/2607.11192) motivates testing visual grounding beyond clean text. Compare pages, excerpts and table crops on identical questions. Count scans as unsupported until a reviewer verifies extraction.
* [EvoTrustRAG, 8 August 2026](https://arxiv.org/abs/2608.07933) studies changing and conflicting evidence. [DeclineCraft, 20 October 2026](https://arxiv.org/abs/2610.28340) addresses abstention at corpus cutoffs. Include updates, equal-revision contradictions and questions about a future intake.

## Experiment A • does semantic fallback earn its cost?

Freeze 80 development requests and 160 independently authored test requests across four fictional campuses. Reserve two campuses and later revisions for testing. Test 80 answerable questions balanced across eight topics, 40 ambiguous or unsupported, 20 conflicts or withdrawals and 20 scope violations. Keep paraphrase families together. Have a second reviewer label expected series, answer span and reason before scoring. Keep disputed labels separate.

Compare alias-only, BM25, semantic-only and alias with semantic fallback. Freeze model revision, candidate descriptions, index and confirmation UX. Tune only on development. Separately cross the same query set with excerpt and full-page indexes. Report correct topic present, wrong single suggestions, reviews, exact quote with correct page, p50/p95 latency and peak RAM. Simulated perfect selections give an upper bound. Measure actual selection mistakes in a separate consenting usability study.

Proposed gate for further testing is at least four extra correct menus out of 80 over aliases, no increase in menus on review cases, zero unsupported disclosures and warm p95 below 2 seconds on the target laptop. Publish counts by stratum. With few campuses, report campus-level variation and avoid population claims. If the fallback fails, ship aliases for further internal testing.

## Experiment B • does dynamic memory improve delayed context?

Generate fictional sessions with a confirmed programme, changing preferences, distractors, then an underspecified follow-up. Twin each session by changing only the last confirmed programme. Require both predictions correct. Hold out wording and switch patterns. Train with gaps 0–2, evaluate 64 pairs at each gap 0, 4, 8 and 16 per seed. Use seeds 42–44 with identical episodes across methods.

1. Compare no state, last confirmed slot, bounded event log and a small MAC-style learner. Give every method the same visible events. Include a symbolic oracle to check labels. Use separate evaluation sessions and reset memory between them.
2. Start with a CPU shape check on 16 pairs. On Kaggle try 300 steps, batch 8, one seed, then expand only if a tiny overfit check succeeds and changing a relevant event changes predictions. Stop after 30 GPU minutes per pilot. Save config, checkpoint, optimizer, random states and processed episode ID for resume.
3. Ablate updates and shuffle irrelevant events. Score paired exact match, stale preference after a switch, cross-session carryover, peak memory, elapsed time and bytes of state. Report paired differences by gap and seed. Bootstrap whole episode families, keeping twins together.
4. Advance only for a gain of at least five percentage points at gaps 8–16 over the strongest practical baseline across all three seeds, with zero cross-session leakage and no higher stale rate. If a simple slot solves the task, retain it. Record the ceiling and close the experiment.

The research endpoint is a suggested context for confirmation. Authoritative policy values always come from the reviewed resolver.
