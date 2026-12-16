# Phase 4 · Structured record recall

[CPU training](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49794916384)
used seeds 42, 43 and 44. Both treatments use the same examples and initializations.
From research/titans with PyTorch 2.6 on CPU:

    python -m unittest -v test_mac test_phase2 test_retention test_records
    python records.py --seed 42
    python records.py --seed 43
    python records.py --seed 44
    PYTHONPATH=. python ../diagnostics/version_stress.py

The private Kaggle package in kaggle/phase4 runs the same experiment offline on CPU.
Each run trains a separate 2,412-parameter model with structured rows, learned
query/key projections, a learned linear score for approval and version, and a
digit embedding and decoder. It does not use Titans fast weights. The auxiliary
treatment adds 0.5 times source-row cross entropy to answer cross entropy.

## Findings

Training progresses from 100 single-record steps to 150 four-key steps to 300
steps with four keys and three revisions. Batch size 32. Two digit values for
each key are excluded throughout training. The test uses those values, which
can repeat within the same key. This makes answer accuracy alone insufficient.
The paired test changes only the correct value and requires both answers correct.

All six fits reached 256/256 pairs on the eight-key test, including correct
source selection on 512/512 queries. Auxiliary supervision showed no advantage
at that ceiling. Zeroing query scores at inference reduced mean paired accuracy
to 10.48%. Hiding approval reduced it to 69.14%. These are ablations of fitted
models, not separately retrained controls. Evaluation fixtures repeat across seeds.

All models also solved the 192 Phase 3 pairs after structured parsing. Those
fixtures are known diagnostics. The byte models used a different budget and
input representation. No claims about general text, large-context retention,
enterprise readiness or superiority to Titans follow from these scores.

## Where learned authority fails

[Stress run](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49795160631)
reused six frozen checkpoints. The job depends on temporary Actions artifacts.
After expiration, reproduce locally with the commands above. See
[archived metrics](results/phase4-cpu.json).

In 256 cases per condition, only the unapproved revision number changed.
All models ranked the approved row first in every case through version 3,
then failed to rank it first even once at 4, 8, 16, 32 and 100. Answer scores
are distinct from ranking: at version 4 two runs got 15 and 2 answers right,
respectively, despite incorrect top rows. At 8 and above no answers were right.
An unbounded version score can overwhelm the learned approval bonus.

Use guarded.guarded_answer from the research directory only with trusted scope,
typed records, a single canonical key and complete authorized revision history.
The existing evidence.resolve determines the answer. An optional ranking callback
can reorder corroborating citations only. It cannot override eligibility or
introduce a source. This is an offline adapter, not a live API authorization layer.
Run python -m unittest -v test_guarded from research to repeat the
[guard checks](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49795391736).
Next test query-to-key matching on held-out language and ambiguous requests
while keeping policy authority outside the learned model.
