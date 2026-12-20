# Evidence and realistic expectations

[Per-seed data](../ASTRA71/reports/replication.json) · [Experiment](../ASTRA71/tensor/replicate.py) · [Generator](../ASTRA71/tensor/learner.py)

## How much headroom is there?

Each cell counts pairs where both corrected preferences were recalled. Each row uses 384 pairs. A gap counts intervening events. It does not represent elapsed minutes or days.

| Gap | Fixed | Short | Mixed | Best observed within gap |
|---:|---:|---:|---:|---:|
| 0 | 384 | 384 | 384 | 384 |
| 4 | 258 | 269 | 241 | 269 |
| 8 | 137 | 107 | 145 | 145 |
| 16 | 42 | 19 | 61 | 61 |
| 32 | 15 | 11 | 19 | 19 |
| Total | 836 | 790 | 850 | 878 |

On the equal-weight historical panel the best single method scored 850/1,920 = 44.27%. Looking at the results first and selecting one method per delay gives 878/1,920 = 45.73%. All 28 additional successes come from gap 4. That is 1.46 percentage points of headroom for this specific grouping of frozen predictors. It is an optimistic retrospective calculation. It is neither a measured 7.2 score nor a bound on new models or per-example routing. The earlier five-point gain target cannot be met by such a switch on this panel.

If 10% of future queries had gap 4 and the same conditional rates held, switching perfectly at that gap would add about 0.73 points. At 50% it would add about 3.65 points. These sensitivity calculations assume unchanged conditional performance and zero routing mistakes elsewhere. No real usage distribution has been measured.

## A benchmark trap

The tensor generator always places the old and corrected values first, followed by distractors and a rejected old value. The query always names the first key. A method could store just the second label or infer gap from length. That would say little about real conversations. Also, mixed training processed more events than short training. The small number of seed pairs limits confidence.

A credible test needs arbitrary correction positions, multiple returning keys, separate clocks for time and event count, gaps with no edits, late and repeated confirmations, unknowns, erased keys and account changes. Choose the queried key after generating the stream. Hold out campuses, templates and edit patterns. Prevent future gap, evaluator labels and implicit query markers from entering the write gate. A useful falsification test is an unchanged target with the same gap but a different distractor distribution.

## Expected outcomes, ranked by confidence

| Expectation | Confidence | What would change the judgment |
|---|---|---|
| Exact state remains best for a few explicit campus and programme choices | High under stable IDs and current records | A measured storage constraint or a task requiring semantic generalization |
| A visible context selector helps staff more than an opaque neural memory | Moderate, untested with staff | Faster correct completion with suggestions in a counterbalanced comparison |
| Delay-only selection adds little on the recorded panel | High for that arithmetic, low for new data | New independent streams where the best method varies substantially by delay |
| Damage protection can reduce some stale guesses while sacrificing coverage | Plausible, preliminary | Equal-coverage comparison on unseen queries and matched state budgets |
| An adaptive gate beats an exact map in a live admissions workflow | Low | Independent, reproducible gains at matched budget and equal safety |

The [7.1 scalar diagnostic](../ASTRA71/reports/ci.json) shows four unknown-key suggestions in 16 trials for damage deferral, compared with zero for exact lookup. Those trials include repeated families. Do not generalize the percentage to customers. The scalar and neural experiments use different generators and denominators.

## A stronger research question

Can observable conflict and correction history tell an assistant when to ask a clarifying question more effectively than age alone, without increasing wrong-context answers?

Compare explicit selection, exact last confirmed state, recency alone, recency plus conflict, and a calibrated learned proposer. Keep the same evidence resolver and visibility rules. Evaluate wrong suggestions per eligible query, accepted wrong context, clarification burden, coverage, latency, state bytes and correct completion. Separate predictive risk from the evidence decision.

At fixed coverage, prefer the simplest method with the lowest wrong-context risk. At fixed risk, prefer the method that saves the most user effort after review costs. If the result depends on a single institution or wording family, report that limitation. A negative result still supports a useful exact-state application. See [prior work](../ASTRA71/RESEARCH.md) for the distinction between existing memory techniques and an unverified contribution.
