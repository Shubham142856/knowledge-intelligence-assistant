# Decision design and fallback behavior

## Four independent decisions

1. **Can this user access this material?** Authenticated principal and current permissions decide. Missing identity permits only explicitly public collections. No learned feature can expand access.
2. **Which context did the user intend?** An explicit current selection takes precedence. Contradictory text prompts clarification. Remembered details are editable hints. A switch between applicants clears all prior context, even for the same counselor.
3. **Which policy applies?** Require the complete authorized series for the chosen institution, programme, intake, audience and topic. Distinguish deadline, application fee and payment deadline. Read the latest applicable approved revision before checking withdrawal or expiry. Never silently resurrect a superseded policy.
4. **What can be displayed?** Verify the current approved page and exact excerpt. On conflict or digest mismatch suppress the value. Link only authorized pages. Recheck before use if the snapshot changes.

## Temporal reasoning

Track two clocks. Event distance describes interference from intervening choices. Wall time describes potential staleness. A long quiet weekend and a busy half hour can have opposite profiles. Catalog change is a separate invalidation signal. Never infer policy validity from either clock.

At observation time accept only a confirmed preference with a valid scope and consent. A correction replaces the prior exact value and invalidates associated learned hints. At query time the elapsed distance since an observed confirmation may be known. The future delay at the moment of writing is unknown. A last-seen timestamp table is itself memory and must be counted. If that table can hold the full preference at negligible extra cost, prefer exact storage.

A possible research-only decision rule compares the expected burden of offering a hint with asking directly. Let p be calibrated probability of correct context, t the effort to verify a hint, c the cost of correcting a wrong hint and q the effort of a neutral question, all measured in the same units. Offer only if t + (1 − p)c < q. Example with t=2 seconds, c=30 seconds and q=5 seconds requires p above 0.90. Treat this as an illustration. Missing calibration defaults to a neutral question. Hard authorization and evidence constraints always apply separately.

## Failure behavior

| What breaks | What the person sees | Recovery evidence |
|---|---|---|
| Unsupported language or intent | Topic menu with a decline option | Correctly labeled held-out examples |
| Learned model unavailable or slow | Exact current selection or blank selector | Timed replay with the model disabled |
| Uncertain, unknown or conflicting preference | One targeted clarification | Wrong-context rate and coverage at a fixed threshold |
| Memory corrupted or session expired | Clean session and re-selection | Empty-state and prior-user isolation checks |
| Correction followed by cache eviction | No obsolete suggestion | Counterfactual twin and post-eviction check |
| Forget request or role change | Immediate removal of stale context | Generation invalidation and restore tests |
| Two users edit the same preference | Only one accepted version, then fresh selection | Race test against the same prior version |
| Missing, withdrawn or conflicting notice | No date or amount, explicit review status | Active, withdrawn and same-revision disagreement fixtures |
| Scanned PDF or broken table | Manual verification required | Reviewer verifies row, heading, unit and footnote |
| Index or vector service unavailable | Exact topic lookup against current verified history | Same citation under both paths |
| Source unavailable or freshness uncertain | No policy answer until current evidence is verified | Current manifest and page digest |
| Review handoff offline | Clear notice that no request was submitted | Acknowledged durable receipt before claiming success |
| Insufficient compute | Disable learned suggestions and use CPU exact lookup | Peak memory and response times on the intended laptop |
| Product saves no time | Keep the simpler handbook or source-review service | Measured net staff time including upkeep |

## Real-world limits

The existing campus code is a fictional single-user demonstration. It lacks the identity, access review, atomic document publication, shared-desk controls, retention assurance and staffed review workflow required for actual institutional use. This design proposes behavior and decision criteria only. It neither changes the running application nor creates a live service.
