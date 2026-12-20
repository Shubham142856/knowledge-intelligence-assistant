# Codex handoff • implementation backlog

Use the branch containing this folder as the design reference. Prefer a separate implementation branch. Check for uncommitted work and existing modules before choosing paths. Preserve the historical ASTRA7 files. This document describes future artifacts.

## First prompt for the linked Codex workspace

> Read ASTRA71/README.md and the linked specifications. Inspect the checkout and identify its commit. Work on M0 and M1 first. Use a separate implementation branch and preserve existing user files. Keep Windows project storage, temporary data, environments and caches on D. Run only the small synthetic CPU checks initially. Produce a reproducible command, observed outcomes, changed files, remaining failures and rollback steps. Never report planned metrics as measured.

## Candidate source tree

```text
src/kia/
  contracts/     events, scopes, versions, adapter interfaces
  policy/        series, snapshots, approval, citation verifier
  session/       confirmation, projection, erase, outbox
  retrieval/     aliases, semantic search, language adapters
  memory/        packed, lru, delta, traces, controller
  evaluation/    generator, replay, metrics, budgets, bootstrap
  service/       endpoints, authorization, telemetry
experiments/     manifests, CPU reference, Kaggle notebook builder
tests/           unit, property, integration, isolation, replay
```

The policy module must run without Torch. Keep framework imports out of core contracts. Inject a clock, store and deterministic RNG. Use typed domain errors and explicit review results. Never silently swallow a failed import, rejected write or missing benchmark arm.

## Delivery sequence

| Milestone | Dependencies | Work and exit evidence |
|---|---|---|
| M0 • reproduce | none | Run original tests and 7.0 pilot. Compare all non-timing counts with reference. Archive interpreter, paths, commit and checksum differences. If the local archive is partial, use a fresh D checkout |
| M1 • exact baseline | M0 | Define adapter interface and reference event reducer. Implement dense packed and sparse map. Round-trip every slot value and absence. Measure bytes after edits, deletion and reset. Keep the full oracle inaccessible to methods |
| M2 • generator | M1 | Generate twins, no-op and revert histories, unknowns and scope switches. Independently verify final dictionaries and forbidden leakage. Freeze a tiny golden corpus |
| M3 • scalar controls | M2 | Plain delta, protected solve, cached diff and ablations. Test isolated exact write, orthogonal no-drift, equal-key overwrite, singular-set regularization and no-write invariance |
| M4 • controller | M3 | Add fast/slow traces, invalidation markers, bounded damage and replay. Assert declined candidate leaves velocity unchanged. Account for every byte. Run a small development sweep |
| M5 • tensor parity | M4 | Port to PyTorch. Compare float64 per-event states to scalar within 1e-8 on a short well-conditioned fixture. Check finite gradients and reset masks. Build a notebook from source and verify its digest |
| M6 • study | M5 | Freeze config, select controls and run paired evaluation. Archive all failed arms and uncertainty. If the ceiling is exact, publish that result and keep learning offline |
| M7 • application | M1, M2 | Add transactional session and reviewer flow to the existing evidence resolver. Race confirm against deletion and revocation. Rehearse rollback with a stale snapshot |
| M8 • shadow trial | M6, M7 | Run in isolated synthetic replay first. Review consent and retention before any user trial. Compare suggestions without changing issued answers. Disable by feature flag |

M7 can proceed alongside the learning research. A failed research claim should never block a better exact-state product.

## Environment and experiment lifecycle

For Windows use D:\KIA-Research\ASTRA71 as the source root, D:\Python313\python.exe for the standard-library reference, and D:\KIA-Research\runtime for isolated environments and caches. Before setup check actual resolved paths, junctions, free space and interpreter compatibility. Set TEMP, TMP, PIP_CACHE_DIR, HF_HOME, TORCH_HOME, XDG_CACHE_HOME, PYTHONPYCACHEPREFIX and JUPYTER_CONFIG_DIR under the runtime directory. Use process-local settings. Reject unexpected roots. Keep datasets and run outputs outside the checkout. OS-managed files remain outside project control.

For Kaggle use an offline synthetic notebook with accelerator detection and a CPU smoke path. Start with 16 families and a single seed. Reserve GPU for tensor experiments after parity. Save parameter, optimizer, scheduler, RNG, sampler offset, hyperparameters and source digest together. Write a temporary checkpoint, validate it, then publish it atomically within the working directory. Verify saved outputs actually persist across runs before relying on resume. On memory exhaustion first reduce batch size, record effective batch and avoid changing the evaluation data. No paid service is required by the design.

Each run gets a fresh directory containing config.json, environment.json, generator.json, deterministic predictions, timing records, failures, summary and a file digest manifest. Mark it complete only after all expected strata and methods have been accounted for. Never append an interrupted partial run to final scores. CI on each change runs tiny replay, isolation and schema checks. Schedule larger experiments explicitly.

## Open-ended roadmap

| Extension | Trigger | Evidence required |
|---|---|---|
| Multilingual retrieval | Misses concentrate in another language | Independently labeled mixed-language panel, ambiguity and citation checks |
| Table and scanned PDF support | Material facts are absent from extracted prose | Rendered page and cell-level accuracy including units and exceptions |
| Learned context routing | Users repeatedly reselect the same valid context | Fewer interactions at unchanged error, scope and deletion outcomes |
| Multimodal or graph memory | Queries depend on image regions or linked policy clauses | Matched inputs and an ablation removing relations or visual features |
| Distributed service | Measured contention or recovery targets fail | Load, isolation, backup restore, failover and cost comparison |
| Research release | Repeatable gain survives independent evaluation | External replication instructions, dataset rights and limitations |

For every new direction record user problem, strongest simple solution, resource ceiling, failure threshold, data rights, decision owner and rollback. Version interfaces independently from experiments. Retire methods when simpler ones dominate. Preserve negative results and require a new held-out panel after redesign.
