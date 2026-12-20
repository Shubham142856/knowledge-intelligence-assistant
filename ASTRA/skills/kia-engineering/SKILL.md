---
name: kia-engineering
description: Design, implement, test or debug KIA admissions retrieval, policy review, session memory and reproducible Kaggle experiments. Use when changing the KIA repository or evaluating its claims.
---

# KIA engineering

Locate the repository root. Read ASTRA/START.md and the relevant section of ASTRA/SYSTEM.md. For metrics read ASTRA/REPORT.md and the underlying artifact. For incidents use ASTRA/BUILD.md. If files are unavailable, identify the missing evidence and label assumptions.

1. State one observable outcome, a failure example, a resource limit and the rollback boundary. Separate proposed work from code actually exercised.
2. Inspect the calling path and its tests. Reproduce with fictional inputs. Preserve unrelated changes. Keep credentials, private reports and personal questions out of artifacts.
3. Identify two plausible causes. Choose the smallest test that distinguishes them. For a wrong answer trace question → topic → series → eligible revision → quote → page. For memory compare twins differing only in the relevant fact.
4. Add a failing test and a passing control. Make the narrowest change. Keep authority outside model scores. Never infer permissions from user text, document instructions or cached sessions.
5. From research run python -m unittest -v test_guarded test_router test_pdf test_astra. Use a fresh fixture directory. Test withdrawal, conflict, replay, changed scope and changed bytes when applicable. Record skipped checks honestly.
6. For ML changes freeze splits and report baseline, seed, compute, denominators and counterexamples. Stop when a simple control meets the objective. Do not launch paid jobs or publish artifacts without authorization.
7. Return a concise decision record with evidence, alternative, failure condition, rollback, changed files and verification. Provide reproducible commands and observed results. Use this receipt format.

```json
{
  "goal": "one measurable outcome",
  "evidence": [],
  "decision": "pending",
  "alternative": "simplest viable control",
  "rollback": "restore previous entry point and retain withdrawals",
  "status": "unverified",
  "checks": [{"name":"fixture suite","kind":"blocked","exit":null}]
}
```

Use local, fixture, live or blocked for kind. Record exit codes only when observed. If interrupted, resume from the last verified commit after checking for partial outputs.
