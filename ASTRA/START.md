# KIA · ASTRA 6.3

Engineering handoff for Phase 5C • Python 3.13 • local CPU • fictional data

Start with one question. Can an applicant distinguish the last date to apply from the last date to pay, and inspect the correct page? This slice tests that boundary. ASTRA 6.3 is a package label. KIA remains the application.

## First run on Windows

Extract the repository ZIP to a short path. Open PowerShell in the extracted directory containing research and ASTRA. Use a fresh directory on repeats. The fixture generator refuses to overwrite notices.

```powershell
py -3.13 -m venv .venv
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location research
& $python -m pip install "pypdf>=6.1,<8" "reportlab>=4.2,<5"
& $python -m unittest -v test_guarded test_router test_pdf test_astra
& $python pdf_demo.py
& $python astra.py fictional-campus/manifest.json "application deadline"
```

Type **apply_by**. Expect “The closing date for admissions is 30 June 2026.” Check notice-2.pdf page 2 and the digest. Run again with “tuition payment deadline” and type **pay_by** for 15 July on notice-3.pdf page 1. Press Enter to decline. Try “tuition and housing” to see review. The clock is fixed at 1 May 2026. All values are fictitious.

Only installation needs network access here. No API keys, GPU, Kaggle login or model downloads for this path. Use a separate environment for the [semantic benchmark](../research/PHASE5B.md).

## Read in this order

1. [Architecture and contracts](SYSTEM.md) — implemented boundaries, production design, failure decisions.
2. [Evidence and experiments](REPORT.md) — existing work, source papers, controlled experiments.
3. [Implementation schedule and incident drills](BUILD.md) — first week, later milestones, stop conditions.
4. [Portable skill](skills/kia-engineering/SKILL.md) — give the folder to an assistant that supports repository skills or attach the Markdown with the relevant files. No installation required for manual use.
5. [Reference code](../research/astra.py), [tests](../research/test_astra.py), [CI](../.github/workflows/astra-check.yml). CI is scoped to this handoff branch. Adapt triggers before merging.

The archive includes the prior repository at 105625208057ca6d052f51d7c3b3bf22d27e7489 plus this branch's work. The CLI combines the alias router with reviewed extraction. Semantic search and learned memory remain independent experiments. The original app entry point is unchanged. No hosted service, real user authentication, institution approval, private run exports or trained production model are included in this handoff.
