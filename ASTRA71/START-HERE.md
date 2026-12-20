# ASTRA 7.1 • runnable research lab

Start with the [measured results](reports/RESULTS.md). This implementation adds a local reference lab, a PyTorch experiment and a fictional campus example. The [original design](README.md) is preserved as the specification. Its planned capabilities extend beyond the running code.

## Pick a path

| Goal | Entry point | Requirements |
|---|---|---|
| Reproduce paired corrections | [Run-Lab.ps1](Run-Lab.ps1) | Python 3.13 standard library on D |
| Study storage and gates | [memory.py](lab/memory.py) and [replay.py](lab/replay.py) | No additional dependencies |
| Explore preference transactions | [session.py](lab/session.py) and [tests](lab/test_lab.py) | SQLite in Python |
| Train adaptive gates | [standalone notebook](tensor/ASTRA71.ipynb) | PyTorch. CPU default, optional GPU |
| Repeat the horizon study | [replicate.py](tensor/replicate.py) alongside [learner.py](tensor/learner.py) | CI used Python 3.12 and Torch 2.6.0 CPU |
| Try verified questions | [campus.py](demo/campus.py) | Full archive, pypdf 7.4.2 and reportlab 4.5.1 |
| Investigate failures | [Diagnosis](DIAGNOSIS.md) and [portable assistant skill](skills/kia-lab/SKILL.md) | Attach Markdown to any compatible assistant |

## Windows D drive

Extract the repository on D and open PowerShell inside ASTRA71. Avoid directory junctions. Run the following separately. Each creates a fresh output path under runs. The launcher checks D paths, redirects process temporary files and disables bytecode and site packages. It does not install software. Windows-managed system activity is outside its control.

```powershell
.\Run-Lab.ps1
.\Run-Lab.ps1 -Sparse
```

A valid run has manifest.json, rows.csv and report.json. Compare scores with reports/ci.json. Check plans first. Timing and operating-system strings vary. Use a clean output directory for every retry. No overwrite is needed. If a ZIP download fails, save [Get-Lab.ps1](Get-Lab.ps1) on D, inspect it and run it from that directory. It downloads a pinned subset of ten files and checks each Git blob ID. This minimal route excludes the campus app, full design and follow-up report. Windows scripts were not run on your laptop.

## Linux CI equivalents

Run inside ASTRA71/lab for the standard-library path.

```sh
python -m unittest -v test_lab
python replay.py tiny
python replay.py sparse --panel sparse --n 1
```

The optional --primary-grid switch enumerates the larger raw comparison. It is costly because snapshots are serialized at each step. It does not enforce equal budgets, freeze tuned thresholds or select a strongest baseline. Treat it as exploratory until those checks are added.

In an isolated environment with the dependencies above run python campus.py from demo. Ask “application deadline”, choose apply_by and repeat. The demo stores the topic only when requested. It is single-user, uses the fictional date 1 May 2026, and removes the temporary database on normal exit. It has no authenticated web service. CI covers a changed PDF. The local preferences transaction is separate from document resolution.

For Kaggle import tensor/ASTRA71.ipynb alone. No datasets or internet are required when PyTorch is available. Run once on CPU before changing use_gpu. The final cell writes model weights and metrics only on Kaggle and refuses to overwrite an existing export. It does not save full optimizer state. To run the three-seed extension use both Python files in tensor with python replicate.py. No account, GPU session or external deployment was used by these instructions.

## Contract versus current implementation

| Area | Implemented | Remaining |
|---|---|---|
| M0–M2 | Historical replay, exact snapshots, paired generators, unseen queries and isolation checks | Independent labels and locked external test panel |
| M3–M4 | Scalar delta, protected covariance direction, cached corrections, dual traces, damage and random controls | Equal-budget fitting, learned rejection, logged per-write deferral matching, trace checkpoint restore |
| M5 | Tensor recurrence parity, trained gates, offline notebook and repeated fits | Full scalar-adapter parity, GPU validation, resume and equal-token controls |
| M6 | CSV, JSON, bootstrap and measured diagnostics | Confirmatory analysis with locked selection, peak RSS and latency |
| M7 | Local SQLite version invalidation, single-use confirmations, logical erasure and campus example | Real identity, authenticated API, outbox, backup erasure, reviewer UI and snapshot locking |
| M8 | Offline research separation | Independent review and consented shadow validation |

The FIFO mode preserves insertion order of distinct keys. LRU refreshes reads. Cache-only refreshes writes. Plain delta and protected-direction skip exact readout but maintain a small context buffer. The scalar implementation uses score margins, not calibrated probabilities. A rejected update marks a key unavailable on latent reads. Marker overflow clears traces. Erasure resets the entire learned adapter. The exact stores delete only the selected slot. These are conservative choices with measurable availability costs. No inference code calls paid APIs.

## Continue work

Read [the architecture](SYSTEM.md), [math](ALGORITHM.md), [prior work](RESEARCH.md), [experiment design](EVALUATION.md) and [milestone plan](IMPLEMENT.md). Preserve negative results. Keep exact lookup as a viable competitor in every new study. The portable skill is a project file and has not been installed into any account.
