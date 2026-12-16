# Phase 3 · Does the answer follow the evidence?

Run from research/titans with PyTorch 2.6 on CPU. No API keys, model downloads or customer data.

    python -m unittest -v test_mac test_phase2 test_retention
    python retention.py --mode mac --steps 100 --batch 8 --pairs 64
    python retention.py --mode matched --steps 100 --batch 8 --pairs 64
    python retention.py --mode dual --steps 100 --batch 8 --pairs 64
    python pointer.py

The private Kaggle package at kaggle/phase3 uses a larger exploratory budget
(300 steps, batch 16, 256 pairs per gap). Its structured control stays at the CPU
budget for reference. Keep Phase 1 and Phase 2 reports separate. The PowerShell
collector at kaggle/collect-kia.ps1 downloads existing results without pushing a job.

## Intervention

Each example has a twin with one changed byte in the highest approved revision
of the queried key. A symbolic resolver verifies both labels. Accuracy counts
individual answers. Paired accuracy requires both predictions to be correct.
Prediction change measures any top-1 response to the edit, including wrong ones.
Unrelated records are appended before the query. Training gaps are 0–2.
Evaluation uses 64 pairs at each of 0, 4 and 8 extra records in the CPU pilot.
The two answers in a pair are dependent. Treat the pair as one experimental unit.

## Model comparison

Dual MAC maintains two traces of fast weights and momentum. It reads a mixture
selected by the first byte of each segment and writes a shared candidate into both
traces after the segment. Learned interpolation rates are 0.70–1.00 and 0–0.30.
The matched control uses 0.35–0.65 for both traces with the same parameters.
The first-byte router has limited information (query segments begin with spaces).
The original MAC is a separate reference. Model training uses matched examples,
not equal elapsed time. Candidate updates still run at every token.

The pointer is privileged. It sees whether keys match, numeric revision and
approval, and copies observed values by summing attention probabilities.
It assumes fixed record offsets. The approval ablation retrains without that field.
Real records need trusted parsing, authorization and full revision history.
The enterprise evidence resolver remains independent of every learned model.

## CPU pilot findings

[Run 1](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49788414908)
and [run 2](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49788694694)
are summarized in [the report](results/phase3-cpu.json).

At seed 42 after 100 steps of 8 examples, all three MAC models scored
34/384 individually, 0/192 paired and 0/192 top-1 changes. The pointer
scored 192/192 paired with approval and 103/192 without. All 12 tests passed.
These are small synthetic diagnostics with an explicit metadata advantage.
They do not establish an advantage on real document QA or over published Titans.
Before scaling, test a single-field copy task, randomize the schema and compare
with a metadata-aware neural record encoder under matched inputs.
