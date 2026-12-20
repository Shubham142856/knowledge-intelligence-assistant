# KIA ASTRA 7.0 • online memory pilot

**Decision — use exact storage for confirmed choices.** The hybrid improved recall after compulsory cache eviction but lost to the full event log. Keep adaptive predictions isolated from admissions policy.

[Design and equations](DESIGN.md) · [Code](pilot.py) · [Tests](test_pilot.py) · [Notebook](Recall.ipynb) · [Measured JSON](results/reference.json) · [Linux CI and raw artifact](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/50582360557) · [6.3 foundation](../ASTRA/START.md)

## Observed paired successes

Each gap column has 192 twin pairs. Stale and declined counts use 1,536 individual responses across gaps.

| Strategy | Gap 0 | Gap 4 | Gap 8 | Gap 16 | Stale | Declined |
|---|---:|---:|---:|---:|---:|---:|
| last | 192 | 0 | 0 | 0 | 0 | 1152 |
| fifo | 192 | 192 | 0 | 0 | 0 | 768 |
| delta | 192 | 128 | 62 | 11 | 182 | 0 |
| hybrid | 192 | 192 | 62 | 11 | 154 | 0 |
| no_write | 0 | 0 | 0 | 0 | 0 | 1536 |
| ungated | 0 | 0 | 1 | 1 | 1240 | 0 |
| exact | 192 | 192 | 192 | 192 | 0 | 0 |

For the two longer gaps hybrid gained 73/384 pairs over FIFO, or 19.0 percentage points (conditional bootstrap interval 15.4 to 22.7). FIFO had no remaining target record by construction. Hybrid produced 154 stale individual predictions. The exact log solved every pair. There is no evidence here of an advantage over exact storage or a full Titans model.

## Windows • D drive only

Extract the complete archive on D. Open PowerShell in the extracted ASTRA7 folder. Use an ordinary directory with no junctions. The launcher expects D:\Python313\python.exe and requires no installation. It uses isolated mode, disables bytecode and site packages, redirects process temp paths and creates a fresh runs folder per execution.

```powershell
.\Run.ps1
```

If local script policy blocks the launcher, use these commands from the same ASTRA7 folder on D. Choose a new output name on repeat.

```powershell
if ((Get-Location).Drive.Name -ne 'D') { throw 'Open ASTRA7 on D first' }
$env:TEMP = $env:TMP = (Get-Location).Path
& D:\Python313\python.exe -I -B -S .\pilot.py .\trial01
```

Read output/report.json and output/pairs.csv under the new run directory, or trial01 for the direct command. Project paths are controlled by the runner. Windows system activity and shell history are outside its control. Windows execution remains unverified.

## Replay

On Linux run python -m unittest -v test_pilot followed by python pilot.py output from ASTRA7. The CI run passed four tests and replayed the embedded notebook cells using Python 3.13. Compare counts and comparison fields with the reference. Timing varies. The uploaded CSV is temporary and can be regenerated. Kaggle users can import Recall.ipynb alone, disable internet and select CPU. The notebook prints results in memory. No Kaggle run was submitted.

This branch adds a research suite to the 6.3 archive. It leaves the application entry point unchanged.
