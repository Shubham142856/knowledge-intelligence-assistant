param([switch]$Sparse)
$ErrorActionPreference = 'Stop'
if ($PSScriptRoot -notlike 'D:\*') { throw 'Extract ASTRA71 on D first.' }
$python = 'D:\Python313\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'Missing D:\Python313\python.exe' }
$lab = Join-Path $PSScriptRoot 'lab'
$run = Join-Path $PSScriptRoot ('runs\' + [guid]::NewGuid().ToString('N'))
$before = @($env:TEMP,$env:TMP)
Push-Location -LiteralPath $lab
try {
    & $python -I -B -S -c "import pathlib,sys; assert all(pathlib.Path(p).resolve().drive.upper()=='D:' for p in [sys.executable,'.','../study.json','memory.py','session.py','replay.py','test_lab.py',sys.argv[1],*sys.path])" $run
    if ($LASTEXITCODE -ne 0) { throw 'Path check failed' }
    New-Item -ItemType Directory -Path $run | Out-Null
    $env:TEMP = $env:TMP = $run
    & $python -I -B -S -c "import sys,unittest; sys.path.insert(0,'.'); unittest.main(module='test_lab',verbosity=2)"
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
    $out = Join-Path $run 'output'
    $options = @()
    if ($Sparse) { $options = @('--panel','sparse','--n','1') }
    & $python -I -B -S -c "import runpy,sys; sys.path.insert(0,'.'); runpy.run_module('replay',run_name='__main__')" $out @options
    if ($LASTEXITCODE -ne 0) { throw 'Replay failed. Preserve the partial run for diagnosis.' }
    Write-Host "Completed $out\report.json"
} finally {
    $env:TEMP = $before[0]
    $env:TMP = $before[1]
    Pop-Location
}
