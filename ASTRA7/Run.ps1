$ErrorActionPreference = 'Stop'
$python = 'D:\Python313\python.exe'
if ($PSScriptRoot -notlike 'D:\*') { throw 'Extract the project to D first.' }
if (!(Test-Path -LiteralPath $python -PathType Leaf)) { throw 'D:\Python313\python.exe required' }
$run = Join-Path $PSScriptRoot ('runs\' + [guid]::NewGuid().ToString('N'))
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
Push-Location -LiteralPath $PSScriptRoot
try {
    New-Item -ItemType Directory -Path $run | Out-Null
    $env:TEMP = $run
    $env:TMP = $run
    & $python -I -B -S -c "import pathlib,sys; assert all(pathlib.Path(p).resolve().drive.upper()=='D:' for p in [sys.executable,'.','pilot.py','test_pilot.py',sys.argv[1],*sys.path])" $run
    if ($LASTEXITCODE -ne 0) { throw 'Python or project paths outside D detected' }
    & $python -I -B -S -c "import sys; sys.path.insert(0,'.'); import unittest; unittest.main(module='test_pilot',verbosity=2)"
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed' }
    & $python -I -B -S .\pilot.py (Join-Path $run 'output')
    if ($LASTEXITCODE -ne 0) { throw 'Pilot failed' }
    Write-Host "Results in $run\output"
} finally {
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    Pop-Location
}
