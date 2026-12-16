# Run from the KIA-Research folder. Only reads Kaggle outputs. No submissions.
param([ValidateSet(1,2,3)][int[]]$Phase = @(1,2))
$ErrorActionPreference = 'Stop'
$cli = Join-Path $PWD '.venv\Scripts\kaggle.exe'
if (!(Test-Path $cli)) { throw 'Run this inside KIA-Research with the Kaggle venv installed.' }
$ids = @{1='kia-titans-mac-phase-1'; 2='kia-phase-2-selective-memory'; 3='kia-phase-3-paired-retention'}
$report = @()
foreach ($i in $Phase) {
    $id = 'shubhamraikwar142/' + $ids[$i]
    $status = & $cli kernels status $id
    Write-Host $status
    if ($LASTEXITCODE -ne 0 -or "$status" -notmatch '\bCOMPLETE\b') { continue }
    $folder = Join-Path $PWD ("results\phase{0}-{1}" -f $i, [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $folder -Force | Out-Null
    & $cli kernels output $id -p $folder
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $id" }
    $pattern = if ($i -eq 1) { 'metrics.jsonl' } else { 'summary.json' }
    $items = @(Get-ChildItem -Path $folder -Filter $pattern -Recurse -File)
    if (!$items.Count) { Write-Warning "No $pattern in $folder" }
    foreach ($file in $items) {
        $data = if ($i -eq 1) {
            Get-Content $file.FullName -Tail 1 | ConvertFrom-Json
        } else {
            Get-Content $file.FullName -Raw | ConvertFrom-Json
        }
        $report += [pscustomobject]@{phase=$i; run=$file.Directory.Name; data=$data}
    }
}
if ($report.Count) {
    $output = Join-Path $PWD ('kia-results-' + [guid]::NewGuid().ToString('N') + '.json')
    ConvertTo-Json -InputObject $report -Depth 20 | Set-Content -Path $output -Encoding UTF8
    Write-Host "Metrics saved to $output"
}
