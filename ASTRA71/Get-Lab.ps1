# Small fallback for failed ZIP downloads. Download only. No automatic execution.
$ErrorActionPreference = 'Stop'
if ($PSScriptRoot -notlike 'D:\*') { throw 'Save this script on D before running' }
$ref = '98c5c76c9361c3834caf58d8de3add21aee3240c'
$base = "https://raw.githubusercontent.com/Shubham142856/knowledge-intelligence-assistant/$ref/ASTRA71"
$files = [ordered]@{
    'study.json' = '5f0e04572944502fa805b26ed2f2e6c482a67ce1'
    'lab/memory.py' = 'af84b00d037869f649fb966d3b2341aadbe7f055'
    'lab/session.py' = '6cdc1e057d47073f66227d2afe4d70651e5c72a1'
    'lab/replay.py' = '2c3bd682bb3bcf848dec218baa428cbc4efa6464'
    'lab/test_lab.py' = '13d0211441998a55272ca019e6df66b354f2266b'
    'Run-Lab.ps1' = '4a60b4ad78c625d820478117964ee950cceef10d'
    'tensor/ASTRA71.ipynb' = 'c353519d9b7d1a8adbe2f24a33a298869723c031'
    'tensor/learner.py' = 'ab70bbbbd07bad8cd44546e1d368d360d22a9a48'
    'tensor/replicate.py' = 'a4023bc519861b9bc694a84ede9ca2f8a8b21b28'
    'reports/ci.json' = 'f2ccb56d077352bc8a09026d9c0b210b2d6fbe7b'
}
$folder = Join-Path $PSScriptRoot ('ASTRA71-' + [guid]::NewGuid().ToString('N'))
foreach ($item in $files.GetEnumerator()) {
    $dest = Join-Path $folder $item.Key
    New-Item -ItemType Directory -Force -Path (Split-Path $dest) | Out-Null
    curl.exe -q -fL --retry 2 --connect-timeout 15 --max-time 90 "$base/$($item.Key)" -o "$dest.part"
    if ($LASTEXITCODE -ne 0) { throw "Download failed at $dest" }
    $data = [IO.File]::ReadAllBytes("$dest.part")
    $head = [Text.Encoding]::ASCII.GetBytes("blob " + $data.Length + [char]0)
    $sha = [Security.Cryptography.SHA1]::Create()
    try {
        $hex = [BitConverter]::ToString($sha.ComputeHash([byte[]]($head+$data))).Replace('-','').ToLowerInvariant()
    } finally { $sha.Dispose() }
    if ($hex -ne $item.Value) { throw "Git blob mismatch at $dest" }
    Move-Item -LiteralPath "$dest.part" -Destination $dest
}
Write-Host "Verified lab files in $folder"
