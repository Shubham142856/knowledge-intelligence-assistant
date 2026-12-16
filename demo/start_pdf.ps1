# KIA Phase 5B. Run in a dedicated directory, not an existing project.
param([switch]$LexicalOnly)
$ErrorActionPreference = 'Stop'
$base = 'https://raw.githubusercontent.com/Shubham142856/knowledge-intelligence-assistant/a5a476bb1266f5979df1a850d227b87e19af7326/research'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force -Path 'titans' | Out-Null
foreach ($file in @('pdf_search.py','pdf_demo.py','pdf-requirements.txt','guarded.py','titans/evidence.py')) {
    Invoke-WebRequest -UseBasicParsing -Uri "$base/$file" -OutFile (Join-Path $PSScriptRoot $file)
}
$python = Join-Path $PSScriptRoot '.pdf-env\Scripts\python.exe'
if (!(Test-Path $python)) {
    py -3.13 -m venv .pdf-env
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.13 environment creation failed' }
}
if ($LexicalOnly) {
    & $python -m pip install 'pypdf>=6.1,<8' 'reportlab>=4.2,<5'
} else {
    & $python -m pip install -r pdf-requirements.txt
}
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed' }
if (!(Test-Path '.\fictional-campus\manifest.json')) {
    & $python pdf_demo.py
    if ($LASTEXITCODE -ne 0) { throw 'Demo preparation failed' }
}
$method = 'lexical'
if (!$LexicalOnly) {
    $env:HF_HUB_DISABLE_XET = '1'
    & $python pdf_search.py --prepare
    if ($LASTEXITCODE -eq 0) { $method = 'semantic' }
    else { Write-Warning 'Model unavailable. Using keyword retrieval only.' }
}
& $python pdf_search.py --manifest .\fictional-campus\manifest.json --method $method
