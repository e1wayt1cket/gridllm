# Scan the full 90-day train block at four discharge asks, in three chunks.
# Each chunk writes its own JSON; a failed chunk leaves the others intact and
# names itself, so only that file has to be produced again.

param([string]$Chunks = "1,2,3")

$ErrorActionPreference = "Stop"
$env:PYTHONPATH = "src;reports/market_mechanism_audit/M2_current_mechanism_diagnosis_2026-11-25/prototype;reports/v8/prototype"
$py = "output/runtime/load_market_20261113/Scripts/python.exe"
$scan = "reports/v8/prototype/m5c2_scan.py"
$levels = "325,375,484,493"

foreach ($index in $Chunks.Split(",")) {
    $dates = (Get-Content "tmp/m5c3/train90_$index.txt" -Raw).Trim()
    & $py $scan --dates $dates --levels $levels --out "tmp/m5c3/scan_train90_c$index.json" --workers 2
    if ($LASTEXITCODE -ne 0) {
        throw "chunk $index failed with exit code $LASTEXITCODE"
    }
}
Write-Host "all three chunks written"
