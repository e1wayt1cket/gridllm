[CmdletBinding()]
param(
    [string]$ConfigDir = ""
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    $env:PYTHONPATH = Join-Path $Root "src"

    Write-Host "== environment =="
    & python -c "import sys, yaml, numpy, pandas, torch, gurobipy as gp; m = gp.Model(); m.Params.OutputFlag = 0; m.optimize(); print('python', sys.version.split()[0]); print('gurobi', tuple(gp.gurobi.version()))"
    if ($LASTEXITCODE -ne 0) {
        [Console]::Error.WriteLine("Python, dependency or Gurobi licence check failed")
        exit 10
    }

    Write-Host "== formal manifest, budget contract and hashes =="
    # The gate selects the contract by protocol_version and reports
    # budget_contract_ok, so the v6-only training_contract.py step is not run.
    $launchArgs = @("src/run_formal_training_v8.py", "--check")
    if ($ConfigDir -ne "") { $launchArgs += @("--config-dir", $ConfigDir) }
    & python @launchArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
