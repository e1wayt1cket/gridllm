"""Verify a complete 96-period four-participant mechanism on an analytic bus."""

from dataclasses import replace
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from local_da_contracts import DayAheadInput, Generator, RadialNetwork, StorageBid, StorageUnit
from local_da_clearing import clear_day
from local_da_accounting import settle_day
from run_local_da import archive_result, sha, write_json

output = ROOT / "reports/local_da_clearing_2026-11-13/evidence/horizon96"
output.mkdir(exist_ok=False)
price = np.tile(np.r_[np.full(8, 20.), np.full(8, 200.)], 6)
units = tuple(StorageUnit(f"ESS{i}", 0, energy_mwh=1.6) for i in range(4))
bids = {unit.name: StorageBid(np.full(96, .4), np.full(96, .4),
                             np.full(96, 50.), np.full(96, 100.)) for unit in units}
day = DayAheadInput(RadialNetwork(1, 0, (), np.array([]), np.array([])),
                    np.full((96, 1), 3.), np.zeros((96, 1)), price,
                    units, (Generator("PV", 0, np.full(96, .2)),), bids, 0., 600.,
                    terminal_soc_equal=True)
results = []
for label, candidate in [("baseline", day),
                         ("ESS0_high_discharge", replace(day, bids={**bids, "ESS0":
                          replace(bids["ESS0"], discharge_price_cny_mwh=np.full(96, 600.))}))]:
    result = clear_day(candidate, seconds=60, log_path=output / f"{label}.log")
    assert result["qualified_for_settlement"], result
    ledger = settle_day(candidate, result, inventory_price_cny_mwh=200.)
    assert set(ledger["units"]) == set(bids)
    assert abs(ledger["cash_closure_residual_cny"]) < 1e-6
    archive_result(output / label, result)
    write_json(output / f"{label}_ledger.json", ledger)
    results.append({"scenario": label, "qualified_for_settlement": result["qualified_for_settlement"],
                    "price_qualification": result["price_qualification"],
                    "integer_variables_declared": result["dispatch"]["declared_integer_variables"],
                    "binary_variables_declared": result["dispatch"]["declared_binary_variables"],
                    "clearing_objective": result["pricing"]["clearing_objective"],
                    "simultaneous_max_mw": result["physical_audit"]["simultaneous_max_mw"],
                    "participant_payoffs_cny": {name: unit["economic_payoff_cny"] for name, unit in ledger["units"].items()},
                    "generator_payment_cny": ledger["generator_payment_cny"]})
sources = [ROOT / "src" / name for name in ["local_da_contracts.py", "local_da_clearing.py",
           "local_da_accounting.py", "run_local_da.py"]] + [Path(__file__)]
write_json(output / "manifest.json", {"status": "PASS_ANALYTIC_96_PERIOD_MECHANISM",
           "scope": "Synthetic single-bus acceptance case, not the IEEE33 real-load scenario",
           "results": results, "inputs": {str(p.relative_to(ROOT)): sha(p) for p in sources},
           "outputs": {p.name: sha(p) for p in output.iterdir() if p.is_file()}})
print(json.dumps(results), flush=True)
