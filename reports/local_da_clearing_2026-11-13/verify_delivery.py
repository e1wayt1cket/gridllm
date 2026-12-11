"""Verify archived results without calling the new clearing or settlement code."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "reports/local_da_clearing_2026-11-13"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            result.update(chunk)
    return result.hexdigest()


def verify_manifest(path):
    manifest = json.loads(path.read_text())
    for name, expected in manifest["inputs"].items():
        assert sha(ROOT / name) == expected, name
    for name, expected in manifest["outputs"].items():
        assert sha(path.parent / name) == expected, name
    return manifest


def unarchive(path):
    metadata = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        def read(value):
            if isinstance(value, dict):
                if set(value) == {"npz_key", "shape"}:
                    array = archive[value["npz_key"]].copy()
                    assert list(array.shape) == value["shape"]
                    assert np.isfinite(array).all()
                    return array
                return {key: read(item) for key, item in value.items()}
            if isinstance(value, list):
                return [read(item) for item in value]
            return value
        return read(metadata)


def main():
    real = TASK / "evidence/real_day_final"
    verify_manifest(real / "manifest.json")
    day = unarchive(real / "baseline")
    relaxed = unarchive(real / "continuous_relaxation_diagnostic")
    assert day["dispatch"]["solver_status"] == relaxed["solver_status"] == 3
    assert day["dispatch"]["solution_count"] == relaxed["solution_count"] == 0
    assert not day["qualified_for_settlement"] and "pricing" not in day
    assert not (real / "settlement.json").exists()
    conflict = json.loads((real / "infeasibility_conflict.json").read_text())
    assert conflict["linear_constraints"] and conflict["variable_upper_bounds"]
    final_log = (real / "exact_solver.log").read_text()
    assert "(0 binary)" in final_log and "Model is infeasible" in final_log
    horizon = TASK / "evidence/horizon96"
    verify_manifest(horizon / "manifest.json")
    reconstructed = []
    for label in ["baseline", "ESS0_high_discharge"]:
        record = unarchive(horizon / label)
        ledger = json.loads((horizon / f"{label}_ledger.json").read_text())
        assert record["qualified_for_settlement"]
        assert record["price_qualification"] == "SMOOTH_PASS"
        assert record["dispatch"]["declared_integer_variables"] == 0
        assert record["dispatch"]["declared_binary_variables"] == 0
        assert record["physical_audit"]["passed"] and record["ac_replay"]["passed"]
        result = record["pricing"]
        price = np.tile(np.r_[np.full(8, 20.), np.full(8, 200.)], 6)
        assert np.max(abs(result["lmp_cny_mwh"][:, 0] - price)) < 1e-5
        injection = result["generation"]["PV"].copy()
        for name in [f"ESS{i}" for i in range(4)]:
            charge, discharge, energy = result["charge"][name], result["discharge"][name], result["energy"][name]
            assert np.minimum(charge, discharge).max() <= 1e-6
            assert abs(np.diff(energy) - .25 * (.92 * charge - discharge / .92)).max() < 1e-6
            assert abs(energy[0] - .8) < 1e-6 and abs(energy[-1] - .8) < 1e-6
            assert energy.min() >= .16 - 1e-6 and energy.max() <= 1.44 + 1e-6
            revenue = float(np.dot(price, discharge) * .25)
            purchase = float(np.dot(price, charge) * .25)
            degradation = float((charge + discharge).sum() * .25 * 100)
            inventory = float((energy[-1] - energy[0]) * 200)
            unit = ledger["units"][name]
            assert abs(unit["net_cash_cny"] - revenue + purchase) < 1e-5
            assert abs(unit["economic_payoff_cny"] - revenue + purchase + degradation - inventory) < 1e-5
            injection += discharge - charge
        assert abs(result["pcc_mw"] + injection - 3.).max() < 1e-6
        generator_cash = float(np.dot(price, result["generation"]["PV"]) * .25)
        assert abs(ledger["generator_payment_cny"] - generator_cash) < 1e-5
        residual = (ledger["consumer_payment_cny"] - ledger["external_net_payment_cny"]
                    - ledger["ess_net_payment_cny"] - generator_cash - ledger["operator_residual_cny"])
        assert abs(residual) < 1e-6
        assert all(p["smooth_pass"] for p in record["price_probes"])
        reconstructed.append({"scenario": label, "cash_residual_cny": residual,
                              "participant_count": len(ledger["units"]), "periods": 96})
    result = {"verdict": "PASS_ARCHIVE_AND_ACCOUNTING_RECONCILIATION",
              "synthetic_96_period_cases": reconstructed,
              "real_ieee33_day": "INFEASIBLE_EXACT_AND_RELAXED_NO_SETTLEMENT",
              "real_day_prices_qualified": False, "final_solver_log_zero_binary": True,
              "verifier_sha256": sha(__file__)}
    write_path = TASK / "evidence/verification.json"
    write_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
