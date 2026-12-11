"""Retry identical conditional pricing with declared numerical settings only."""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from local_da_accounting import settle_day
from local_da_candidate import audit_candidate, build_candidate_day, candidate_model
from local_da_clearing import choose_directions, probe_prices
from run_local_da import archive_result, sha, write_json


def restore(path, arrays):
    import json
    value = json.loads(path.read_text(encoding="utf-8"))

    def visit(item):
        if isinstance(item, dict):
            if "npz_key" in item:
                return arrays[item["npz_key"]].copy()
            return {key: visit(entry) for key, entry in item.items()}
        if isinstance(item, list):
            return [visit(entry) for entry in item]
        return item

    return visit(value)


def main():
    task = Path(__file__).resolve().parent
    output = task / "pricing_refine"
    output.mkdir(exist_ok=False)
    day, rules, ratings, _, _ = build_candidate_day()
    with np.load(task / "evidence/reference/full_service.npz", allow_pickle=False) as archive:
        original = restore(task / "evidence/reference/full_service.json", archive)
    dispatch = original["dispatch"]
    assert original["physical_qualified"] and dispatch["optimal"]
    directions, idle = choose_directions(dispatch)
    configurations = [dict(BarQCPConvTol=1e-9, NumericFocus=3, ScaleFlag=2),
                       dict(BarQCPConvTol=1e-10, NumericFocus=3, ScaleFlag=2, Presolve=0, BarHomogeneous=1)]
    final = {"qualified_for_settlement": False, "price_qualification": "NOT_TESTED", "attempts": []}

    def make(settings, log_path, chosen):
        model = candidate_model(day, rules, ratings, exact=False, directions=chosen,
                                 seconds=120, log_path=log_path)
        for key, value in settings.items():
            model.model.setParam(key, value)
        return model

    for number, settings in enumerate(configurations, 1):
        folder = output / f"attempt{number}"
        folder.mkdir()
        write_json(folder / "settings.json", settings)
        model = make(settings, folder / "pricing.log", directions)
        record = {"qualified_for_settlement": False, "price_qualification": "NOT_TESTED",
                  "settings": settings, "dispatch": dispatch}
        try:
            pricing = model.solve(prices=True)
            record["pricing"] = pricing
            if pricing["optimal"] and "lmp_cny_mwh" in pricing:
                tolerance = max(.01, abs(dispatch["clearing_objective"])*1e-6)
                gap = abs(pricing["clearing_objective"]-dispatch["clearing_objective"])
                record["conditional_objective_difference_cny"] = gap
                record["pricing_audit"] = audit_candidate(day, rules, ratings, pricing)
                if gap <= tolerance and record["pricing_audit"]["passed"]:
                    voltage = np.sqrt(pricing["voltage_sq"])
                    peak = int(pricing["pcc_mw"].argmax())
                    periods = {peak}
                    binding = np.flatnonzero(((voltage <= .93+1e-6) | (voltage >= 1.05-1e-6)).any(axis=1))
                    if len(binding):
                        periods.add(int(binding[np.argmin(voltage[binding].min(axis=1))]))
                    probes = probe_prices(model, pricing, periods=sorted(periods), buses=[0,9,14,17,27,32])
                    record["price_probes"] = probes
                    record["price_qualification"] = "SMOOTH_PASS" if all(item["smooth_pass"] for item in probes) else "NONSMOOTH_OR_FAILED"
                else:
                    record["failure"] = "Objective or physical audit failed"
        finally:
            model.close()
        has_prices = pricing["optimal"] and "lmp_cny_mwh" in pricing
        if has_prices and "price_probes" in record:
            alternate_directions = {name: np.where(idle[name], -1, values) for name, values in directions.items()}
            alternate = make(settings, folder / "alternate_idle.log", alternate_directions)
            try:
                other = alternate.solve(prices=True)
            finally:
                alternate.close()
            record["alternate_idle"] = other
            stable = other["optimal"] and "lmp_cny_mwh" in other
            if stable:
                delta = abs(other["lmp_cny_mwh"]-pricing["lmp_cny_mwh"])
                record["idle_price_difference_max_cny_mwh"] = float(delta.max())
                stable = bool((delta <= np.maximum(.1, abs(pricing["lmp_cny_mwh"])*.01)).all())
                stable = stable and abs(other["clearing_objective"]-pricing["clearing_objective"]) <= tolerance
            record["idle_direction_stable"] = bool(stable)
            record["qualified_for_settlement"] = (record["price_qualification"]=="SMOOTH_PASS"
                                                    and stable and record["pricing_audit"]["passed"])
        archive_result(folder / "result", record)
        summary = {key: record[key] for key in ["qualified_for_settlement", "price_qualification",
                   "conditional_objective_difference_cny", "idle_direction_stable", "idle_price_difference_max_cny_mwh", "failure"] if key in record}
        summary.update(attempt=number, solver_status=pricing["solver_status_name"], prices_extracted="lmp_cny_mwh" in pricing)
        final["attempts"].append(summary)
        print(summary, flush=True)
        if has_prices and record.get("pricing_audit", {}).get("passed", False):
            final.update(selected_attempt=number, qualified_for_settlement=record["qualified_for_settlement"],
                         price_qualification=record["price_qualification"])
            if record["qualified_for_settlement"]:
                ledger = settle_day(day, record, inventory_price_cny_mwh=float(day.external_price_cny_mwh[-1]))
                ledger["scope"] = "Active-energy ledger; reactive service and capital costs not included"
                write_json(output / "settlement.json", ledger)
            break
    write_json(output / "summary.json", final)
    inputs = [Path(__file__), task / "PRICING_REFINE_SPEC.md", task / "evidence/manifest.json",
              ROOT / "src/local_da_candidate.py", ROOT / "src/local_da_clearing.py", ROOT / "src/local_da_operating.py"]
    write_json(output / "manifest.json", {"inputs": {str(p.relative_to(ROOT)):sha(p) for p in inputs},
                "outputs": {str(p.relative_to(output)):sha(p) for p in output.rglob("*") if p.is_file()},
                "same_physics_and_objective": True})


if __name__ == "__main__":
    main()
