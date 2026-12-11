"""Full-information storage profit probe for the local day-ahead market.

Three layers, kept separate because they answer different questions:

1. Price-taker LP bound. The fleet quotes zero quantity, the day clears, and
   each unit's own bus LMP is used as an exogenous price series. A unit then
   chooses its charge/discharge schedule freely. This is an upper bound on what
   the market could pay if the unit's own dispatch did not move prices.
2. Mechanism-realised profit. The day clears again with constant quotes and the
   unit is paid its own bus LMP on the settled legs. The gap to the bound is
   what the quote mechanism costs.
3. Normality. Physical audits, AC replay, SOC and voltage bounds, gateway
   import, LMP range and the settlement ledger's closure residual.

Diagnostic only. Nothing here trains, selects or qualifies a policy.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from local_da_accounting import unit_cash
from local_da_clearing import clear_day
from local_da_days import load_pair
from local_da_days_v8 import window_day_v8
from local_da_settlement_v8 import settlement_prices_v8, settle_day_v8

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "reports/candidate_days_v3_2026-11-17/evidence"
QUALIFICATION = ROOT / "reports/v8/qualification_summary.json"
OUT = ROOT / "reports/dev_full_info_2026-12-09"

DT = 0.25
TRUTHFUL = np.array([0.0, 0.4, 0.0, 0.4])
ASK_375 = np.array([0.0, 0.4, 375.0, 0.4])
SOC = {f"ESS{bus}": 0.5 for bus in (9, 14, 17, 27)}


def sample_days(limit=None):
    """One certified day per month, in split order, never a rejected day."""
    split = json.loads((V3 / "split.json").read_text(encoding="utf-8"))
    rejected = set(json.loads(QUALIFICATION.read_text(encoding="utf-8"))["unqualified_days"])
    seen, picked = set(), []
    for block in ("train", "validation", "test", "holiday"):
        for entry in split["pairs"][block]:
            date, price_date = entry.split("|")
            month = date[:7]
            if date in rejected or month in seen:
                continue
            seen.add(month)
            picked.append({"load_date": date, "price_date": price_date, "block": block})
    picked.sort(key=lambda row: row["load_date"])
    return picked[:limit] if limit else picked


def lp_bound(price, unit, inventory_price):
    """Maximum whole-day cash from an exogenous price series, terminal free."""
    price = np.asarray(price, dtype=float)
    T = int(price.size)
    e0 = unit.soc_initial * unit.energy_mwh
    e_min = unit.soc_min * unit.energy_mwh
    e_max = unit.soc_max * unit.energy_mwh
    cost = unit.degradation_cny_mwh

    c = np.empty(3 * T + 1)
    c[:T] = (price + cost) * DT
    c[T:2 * T] = (cost - price) * DT
    c[2 * T:] = 0.0
    c[3 * T] = -inventory_price

    A = np.zeros((T, 3 * T + 1))
    for t in range(T):
        A[t, 2 * T + t] = -1.0
        A[t, 2 * T + t + 1] = 1.0
        A[t, t] = -DT * unit.eta_charge
        A[t, T + t] = DT / unit.eta_discharge
    bounds = ([(0.0, unit.power_mw)] * T + [(0.0, unit.power_mw)] * T
              + [(e0, e0)] + [(e_min, e_max)] * T)
    result = linprog(c, A_eq=A, b_eq=np.zeros(T), bounds=bounds,
                     method="highs", options={"presolve": False})
    if not result.success:
        raise RuntimeError(f"bound LP failed: {result.status} {result.message}")
    return -float(result.fun) - inventory_price * e0


def clear(day, probes=False):
    started = time.monotonic()
    output = clear_day(day, price_probes=probes)
    output["seconds"] = time.monotonic() - started
    return output


def day_profit(day, output):
    """Per-unit cash on the clearing's own LMP and on the v8 settlement prices."""
    pricing = output.get("pricing")
    if not pricing or "lmp_cny_mwh" not in pricing:
        return None
    lmp = np.asarray(pricing["lmp_cny_mwh"], dtype=float)
    inventory = float(day.external_price_cny_mwh[-1])
    v8 = settle_day_v8(
        day, lmp=lmp, generation=pricing["generation"],
        charge=pricing["charge"], discharge=pricing["discharge"],
        energy=pricing["energy"], pcc_mw=pricing["pcc_mw"],
        inventory_price_cny_mwh=inventory)
    rows = {}
    for unit in day.storage:
        raw = unit_cash(day, unit, charge=pricing["charge"][unit.name],
                        discharge=pricing["discharge"][unit.name],
                        price=lmp[:, unit.bus],
                        energy=pricing["energy"][unit.name],
                        inventory_price_cny_mwh=inventory)
        rows[unit.name] = {
            "raw": raw["economic_payoff_cny"],
            "v8": v8["units"][unit.name]["economic_payoff_cny"],
            "charge_mwh": raw["charge_mwh"],
            "discharge_mwh": raw["discharge_mwh"],
            "revenue_cny": raw["revenue_cny"],
            "purchase_cny": raw["purchase_cny"],
            "degradation_cny": raw["degradation_cny"],
            "inventory_value_cny": raw["inventory_value_cny"],
            "energy_min_mwh": float(np.min(pricing["energy"][unit.name])),
            "energy_max_mwh": float(np.max(pricing["energy"][unit.name])),
            "simultaneous_mw": float(np.minimum(pricing["charge"][unit.name],
                                                pricing["discharge"][unit.name]).max()),
        }
    return {"units": rows, "lmp": lmp, "pricing": pricing,
            "v8_prices": v8["prices"], "v8_closure": v8["cash_closure_residual_cny"]}


def normality(day, output, profit):
    pricing, lmp = profit["pricing"], profit["lmp"]
    voltage = np.sqrt(np.maximum(np.asarray(pricing["voltage_sq"], dtype=float), 0.0))
    dt = day.dt_hours
    consumer = float((lmp * day.active_load_mw).sum() * dt)
    external = float((np.dot(day.external_price_cny_mwh, pricing["pcc_mw"])
                      + day.emergency_import_premium_cny_mwh
                      * float(np.asarray(pricing.get("pcc_emergency_mw",
                                                     np.zeros_like(pricing["pcc_mw"]))).sum())) * dt)
    ess = sum(row["raw"] + row["degradation_cny"] - row["inventory_value_cny"]
              for row in profit["units"].values())
    generator = sum(float(np.dot(lmp[:, g.bus], pricing["generation"][g.name]) * dt)
                    for g in day.generators)
    operator = consumer - ess - generator - external
    return {
        "dispatch_optimal": bool(output["dispatch"].get("optimal", False)),
        "qualified_for_settlement": bool(output.get("qualified_for_settlement", False)),
        "price_qualification": output.get("price_qualification"),
        "physical_audit_passed": bool(output.get("physical_audit", {}).get("passed", False)),
        "exact_physical_audit_passed": bool(output.get("exact_physical_audit", {}).get("passed", False)),
        "ac_replay_passed": bool(output.get("ac_replay", {}).get("passed", False)),
        "simultaneous_max_mw": max(row["simultaneous_mw"] for row in profit["units"].values()),
        "voltage_min_pu": float(voltage.min()),
        "voltage_max_pu": float(voltage.max()),
        "import_max_mw": float(np.max(pricing["pcc_mw"])),
        "import_limit_mw": day.import_limit_mw + (day.import_emergency_mw or 0.0),
        "lmp_min": float(lmp.min()),
        "lmp_max": float(lmp.max()),
        "lmp_below_zero_periods": int((lmp < 0).sum()),
        "lmp_above_1500_periods": int((lmp > 1500).sum()),
        "v8_closure_residual_cny": float(profit["v8_closure"]),
        "raw_cash_closure_residual_cny": float(consumer - ess - generator - external - operator),
    }


def quote_grid(day, unit_name, base=ASK_375):
    """Constant-quote scan of one unit; the other three stay at `base`."""
    rows = []
    for charge_ask in (0.0, 100.0, 300.0):
        for discharge_ask in (375.0, 500.0, 700.0):
            quotes = {name: base.copy() for name in SOC}
            quotes[unit_name] = np.array([charge_ask, 0.4, discharge_ask, 0.4])
            windows = window_day_v8(load_pair(day["load_date"]), 0, 96, soc=SOC, quotes=quotes)
            profit = day_profit(windows, clear(windows))
            if profit is None:
                continue
            rows.append({"charge_ask": charge_ask, "discharge_ask": discharge_ask,
                         "raw": profit["units"][unit_name]["raw"],
                         "cycles_mwh": profit["units"][unit_name]["discharge_mwh"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--grid-days", type=int, default=0,
                        help="run the constant-quote grid on the first N days")
    parser.add_argument("--grid-dates", default="",
                        help="comma-separated load dates to grid, in addition")
    parser.add_argument("--grid-units", default="ESS9,ESS14,ESS17,ESS27")
    parser.add_argument("--price-probes", action="store_true")
    parser.add_argument("--output", default=str(OUT))
    args = parser.parse_args()

    days = sample_days(args.limit)
    records = []
    for index, day_info in enumerate(days):
        pair = load_pair(day_info["load_date"])
        absent = window_day_v8(pair, 0, 96, soc=SOC,
                            quotes={name: np.array([0.0, 0.0, 0.0, 0.0]) for name in SOC})
        absent_out, absent_error = None, None
        try:
            absent_out = clear(absent, probes=False)
        except Exception as error:  # noqa: BLE001 - a diagnostic, not a gate
            absent_error = str(error)
        absent_lmp, absent_v8 = None, None
        if absent_out and "lmp_cny_mwh" in absent_out.get("pricing", {}):
            absent_lmp = np.asarray(absent_out["pricing"]["lmp_cny_mwh"], dtype=float)
            absent_v8 = settlement_prices_v8(
                absent, lmp=absent_lmp,
                generation=absent_out["pricing"]["generation"])
        else:
            absent_error = absent_error or "fleet-absent pricing unavailable"
        fleet_absent = {"ok": absent_lmp is not None, "failure": absent_error,
                        "peak_load_mw": float(pair["active"][:96].sum(axis=1).max())}
        inventory = float(pair["external_price"][-1])

        truthful_day = window_day_v8(pair, 0, 96, soc=SOC, quotes={name: TRUTHFUL for name in SOC})
        truthful_out = clear(truthful_day, probes=args.price_probes)
        truthful = day_profit(truthful_day, truthful_out)
        if truthful is None:
            records.append({**day_info, "failure": "truthful pricing unavailable"})
            continue

        ask_day = window_day_v8(pair, 0, 96, soc=SOC, quotes={name: ASK_375 for name in SOC})
        ask_out = clear(ask_day, probes=False)
        ask = day_profit(ask_day, ask_out)
        if ask is None:
            records.append({**day_info, "failure": "375 pricing unavailable"})
            continue

        v8_prices = truthful["v8_prices"]
        units = {}
        for unit in truthful_day.storage:
            units[unit.name] = {
                "lp_bound_raw_absent": (lp_bound(absent_lmp[:, unit.bus], unit, inventory)
                                        if absent_lmp is not None else None),
                "lp_bound_raw_truthful": lp_bound(truthful["lmp"][:, unit.bus], unit, inventory),
                "lp_bound_v8_absent": (lp_bound(absent_v8["nodal_post"][:, unit.bus], unit, inventory)
                                       if absent_v8 is not None else None),
                "lp_bound_v8_truthful": lp_bound(v8_prices["nodal_post"][:, unit.bus], unit, inventory),
                "truthful_raw": truthful["units"][unit.name]["raw"],
                "truthful_v8": truthful["units"][unit.name]["v8"],
                "ask375_raw": ask["units"][unit.name]["raw"],
                "ask375_v8": ask["units"][unit.name]["v8"],
                "truthful_charge_mwh": truthful["units"][unit.name]["charge_mwh"],
                "truthful_discharge_mwh": truthful["units"][unit.name]["discharge_mwh"],
                "ask375_charge_mwh": ask["units"][unit.name]["charge_mwh"],
                "ask375_discharge_mwh": ask["units"][unit.name]["discharge_mwh"],
            }
        record = {**day_info, "inventory_price": inventory,
                  "fleet_absent": fleet_absent,
                  "absent_lmp_range": ([float(absent_lmp.min()), float(absent_lmp.max())]
                                       if absent_lmp is not None else None),
                  "units": units,
                  "normality": normality(truthful_day, truthful_out, truthful),
                  "seconds": {"fleet_absent": (absent_out["seconds"] if absent_out else 0.0),
                              "truthful": truthful_out["seconds"],
                              "ask375": ask_out["seconds"]}}
        grid_dates = {date.strip() for date in args.grid_dates.split(",") if date.strip()}
        if index < args.grid_days or day_info["load_date"] in grid_dates:
            grid_units = [name.strip() for name in args.grid_units.split(",") if name.strip()]
            record["grid"] = {name: quote_grid(day_info, name) for name in grid_units}
        records.append(record)
        print(f"{day_info['load_date']} done in "
              f"{sum(record['seconds'].values()):.1f}s", flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    path.write_text(json.dumps({"days": records}, indent=1), encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
