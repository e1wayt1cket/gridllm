"""Persist the measurement behind each declared cone exception.

The qualification run marks these six days as label-qualified but not
settle-qualified; this re-clears each one on the same construction as the
qualification measurement and records the numbers the declaration quotes: the
pricing model's cone residual, the exact model's audit, and the nonlinear
replay. It writes evidence only; it changes no day and no manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import grid  # noqa: F401  (Gurobi environment must exist before pandapower loads)
import numpy as np
from local_da_accounting import ac_replay, physical_audit
from local_da_clearing import ClearingModel, choose_directions, probe_prices
from run_local_da import build_day

DATES = ("2022-10-02", "2021-12-05", "2022-11-04", "2022-12-02",
         "2021-12-25", "2021-12-08")


def measure(date: str) -> dict:
    day, _ = build_day(date)
    exact = ClearingModel(day, exact=True, seconds=120)
    try:
        award = exact.solve()
        exact_audit = physical_audit(day, award)
    finally:
        exact.close()
    directions, idle = choose_directions(award, idle_direction=0)
    model = ClearingModel(day, directions=directions, exact=False, seconds=120)
    try:
        pricing = model.solve(prices=True)
        buses = {day.network.slack, *(unit.bus for unit in day.storage)}
        peak = int(np.argmax(pricing["pcc_mw"]))
        voltage = np.sqrt(pricing["voltage_sq"][peak])
        buses.update(int(bus) for bus in np.flatnonzero(
            (voltage <= day.network.voltage_min + 1e-6)
            | (voltage >= day.network.voltage_max - 1e-6)))
        probes = probe_prices(model, pricing, buses=sorted(buses))
    finally:
        model.close()
    audit = physical_audit(day, pricing)
    replay = ac_replay(day, pricing)
    return {
        "date": date,
        "price_status": int(pricing["solver_status"]),
        "price_retried": bool(pricing.get("price_retried", False)),
        "objective_difference_cny": (pricing["clearing_objective"]
                                     - award["clearing_objective"]),
        "idle_periods": int(sum(int(v.sum()) for v in idle.values())),
        "pricing_cone_residual_mw2": audit["cone_tightness_max_mw2"],
        "pricing_audit_passed": audit["passed"],
        "pricing_audit": audit,
        "exact_cone_residual_mw2": exact_audit["cone_tightness_max_mw2"],
        "exact_audit_passed": exact_audit["passed"],
        "exact_audit": exact_audit,
        "ac_replay_passed": replay["passed"],
        "ac_voltage_difference_max_pu": replay["voltage_difference_max_pu"],
        "probe_count": len(probes),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="reports/local_da_v7_2026-11-23/"
                                       "qualification/cone_exceptions.json")
    args = parser.parse_args(argv)
    rows = [measure(date) for date in DATES]
    out = Path(args.out)
    out.write_text(json.dumps({"days": rows}, indent=2), encoding="utf-8")
    for row in rows:
        print(json.dumps(row), flush=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
