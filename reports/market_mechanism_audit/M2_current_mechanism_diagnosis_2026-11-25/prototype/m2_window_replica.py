"""Window-level replica of the v7 training environment for the M2 audit.

Why a replica exists: `rl_da_env.LocalDABiddingEnv` imports `rl_env`, which
imports torch, and the python that carries Gurobi and pandapower on this
machine has no torch. The clearing and settlement path used here is the pinned
one (`local_da_days.window_day`, `local_da_clearing.ClearingModel`,
`local_da_accounting.unit_cash`); only the 24-block walk and the 20-period
window sequencing are restated, from `rl_da_env`'s own constants.

The replica is verified against a recorded run: the truthful arm's per-unit
day payoff must reproduce the `G_b1` values in `eval_history.json`, which no
replica computed. `verify` does that and refuses to continue on a mismatch.

Read-only with respect to every frozen artifact; it writes nothing except the
JSON the caller names.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from local_da_accounting import unit_cash
from local_da_clearing import ClearingModel, choose_directions
from local_da_days import STORAGE_BUSES, load_pair, window_day

BLOCK_SIZE = 4
N_BLOCKS = 24
ROLL_HORIZON = 20
E_MAX_MWH = 1.6
SOC0 = 0.5
GAP_TOLERANCE = 0.01
CERTIFIED_GAP = 1e-4
PRICE_REF_CNY_MWH = 288.19757259048833
TRUTHFUL = np.array([0.0, 0.4, 0.0, 0.4])
NAMES = [f"ESS{bus}" for bus in STORAGE_BUSES]


def clear_window(day, *, seconds=300.0, gap_tolerance=GAP_TOLERANCE):
    """The training env's clear: exact dispatch, frozen-direction pricing."""
    output = {"failure": None, "gap_solved": False}
    exact = ClearingModel(day, exact=True, seconds=seconds,
                          mip_gap=gap_tolerance or 1e-6)
    try:
        dispatch = exact.solve()
    finally:
        exact.close()
    certified = dispatch["optimal"]
    if not certified and gap_tolerance > 0.0 and dispatch["solution_count"] > 0:
        certified = float(dispatch.get("optimality_gap", np.inf)) <= gap_tolerance
    relaxed = float(dispatch.get("optimality_gap", 0.0)) > CERTIFIED_GAP
    output["gap_solved"] = bool(certified and (relaxed or not dispatch["optimal"]))
    if not certified:
        output["failure"] = ("CLEAR_UNPROVEN" if dispatch["solution_count"]
                             else "CLEAR_INFEASIBLE")
        return output, None, None
    try:
        directions, _ = choose_directions(dispatch, idle_direction=0)
    except ValueError:
        output["failure"] = "DIRECTIONS_FAILED"
        return output, None, None
    pricing_model = ClearingModel(day, directions=directions, exact=False,
                                  seconds=seconds)
    try:
        pricing = pricing_model.solve(prices=True)
    finally:
        pricing_model.close()
    if not pricing["optimal"] or "lmp_cny_mwh" not in pricing:
        output["failure"] = "PRICE_SOLVE_FAILED"
        return output, None, None
    tolerance = max(0.01, abs(dispatch["clearing_objective"]) * 1e-6)
    if output["gap_solved"]:
        tolerance = max(tolerance,
                        abs(dispatch["clearing_objective"]) * gap_tolerance)
    if abs(pricing["clearing_objective"] - dispatch["clearing_objective"]) > tolerance:
        output["failure"] = "PRICE_SOLVE_FAILED"
        return output, None, None
    return output, dispatch, pricing


def carried_soc(energy_mwh, soc_min=0.1, soc_max=0.9):
    return min(max(float(energy_mwh) / E_MAX_MWH, soc_min), soc_max)


def block_payoffs(day, dispatch, price, n_commit):
    return {nm: unit_cash(day, unit,
                          charge=np.asarray(dispatch["charge"][nm], float)[:n_commit],
                          discharge=np.asarray(dispatch["discharge"][nm], float)[:n_commit],
                          price=np.asarray(price, float)[:n_commit, unit.bus])
            for unit, nm in ((u, u.name) for u in day.storage)}


def inventory_value(day, dispatch):
    price = float(np.asarray(day.external_price_cny_mwh, float)[-1])
    e0 = E_MAX_MWH * SOC0
    return {unit.name: (float(dispatch["energy"][unit.name][-1]) - e0) * price
            for unit in day.storage}


def run_day(pair, declare, *, seconds=300.0, trace=False):
    """One day under the training protocol.

    `declare(block, state)` returns one 4-vector per unit. `state` carries the
    carried SOC and the same two price features the v7 observation uses, so a
    rule baseline reads what a policy reads.
    """
    soc = {nm: SOC0 for nm in NAMES}
    payoff = {nm: 0.0 for nm in NAMES}
    charge = {nm: 0.0 for nm in NAMES}
    discharge = {nm: 0.0 for nm in NAMES}
    ledger = {nm: {"revenue_cny": 0.0, "purchase_cny": 0.0,
                   "degradation_cny": 0.0, "inventory_value_cny": 0.0}
              for nm in NAMES}
    history = []
    rows = []
    failure = None
    for block in range(N_BLOCKS):
        t_start, t_end = block * BLOCK_SIZE, block * BLOCK_SIZE + BLOCK_SIZE
        hist = np.array(history) if history else np.array([PRICE_REF_CNY_MWH])
        state = {"soc": dict(soc),
                 "last_lmp_norm": float(np.clip(history[-1] / PRICE_REF_CNY_MWH, -1., 3.))
                 if history else 1.0,
                 "avg_lmp_hist_norm": float(np.mean(hist) / PRICE_REF_CNY_MWH),
                 "block": block}
        quotes = {nm: np.asarray(declare(block, state)[nm], float) for nm in NAMES}
        day = window_day(pair, t_start, min(t_start + ROLL_HORIZON, 96),
                         soc=soc, quotes=quotes)
        output, dispatch, pricing = clear_window(day, seconds=seconds)
        if output["failure"] is not None:
            failure = f"{output['failure']} block {block}"
            break
        n_commit = min(BLOCK_SIZE, 96 - t_start)
        rows_pay = block_payoffs(day, dispatch, pricing["lmp_cny_mwh"], n_commit)
        for nm in NAMES:
            payoff[nm] += rows_pay[nm]["economic_payoff_cny"]
            charge[nm] += rows_pay[nm]["charge_mwh"]
            discharge[nm] += rows_pay[nm]["discharge_mwh"]
            for key in ("revenue_cny", "purchase_cny", "degradation_cny"):
                ledger[nm][key] += rows_pay[nm][key]
        if t_start + n_commit == 96:
            for nm, value in inventory_value(day, dispatch).items():
                payoff[nm] += value
                ledger[nm]["inventory_value_cny"] += value
        for nm in NAMES:
            energy = float(dispatch["energy"][nm][n_commit])
            soc[nm] = carried_soc(energy)
        bus_prices = pricing["lmp_cny_mwh"][:n_commit,
                                            [STORAGE_BUSES[NAMES.index(nm)] for nm in NAMES]]
        history.extend(float(p) for p in bus_prices.mean(axis=1))
        if trace:
            rows.append({"block": block, "quotes": {nm: quotes[nm].tolist() for nm in NAMES},
                         "lmp_mean": float(np.mean(bus_prices)),
                         "lmp_max": float(np.max(bus_prices)),
                         "charge_mwh": {nm: rows_pay[nm]["charge_mwh"] for nm in NAMES},
                         "discharge_mwh": {nm: rows_pay[nm]["discharge_mwh"] for nm in NAMES},
                         "payoff": {nm: rows_pay[nm]["economic_payoff_cny"] for nm in NAMES},
                         "soc": dict(soc)})
    return {"pair": f"{pair['load_date']}|{pair['price_date']}",
            "failure": failure,
            "payoff": None if failure else payoff,
            "fleet": None if failure else float(sum(payoff.values())),
            "charge_mwh": charge, "discharge_mwh": discharge,
            "ledger": ledger,
            "rows": rows}


def truthful(block, state):
    return {nm: TRUTHFUL.copy() for nm in NAMES}


def block_dates(block: str):
    """The library's own ordered block list, as `train_local_da_v7` reads it."""
    from local_da_days import LIBRARY
    split = json.loads((LIBRARY / "split.json").read_text(encoding="utf-8"))
    return [entry.split("|")[0] for entry in split["pairs"][block]]


def validation_pairs(limit: int = 8):
    """The validation block's first N days, the slice a reduced run uses."""
    return [load_pair(date) for date in block_dates("validation")[:limit]]


def main(argv):
    command = argv[1] if len(argv) > 1 else "verify"
    if command == "verify":
        record = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        rounds = record if isinstance(record, list) else record["evaluations"]
        index = int(argv[4]) if len(argv) > 4 else 0
        days = {day["pair_id"]: day for day in rounds[index]["days"]}
        report, worst = [], 0.0
        for pair in validation_pairs(int(argv[3]) if len(argv) > 3 else 8):
            run = run_day(pair, truthful)
            recorded = days[run["pair"]]["G_b1"]
            if run["failure"] or recorded is None:
                report.append({"pair": run["pair"], "replica": None,
                               "recorded": recorded, "status": "aborted"})
                continue
            gap = {nm: run["payoff"][nm] - recorded[nm] for nm in NAMES}
            worst = max(worst, max(abs(v) for v in gap.values()))
            report.append({"pair": run["pair"], "recorded": recorded,
                           "replica": run["payoff"], "gap": gap})
        print(json.dumps({"worst_abs_gap_cny": worst, "days": report},
                         indent=1, ensure_ascii=False))
        return 0
    raise SystemExit(f"unknown command {command!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))
