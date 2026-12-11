"""Root-cause probe for the recorded PRICE_SOLVE_FAILED window.

The recorded candidate is the four-entry quote
`[charge_price, charge_quantity, discharge_price, discharge_quantity]` =
`[111.4087, 0.341364, 428.1791, 0.302909]` on ESS17, 2021-10-18, block 17. The
entry order is the one `local_da_days.window_day` unpacks, not the position of
the numbers in the optimizer's unit cube.

For each variant the probe replays the protocol to the block under test, then
rebuilds that window's exact dispatch and direction-fixed pricing models
directly, so both solve records and their Gurobi logs survive. It never clips a
quote, substitutes a price or returns a partial day: a window that does not
certify is reported as such.

Read-only with respect to every frozen artifact. Writes only the JSON and logs
the caller names.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import m2_window_replica as replica
from m2_window_replica import BLOCK_SIZE, NAMES, ROLL_HORIZON, SOC0, TRUTHFUL
from local_da_days import load_pair
from local_da_days_v8 import window_day_v8
from local_da_clearing import ClearingModel, choose_directions

#: The recorded failing quote, in `window_day`'s unpacking order.
FAILING = np.array([111.40870658149422, 0.3413639677447284,
                    428.17913765001185, 0.3029088794488949])
DAY = "2021-10-18"
BLOCK = 17


_DROP = object()


def plain(value):
    """The solve record without its per-period arrays; those are summarized."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            converted = plain(item)
            if converted is not _DROP:
                out[key] = converted
        # A dict that held only arrays is as absent as the arrays were.
        return _DROP if value and not out else out
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return _DROP
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def quotes_for(unit, quote):
    out = {nm: TRUTHFUL.copy() for nm in NAMES}
    out[unit] = np.asarray(quote, float).copy()
    return out


def walk_to(pair, quotes, stop_block):
    """Replay blocks `0..stop_block`, carrying SOC exactly as `measure_m5a.walk`."""
    soc = {nm: SOC0 for nm in NAMES}
    blocks = []
    for block in range(stop_block + 1):
        t_start = block * BLOCK_SIZE
        day = window_day_v8(pair, t_start, min(t_start + ROLL_HORIZON, 96),
                            soc=soc, quotes=quotes)
        output, dispatch, pricing = replica.clear_window(day)
        blocks.append({"block": block, "failure": output["failure"],
                       "gap_solved": bool(output["gap_solved"]),
                       "soc_in": {nm: round(soc[nm], 6) for nm in NAMES}})
        if block == stop_block or output["failure"] is not None:
            return {"blocks": blocks, "day": day,
                    "failed_block": block if output["failure"] else None}
        n_commit = min(BLOCK_SIZE, 96 - t_start)
        for unit in day.storage:
            soc[unit.name] = replica.carried_soc(
                float(dispatch["energy"][unit.name][n_commit]))
    raise AssertionError("unreachable")


def cone_residual(dispatch, day):
    """Largest violation of `p^2 + q^2 <= v_start * i` in the solution."""
    p = np.asarray(dispatch["branch_p"], float)
    q = np.asarray(dispatch["branch_q"], float)
    i = np.asarray(dispatch["current_sq"], float)
    v = np.asarray(dispatch["voltage_sq"], float)
    start = [branch[0] for branch in day.network.branches]
    lhs = p ** 2 + q ** 2
    rhs = v[:, start] * i
    absolute = float(np.max(lhs - rhs))
    relative = float(np.max((lhs - rhs) / np.maximum(1.0, np.abs(rhs))))
    return {"max_abs": absolute, "max_rel": relative}


def unit_bounds(dispatch, day):
    out = {}
    for unit in day.storage:
        nm = unit.name
        ch = np.asarray(dispatch["charge"][nm], float)
        dis = np.asarray(dispatch["discharge"][nm], float)
        en = np.asarray(dispatch["energy"][nm], float)
        out[nm] = {
            "energy_start_mwh": float(en[0]), "energy_end_mwh": float(en[-1]),
            "soc_min_mwh": unit.soc_min * unit.energy_mwh,
            "soc_max_mwh": unit.soc_max * unit.energy_mwh,
            "charge_ub_mw": float(day.bids[nm].charge_quantity_mw[0]),
            "discharge_ub_mw": float(day.bids[nm].discharge_quantity_mw[0]),
            "charge_max_mw": float(ch.max()), "discharge_max_mw": float(dis.max()),
            "simultaneous_periods": int(np.sum((ch > 1e-9) & (dis > 1e-9))),
        }
    return out


def inspect(day, name, log_dir):
    """Solve the window's exact and pricing models and keep both records."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    exact_path = log_dir / f"{name}_exact.log"
    exact = ClearingModel(day, exact=True, seconds=300, mip_gap=0.01,
                          log_path=exact_path)
    began = time.perf_counter()
    try:
        dispatch = exact.solve()
    finally:
        exact.close()
    record = {"name": name, "exact": plain(dispatch),
              "exact_seconds": round(time.perf_counter() - began, 3),
              "exact_log": str(exact_path)}
    if dispatch.get("solution_count", 0) == 0:
        record["classification"] = "CLEAR_INFEASIBLE"
        return record
    try:
        directions, _ = choose_directions(dispatch, idle_direction=0)
    except ValueError as error:
        record.update(classification="DIRECTIONS_FAILED", error=str(error))
        return record
    price_path = log_dir / f"{name}_pricing.log"
    model = ClearingModel(day, directions=directions, exact=False, seconds=300,
                          log_path=price_path)
    began = time.perf_counter()
    try:
        pricing = model.solve(prices=True)
    finally:
        model.close()
    record.update(pricing=plain(pricing),
                  pricing_seconds=round(time.perf_counter() - began, 3),
                  pricing_log=str(price_path),
                  lmp_present="lmp_cny_mwh" in pricing,
                  objective_diff=float(pricing["clearing_objective"]
                                       - dispatch["clearing_objective"])
                  if "clearing_objective" in pricing else None,
                  cone_residual=cone_residual(pricing, day),
                  units=unit_bounds(dispatch, day))
    tolerance = max(0.01, abs(dispatch["clearing_objective"]) * 1e-6)
    record["tolerance"] = tolerance
    if "clearing_objective" not in pricing or not pricing.get("solution_count"):
        record["classification"] = "PRICE_INFEASIBLE"
    elif pricing.get("optimal"):
        record["classification"] = "PRICED"
    elif abs(record["objective_diff"]) <= tolerance:
        record["classification"] = "PRICE_CERTIFICATION"
    else:
        record["classification"] = "PRICE_INCONSISTENT"
    return record


def variant(name, quote):
    return {"name": name, "quote": [float(v) for v in quote]}


def variants():
    q = FAILING
    out = [variant("a_original_run1", q), variant("a_original_run2", q),
           variant("b_charge_qty_0.30", [q[0], 0.30, q[2], q[3]])]
    for quantity in (0.31, 0.32, 0.33, 0.34, 0.341, 0.3412, 0.3413, 0.34136):
        out.append(variant(f"c_charge_qty_{quantity}", [q[0], quantity, q[2], q[3]]))
    for price in (400.0, 450.0, 500.0):
        out.append(variant(f"d_discharge_price_{int(price)}",
                           [q[0], q[1], price, q[3]]))
    return out


def run(out_path, log_dir):
    pair = load_pair(DAY)
    records = []
    for entry in variants():
        began = time.perf_counter()
        walked = walk_to(pair, quotes_for("ESS17", entry["quote"]), BLOCK)
        record = dict(entry)
        record["blocks"] = walked["blocks"]
        record["reached_block"] = walked["blocks"][-1]["block"]
        if walked["failed_block"] is not None and walked["failed_block"] < BLOCK:
            record["classification"] = f"STOPPED_{walked['blocks'][-1]['failure']}"
            record["seconds"] = round(time.perf_counter() - began, 3)
            records.append(record)
            print(entry["name"], record["classification"], flush=True)
            continue
        record.update(inspect(walked["day"], entry["name"], log_dir))
        record["seconds"] = round(time.perf_counter() - began, 3)
        records.append(record)
        print(entry["name"], record["classification"],
              "failed_block", walked["failed_block"], flush=True)
    payload = {"day": DAY, "block": BLOCK, "unit": "ESS17",
               "failing_quote": [float(v) for v in FAILING],
               "records": records}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tmp/m5c2/failure_probe.json")
    parser.add_argument("--logs", default="tmp/m5c2/logs")
    args = parser.parse_args(argv)
    payload = run(args.out, args.logs)
    for record in payload["records"]:
        print(json.dumps({"name": record["name"],
                          "classification": record.get("classification"),
                          "failed_block": record.get("failed_block"),
                          "objective_diff": record.get("objective_diff"),
                          "pricing_status": (record.get("pricing") or {}).get("solver_status"),
                          "pricing_optimal": (record.get("pricing") or {}).get("optimal"),
                          "lmp_present": record.get("lmp_present")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
