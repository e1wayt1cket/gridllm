"""M9-C Stage A: cap-version audit, branch tests, pricing and reclear stress.

Stage A answers four questions on the M9-A++ pilot states, without changing any
frozen artifact:

* does the rule's accepted objective set fit inside cap v2 on all three target
  signs, and how does cap v2's upper bound compare with cap v1's;
* what does the installed Gurobi report for a zero-objective incumbent, and how
  does `clear_window`'s acceptance logic read it;
* under a fixed quote vector, does the original pricing LP return the same
  primal dispatch and LMP vector when the solver settings change (experiment A);
  the LMP drift is credited only when every primal dispatch variable agrees;
* under a fixed quote vector, does a full award-plus-pricing reclear return the
  same dispatch, LMP and P2 payoffs when the solver settings change (experiment
  B).  B is outcome sensitivity; it is never attributed to dual non-uniqueness.

The cap version is a label on the bound solve, never on the M9-A++ record.
`price_unstable` is decided from experiment A alone.  A no-drift result means
no drift above the threshold was found at the tested settings; it is not a
uniqueness proof.

Run:
    PYTHONPATH=src python tools/audit_m9c_stage_a.py --out-dir reports/v8/m9c_stage_a
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_profit_bounds_m9a_pp as m9a_pp  # noqa: E402
from audit_paired_clears_m9a import settle_retry  # noqa: E402

DEFAULT_OUT = Path("reports/v8/m9c_stage_a")
CAP_V1 = "v1"
CAP_V2 = "v2"
DELTA = 0.01                 # GAP_TOLERANCE, the rule's relative acceptance gap
EPS = 0.001                  # MIPGapAbs, the rule's absolute acceptance gap
TIE_CNY = 0.1                # per committed block
SMALL_CNY = 10.0             # per committed block
PRIMAL_TOL = 1e-6
LMP_TOL = 1e-6               # CNY/MWh
P2_TOL = 0.1                 # CNY/block, the price-transmission threshold
SCOPE = "PRICE_CONDITIONAL_ON_OBSERVED_LMP"

STATUS_NAMES = {
    1: "LOADED", 2: "OPTIMAL", 3: "INFEASIBLE", 4: "INF_OR_UNBD",
    5: "UNBOUNDED", 6: "CUTOFF", 7: "ITERATION_LIMIT", 8: "NODE_LIMIT",
    9: "TIME_LIMIT", 10: "SOLUTION_LIMIT", 11: "INTERRUPTED", 12: "NUMERIC",
    13: "SUBOPTIMAL", 14: "INPROGRESS", 15: "USER_OBJ_LIMIT",
    16: "WORK_LIMIT", 17: "MEM_LIMIT",
}

FROZEN_TREES = [
    Path("reports/v8/m9a"),
    Path("reports/v8/m9a_plus"),
    Path("reports/v8/m9a_plus_plus"),
    Path("reports/v2_cy_jn_2025/formal_training_v7"),
    Path("reports/v2_cy_jn_2025/formal_training_v8"),
]

ARM_COLUMNS = [
    "state_id", "date", "block", "split", "agent", "quote", "role",
    "branch", "clearing_objective_cny", "objective_bound_cny",
    "optimality_gap", "gap_solved", "cap_v1_cny", "cap_v2_cny",
    "cap_diff_cny", "min_bound_cny", "max_bound_cny", "min_status",
    "max_status", "min_bound_valid", "max_bound_valid", "min_certified",
    "max_certified", "payoff_observed_cny",
]
PAIR_COLUMNS = [
    "state_id", "date", "block", "split", "agent", "pair",
    "gap_observed_cny", "gap_lo_v1_cny", "gap_hi_v1_cny", "width_v1_cny",
    "class_v1", "gap_lo_v2_cny", "gap_hi_v2_cny", "width_v2_cny",
    "class_v2", "ref_cap_v1_cny", "ref_cap_v2_cny", "ref_cap_diff_cny",
    "quote_cap_v1_cny", "quote_cap_v2_cny", "quote_cap_diff_cny",
    "endpoints_valid", "endpoints_certified", "scope",
]
SOLVER_COLUMNS = [
    "state_id", "agent", "quote", "kind", "status", "status_name",
    "bound_valid", "certified", "runtime_seconds", "objective_value",
    "objective_bound", "mip_gap", "note",
]


# -- cap and bound ----------------------------------------------------------


def cap_cny(a0: float, version: str) -> float:
    """Upper cap on the rule's accepted objective at a reported `a0`."""
    a0 = float(a0)
    if version == CAP_V1:
        return a0 + abs(a0) * DELTA
    if a0 > 0.0:
        return max(a0 / (1.0 - DELTA), a0 + EPS)
    if a0 < 0.0:
        return max(a0 / (1.0 + DELTA), a0 + EPS)
    return EPS


def _status_name(status: int) -> str:
    return STATUS_NAMES.get(int(status), f"STATUS_{int(status)}")


def _bound(day, price, cap, *, sense, agent, seconds):
    """Optimise one unit's P2 profit over the near-optimal MIP set."""
    from gurobipy import GRB
    from local_da_clearing import ClearingModel

    model = ClearingModel(day, exact=True, seconds=seconds)
    try:
        m = model.model
        m.addConstr(m.getObjective() <= float(cap), name="near_optimal")
        unit = next(u for u in day.storage if u.name == agent)
        expr = m9a_pp._profit_expr(model, day, unit, price,
                                   m9a_pp.COMMITTED_PERIODS)
        m.setObjective(expr, GRB.MAXIMIZE if sense == "max" else GRB.MINIMIZE)
        started = time.monotonic()
        m.optimize()
        runtime = time.monotonic() - started
        status = int(m.Status)
        info = {"status": status, "status_name": _status_name(status),
                "optimal": status == GRB.OPTIMAL,
                "feasible": int(m.SolCount) > 0,
                "runtime_seconds": runtime,
                "bound_valid": False, "official_note": ""}
        if int(m.SolCount) == 0:
            info.update(objective=None, objective_bound=None,
                        optimality_gap=None, bound_value=None,
                        certified=False)
            return info
        gap = float(m.MIPGap) if m.IsMIP else 0.0
        bound = float(m.ObjBound) if m.IsMIP else float(m.ObjVal)
        valid = bool(status in (2, 13, 9, 8, 10, 11, 7, 6, 15)
                     and np.isfinite(bound))
        info.update(objective=float(m.ObjVal), objective_bound=bound,
                    optimality_gap=gap, bound_value=bound, bound_valid=valid,
                    certified=bool(status == GRB.OPTIMAL
                                   and gap <= m9a_pp.CERTIFIED_GAP))
        return info
    finally:
        model.close()


def _arm(pair, state, agent, quote, *, seconds, cap_version, baseline=None):
    """One arm's observed clear and its two bounds under one cap version."""
    got = (baseline if baseline is not None else
           settle_retry(pair, state["block"], state["soc"],
                        m9a_pp._quotes_for(m9a_pp.NAMES, agent, quote),
                        seconds=seconds))
    record = {"date": pair["load_date"], "block": state["block"],
              "split": state["split"], "agent": agent, "quote": float(quote),
              "solves": [], "error": got["error"]}
    if got["error"] is not None:
        return record, got
    day, result = got["day"], got["result"]
    dispatch, pricing = result["dispatch"], result["pricing"]
    price = np.asarray(pricing["lmp_cny_mwh"], dtype=float)
    a0 = float(dispatch["clearing_objective"])
    cap = cap_cny(a0, cap_version)
    record.update(
        day=day, payoff={nm: float(v) for nm, v in got["payoffs"].items()},
        payoff_observed_cny=float(got["payoffs"][agent]),
        clearing_objective_cny=a0,
        objective_bound_cny=float(dispatch["objective_bound"]),
        optimality_gap=float(dispatch["optimality_gap"]),
        gap_solved=bool(result["gap_solved"]),
        cap_cny=cap, cap_version=cap_version,
        branch=("positive" if a0 > 0 else "negative" if a0 < 0 else "zero"),
        price=price)
    if baseline is None:
        record["solves"].append({
            "kind": "clear", "status": int(dispatch["solver_status"]),
            "status_name": _status_name(int(dispatch["solver_status"])),
            "bound_valid": True, "certified": bool(dispatch["optimal"]),
            "runtime_seconds": float(dispatch["runtime_seconds"]),
            "objective_value": a0,
            "objective_bound": float(dispatch["objective_bound"]),
            "mip_gap": float(dispatch["optimality_gap"]),
            "note": "accepted dispatch"})
    for kind, sense in (("min", "min"), ("max", "max")):
        info = _bound(day, price, cap, sense=sense, agent=agent,
                      seconds=seconds)
        record[kind] = info
        record["solves"].append({
            "kind": f"bound_{cap_version}_{kind}", "status": info["status"],
            "status_name": info["status_name"],
            "bound_valid": info["bound_valid"],
            "certified": info["certified"],
            "runtime_seconds": info["runtime_seconds"],
            "objective_value": info["objective"],
            "objective_bound": info["objective_bound"],
            "mip_gap": info["optimality_gap"],
            "note": "near-optimal profit extremum"})
    return record, got


def _bound_of(arm, kind):
    info = arm.get(kind) if arm else None
    if not info or not info.get("feasible"):
        return None
    return float(info["bound_value"])


def _pair_row(quote_arm, ref_arm, v1_quote, v1_ref):
    """One pair under cap v1 and cap v2, plus the signed cap difference."""
    q = float(quote_arm["quote"])
    ref_a0 = float(ref_arm["clearing_objective_cny"])
    q_a0 = float(quote_arm["clearing_objective_cny"])
    ref_caps = {v: cap_cny(ref_a0, v) for v in (CAP_V1, CAP_V2)}
    q_caps = {v: cap_cny(q_a0, v) for v in (CAP_V1, CAP_V2)}

    def interval(arm):
        lo, hi = _bound_of(arm, "min"), _bound_of(arm, "max")
        if lo is None or hi is None:
            return None, None, "UNCERTAIN_LABEL", None
        return lo, hi, m9a_pp._classify_interval(lo, hi), hi - lo

    def pair_interval(ref, quote):
        rlo, rhi, _, _ = interval(ref)
        qlo, qhi, _, _ = interval(quote)
        if None in (rlo, rhi, qlo, qhi):
            return None, None, "UNCERTAIN_LABEL", None
        if q < m9a_pp.REFERENCE_QUOTE:
            lo, hi = rlo - qhi, rhi - qlo
        else:
            lo, hi = qlo - rhi, qhi - rlo
        return lo, hi, m9a_pp._classify_interval(lo, hi), hi - lo

    lo1, hi1, cls1, w1 = pair_interval(v1_ref, v1_quote)
    lo2, hi2, cls2, w2 = pair_interval(ref_arm, quote_arm)
    valid = all(bool((arm.get(k) or {}).get("bound_valid"))
                for arm in (ref_arm, quote_arm) for k in ("min", "max"))
    certified = all(bool((arm.get(k) or {}).get("certified"))
                    for arm in (ref_arm, quote_arm) for k in ("min", "max"))
    return {
        "state_id": f"{quote_arm['date']}|{quote_arm['block']}",
        "date": quote_arm["date"], "block": quote_arm["block"],
        "split": quote_arm["split"], "agent": quote_arm["agent"],
        "pair": f"{min(m9a_pp.REFERENCE_QUOTE, q):g}_vs_"
                f"{max(m9a_pp.REFERENCE_QUOTE, q):g}",
        "gap_observed_cny": float(
            (ref_arm if q < m9a_pp.REFERENCE_QUOTE else quote_arm)
            ["payoff_observed_cny"]
            - (quote_arm if q < m9a_pp.REFERENCE_QUOTE else ref_arm)
            ["payoff_observed_cny"]),
        "gap_lo_v1_cny": lo1, "gap_hi_v1_cny": hi1, "width_v1_cny": w1,
        "class_v1": cls1,
        "gap_lo_v2_cny": lo2, "gap_hi_v2_cny": hi2, "width_v2_cny": w2,
        "class_v2": cls2,
        "ref_cap_v1_cny": ref_caps[CAP_V1],
        "ref_cap_v2_cny": ref_caps[CAP_V2],
        "ref_cap_diff_cny": ref_caps[CAP_V2] - ref_caps[CAP_V1],
        "quote_cap_v1_cny": q_caps[CAP_V1],
        "quote_cap_v2_cny": q_caps[CAP_V2],
        "quote_cap_diff_cny": q_caps[CAP_V2] - q_caps[CAP_V1],
        "endpoints_valid": valid, "endpoints_certified": certified,
        "scope": SCOPE,
    }


# -- branch tests -----------------------------------------------------------


def branch_rows():
    """Path-boundary rows for each target sign, with no solver call."""
    rows = []
    for a0 in (50.0, 5.0, 1.0, 0.05, 0.0, -0.05, -1.0, -5.0, -50.0):
        cap = cap_cny(a0, CAP_V2)
        cap1 = cap_cny(a0, CAP_V1)
        if a0 > 0.0:
            rel = a0 / (1.0 - DELTA)
        elif a0 < 0.0:
            rel = a0 / (1.0 + DELTA)
        else:
            rel = None
        absolute = a0 + EPS
        rows.append({
            "a0_cny": a0, "cap_v1_cny": cap1, "cap_v2_cny": cap,
            "cap_diff_cny": cap - cap1,
            "branch": "positive" if a0 > 0 else "negative" if a0 < 0 else "zero",
            "cap_rel_cny": rel, "cap_abs_cny": absolute,
            "award_inside": bool(a0 <= cap + 1e-12),
            "rel_inside": bool(rel is not None and rel <= cap + 1e-12),
            "abs_inside": bool(absolute <= cap + 1e-12),
        })
    return rows


def branch_feasibility_tests():
    """Fix one candidate per sign, add the cap constraint, and solve."""
    import gurobipy as gp

    cases = [
        ("positive", 0.0, 10.0, 5.0, 5.0405),
        ("negative", -10.0, 0.0, -5.0, -4.9605),
        ("zero", -1.0, 1.0, 0.0, 0.0005),
    ]
    rows = []
    for name, lb, ub, a0, candidate in cases:
        cap = cap_cny(a0, CAP_V2)
        model = gp.Model(f"branch_{name}")
        model.Params.OutputFlag = 0
        x = model.addVar(lb=lb, ub=ub, name="x")
        if name == "zero":
            model.setObjective(0.0 * x, gp.GRB.MINIMIZE)
        else:
            model.setObjective(x, gp.GRB.MINIMIZE)
        model.addConstr(x <= cap, name="cap")
        x.lb = x.ub = float(candidate)
        model.optimize()
        rows.append({
            "branch": name, "a0_cny": a0, "cap_cny": cap,
            "candidate_cny": candidate,
            "feasible": bool(model.Status == gp.GRB.OPTIMAL),
            "status": _status_name(model.Status),
        })
        model.dispose()
    return rows


def zero_objective_probe():
    """Record what the installed Gurobi reports for the zero-objective cases."""
    import gurobipy as gp

    out = {"version": {"gurobipy": gp.__version__,
                       "gurobi": list(gp.gurobi.version())},
           "cases": []}

    # Case 1: a MIP whose objective is identically zero.  Gurobi reports
    # ObjVal = ObjBound = 0 and a gap of 0, so the relative path is usable.
    model = gp.Model("zero_bound_zero")
    model.Params.OutputFlag = 0
    y = model.addVar(vtype=gp.GRB.BINARY, name="y")
    model.setObjective(0.0 * y, gp.GRB.MINIMIZE)
    model.optimize()
    out["cases"].append({
        "case": "ObjVal_zero_ObjBound_zero",
        "status": _status_name(model.Status),
        "dispatch_optimal_read": bool(model.Status == gp.GRB.OPTIMAL),
        "obj_val": float(model.ObjVal),
        "obj_bound": float(model.ObjBound),
        "mip_gap": float(model.MIPGap),
        "is_mip": bool(model.IsMIP),
    })
    model.dispose()

    # Case 2: a zero incumbent against a nonzero bound.  A large MIPGapAbs
    # stops below the true optimum, so the incumbent is 0 while the bound is
    # -10; the relative gap is infinite because its denominator is ObjVal.
    model = gp.Model("zero_incumbent_negative_bound")
    model.Params.OutputFlag = 0
    y = model.addVar(vtype=gp.GRB.BINARY, name="y")
    x = model.addVar(lb=-10.0, ub=0.0, name="x")
    model.addConstr(x >= -10.0 * y, name="link")
    model.setObjective(x, gp.GRB.MINIMIZE)
    model.NumStart = 1
    y.Start = 0.0
    x.Start = 0.0
    model.Params.MIPGapAbs = 1e9
    model.optimize()
    out["cases"].append({
        "case": "ObjVal_zero_ObjBound_nonzero",
        "status": _status_name(model.Status),
        "dispatch_optimal_read": bool(model.Status == gp.GRB.OPTIMAL),
        "obj_val": float(model.ObjVal) if model.SolCount else None,
        "obj_bound": float(model.ObjBound),
        "mip_gap": float(model.MIPGap),
        "is_mip": bool(model.IsMIP),
        "solution_count": int(model.SolCount),
        "note": "status may read OPTIMAL while the relative gap is infinite",
    })
    model.dispose()
    out["acceptance_read"] = (
        "clear_window accepts a solve as certified when dispatch['optimal'] "
        "is true or MIPGap <= GAP_TOLERANCE; a zero incumbent with a nonzero "
        "bound is not classified by zero_branch alone")
    return out


# -- experiment A: original pricing LP under settings -----------------------


SETTINGS_A = [
    ("default", {}),
    ("seed1", {"Seed": 1}),
    ("barrier_homogeneous", {"Method": 2, "BarHomogeneous": 1}),
]


def _apply_params(model, params):
    for key, value in params.items():
        setattr(model.Params, key, value)


def _primal_vector(info):
    keys = ("pcc_mw", "pcc_emergency_mw", "qcc_mvar", "voltage_sq",
            "branch_p", "branch_q", "current_sq")
    parts = []
    for key in keys:
        if key not in info:
            return None
        parts.append(np.asarray(info[key], dtype=float).ravel())
    for key in ("charge", "discharge", "energy", "generation", "generator_q"):
        block = info.get(key)
        if not isinstance(block, dict):
            return None
        for name in sorted(block):
            parts.append(np.asarray(block[name], dtype=float).ravel())
    return np.concatenate(parts)


def price_stress(contexts, *, seconds):
    """Experiment A.  Every primal dispatch must agree before an LMP is used."""
    from local_da_clearing import ClearingModel

    rows, solves = [], []
    for ctx in contexts:
        day = ctx["day"]
        directions = ctx["result"]["directions"]
        award = ctx["result"]["dispatch"]
        base_vec = base_price = None
        base_p2 = {}
        for name, params in SETTINGS_A:
            model = ClearingModel(day, directions=directions, exact=False,
                                  seconds=seconds)
            error = None
            try:
                _apply_params(model.model, params)
                info = model.solve(prices=True)
            except Exception as exc:
                info = None
                error = f"{type(exc).__name__}: {exc}"
            finally:
                model.close()
            if info is None:
                rows.append({
                    "state_id": ctx["state_id"], "setting": name,
                    "dispatch_consistent": None, "max_primal_diff": None,
                    "max_lmp_diff_cny_mwh": None, "price_reading": "Pi",
                    "price_isolated": False,
                    "status": "NOT_TESTED_OR_FAILED", "note": error})
                continue
            vec = _primal_vector(info)
            lmp = info.get("lmp_cny_mwh")
            solves.append({
                "state_id": ctx["state_id"], "agent": "ALL", "quote": None,
                "kind": f"pricing_{name}", "status": info["solver_status"],
                "status_name": _status_name(info["solver_status"]),
                "bound_valid": bool(lmp is not None),
                "certified": bool(info["optimal"]),
                "runtime_seconds": info["runtime_seconds"],
                "objective_value": info.get("clearing_objective"),
                "objective_bound": None, "mip_gap": None,
                "note": "original pricing LP, no primal constraints added"})
            if lmp is None or vec is None:
                rows.append({
                    "state_id": ctx["state_id"], "setting": name,
                    "dispatch_consistent": None, "max_primal_diff": None,
                    "max_lmp_diff_cny_mwh": None, "price_reading": "Pi",
                    "price_isolated": False, "status": "NOT_TESTED_OR_FAILED",
                    "note": info.get("price_extraction_error", "")})
                continue
            lmp = np.asarray(lmp, dtype=float)
            if base_vec is None:
                base_vec, base_price = vec, lmp
                for unit in day.storage:
                    legs = (np.asarray(award["discharge"][unit.name])[:4]
                            - np.asarray(award["charge"][unit.name])[:4])
                    base_p2[unit.name] = legs
                rows.append({
                    "state_id": ctx["state_id"], "setting": name,
                    "dispatch_consistent": True, "max_primal_diff": 0.0,
                    "max_lmp_diff_cny_mwh": 0.0, "price_reading": "Pi",
                    "price_isolated": True, "status": "BASELINE",
                    "note": "reference setting"})
                continue
            diff = float(np.max(np.abs(vec - base_vec))) if vec.size == base_vec.size else float("inf")
            lmp_diff = float(np.max(np.abs(lmp - base_price)))
            consistent = bool(diff <= PRIMAL_TOL)
            p2 = {}
            for unit in day.storage:
                legs = base_p2[unit.name]
                p2[unit.name] = float(abs(np.sum(
                    0.25 * (lmp[:len(legs), unit.bus]
                            - base_price[:len(legs), unit.bus]) * legs)))
            rows.append({
                "state_id": ctx["state_id"], "setting": name,
                "dispatch_consistent": consistent,
                "max_primal_diff": diff,
                "max_lmp_diff_cny_mwh": lmp_diff,
                "price_reading": "Pi",
                "price_isolated": consistent,
                "status": ("PRICE_DRIFT_OBSERVED" if consistent and lmp_diff > LMP_TOL else
                           "NO_DRIFT_AT_TESTED_SETTING" if consistent else
                           "NOT_ISOLATED_DISPATCH_CHANGED"),
                "p2_price_transmission_max_cny": max(p2.values()),
                "p2_price_transmission_by_unit": json.dumps(p2),
            })
    return rows, solves


# -- experiment B: full reclear at fixed quotes -----------------------------


SETTINGS_B = [("default", {}), ("seed1", {"Seed": 1})]


def _clear_chain(day, params, *, seconds):
    from gurobipy import GRB
    from local_da_clearing import ClearingModel, choose_directions
    from rl_da_env import GAP_TOLERANCE, block_payoffs

    model = ClearingModel(day, exact=True, seconds=seconds,
                          mip_gap=GAP_TOLERANCE)
    try:
        _apply_params(model.model, params)
        dispatch = model.solve()
    finally:
        model.close()
    certified = bool(dispatch.get("optimal"))
    if not certified and GAP_TOLERANCE > 0.0 and dispatch.get("solution_count", 0) > 0:
        certified = float(dispatch.get("optimality_gap", np.inf)) <= GAP_TOLERANCE
    if not certified:
        return {"failure": "CLEAR_UNPROVEN", "dispatch": dispatch}
    directions, _ = choose_directions(dispatch, idle_direction=0)
    pricing_model = ClearingModel(day, directions=directions, exact=False,
                                  seconds=seconds)
    try:
        _apply_params(pricing_model.model, params)
        pricing = pricing_model.solve(prices=True)
    finally:
        pricing_model.close()
    if not pricing.get("optimal") or "lmp_cny_mwh" not in pricing:
        return {"failure": "PRICE_SOLVE_FAILED", "dispatch": dispatch,
                "pricing": pricing}
    n_commit = min(4, day.periods)
    payoffs = block_payoffs(day, dispatch, pricing["lmp_cny_mwh"], n_commit)
    return {"failure": None, "dispatch": dispatch, "pricing": pricing,
            "payoffs": {nm: float(row["economic_payoff_cny"])
                        for nm, row in payoffs.items()},
            "primal": _primal_vector(pricing)}


def reclear(contexts, *, seconds):
    """Experiment B.  Fixed quotes, full award plus pricing, two settings."""
    rows, solves = [], []
    for ctx in contexts:
        day = ctx["day"]
        base = None
        for name, params in SETTINGS_B:
            started = time.monotonic()
            try:
                out = _clear_chain(day, params, seconds=seconds)
            except Exception as exc:
                out = {"failure": f"{type(exc).__name__}: {exc}",
                       "dispatch": None}
            runtime = time.monotonic() - started
            solves.append({
                "state_id": ctx["state_id"], "agent": "ALL", "quote": None,
                "kind": f"reclear_{name}",
                "status": (out.get("dispatch") or {}).get("solver_status"),
                "status_name": _status_name(
                    (out.get("dispatch") or {}).get("solver_status", -1)),
                "bound_valid": out["failure"] is None,
                "certified": bool((out.get("dispatch") or {}).get("optimal")),
                "runtime_seconds": runtime,
                "objective_value": (out.get("dispatch") or {}).get(
                    "clearing_objective"),
                "objective_bound": (out.get("dispatch") or {}).get(
                    "objective_bound"),
                "mip_gap": (out.get("dispatch") or {}).get("optimality_gap"),
                "note": out["failure"] or "full reclear"})
            if out["failure"] is not None:
                rows.append({"state_id": ctx["state_id"], "setting": name,
                             "reclear_status": out["failure"],
                             "reclear_outcome_sensitive": None,
                             "note": "no outcome to compare"})
                continue
            lmp = np.asarray(out["pricing"]["lmp_cny_mwh"], dtype=float)
            payoff = out["payoffs"]
            if base is None:
                base = {"primal": out["primal"], "lmp": lmp,
                        "payoff": payoff}
                rows.append({"state_id": ctx["state_id"], "setting": name,
                             "reclear_status": "BASELINE",
                             "reclear_outcome_sensitive": False,
                             "note": "reference setting"})
                continue
            primal_diff = (float(np.max(np.abs(out["primal"] - base["primal"])))
                           if out["primal"].size == base["primal"].size
                           else float("inf"))
            lmp_diff = float(np.max(np.abs(lmp - base["lmp"])))
            payoff_diff = max(abs(payoff[nm] - base["payoff"][nm])
                              for nm in payoff)
            sensitive = bool(primal_diff > PRIMAL_TOL or lmp_diff > LMP_TOL
                             or payoff_diff > P2_TOL)
            rows.append({
                "state_id": ctx["state_id"], "setting": name,
                "reclear_status": "RECLEAR_OUTCOME_SENSITIVE" if sensitive
                else "NO_OUTCOME_DRIFT_AT_TESTED_SETTING",
                "reclear_outcome_sensitive": sensitive,
                "max_primal_diff": primal_diff,
                "max_lmp_diff_cny_mwh": lmp_diff,
                "max_payoff_diff_cny": payoff_diff,
                "note": "outcome sensitivity only; not a dual-uniqueness result"})
    return rows, solves


# -- frozen artifacts and import side effects -------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_trees(trees):
    out = {}
    for tree in trees:
        if not tree.exists():
            out[str(tree)] = "MISSING"
            continue
        for path in sorted(p for p in tree.rglob("*") if p.is_file()):
            out[str(path)] = sha256_file(path)
    return out


IMPORT_PROBE = r"""
import json, sys
events = []

def hook(event, args):
    if event == "open" and len(args) >= 2 and isinstance(args[1], str):
        if any(c in args[1] for c in "wax+"):
            events.append(["open_write", str(args[0]), args[1]])
    elif event in ("os.mkdir", "os.makedirs"):
        events.append([event, str(args[0])])
    elif event in ("os.rename", "os.remove"):
        events.append([event, str(args[0])])

sys.addaudithook(hook)
sys.path.insert(0, "tools")
sys.path.insert(0, "src")
import audit_profit_bounds_m9a_pp  # noqa: F401
print(json.dumps(events))
"""


def import_side_effects():
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ)
        env["PYTHONPATH"] = "src"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", IMPORT_PROBE],
            cwd=str(Path.cwd()), capture_output=True, text=True,
            env=env, timeout=300)
        try:
            events = json.loads(proc.stdout.strip() or "[]")
        except json.JSONDecodeError:
            events = [["probe_failed", proc.stdout, proc.stderr]]
        return {"returncode": proc.returncode, "events": events,
                "clean": proc.returncode == 0 and not events,
                "stderr_tail": proc.stderr[-2000:]}


# -- driver -----------------------------------------------------------------


def _write(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})


def _m9a_observed():
    path = Path("reports/v8/m9a_plus_plus/profit_bounds.csv")
    out = {}
    if not path.exists():
        return out
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["state_id"], row["agent"], round(float(row["quote"]), 6))
            out[key] = float(row["payoff_observed_cny"])
    return out


def run(out_dir: Path, *, seconds: float):
    import torch
    from local_da_days import load_pair

    torch.set_num_threads(1)
    started = time.monotonic()
    before = hash_trees(FROZEN_TREES)
    side = import_side_effects()
    branches = branch_rows()
    feasibility = branch_feasibility_tests()
    zero = zero_objective_probe()

    split = m9a_pp._split_lookup()
    observed_ref = _m9a_observed()
    arms, pairs, solver_rows, contexts = [], [], [], []
    reproduction = []
    for date, block, soc_values, jobs in m9a_pp.PILOT:
        pair = load_pair(date)
        state = {"block": block, "soc": m9a_pp._soc_dict(soc_values),
                 "split": m9a_pp._split_of(date, split)}
        baseline = settle_retry(
            pair, block, state["soc"],
            m9a_pp._quotes_for(m9a_pp.NAMES, m9a_pp.NAMES[0],
                               m9a_pp.REFERENCE_QUOTE),
            seconds=seconds)
        if baseline["error"] is not None:
            print("ERROR", date, block, "reference", baseline["error"])
            continue
        contexts.append({"state_id": f"{date}|{block}",
                         "day": baseline["day"],
                         "result": baseline["result"]})
        base_dispatch = baseline["result"]["dispatch"]
        solver_rows.append({
            "state_id": f"{date}|{block}", "agent": "ALL",
            "quote": m9a_pp.REFERENCE_QUOTE, "kind": "clear_baseline",
            "status": int(base_dispatch["solver_status"]),
            "status_name": _status_name(int(base_dispatch["solver_status"])),
            "bound_valid": True,
            "certified": bool(base_dispatch["optimal"]),
            "runtime_seconds": float(base_dispatch["runtime_seconds"]),
            "objective_value": float(base_dispatch["clearing_objective"]),
            "objective_bound": float(base_dispatch["objective_bound"]),
            "mip_gap": float(base_dispatch["optimality_gap"]),
            "note": "shared reference clear"})
        for agent, quote in jobs:
            ref_v1, _ = _arm(pair, state, agent, m9a_pp.REFERENCE_QUOTE,
                             seconds=seconds, cap_version=CAP_V1,
                             baseline=baseline)
            ref_v2, _ = _arm(pair, state, agent, m9a_pp.REFERENCE_QUOTE,
                             seconds=seconds, cap_version=CAP_V2,
                             baseline=baseline)
            quote_v1, _ = _arm(pair, state, agent, quote, seconds=seconds,
                               cap_version=CAP_V1)
            quote_v2, _ = _arm(pair, state, agent, quote, seconds=seconds,
                               cap_version=CAP_V2)
            for arm in (ref_v1, ref_v2, quote_v1, quote_v2):
                arm["role"] = ("reference" if arm["quote"]
                               == m9a_pp.REFERENCE_QUOTE else "quote")
                arms.append(arm)
                for solve in arm["solves"]:
                    solver_rows.append({
                        "state_id": f"{arm['date']}|{arm['block']}",
                        "agent": arm["agent"], "quote": arm["quote"], **solve})
            row = _pair_row(quote_v2, ref_v2, quote_v1, ref_v1)
            pairs.append(row)
            key = (f"{date}|{block}", agent, round(float(quote), 6))
            if key in observed_ref:
                reproduction.append({
                    "state_id": key[0], "agent": agent, "quote": quote,
                    "m9a_pp_observed_cny": observed_ref[key],
                    "stage_a_observed_cny": quote_v2["payoff_observed_cny"],
                    "abs_diff_cny": abs(observed_ref[key]
                                        - quote_v2["payoff_observed_cny"])})
            print("PAIR", row["state_id"], agent, row["pair"],
                  "v1", row["gap_lo_v1_cny"], row["gap_hi_v1_cny"],
                  row["class_v1"],
                  "v2", row["gap_lo_v2_cny"], row["gap_hi_v2_cny"],
                  row["class_v2"])

    stress_rows, stress_solves = price_stress(contexts, seconds=seconds)
    reclear_rows, reclear_solves = reclear(contexts, seconds=seconds)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "arm_bounds.csv", arms, ARM_COLUMNS)
    _write(out_dir / "cap_comparison.csv", pairs, PAIR_COLUMNS)
    _write(out_dir / "observed_reproduction.csv", reproduction,
           ["state_id", "agent", "quote", "m9a_pp_observed_cny",
            "stage_a_observed_cny", "abs_diff_cny"])
    _write(out_dir / "price_stress_a.csv", stress_rows,
           ["state_id", "setting", "dispatch_consistent", "max_primal_diff",
            "max_lmp_diff_cny_mwh", "price_reading", "price_isolated",
            "status", "p2_price_transmission_max_cny",
            "p2_price_transmission_by_unit", "note"])
    _write(out_dir / "reclear_b.csv", reclear_rows,
           ["state_id", "setting", "reclear_status",
            "reclear_outcome_sensitive", "max_primal_diff",
            "max_lmp_diff_cny_mwh", "max_payoff_diff_cny", "note"])
    _write(out_dir / "solver_cost_summary.csv",
           solver_rows + stress_solves + reclear_solves, SOLVER_COLUMNS)
    (out_dir / "branch_tests.json").write_text(
        json.dumps({"path_rows": branches, "feasibility": feasibility,
                    "delta": DELTA, "epsilon_cny": EPS}, indent=2,
                   sort_keys=True), encoding="utf-8")
    (out_dir / "zero_branch_probe.json").write_text(
        json.dumps(zero, indent=2, sort_keys=True), encoding="utf-8")

    after = hash_trees(FROZEN_TREES)
    unchanged = before == after
    isolated = [r for r in stress_rows if r.get("price_isolated") is True]
    unstable = [r for r in isolated
                if (r.get("p2_price_transmission_max_cny") or 0.0) > P2_TOL]
    summary = {
        "scope": SCOPE,
        "counts": {
            "pairs": len(pairs), "arms": len(arms),
            "valid_endpoints": sum(1 for r in pairs if r["endpoints_valid"]),
            "certified_endpoints": sum(1 for r in pairs
                                       if r["endpoints_certified"]),
            "material_v1": sum(1 for r in pairs
                               if r["class_v1"] == "MATERIAL_CONFIRMED"),
            "material_v2": sum(1 for r in pairs
                               if r["class_v2"] == "MATERIAL_CONFIRMED"),
            "price_settings_isolated": len(isolated),
            "price_settings_not_isolated": sum(
                1 for r in stress_rows
                if r.get("status") == "NOT_ISOLATED_DISPATCH_CHANGED"),
            "price_unstable_states": len({r["state_id"] for r in unstable}),
            "reclear_sensitive_states": len({
                r["state_id"] for r in reclear_rows
                if r.get("reclear_outcome_sensitive") is True}),
        },
        "cap_diffs": sorted({round(r["ref_cap_diff_cny"], 6) for r in pairs}
                            | {round(r["quote_cap_diff_cny"], 6)
                               for r in pairs}),
        "reproduction_max_abs_diff_cny": max(
            [r["abs_diff_cny"] for r in reproduction] or [0.0]),
        "price_unstable": bool(unstable),
        "price_reading": "Pi (balance constraint dual / dt)",
        "frozen_unchanged": unchanged,
        "import_side_effects_clean": side["clean"],
        "runtime_seconds": time.monotonic() - started,
        "gurobi_versions": zero["version"],
    }
    (out_dir / "acceptance.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "frozen_hashes_before.json").write_text(
        json.dumps(before, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "frozen_hashes_after.json").write_text(
        json.dumps(after, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "import_side_effects.json").write_text(
        json.dumps(side, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary["counts"], indent=2))
    if not unchanged:
        raise SystemExit("a frozen artifact changed during Stage A")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seconds", type=float, default=120.0)
    args = parser.parse_args(argv)
    run(args.out_dir, seconds=args.seconds)


if __name__ == "__main__":
    main()
