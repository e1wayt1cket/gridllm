"""M9-A++: profit bounds for the paired quote differentials.

The M9 target is `block_payoffs`: the award's committed legs settled at the
conditional pricing solve's raw bus LMP. LMP is the dual of the active balance,
so it is not a term of the clearing objective and can move when the award moves
inside the accepted tolerance. This tool keeps the two objects separate:

* a price-conditional bound fixes one arm's observed LMP vector and optimises
  the unit's settlement profit over the exact MIP set whose clearing objective
  is within `GAP_TOLERANCE` of the solver's own best bound;
* a repricing probe solves the pricing model at a bound dispatch's own direction
  pattern and reports the profit at the price that dispatch would actually face.

The result is a conditional interval, never a market-wide certificate. No
frozen file is modified; output is new under reports/v8/m9a_plus_plus/.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_paired_clears_m9a import _sha256, settle_retry  # noqa: E402

DEFAULT_OUT = Path("reports/v8/m9a_plus_plus")
M9A_PLUS_DIR = Path("reports/v8/m9a_plus")
SPLIT_JSON = Path("reports/v8/m9a/date_split.json")
REFERENCE_QUOTE = 375.0
COMMITTED_PERIODS = 4
TIE_CNY = 0.1
SMALL_CNY = 10.0
SCOPE = "PRICE_CONDITIONAL_ON_OBSERVED_LMP"
CERTIFIED_GAP = 1e-4

# Small feasibility set: every state appears in the priority lists of the task.
PILOT = [
    ("2021-07-30", 14,
     (0.49999999611531154, 0.49999994477662024, 0.4981090615244297,
      0.2941810631742581), [("ESS27", 325.0)]),
    ("2021-06-18", 20,
     (0.5, 0.5, 0.5, 0.47090659618537034), [("ESS27", 325.0)]),
    ("2022-06-21", 20,
     (0.4962417253165004, 0.49113603933398353, 0.48130813933062266,
      0.458344603887741), [("ESS14", 325.0)]),
    ("2022-10-30", 14,
     (0.3824031986066874, 0.47306922835317355, 0.48700346523035787,
      0.34368491474219665), [("ESS14", 325.0)]),
    ("2021-10-06", 20,
     (0.45964648034408156, 0.4913062227105146, 0.4985341727485217,
      0.464241341711622), [("ESS14", 325.0)]),
    ("2021-12-24", 14,
     (0.40001459848307014, 0.4312846782082926, 0.48718805335528514,
      0.2880678991764249), [("ESS9", 484.0), ("ESS14", 484.0),
                            ("ESS27", 484.0)]),
    ("2021-12-24", 17,
     (0.32965199921885546, 0.33882993687770374, 0.4617048708855902,
      0.1589010476554185), [("ESS14", 484.0), ("ESS17", 484.0)]),
    ("2021-12-24", 20,
     (0.27827758189300067, 0.2446563082486744, 0.2751958463868375,
      0.1554340637480653), [("ESS27", 325.0), ("ESS27", 484.0)]),
]

FLEET_STATES = {("2022-06-21", 20), ("2021-12-24", 14), ("2021-12-24", 20)}

# The three pilot arms whose accepted dispatch is certified to 1e-4. Only these
# support a tight-band profit range: for a relaxed arm the true optimum can sit
# below the award by the whole acceptance gap, so a 1e-4 band around the award
# is not a band around the optimum.
TIGHT = [
    ("2021-12-24", 14,
     (0.40001459848307014, 0.4312846782082926, 0.48718805335528514,
      0.2880678991764249), "ESS9", 484.0),
    ("2021-12-24", 20,
     (0.27827758189300067, 0.2446563082486744, 0.2751958463868375,
      0.1554340637480653), "ESS27", 325.0),
    ("2021-12-24", 20,
     (0.27827758189300067, 0.2446563082486744, 0.2751958463868375,
      0.1554340637480653), "ESS27", 484.0),
]
NAMES = [f"ESS{bus}" for bus in (9, 14, 17, 27)]

PAIR_COLUMNS = [
    "date", "block", "state_id", "split", "agent", "pair", "lo_quote",
    "hi_quote", "gap_observed_cny", "label_m9a_plus", "class_m9a_plus",
    "gap_lo_cny", "gap_hi_cny", "bound_width_cny", "bound_class",
    "gap_lo_repriced_cny", "gap_hi_repriced_cny", "bound_class_repriced",
    "gap_lo_fixed_ref_cny", "gap_hi_fixed_ref_cny", "bound_class_fixed_ref",
    "fleet_gap_lo_cny", "fleet_gap_hi_cny", "fleet_bound_class",
    "scope", "market_wide_certificate", "lo_arm_min_cny", "lo_arm_max_cny",
    "hi_arm_min_cny", "hi_arm_max_cny", "lo_arm_min_certified",
    "lo_arm_max_certified", "hi_arm_min_certified", "hi_arm_max_certified",
    "lo_observed_cny", "hi_observed_cny", "note",
]
PROFIT_COLUMNS = [
    "date", "block", "state_id", "split", "agent", "quote", "role",
    "payoff_observed_cny", "clearing_objective_cny", "objective_bound_cny",
    "optimality_gap", "gap_solved", "price_min_cny", "price_max_cny",
    "z_cap_cny", "min_bound_cny", "max_bound_cny", "min_incumbent_cny",
    "max_incumbent_cny", "min_certified", "max_certified",
    "fleet_min_bound_cny", "fleet_max_bound_cny", "reprice_min_profit_cny",
    "reprice_max_profit_cny", "reprice_min_delta_cny", "reprice_max_delta_cny",
    "committed_price_max_abs_diff_cny_mwh", "scope", "market_wide_certificate",
]
SOLVER_COLUMNS = [
    "state_id", "agent", "quote", "role", "solve_kind", "status", "optimal",
    "feasible", "runtime_seconds", "objective_value", "objective_bound",
    "mip_gap", "absolute_gap", "note",
]


def _probe():
    import diagnose_critic_quotes_v8 as probe
    return probe


def _soc_dict(values):
    return dict(zip(NAMES, values))


def _quotes_for(names, agent, quote):
    probe = _probe()
    index = names.index(agent)
    vector = probe.joint_action(index, quote, len(names))
    return {nm: vector[4 * j:4 * j + 4] for j, nm in enumerate(names)}


def _split_lookup():
    recorded = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    out = {}
    for name in ("fit", "select", "holdout"):
        for date in recorded[name]:
            out[date] = name
    return out


def _split_of(date, split):
    return split.get(date, "UNKNOWN")


def _profit_expr(model, day, unit, price, n_commit):
    import gurobipy as gp

    ch = model.charge[unit.name]
    dis = model.discharge[unit.name]
    bus = unit.bus
    return gp.quicksum(
        day.dt_hours * (float(price[t, bus]) * (dis[t] - ch[t])
                        - unit.degradation_cny_mwh * (ch[t] + dis[t]))
        for t in range(n_commit))


def _fleet_profit_expr(model, day, price, n_commit):
    import gurobipy as gp

    return gp.quicksum(
        _profit_expr(model, day, unit, price, n_commit) for unit in day.storage)


def _bound(day, price, z_cap, *, sense, agent=None, fleet=False,
           seconds=120.0):
    """Optimise profit over the near-optimal MIP set at a fixed price vector."""
    from local_da_clearing import ClearingModel
    from gurobipy import GRB

    model = ClearingModel(day, exact=True, seconds=seconds)
    try:
        m = model.model
        m.addConstr(m.getObjective() <= float(z_cap), name="near_optimal")
        expr = (_fleet_profit_expr(model, day, price, COMMITTED_PERIODS)
                if fleet else _profit_expr(
                    model, day, next(u for u in day.storage if u.name == agent),
                    price, COMMITTED_PERIODS))
        m.setObjective(expr, GRB.MAXIMIZE if sense == "max" else GRB.MINIMIZE)
        started = time.monotonic()
        m.optimize()
        runtime = time.monotonic() - started
        info = {
            "sense": sense, "status": int(m.Status),
            "optimal": m.Status == GRB.OPTIMAL,
            "feasible": m.SolCount > 0,
            "runtime_seconds": runtime,
            "declared_integer_variables": int(m.NumIntVars),
            "note": "",
        }
        if m.SolCount == 0:
            return {**info, "objective": None, "objective_bound": None,
                    "optimality_gap": None, "charge": None, "discharge": None}
        gap = float(m.MIPGap)
        info.update(objective=float(m.ObjVal),
                    objective_bound=float(m.ObjBound),
                    optimality_gap=gap,
                    # A bound extremum must come from the solver's bound, not
                    # the incumbent, so an unfinished solve still widens rather
                    # than narrows the interval.
                    bound_value=float(m.ObjBound),
                    certified=bool(m.Status == GRB.OPTIMAL
                                   and gap <= CERTIFIED_GAP),
                    charge={u.name: np.array([model.charge[u.name][t].X
                                              for t in range(day.periods)])
                            for u in day.storage},
                    discharge={u.name: np.array(
                        [model.discharge[u.name][t].X
                         for t in range(day.periods)]) for u in day.storage})
        return info
    finally:
        model.close()


def _repriced(day, charge, discharge, *, agent, observed_price, seconds=120.0):
    """Price a bound dispatch at its own directions; report the settled profit."""
    from local_da_clearing import ClearingModel, choose_directions
    from local_da_accounting import unit_cash

    directions, _ = choose_directions(
        {"charge": charge, "discharge": discharge}, idle_direction=0)
    model = ClearingModel(day, directions=directions, exact=False,
                          seconds=seconds)
    try:
        pricing = model.solve(prices=True)
    finally:
        model.close()
    if not pricing.get("optimal") or "lmp_cny_mwh" not in pricing:
        return {"status": "PRICE_SOLVE_FAILED", "pricing": pricing}
    price = np.asarray(pricing["lmp_cny_mwh"], dtype=float)
    unit = next(u for u in day.storage if u.name == agent)
    profit = float(unit_cash(
        day, unit, charge=np.asarray(charge[agent])[:COMMITTED_PERIODS],
        discharge=np.asarray(discharge[agent])[:COMMITTED_PERIODS],
        price=price[:COMMITTED_PERIODS, unit.bus])["economic_payoff_cny"])
    diff = float(np.max(np.abs(
        price[:COMMITTED_PERIODS, unit.bus]
        - np.asarray(observed_price)[:COMMITTED_PERIODS, unit.bus])))
    return {"status": "OPTIMAL", "profit_cny": profit,
            "pricing_objective": pricing["clearing_objective"],
            "committed_price_max_abs_diff_cny_mwh": diff}


def _arm(pair, state, agent, quote, *, seconds, fleet=False, baseline=None,
         tol=None):
    """One arm's payoffs and price-conditional bounds for `agent`.

    `baseline` reuses one reference clear across agents: the clearing is the
    same, only the bounded unit's profit objective changes.
    """
    got = (baseline if baseline is not None
           else settle_retry(pair, state["block"], state["soc"],
                             _quotes_for(NAMES, agent, quote),
                             seconds=seconds))
    record = {"date": pair["load_date"], "block": state["block"],
              "split": state["split"], "agent": agent, "quote": quote,
              "fleet": fleet, "solves": [], "error": got["error"]}
    if got["error"] is not None:
        return record
    day, result = got["day"], got["result"]
    dispatch, pricing = result["dispatch"], result["pricing"]
    price = np.asarray(pricing["lmp_cny_mwh"], dtype=float)
    record.update(
        day=day, payoff={nm: float(v) for nm, v in got["payoffs"].items()},
        payoff_observed_cny=float(got["payoffs"][agent]),
        clearing_objective_cny=float(dispatch["clearing_objective"]),
        objective_bound_cny=float(dispatch["objective_bound"]),
        optimality_gap=float(dispatch["optimality_gap"]),
        gap_solved=bool(result["gap_solved"]),
        price_status=result.get("price_status"),
        price_min_cny=float(price.min()), price_max_cny=float(price.max()),
        price=price)
    if baseline is None:
        record["solves"].append({
            "solve_kind": "clear", "status": int(dispatch["solver_status"]),
            "optimal": bool(dispatch["optimal"]),
            "feasible": True,
            "runtime_seconds": float(dispatch["runtime_seconds"]),
            "objective_value": record["clearing_objective_cny"],
            "objective_bound": record["objective_bound_cny"],
            "mip_gap": record["optimality_gap"],
            "absolute_gap": max(0.0, record["clearing_objective_cny"]
                                - record["objective_bound_cny"]),
            "note": "accepted dispatch"})
    fraction = _gap_tolerance() if tol is None else float(tol)
    # Upper cap from the accepted objective, not the solver bound: the award is
    # a feasible point at or above the optimum, so this set contains both the
    # true tolerance band and the rule's bound-relative acceptance set.
    z_cap = record["clearing_objective_cny"] + (
        abs(record["clearing_objective_cny"]) * fraction)
    record["z_cap_cny"] = float(z_cap)
    record["tol_fraction"] = float(fraction)
    for kind, sense, is_fleet in (
            ("min", "min", False), ("max", "max", False),
            ("fleet_min", "min", True), ("fleet_max", "max", True)):
        if is_fleet and not fleet:
            continue
        info = _bound(day, price, z_cap, sense=sense, agent=agent,
                      fleet=is_fleet, seconds=seconds)
        record[kind] = info
        record["solves"].append({
            "solve_kind": kind, "status": info["status"],
            "optimal": bool(info["optimal"]), "feasible": bool(info["feasible"]),
            "runtime_seconds": float(info["runtime_seconds"]),
            "objective_value": info.get("objective"),
            "objective_bound": info.get("objective_bound"),
            "mip_gap": info.get("optimality_gap"),
            "absolute_gap": (None if info.get("objective") is None
                             else abs(float(info["objective"])
                                      - float(info["objective_bound"]))),
            "note": info.get("note", "")})
    for kind in ("min", "max"):
        info = record.get(kind)
        record[f"reprice_{kind}"] = None
        if info and info.get("feasible"):
            again = _repriced(day, info["charge"], info["discharge"],
                              agent=agent, observed_price=price,
                              seconds=seconds)
            record[f"reprice_{kind}"] = again
            record["solves"].append({
                "solve_kind": f"reprice_{kind}", "status": "OPTIMAL"
                if again["status"] == "OPTIMAL" else again["status"],
                "optimal": again["status"] == "OPTIMAL",
                "feasible": again["status"] == "OPTIMAL",
                "runtime_seconds": None, "objective_value": None,
                "objective_bound": None, "mip_gap": None, "absolute_gap": None,
                "note": "pricing solve at the bound dispatch"})
    return record


def _gap_tolerance():
    from rl_da_env import GAP_TOLERANCE
    return float(GAP_TOLERANCE)


def _bound_of(arm, kind):
    info = arm.get(kind) if arm else None
    if not info or not info.get("feasible"):
        return None
    return float(info["bound_value"])


def _sens_range(arm):
    """Widen an arm's conditional interval by its repriced extrema.

    The result is a sensitivity range, not a bound: only the two extremal
    incumbents were re-priced, not every dispatch in the near-optimal set.
    """
    lo = _bound_of(arm, "min")
    hi = _bound_of(arm, "max")
    rmin = (arm.get("reprice_min") or {}).get("profit_cny")
    rmax = (arm.get("reprice_max") or {}).get("profit_cny")
    lows = [v for v in (lo, rmin) if v is not None]
    highs = [v for v in (hi, rmax) if v is not None]
    if not lows or not highs:
        return None, None
    return min(lows), max(highs)


def _pair(quote_arm, ref_arm, label, cls):
    q = float(quote_arm["quote"])
    ref_lo = _bound_of(ref_arm, "min")
    ref_hi = _bound_of(ref_arm, "max")
    q_lo = _bound_of(quote_arm, "min")
    q_hi = _bound_of(quote_arm, "max")
    if None in (ref_lo, ref_hi, q_lo, q_hi):
        return {"gap_lo_cny": None, "gap_hi_cny": None,
                "bound_class": "UNCERTAIN_LABEL",
                "note": "a bound solve is missing"}
    if q < REFERENCE_QUOTE:
        lo_arm, hi_arm = quote_arm, ref_arm
        delta_lo, delta_hi = ref_lo - q_hi, ref_hi - q_lo
    else:
        lo_arm, hi_arm = ref_arm, quote_arm
        delta_lo, delta_hi = q_lo - ref_hi, q_hi - ref_lo
    q_sl, q_sh = _sens_range(quote_arm)
    r_sl, r_sh = _sens_range(ref_arm)
    if None in (q_sl, q_sh, r_sl, r_sh):
        sens_lo = sens_hi = None
        sens_class = "UNCERTAIN_LABEL"
    else:
        if q < REFERENCE_QUOTE:
            sens_lo, sens_hi = r_sl - q_sh, r_sh - q_sl
        else:
            sens_lo, sens_hi = q_sl - r_sh, q_sh - r_sl
        sens_class = _classify_interval(sens_lo, sens_hi)
    ref_observed = float(ref_arm["payoff_observed_cny"])
    if q < REFERENCE_QUOTE:
        fixed_lo = ref_observed - q_hi
        fixed_hi = ref_observed - q_lo
    else:
        fixed_lo = q_lo - ref_observed
        fixed_hi = q_hi - ref_observed
    fixed_class = _classify_interval(fixed_lo, fixed_hi)
    q_fl, q_fh = _bound_of(quote_arm, "fleet_min"), _bound_of(
        quote_arm, "fleet_max")
    r_fl, r_fh = _bound_of(ref_arm, "fleet_min"), _bound_of(
        ref_arm, "fleet_max")
    if None in (q_fl, q_fh, r_fl, r_fh):
        fleet_lo = fleet_hi = None
        fleet_class = "NOT_RUN"
    else:
        if q < REFERENCE_QUOTE:
            fleet_lo, fleet_hi = r_fl - q_fh, r_fh - q_fl
        else:
            fleet_lo, fleet_hi = q_fl - r_fh, q_fh - r_fl
        fleet_class = _classify_interval(fleet_lo, fleet_hi)
    row = {
        "date": quote_arm["date"], "block": quote_arm["block"],
        "state_id": f"{quote_arm['date']}|{quote_arm['block']}",
        "split": quote_arm["split"], "agent": quote_arm["agent"],
        "pair": f"{min(REFERENCE_QUOTE, q):g}_vs_{max(REFERENCE_QUOTE, q):g}",
        "lo_quote": float(min(REFERENCE_QUOTE, q)),
        "hi_quote": float(max(REFERENCE_QUOTE, q)),
        "gap_observed_cny": float(hi_arm["payoff_observed_cny"]
                                  - lo_arm["payoff_observed_cny"]),
        "label_m9a_plus": label, "class_m9a_plus": cls,
        "gap_lo_cny": float(delta_lo), "gap_hi_cny": float(delta_hi),
        "bound_width_cny": float(delta_hi - delta_lo),
        "bound_class": _classify_interval(delta_lo, delta_hi),
        "gap_lo_repriced_cny": sens_lo, "gap_hi_repriced_cny": sens_hi,
        "bound_class_repriced": sens_class,
        "gap_lo_fixed_ref_cny": float(fixed_lo),
        "gap_hi_fixed_ref_cny": float(fixed_hi),
        "bound_class_fixed_ref": fixed_class,
        "fleet_gap_lo_cny": fleet_lo, "fleet_gap_hi_cny": fleet_hi,
        "fleet_bound_class": fleet_class,
        "scope": SCOPE, "market_wide_certificate": False,
        "lo_arm_min_cny": _bound_of(lo_arm, "min"),
        "lo_arm_max_cny": _bound_of(lo_arm, "max"),
        "hi_arm_min_cny": _bound_of(hi_arm, "min"),
        "hi_arm_max_cny": _bound_of(hi_arm, "max"),
        "lo_arm_min_certified": bool(lo_arm["min"]["certified"]),
        "lo_arm_max_certified": bool(lo_arm["max"]["certified"]),
        "hi_arm_min_certified": bool(hi_arm["min"]["certified"]),
        "hi_arm_max_certified": bool(hi_arm["max"]["certified"]),
        "lo_observed_cny": float(lo_arm["payoff_observed_cny"]),
        "hi_observed_cny": float(hi_arm["payoff_observed_cny"]),
        "note": "",
    }
    return row


def _classify_interval(lo, hi):
    """Classify a bounded gap; never force a sign across zero."""
    if lo >= -TIE_CNY and hi <= TIE_CNY:
        return "ZERO_CONFIRMED"
    if lo <= 0.0 <= hi:
        return "UNCERTAIN_LABEL"
    if hi < 0.0 or lo > 0.0:
        if hi < -SMALL_CNY or lo > SMALL_CNY:
            return "MATERIAL_CONFIRMED"
        if (lo < -SMALL_CNY < hi or lo < SMALL_CNY < hi
                or lo < -TIE_CNY < hi or lo < TIE_CNY < hi):
            return "DIRECTION_CONFIRMED"
        return "SMALL_CONFIRMED"
    return "UNCERTAIN_LABEL"


def _profit_row(arm):
    return {
        "date": arm["date"], "block": arm["block"],
        "state_id": f"{arm['date']}|{arm['block']}", "split": arm["split"],
        "agent": arm["agent"], "quote": arm["quote"],
        "role": "reference" if arm["quote"] == REFERENCE_QUOTE else "quote",
        "payoff_observed_cny": arm["payoff_observed_cny"],
        "clearing_objective_cny": arm["clearing_objective_cny"],
        "objective_bound_cny": arm["objective_bound_cny"],
        "optimality_gap": arm["optimality_gap"],
        "gap_solved": arm["gap_solved"],
        "price_min_cny": arm["price_min_cny"],
        "price_max_cny": arm["price_max_cny"],
        "z_cap_cny": arm["z_cap_cny"],
        "min_bound_cny": _bound_of(arm, "min"),
        "max_bound_cny": _bound_of(arm, "max"),
        "min_incumbent_cny": (arm.get("min") or {}).get("objective"),
        "max_incumbent_cny": (arm.get("max") or {}).get("objective"),
        "min_certified": (arm.get("min") or {}).get("certified"),
        "max_certified": (arm.get("max") or {}).get("certified"),
        "fleet_min_bound_cny": _bound_of(arm, "fleet_min"),
        "fleet_max_bound_cny": _bound_of(arm, "fleet_max"),
        "reprice_min_profit_cny": (arm.get("reprice_min") or {}).get(
            "profit_cny"),
        "reprice_max_profit_cny": (arm.get("reprice_max") or {}).get(
            "profit_cny"),
        "reprice_min_delta_cny": _reprice_delta(arm, "min"),
        "reprice_max_delta_cny": _reprice_delta(arm, "max"),
        "committed_price_max_abs_diff_cny_mwh": max(
            [(arm.get(f"reprice_{k}") or {}).get(
                "committed_price_max_abs_diff_cny_mwh") or 0.0
             for k in ("min", "max")]),
        "scope": SCOPE, "market_wide_certificate": False,
    }


def _reprice_delta(arm, kind):
    """Repriced profit minus the conditional incumbent, not the bound."""
    got = arm.get(f"reprice_{kind}")
    if not got or got.get("profit_cny") is None:
        return None
    return float(got["profit_cny"] - arm[f"{kind}"]["objective"])


def _solver_rows(arm):
    rows = []
    for solve in arm["solves"]:
        rows.append({"state_id": f"{arm['date']}|{arm['block']}",
                     "agent": arm["agent"], "quote": arm["quote"],
                     "role": "reference" if arm["quote"] == REFERENCE_QUOTE
                     else "quote", **solve})
    return rows


def _write(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})


def _m9a_labels():
    path = M9A_PLUS_DIR / "counterfactual_delta_bounds.csv"
    out = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["state_id"], row["agent"], row["pair"])
            out[key] = (row["label_plus"], row["class_primary"])
    return out


def run_pilot(out_dir, *, seconds):
    import torch
    from local_da_days import load_pair

    torch.set_num_threads(1)
    split = _split_lookup()
    labels = _m9a_labels()
    arms, pairs, solver = [], [], []
    for date, block, soc_values, jobs in PILOT:
        pair = load_pair(date)
        state = {"block": block, "soc": _soc_dict(soc_values),
                 "split": _split_of(date, split)}
        fleet = (date, block) in FLEET_STATES
        baseline = settle_retry(pair, block, state["soc"],
                                _quotes_for(NAMES, NAMES[0], REFERENCE_QUOTE),
                                seconds=seconds)
        if baseline["error"] is not None:
            print("ERROR", date, block, "reference", baseline["error"])
            continue
        dispatch = baseline["result"]["dispatch"]
        solver.append({
            "state_id": f"{date}|{block}", "agent": "ALL", "quote": REFERENCE_QUOTE,
            "role": "reference", "solve_kind": "clear", "status":
                int(dispatch["solver_status"]), "optimal":
                bool(dispatch["optimal"]), "feasible": True,
            "runtime_seconds": float(dispatch["runtime_seconds"]),
            "objective_value": float(dispatch["clearing_objective"]),
            "objective_bound": float(dispatch["objective_bound"]),
            "mip_gap": float(dispatch["optimality_gap"]),
            "absolute_gap": max(0.0, float(dispatch["clearing_objective"])
                                - float(dispatch["objective_bound"])),
            "note": "shared reference clear"})
        for agent, quote in jobs:
            ref = _arm(pair, state, agent, REFERENCE_QUOTE, seconds=seconds,
                       fleet=fleet, baseline=baseline)
            arms.append(ref)
            solver += _solver_rows(ref)
            got = _arm(pair, state, agent, quote, seconds=seconds, fleet=fleet)
            if got["error"] is not None:
                print("ERROR", date, block, agent, quote, got["error"])
                continue
            arms.append(got)
            solver += _solver_rows(got)
            key = (got["date"] + f"|{got['block']}", agent,
                   f"{min(REFERENCE_QUOTE, quote):g}_vs_{max(REFERENCE_QUOTE, quote):g}")
            label, cls = labels.get(key, ("NOT_IN_M9A_PLUS", "UNKNOWN"))
            pair_row = _pair(got, ref, label, cls)
            pairs.append(pair_row)
            print("PAIR", pair_row["state_id"], agent, pair_row["pair"],
                  "observed", pair_row["gap_observed_cny"],
                  "bounds", pair_row["gap_lo_cny"], pair_row["gap_hi_cny"],
                  pair_row["bound_class"])
    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "profit_bounds.csv",
           [_profit_row(arm) for arm in arms], PROFIT_COLUMNS)
    _write(out_dir / "paired_delta_bounds.csv", pairs, PAIR_COLUMNS)
    _write(out_dir / "solver_cost_summary.csv", solver, SOLVER_COLUMNS)
    _write_ess14_review(out_dir, pairs)
    tight = None
    tight_path = out_dir / "tight_band.csv"
    if tight_path.exists():
        with tight_path.open(newline="", encoding="utf-8") as handle:
            tight = list(csv.DictReader(handle))
    summary = _summary(arms, pairs, solver, seconds, tight=tight)
    (out_dir / "M9A_plus_plus_acceptance.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary["counts"], indent=2))
    return summary


def run_tight(out_dir, *, seconds):
    """Profit range at a 1e-4 band around a certified award, not the 1% band."""
    import torch
    from local_da_days import load_pair

    torch.set_num_threads(1)
    split = _split_lookup()
    rows, solver = [], []
    for date, block, soc_values, agent, quote in TIGHT:
        pair = load_pair(date)
        state = {"block": block, "soc": _soc_dict(soc_values),
                 "split": _split_of(date, split)}
        arm = _arm(pair, state, agent, quote, seconds=seconds,
                   tol=CERTIFIED_GAP)
        if arm["error"] is not None:
            print("ERROR", date, block, agent, quote, arm["error"])
            continue
        arm["_state_id"] = f"{date}|{block}"
        solver += _solver_rows({**arm, "date": date, "block": block})
        rows.append({
            "date": date, "block": block, "state_id": f"{date}|{block}",
            "agent": agent, "quote": quote,
            "payoff_observed_cny": arm["payoff_observed_cny"],
            "clearing_objective_cny": arm["clearing_objective_cny"],
            "optimality_gap": arm["optimality_gap"],
            "gap_solved": arm["gap_solved"],
            "tol_fraction": arm["tol_fraction"],
            "z_cap_cny": arm["z_cap_cny"],
            "min_bound_cny": _bound_of(arm, "min"),
            "max_bound_cny": _bound_of(arm, "max"),
            "range_width_cny": (float(_bound_of(arm, "max")
                                      - _bound_of(arm, "min"))
                                if _bound_of(arm, "min") is not None else None),
            "min_incumbent_cny": (arm.get("min") or {}).get("objective"),
            "max_incumbent_cny": (arm.get("max") or {}).get("objective"),
            "min_certified": (arm.get("min") or {}).get("certified"),
            "max_certified": (arm.get("max") or {}).get("certified"),
            "reprice_min_delta_cny": _reprice_delta(arm, "min"),
            "reprice_max_delta_cny": _reprice_delta(arm, "max"),
            "note": ("certified award" if not arm["gap_solved"]
                     and float(arm["optimality_gap"]) <= CERTIFIED_GAP
                     else "NOT_A_CERTIFIED_AWARD"),
        })
        print("TIGHT", date, block, agent, quote,
              rows[-1]["min_bound_cny"], rows[-1]["max_bound_cny"],
              rows[-1]["range_width_cny"])
    _write(out_dir / "tight_band.csv", rows,
           ["date", "block", "state_id", "agent", "quote",
            "payoff_observed_cny", "clearing_objective_cny", "optimality_gap",
            "gap_solved", "tol_fraction", "z_cap_cny", "min_bound_cny",
            "max_bound_cny", "range_width_cny", "min_incumbent_cny",
            "max_incumbent_cny", "min_certified", "max_certified",
            "reprice_min_delta_cny", "reprice_max_delta_cny", "note"])
    _write(out_dir / "tight_band_solvers.csv", solver, SOLVER_COLUMNS)
    return rows


def _write_ess14_review(out_dir, pairs):
    source = M9A_PLUS_DIR / "ESS14_solver_precision_audit.csv"
    pilot = {(r["state_id"], r["agent"], r["pair"]): r for r in pairs}
    rows = []
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["state_id"], row["agent"], row["pair"])
            bound = pilot.get(key)
            rows.append({
                "state_id": row["state_id"], "date": row["date"],
                "block": row["block"], "split": row["split"],
                "gap_observed_cny": row["gap_cny"],
                "label_m9a_plus": row["label_plus"],
                "class_m9a_plus": row["class_primary"],
                "pilot_run": bound is not None,
                "gap_lo_cny": (bound or {}).get("gap_lo_cny"),
                "gap_hi_cny": (bound or {}).get("gap_hi_cny"),
                "bound_class": (bound or {}).get("bound_class",
                                                 "NOT_RUN_PILOT"),
                "scope": SCOPE if bound else ""})
    _write(out_dir / "ESS14_certification_review.csv", rows,
           ["state_id", "date", "block", "split", "gap_observed_cny",
            "label_m9a_plus", "class_m9a_plus", "pilot_run", "gap_lo_cny",
            "gap_hi_cny", "bound_class", "scope"])


def _summary(arms, pairs, solver, seconds, tight=None):
    classes = {}
    fixed_classes = {}
    for row in pairs:
        classes[row["bound_class"]] = classes.get(row["bound_class"], 0) + 1
        fixed = row.get("bound_class_fixed_ref")
        if fixed is not None:
            fixed_classes[fixed] = fixed_classes.get(fixed, 0) + 1
    tight_rows = []
    for row in tight or []:
        tight_rows.append({
            "state_id": row["state_id"], "agent": row["agent"],
            "quote": float(row["quote"]),
            "min_cny": float(row["min_bound_cny"]),
            "max_cny": float(row["max_bound_cny"]),
            "width_cny": float(row["range_width_cny"]),
        })
    composite = []
    index = {(r["state_id"], r["agent"], r["quote"]): r for r in tight_rows}
    for state, agent, quote in list(index):
        if quote != 325.0 or (state, agent, 484.0) not in index:
            continue
        low, high = index[(state, agent, 325.0)], index[(state, agent, 484.0)]
        lo = high["min_cny"] - low["max_cny"]
        hi = high["max_cny"] - low["min_cny"]
        composite.append({"state_id": state, "agent": agent,
                          "pair": "325_vs_484", "delta_lo_cny": lo,
                          "delta_hi_cny": hi,
                          "straddles_zero": bool(lo <= 0.0 <= hi)})
    certified = [s for s in solver if s.get("optimal")
                 and s.get("mip_gap") is not None
                 and s["mip_gap"] <= CERTIFIED_GAP]
    runtimes = [s["runtime_seconds"] for s in solver
                if s.get("runtime_seconds") is not None]
    return {
        "status": "PILOT_COMPLETE_STOP_FOR_REVIEW",
        "scope": SCOPE,
        "market_wide_certificate": False,
        "seconds_per_solve": seconds,
        "counts": {
            "pilot_states": len({(p["date"], p["block"]) for p in pairs}),
            "arms": len(arms), "pairs": len(pairs), "solves": len(solver),
            "signed_bound_classes": classes,
            "fixed_reference_classes": fixed_classes,
            "solver_certified_to_1e-4": len(certified),
        },
        "runtime_seconds": {
            "total": float(sum(runtimes)),
            "max_single": float(max(runtimes)) if runtimes else None,
            "median_single": float(np.median(runtimes)) if runtimes else None,
        },
        "tight_band": {
            "status": "RUN" if tight else "NOT_RUN",
            "rows": tight_rows,
            "composite": composite,
            "note": "1e-4 band around certified awards; price-conditional.",
        },
        "frozen": {
            "reference_quote": REFERENCE_QUOTE,
            "gap_tolerance": _gap_tolerance(),
            "tie_cny": TIE_CNY, "small_cny": SMALL_CNY,
        },
        "limits": [
            "Bounds fix one arm's observed LMP vector; LMP is an endogenous dual.",
            "Repricing probes are sensitivity measurements, not certificates.",
            "The clearing MIP gap bounds the clearing objective, never profit.",
            "No market-wide profit bound is claimed.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--tight", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--date")
    parser.add_argument("--block", type=int)
    parser.add_argument("--soc9", type=float)
    parser.add_argument("--soc14", type=float)
    parser.add_argument("--soc17", type=float)
    parser.add_argument("--soc27", type=float)
    parser.add_argument("--agent", default="ESS14")
    parser.add_argument("--quote", type=float, default=325.0)
    args = parser.parse_args()
    if args.pilot:
        run_pilot(args.out_dir, seconds=args.seconds)
        return 0
    if args.tight:
        run_tight(args.out_dir, seconds=args.seconds)
        return 0
    if not all(v is not None for v in
               (args.date, args.block, args.soc9, args.soc14, args.soc17,
                args.soc27)):
        parser.error("single-state mode needs --date, --block and all four SOC")
    import torch
    torch.set_num_threads(1)
    from local_da_days import load_pair

    pair = load_pair(args.date)
    state = {"block": args.block,
             "soc": _soc_dict((args.soc9, args.soc14, args.soc17, args.soc27)),
             "split": _split_of(args.date, _split_lookup())}
    ref = _arm(pair, state, args.agent, REFERENCE_QUOTE, seconds=args.seconds)
    got = _arm(pair, state, args.agent, args.quote, seconds=args.seconds)
    if ref["error"] is not None or got["error"] is not None:
        print("ERROR", ref["error"], got["error"])
        return 1
    row = _pair(got, ref, "SMOKE", "SMOKE")
    print(json.dumps(row, indent=2, default=str))
    for arm in (ref, got):
        print(_profit_row(arm))
        for s in _solver_rows(arm):
            print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
