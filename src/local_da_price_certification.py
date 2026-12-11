"""Certify a cleared window's bus prices before they can settle a payoff.

Two credibility failures made a dual price unusable without being caught:

* the pricing model can hold a dual that no small load perturbation reproduces
  (the ep170 block-22 event: a 1.09e6 CNY/MWh dual against a measured
  derivative of ~775), and
* the settlement probe sampled one period, so a day-level label was granted
  from a single point.

This module supplies the certification the training reward path applies per
block and the settlement path applies per period: a magnitude bound derived
from the model's own declared prices, then a one-sided finite-difference probe
of the equilibrium at every settled bus. A price that fails either is not a
price the payoff may use.

The probe uses a single `1e-4` MW perturbation. The `1e-5` scale the
settlement probe also carries sits below the objective's numerical resolution
at these magnitudes (a 300 CNY/MWh dual moves a day's objective by < 1e-3
CNY), so its finite difference is noise and it failed a quarter of ordinary
blocks; the larger scale keeps the test meaningful.

The magnitude bound is a project bound, not a rule: one gateway and four
storage units on a radial feeder, so twice the dearest declared source is a
generous ceiling for the congestion rent a bus price can add.
"""

from __future__ import annotations

import numpy as np

from local_da_clearing import (ClearingModel, choose_directions, clear_day,
                               qualification_label)

PASSING = ("SMOOTH_PASS", "SUBGRADIENT_PASS")
PROBE_EPSILON_MW = 1e-4

#: The certificate this module issues. Acceptance artifacts record it so a
#: reader can tell a per-period record from the retired single-period probe.
CERTIFICATION_VERSION = "per_period_v1"


def price_magnitude_bound(day) -> float:
    """A ceiling on a credible bus price, from the declared sources."""
    external = np.abs(np.asarray(day.external_price_cny_mwh, dtype=float))
    ceiling = float(external.max()) + float(day.emergency_import_premium_cny_mwh)
    for generator in day.generators:
        ceiling = max(ceiling, abs(float(generator.offer_cny_mwh)))
    for unit in day.storage:
        bid = day.bids[unit.name]
        ceiling = max(ceiling,
                      float(np.max(np.asarray(bid.discharge_price_cny_mwh)))
                      + unit.degradation_cny_mwh)
    return 2.0 * max(ceiling, 1.0)


def price_magnitude_report(day, lmp, periods, buses) -> dict:
    """Every settled bus price finite and inside the model-derived bound."""
    bound = price_magnitude_bound(day)
    values, violations = [], []
    for t in periods:
        for bus in buses:
            value = float(lmp[t, bus])
            values.append(abs(value))
            if not np.isfinite(value) or abs(value) > bound:
                violations.append({"period": int(t), "bus": int(bus),
                                   "lmp_cny_mwh": value})
    return {"bound_cny_mwh": bound,
            "max_abs_cny_mwh": max(values) if values else 0.0,
            "passed": not violations,
            "violations": violations[:20]}


def probe_prices_at_scale(model, reference, periods, buses) -> list:
    """One-scale demand derivative at each settled bus period."""
    day = model.day
    records = []
    for t in periods:
        for bus in buses:
            constraint = model.balance[t, bus]
            original = constraint.RHS
            dual = float(reference["lmp_cny_mwh"][t, bus])
            values = {}
            try:
                for sign, name in [(1, "right"), (-1, "left")]:
                    constraint.RHS = original + sign * PROBE_EPSILON_MW
                    try:
                        result = model.solve()
                        values[name] = (
                            (result["clearing_objective"]
                             - reference["clearing_objective"])
                            / (sign * PROBE_EPSILON_MW * day.dt_hours)
                            if result.get("optimal") else None)
                    except Exception:
                        # A solver failure on the perturbed RHS is evidence the
                        # derivative does not exist there, not a reason to crash.
                        values[name] = None
            finally:
                constraint.RHS = original
            tolerance = max(.1, abs(dual) * .01)
            smooth = all(value is not None and abs(value - dual) <= tolerance
                         for value in values.values())
            bracket = (values["left"] is not None
                       and values["right"] is not None
                       and values["left"] - tolerance
                       <= dual <= values["right"] + tolerance)
            records.append({"period": int(t), "bus": int(bus),
                            "epsilon_mw": PROBE_EPSILON_MW,
                            "dual_cny_mwh": dual,
                            "left_cny_mwh": values["left"],
                            "right_cny_mwh": values["right"],
                            "smooth_pass": smooth,
                            "subgradient_bracket": bracket})
    return records


def certify_prices(day, model, reference, *, periods, buses) -> dict:
    """Magnitude first, then the equilibrium probe, on a live pricing model."""
    magnitude = price_magnitude_report(day, reference["lmp_cny_mwh"],
                                       periods, buses)
    if not magnitude["passed"]:
        return {"magnitude": magnitude, "probes": [],
                "qualification": "MAGNITUDE_FAILED"}
    probes = probe_prices_at_scale(model, reference, list(periods), list(buses))
    return {"magnitude": magnitude, "probes": probes,
            "qualification": qualification_label(probes)}


def certify_day(day, *, seconds=120.0) -> dict:
    """`clear_day` with the one-period probe replaced by per-period certification.

    The dispatch, physical audits and AC replay are the settlement path's own;
    only the price qualification is recomputed, on a pricing model rebuilt from
    the award's directions so the certified price and the settled price are the
    same solve.
    """
    result = clear_day(day, seconds=seconds, price_probes=False)
    if (result.get("failure") is not None or result.get("dispatch") is None
            or result.get("pricing") is None
            or "lmp_cny_mwh" not in result["pricing"]):
        return result
    try:
        directions, _ = choose_directions(result["dispatch"], idle_direction=0)
    except ValueError:
        result["failure"] = "DIRECTIONS_FAILED"
        return result
    model = ClearingModel(day, directions=directions, exact=False,
                          seconds=seconds)
    try:
        pricing = model.solve(prices=True)
        if (pricing.get("solution_count", 0) <= 0
                or "lmp_cny_mwh" not in pricing):
            result["failure"] = "PRICE_SOLVE_FAILED"
            return result
        buses = sorted({day.network.slack, *(u.bus for u in day.storage)})
        certification = certify_prices(
            day, model, pricing, periods=range(day.periods), buses=buses)
    finally:
        model.close()
    result["pricing"] = pricing
    result["price_magnitude"] = certification["magnitude"]
    result["price_probes"] = certification["probes"]
    result["price_qualification"] = certification["qualification"]
    result["qualified_for_settlement"] = (
        result["physical_audit"]["passed"]
        and result["exact_physical_audit"]["passed"]
        and result["ac_replay"]["passed"]
        and certification["qualification"] in PASSING)
    return result


def qualification_row(date, day, result) -> dict:
    """One acceptance record from a per-period certificate.

    The certificate's own verdict is copied verbatim: a day that failed
    settlement qualification keeps its failure and is never recorded as
    qualified. The certified bus set is the one the training reward path
    certifies, so a settlement KPI and a training block answer the same
    question.
    """
    probes = list(result.get("price_probes") or [])
    dispatch = result.get("dispatch") or {}
    pricing = result.get("pricing") or {}
    return {
        "date": date,
        "price_qualification": result.get("price_qualification", "NOT_TESTED"),
        "qualified_for_settlement": bool(result.get("qualified_for_settlement", False)),
        "dispatch_optimal": bool(dispatch.get("optimal")),
        "dispatch_status": (int(dispatch["solver_status"])
                            if "solver_status" in dispatch else None),
        "pricing_optimal": bool(pricing.get("optimal")),
        "pricing_status": (int(pricing["solver_status"])
                           if "solver_status" in pricing else None),
        "failure": result.get("failure"),
        "physical_audit_passed": bool((result.get("physical_audit") or {}).get("passed")),
        "exact_physical_audit_passed": bool(
            (result.get("exact_physical_audit") or {}).get("passed")),
        "ac_replay_passed": bool((result.get("ac_replay") or {}).get("passed")),
        "certification": {
            "version": CERTIFICATION_VERSION,
            "periods": int(day.periods),
            "buses": sorted({int(day.network.slack),
                             *(int(unit.bus) for unit in day.storage)}),
            "probe_count": len(probes),
            "all_smooth_or_bracketed": bool(probes) and all(
                probe["smooth_pass"] or probe["subgradient_bracket"]
                for probe in probes),
            "magnitude": result.get("price_magnitude"),
        },
    }
