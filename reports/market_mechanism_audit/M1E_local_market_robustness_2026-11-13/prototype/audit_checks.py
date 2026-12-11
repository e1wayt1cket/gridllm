"""Independent physical, price and settlement checks for diagnostic clears."""
from __future__ import annotations

import numpy as np

from experiment_spec import BASES, DT, RATES, T

PHYSICAL_TOL = 1e-6


def inventory_metrics(metrics, units, rate=100.0, basis="external_last_price"):
    def value(unit):
        prices = {"external_last_price": metrics["price_last"],
                  "external_day_mean": metrics["price_mean"], "zero": 0.0,
                  "own_bus_last_lmp": unit["terminal_basis_lmp"],
                  "fleet_day_mean_lmp": metrics["lmp_mean"]}
        return prices[basis] * unit["terminal_mwh"]
    terminal = sum(value(u) for u in units.values())
    throughput = metrics["ess_charge_mwh"] + metrics["ess_discharge_mwh"]
    after = metrics["ess_net_cash_cny"] - rate * throughput
    return {"ess_cycle_cost_cny": rate * throughput, "terminal_value_cny": terminal,
            "ess_net_after_cycle_cny": after, "net_economic_cny": after + terminal,
            "welfare_cny": metrics["welfare_no_cycle_cny"] - rate * throughput,
            "welfare_total_cny": metrics["welfare_no_cycle_cny"] - rate * throughput + terminal}


def physical_checks(market, res, spec):
    injection = np.zeros((T, len(market.buses)))
    reactive = np.zeros_like(injection)
    injection[:, market.bus_pos[market.slack]] = res["pcc_mw"]
    reactive[:, market.bus_pos[market.slack]] = res["qg_mvar"]
    load_error = 0.0
    for agent in market.agents:
        nm = agent.name
        j = market.bus_pos[market.agent_bus[nm]]
        injection[:, j] += market.pv[nm] + market.wind[nm] - res["served"][nm]
        reactive[:, j] -= res["served"][nm] * market.q_ratio
        load_error = max(load_error, float(np.max(np.abs(
            res["served"][nm] + res["unserved"][nm] - np.maximum(market.load[nm], 0)))))
        if nm in market.storage:
            injection[:, j] += res["dis"][nm] - res["ch"][nm]
    cone_gaps, voltage_errors = [], []
    for li, (start, end) in enumerate(market.line_from_to):
        f, to = market.bus_pos[start], market.bus_pos[end]
        p, q, i2 = res["line_p_mw"][:, li], res["line_q_mvar"][:, li], res["line_i2"][:, li]
        r, x = market.r[li], market.x[li]
        injection[:, f] -= p
        injection[:, to] += p - r * i2
        reactive[:, f] -= q
        reactive[:, to] += q - x * i2
        cone_gaps.append(res["voltage"][:, f] * i2 - p * p - q * q)
        voltage_errors.append(res["voltage"][:, to] - res["voltage"][:, f]
                              + 2 * (r * p + x * q) - (r * r + x * x) * i2)
    soc_error, bounds, simultaneous = 0.0, 0.0, 0.0
    for nm, storage in market.storage.items():
        ch, dis, soc = res["ch"][nm], res["dis"][nm], res["soc"][nm]
        expected = (storage.eta_ch * ch - dis / storage.eta_dis) * DT / storage.e_max
        soc_error = max(soc_error, abs(soc[0] - storage.soc0),
                        float(np.max(np.abs(np.diff(soc) - expected))))
        bid = market.quotes[nm]
        bounds = max(bounds, float(np.max(ch - bid["charge_quantity"])),
                     float(np.max(dis - bid["discharge_quantity"])),
                     float(np.max(storage.soc_min - soc)), float(np.max(soc - storage.soc_max)),
                     float(np.max(-ch)), float(np.max(-dis)))
        simultaneous = max(simultaneous, float(np.max(np.minimum(ch, dis))))
    v = np.sqrt(np.maximum(res["voltage"], 0))
    bounds = max(bounds, float(np.max(0.93 - v)), float(np.max(v - 1.05)),
                 float(np.max(res["line_util"] - 1)), float(np.max(-res["line_i2"])),
                 max(float(np.max(-x)) for x in res["served"].values()),
                 max(float(np.max(-x)) for x in res["unserved"].values()))
    if spec["cap_mw"] is not None:
        bounds = max(bounds, float(np.max(res["pcc_mw"] - spec["cap_mw"])))
    if spec["export_limit_mw"] is not None:
        bounds = max(bounds, float(np.max(-res["pcc_mw"] - spec["export_limit_mw"])))
    checks = {"p_balance_max_mw": float(np.max(np.abs(injection))),
              "q_balance_max_mvar": float(np.max(np.abs(reactive))),
              "load_balance_max_mw": load_error, "soc_recursion_max": soc_error,
              "voltage_drop_max": float(np.max(np.abs(voltage_errors))),
              "slack_voltage_max": float(np.max(np.abs(res["voltage"][:, market.bus_pos[market.slack]] - 1))),
              "bound_violation_max": max(0.0, bounds),
              "cone_violation_max_mw2": max(0.0, -float(np.min(cone_gaps))),
              "cone_gap_max_mw2": float(np.max(np.abs(cone_gaps))),
              "simultaneous_max_mw": simultaneous}
    checks["physical_pass"] = all(v <= PHYSICAL_TOL for v in checks.values())
    return checks


def summarize(market, res, spec, ledger):
    full = ledger(market, res)
    units = full.pop("units")
    full["price_last"] = float(market.price[-1])
    full["welfare_no_cycle_cny"] = (-full["voll_cost_cny"] - full["external_cost_cny"]
                                    - full["generation_offer_cost_cny"])
    full.update(inventory_metrics(full, units))
    cap = spec["cap_mw"]
    full["periods_at_cap"] = 0 if cap is None else int(np.sum(res["pcc_mw"] >= cap - 1e-6))
    full["bind_share"] = full["periods_at_cap"] / T
    throughput = full["ess_charge_mwh"] + full["ess_discharge_mwh"]
    full["break_even_cycle_rate_cash_only"] = None if throughput <= 1e-9 else full["ess_net_cash_cny"] / throughput
    full["break_even_cycle_rate_economic"] = None if throughput <= 1e-9 else (
        full["ess_net_cash_cny"] + full["terminal_value_cny"]) / throughput
    for unit in units.values():
        unit["net_economic_cny"] = unit["net_after_cycle_cny"] + full["price_last"] * unit["terminal_mwh"]
    compact = {n: {k: u[k] for k in ("net_cash_cny", "charge_mwh", "discharge_mwh",
                                    "terminal_mwh", "terminal_basis_lmp", "net_economic_cny")}
               for n, u in units.items()}
    check = physical_checks(market, res, spec)
    identities = [
        full["ess_net_cash_cny"] - full["ess_revenue_cny"] + full["ess_purchase_cny"],
        full["ess_net_after_cycle_cny"] - full["ess_net_cash_cny"] + full["ess_cycle_cost_cny"],
        full["net_economic_cny"] - full["ess_net_after_cycle_cny"] - full["terminal_value_cny"],
        full["merchant_balance_cny"] - full["consumer_payment_cny"]
        + full["ess_net_cash_cny"] + full["external_cost_cny"],
    ]
    check["ledger_residual_cny"] = float(max(abs(v) for v in identities))
    check["ledger_pass"] = check["ledger_residual_cny"] <= 1e-6
    return full, compact, check


def price_probe(market, res, archive):
    """Perturb active nodal demand only; retain one-sided derivatives at kinks."""
    t = int(np.argmax(res["pcc_mw"]))
    buses = [market.slack] + [market.agent_bus[n] for n in market.storage]
    records = []
    for bus in buses:
        constraint = market.bal[(t, bus)]
        rhs = constraint.RHS
        dual = float(res["lmp"][t, market.bus_pos[bus]])
        for epsilon in (1e-4, 1e-5):
            points = []
            try:
                for direction in (-1, 1):
                    constraint.RHS = rhs + direction * epsilon
                    solved = market.solve()
                    if solved["status"] != 2:
                        points.append(None)
                    else:
                        archive(f"price_bus{bus}_t{t}_{epsilon:g}_{direction}", solved)
                        points.append(float(solved["objective"]))
            finally:
                constraint.RHS = rhs
                market.m.update()
            tolerance = max(0.1, abs(dual) * 0.01)
            item = {"bus": int(bus), "period": t, "epsilon_mw": epsilon, "lmp": dual}
            if any(v is None for v in points):
                item.update(status="failed", pass_check=False)
            else:
                left = -(res["objective"] - points[0]) / (epsilon * DT)
                right = -(points[1] - res["objective"]) / (epsilon * DT)
                smooth = abs(left - right) <= 2 * tolerance
                passed = (max(abs(left - dual), abs(right - dual)) <= tolerance if smooth
                          else min(left, right) - tolerance <= dual <= max(left, right) + tolerance)
                item.update(left_cny_mwh=left, right_cny_mwh=right,
                            status="smooth" if smooth else "constraint_switch", pass_check=bool(passed))
            records.append(item)
    return {"records": records, "price_pass": all(r["pass_check"] for r in records)}
