"""Diagnostic: does a finite PCC import capacity create a local price?

The production engine prices an unbounded PCC exchange at the exogenous price,
so the local nodal price is that price plus losses (measured in
`probe_current_structure.py`). This probe asks what changes if the exchange
into the feeder is capped, which is the mechanism the M1D design proposes.

It is deliberately a REDUCED model, not the production clearing:

  * active power only (Q = 0). The reactive support assumption `line50_q2.0`
    exists to keep the voltage band satisfied and does not bear on whether a
    binding interface separates the local price from the external one;
  * one aggregate load per bus, one aggregated renewable profile per bus;
  * one storage unit per ESS bus, with the frozen physical parameters;
  * no cycle cost, no discount factor, no terminal inventory term. The
    question is price formation, so the objective carries only the bid
    curves, the unserved-load value and the PCC purchase cost.

Numbers from here are a design probe. They are not a market outcome and must
not be quoted as one.

Usage (from the repository root):

    PYTHONPATH=src python reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/prototype/probe_pcc_capacity.py
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gurobipy as gp  # noqa: E402
from gurobipy import GRB  # noqa: E402

from probe_current_structure import RL_NAMES, build, load_pair  # noqa: E402

DT = 0.25
V_MIN, V_MAX = 0.93 ** 2, 1.05 ** 2
REVERSE_LIMIT_MW = 2.5
ESS_BUS = {"ESS9": 9, "ESS14": 14, "ESS17": 17, "ESS27": 27}
SOC_MIN, SOC_MAX, SOC0 = 0.10, 0.90, 0.50
E_MAX, P_MAX, ETA = 1.6, 0.4, 0.92


def bus_profiles(agents, T: int):
    """Aggregate load, PV and wind by bus from the market's own forecasts."""
    load = {}
    renew = {}
    for a in agents:
        b = int(a.bus)
        ld = np.asarray(a.load_forecast[:T], dtype=float)
        rn = np.asarray(a.pv_forecast[:T], dtype=float)
        if getattr(a, "has_wind", False):
            rn = rn + np.asarray(a.get_wind_forecast()[:T], dtype=float)
        load[b] = load.get(b, 0.0) + ld
        renew[b] = renew.get(b, 0.0) + rn
    return load, renew


def solve(net, load, renew, price, *, pcc_cap_mw, voll, quotes, T=96):
    """One local day-ahead clear. Returns prices, dispatch and cash."""
    ZEROS = np.zeros(T)
    buses = [int(b) for b in net.bus.index]
    slack = int(net.ext_grid.at[0, "bus"])
    lines = []
    for idx in net.line.index:
        f = int(net.line.at[idx, "from_bus"])
        to = int(net.line.at[idx, "to_bus"])
        r = float(net.line.at[idx, "r_ohm_per_km"] * net.line.at[idx, "length_km"])
        x = float(net.line.at[idx, "x_ohm_per_km"] * net.line.at[idx, "length_km"])
        imax = float(net.line.at[idx, "max_i_ka"])
        n_kv = float(net.bus.at[f, "vn_kv"])
        # Per-unit on a 1 MVA base: z_pu = z_ohm / (V_kV^2 / S_MVA)
        zbase = n_kv ** 2 / 1.0
        scale = 1.0 / zbase
        lines.append((f, to, r * scale, x * scale, imax,
                      np.sqrt(3.0) * n_kv * imax))  # ampacity in MW

    m = gp.Model("local_da")
    m.Params.OutputFlag = 0
    m.Params.Method = 2
    m.Params.QCPDual = 1
    m.Params.BarHomogeneous = 1

    v = m.addVars(buses, T, lb=V_MIN, ub=V_MAX, name="v")
    P = m.addVars(len(lines), T, lb=-GRB.INFINITY, name="P")
    I2 = m.addVars(len(lines), T, lb=0.0, name="I2")
    pcc = m.addVars(T, lb=-REVERSE_LIMIT_MW, ub=pcc_cap_mw, name="pcc")
    served = m.addVars(buses, T, lb=0.0, name="served")
    unserved = m.addVars(buses, T, lb=0.0, name="unserved")
    ch = m.addVars(len(RL_NAMES), T, lb=0.0, ub=P_MAX, name="ch")
    dis = m.addVars(len(RL_NAMES), T, lb=0.0, ub=P_MAX, name="dis")
    soc = m.addVars(len(RL_NAMES), T + 1, lb=SOC_MIN, ub=SOC_MAX, name="soc")

    for t in range(T):
        m.addConstr(v[slack, t] == 1.0, f"ref_{t}")
        for b in buses:
            inj = gp.LinExpr()
            if b == slack:
                inj += pcc[t]
            inj -= served[b, t]
            inj += max(float(renew.get(b, ZEROS)[t]), 0.0)
            for k, name in enumerate(RL_NAMES):
                if ESS_BUS[name] == b:
                    inj += dis[k, t] - ch[k, t]
            for li, (f, to, _r, _x, _im, _amp) in enumerate(lines):
                if f == b:
                    inj -= P[li, t]
                if to == b:
                    inj += P[li, t]
                    inj -= _r * I2[li, t]
            m.addConstr(inj == 0, f"bal_{t}_{b}")
            m.addConstr(served[b, t] + unserved[b, t]
                        == max(float(load.get(b, ZEROS)[t]), 0.0),
                        f"ld_{t}_{b}")

        for li, (f, to, r, x, _im, _amp) in enumerate(lines):
            m.addConstr(v[to, t] == v[f, t] - 2 * (r * P[li, t] + 0.0)
                        + (r ** 2) * I2[li, t], f"drop_{t}_{li}")
            m.addQConstr(P[li, t] * P[li, t] <= v[f, t] * I2[li, t],
                         f"cone_{t}_{li}")
            m.addConstr(I2[li, t] <= (_amp / 1.0) ** 2, f"th_{t}_{li}")

    for k in range(len(RL_NAMES)):
        m.addConstr(soc[k, 0] == SOC0, f"soc0_{k}")
        for t in range(T):
            m.addConstr(
                soc[k, t + 1] == soc[k, t]
                + (ETA * ch[k, t] - dis[k, t] / ETA) * DT / E_MAX,
                f"soc_{k}_{t}")

    obj = gp.LinExpr()
    for t in range(T):
        obj -= voll * DT * gp.quicksum(unserved[b, t] for b in buses)
        obj -= float(price[t]) * pcc[t] * DT
        for k in range(len(RL_NAMES)):
            name = RL_NAMES[k]
            pc, pd = quotes[name]
            obj -= pc * ch[k, t] * DT
            obj -= pd * dis[k, t] * DT
    m.setObjective(obj, GRB.MAXIMIZE)
    m.optimize()
    if m.Status != GRB.OPTIMAL:
        return {"status": int(m.Status)}

    # Nodal price: the dual of the bus power balance, over the period length.
    # Gurobi's dual sign for an equality in a maximisation is negative of the
    # marginal value, hence the minus sign in the record.
    lam = np.zeros((T, len(buses)))
    for t in range(T):
        for j, b in enumerate(buses):
            c = m.getConstrByName(f"bal_{t}_{b}")
            lam[t, j] = -c.Pi / DT

    dispatch = {}
    cash = {}
    for k, name in enumerate(RL_NAMES):
        bus = ESS_BUS[name]
        j = buses.index(bus)
        c_arr = np.array([ch[k, t].X for t in range(T)])
        d_arr = np.array([dis[k, t].X for t in range(T)])
        dispatch[name] = {"charge_mwh": float(np.sum(c_arr) * DT),
                          "discharge_mwh": float(np.sum(d_arr) * DT)}
        cash[name] = float(np.sum(DT * lam[:, j] * (d_arr - c_arr)))

    pcc_arr = np.array([pcc[t].X for t in range(T)])
    unc = np.array([sum(unserved[b, t].X for b in buses) for t in range(T)])
    return {
        "status": int(m.Status),
        "objective": float(m.ObjVal),
        "lmp": lam.tolist(),
        "buses": buses,
        "price": [float(x) for x in price[:T]],
        "pcc_mw": [float(x) for x in pcc_arr],
        "unserved_mwh": [float(x) * DT for x in unc],
        "dispatch": dispatch,
        "cash": cash,
        "summary": {
            "pcc_cap_mw": pcc_cap_mw,
            "periods_at_cap": int(np.sum(pcc_arr >= pcc_cap_mw - 1e-6)),
            "pcc_import_max": float(np.max(pcc_arr)),
            "lmp_max": float(np.max(lam)),
            "lmp_mean": float(np.mean(lam)),
            "swing_vs_external_max": float(np.max(lam - np.asarray(price[:T])[:, None])),
            "total_unserved_mwh": float(np.sum(unc) * DT),
            "storage_discharge_mwh": float(sum(
                d["discharge_mwh"] for d in dispatch.values())),
            "storage_charge_mwh": float(sum(
                d["charge_mwh"] for d in dispatch.values())),
            "cash_total": float(sum(cash.values())),
        },
    }


def dt_sum(unserved, buses, t):
    from gurobipy import quicksum
    return quicksum(unserved[b, t] for b in buses)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-index", type=int, default=0)
    parser.add_argument("--voll", type=float, default=1500.0)
    parser.add_argument("--caps", type=float, nargs="+",
                        default=[None, 8.0, 6.0, 5.0, 4.0, 3.5])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    pair = load_pair(args.pair_index)
    _config, net, agents, _load, price = build(pair, 100.0)
    load, renew = bus_profiles(agents, 96)
    quotes = {name: (0.0, 0.0) for name in RL_NAMES}

    records = []
    for cap in args.caps:
        cap_val = 1e6 if cap is None else float(cap)
        res = solve(net, load, renew, price, pcc_cap_mw=cap_val,
                    voll=args.voll, quotes=quotes)
        if res.get("status") != 2:
            records.append({"pcc_cap_mw": cap, "status": res.get("status")})
            continue
        summary = dict(res["summary"])
        summary["pcc_cap_mw"] = cap
        records.append(summary)
        print(json.dumps(summary, ensure_ascii=False))

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "probe_pcc_capacity_result.json")
    with io.open(out, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"pair": pair, "voll": args.voll,
                                 "records": records},
                                ensure_ascii=False, indent=2) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
