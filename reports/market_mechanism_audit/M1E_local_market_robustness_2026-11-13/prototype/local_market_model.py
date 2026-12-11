"""Isolated IEEE33 local day-ahead market: one sign convention, one ledger.

This is a DIAGNOSTIC model, not the production clearing. It mirrors
`dispatch_socp.solve_socp_opf_batch` constraint for constraint -- DistFlow
voltage drop, rotated cone, thermal limit, voltage band, per-agent PV/wind/load
balance, storage SOC recursion -- and differs in exactly three ways, all of them
the M1D design decisions under test:

  1. the PCC import is capped at `pcc_cap_mw` instead of unbounded;
  2. the objective carries NO cycle cost, NO discount factor and NO terminal
     inventory term. Those are participant costs or policy choices, not
     market costs, and charging them here is what M1E item 8 audits;
  3. the unserved-load value is VOLL = 1500 CNY/MWh, so a shortage has a price.

It reports the full ledger (energy cash, degradation, terminal inventory,
welfare) because the M1E brief asks for those as separate lines, and because a
single "profit" number cannot show whether storage earned money by moving
energy or by moving the price.

Nothing here writes to src/, a replay buffer or a checkpoint.

Usage (from the repository root):

    PYTHONPATH=src python reports/market_mechanism_audit/M1E_local_market_robustness_2026-11-13/prototype/local_market_model.py --timing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("M1E_REPO_ROOT", Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(ROOT / "src"))

import config_loader  # noqa: E402
import gurobipy as gp  # noqa: E402
import wholesale_price  # noqa: E402
from gurobipy import GRB  # noqa: E402
from screen_v2_cy_jn_2025 import (PRICE_CURVES, build_agents,  # noqa: E402
                                  build_config)
from experiment_spec import normalize_bids  # noqa: E402

DT = 0.25
T = 96
ESS_NAMES = ("ESS9", "ESS14", "ESS17", "ESS27")
SPLIT = ROOT / "data/processed/v2_cy_jn_2025/common_split.json"
LOADS = ROOT / "data/processed/v2_cy_jn_2025/bus_loads_96x33.npz"
VOLL = 1500.0
REVERSE_LIMIT_MW = 2.5
V_MIN, V_MAX = 0.93 ** 2, 1.05 ** 2

# The two network variants item 7 compares. `line50_q2.0` is the support
# assumption the frozen protocol runs on; `ieee33_standard` is the case33bw
# data as published.
NETWORKS = {
    "line50_q2.0": {"impedance_scale": 0.5, "q_fraction": 2.0},
    "ieee33_standard": {"impedance_scale": 1.0, "q_fraction": 0.0},
}


def train_pairs():
    """Every near-split training pair. Validation, test and holiday never load."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    return list(split["near"]["train"])


def load_day(pair_key: str, network: str):
    """Build one day's network and agents under a named network variant."""
    spec = NETWORKS[network]
    load_date, price_date = pair_key.split("|")
    if pair_key not in train_pairs():
        raise ValueError("Only authorized near.train pairs may be loaded")
    with np.load(ROOT / PRICE_CURVES) as cycles, np.load(LOADS) as loads:
        price = np.asarray(cycles[f"south/{price_date}"], dtype=float)[:T].copy()
        load = np.asarray(loads[f"load/{load_date}"], dtype=float).copy()

    config = build_config(100.0)
    config.network.line_impedance_scale = spec["impedance_scale"]
    config.network.reactive_fraction_of_load_q = spec["q_fraction"]
    config.network.v_min_pu = 0.93
    config.network.v_max_pu = 1.05
    config.network.reverse_power_limit_mw = REVERSE_LIMIT_MW

    net, agents = build_agents(config, load, price, [9, 14, 17, 27])
    config_loader.set_default("wholesale_market.source", "jn2025")
    config_loader.set_default("wholesale_market.day_id", price_date)
    wholesale_price.reset_cache()
    return config, net, agents, price, load


class LocalMarket:
    """One day's SOCP local market, reusable across caps and quote curves.

    The model is built once per (day, network). Only the PCC bound and the
    linear objective coefficients change between solves, which is what makes a
    capacity x offer surface affordable on 53 training days.
    """

    def __init__(self, net, agents, price, config, cycle_rate=100.0):
        self.agents = agents
        self.price = np.asarray(price, dtype=float)
        self.cycle_rate = float(cycle_rate)
        self.buses = [int(b) for b in net.bus.index]
        self.bus_pos = {b: i for i, b in enumerate(self.buses)}
        self.slack = int(net.ext_grid.at[0, "bus"])
        self.line_from_to, self.r, self.x, self.limit = _line_params(net, config)

        self.load = {a.name: np.asarray(a.load_forecast[:T], dtype=float)
                     for a in agents}
        self.pv = {a.name: np.asarray(a.pv_forecast[:T], dtype=float)
                   for a in agents}
        self.wind = {a.name: (np.asarray(a.get_wind_forecast()[:T], dtype=float)
                              if getattr(a, "has_wind", False)
                              else np.zeros(T))
                     for a in agents}
        self.agent_bus = {a.name: int(a.bus) for a in agents}
        self.offer = {a.name: float(getattr(a, "offer_cost", 0.0) or 0.0)
                      for a in agents}
        self.storage = {a.name: a.storage for a in agents
                        if getattr(a, "storage", None) is not None}
        pf = float(config.network.load_power_factor)
        self.q_ratio = (float(np.tan(np.arccos(pf)))
                        * (1.0 - float(config.network.reactive_fraction_of_load_q)))
        self.quotes = {}
        self._build()

    def _build(self):
        m = gp.Model("local_da")
        m.Params.OutputFlag = 0
        m.Params.Method = 2
        m.Params.QCPDual = 1
        m.Params.BarHomogeneous = 1
        m.Params.Threads = 2
        m.Params.Seed = 0
        m.Params.FeasibilityTol = 1e-8
        m.Params.OptimalityTol = 1e-8
        m.Params.BarQCPConvTol = 1e-9
        m.Params.TimeLimit = 120
        m.Params.SoftMemLimit = 2
        self.m = m

        buses, Tn, L = self.buses, T, len(self.line_from_to)
        v = m.addVars(buses, Tn, lb=V_MIN, ub=V_MAX, name="v")
        P = m.addVars(L, Tn, lb=-GRB.INFINITY, name="P")
        Q = m.addVars(L, Tn, lb=-GRB.INFINITY, name="Q")
        I2 = m.addVars(L, Tn, lb=0.0, name="I2")
        pcc = m.addVars(Tn, lb=-REVERSE_LIMIT_MW, ub=GRB.INFINITY, name="pcc")
        qg = m.addVars(Tn, lb=-GRB.INFINITY, name="qg")
        served, unserved = {}, {}
        for a in self.agents:
            nm = a.name
            served[nm] = m.addVars(Tn, lb=0.0, name=f"served_{nm}")
            unserved[nm] = m.addVars(Tn, lb=0.0, name=f"unserved_{nm}")
        ch, dis, soc = {}, {}, {}
        for nm, sp in self.storage.items():
            ch[nm] = m.addVars(Tn, lb=0.0, ub=sp.p_ch_max, name=f"ch_{nm}")
            dis[nm] = m.addVars(Tn, lb=0.0, ub=sp.p_dis_max, name=f"dis_{nm}")
            soc[nm] = m.addVars(Tn + 1, lb=sp.soc_min, ub=sp.soc_max,
                                name=f"soc_{nm}")

        self.v, self.P, self.Q, self.I2 = v, P, Q, I2
        self.pcc, self.qg = pcc, qg
        self.served, self.unserved = served, unserved
        self.ch, self.dis, self.soc = ch, dis, soc
        self.bal = {}

        for t in range(Tn):
            m.addConstr(v[self.slack, t] == 1.0, f"ref_{t}")
            for b in buses:
                inj = gp.LinExpr()
                if b == self.slack:
                    inj += pcc[t]
                for a in self.agents:
                    if self.agent_bus[a.name] != b:
                        continue
                    nm = a.name
                    inj += self.pv[nm][t] + self.wind[nm][t] - served[nm][t]
                    if nm in ch:
                        inj += dis[nm][t] - ch[nm][t]
                for li, (f, to) in enumerate(self.line_from_to):
                    if f == b:
                        inj -= P[li, t]
                    if to == b:
                        inj += P[li, t] - self.r[li] * I2[li, t]
                self.bal[(t, b)] = m.addConstr(inj == 0, f"bal_{t}_{b}")

                qinj = gp.LinExpr()
                if b == self.slack:
                    qinj += qg[t]
                qinj -= served_of(self.served, self.agents, self.agent_bus, b,
                                  t, self.q_ratio)
                for li, (f, to) in enumerate(self.line_from_to):
                    if f == b:
                        qinj -= Q[li, t]
                    if to == b:
                        qinj += Q[li, t] - self.x[li] * I2[li, t]
                m.addConstr(qinj == 0, f"qbal_{t}_{b}")

            for li, (f, to) in enumerate(self.line_from_to):
                m.addConstr(
                    v[to, t] == v[f, t]
                    - 2 * (self.r[li] * P[li, t] + self.x[li] * Q[li, t])
                    + (self.r[li] ** 2 + self.x[li] ** 2) * I2[li, t],
                    f"drop_{t}_{li}")
                m.addQConstr(P[li, t] * P[li, t] + Q[li, t] * Q[li, t]
                             <= v[f, t] * I2[li, t], f"cone_{t}_{li}")
                m.addConstr(I2[li, t] <= self.limit[li] ** 2, f"th_{t}_{li}")

            for a in self.agents:
                nm = a.name
                m.addConstr(served[nm][t] + unserved[nm][t]
                            == max(float(self.load[nm][t]), 0.0),
                            f"ld_{nm}_{t}")

        for nm, sp in self.storage.items():
            m.addConstr(soc[nm][0] == sp.soc0, f"soc0_{nm}")
            for t in range(Tn):
                m.addConstr(
                    soc[nm][t + 1] == soc[nm][t]
                    + (sp.eta_ch * ch[nm][t] - dis[nm][t] / sp.eta_dis)
                    * DT / sp.e_max, f"soc_{nm}_{t}")

        self._set_objective()

    def _set_objective(self):
        obj = gp.LinExpr()
        for t in range(T):
            obj -= VOLL * DT * gp.quicksum(self.unserved[a.name][t]
                                           for a in self.agents)
            obj -= float(self.price[t]) * self.pcc[t] * DT
            for a in self.agents:
                nm = a.name
                rate = self.offer[nm]
                if rate:
                    obj -= rate * DT * gp.quicksum(
                        [self.pv[nm][t], self.wind[nm][t]])
            for nm, bid in self.quotes.items():
                obj -= bid["discharge_price"][t] * self.dis[nm][t] * DT
                obj += bid["charge_price"][t] * self.ch[nm][t] * DT
        self.m.setObjective(obj, GRB.MAXIMIZE)

    def set_cap(self, cap_mw):
        for t in range(T):
            self.pcc[t].UB = GRB.INFINITY if cap_mw is None else float(cap_mw)

    def set_quotes(self, quotes, price_upper=600.0):
        """Four explicit bid curves; charge price is willingness to pay."""
        self.quotes = normalize_bids(quotes, self.storage, price_upper)
        for nm, bid in self.quotes.items():
            for t in range(T):
                self.ch[nm][t].UB = bid["charge_quantity"][t]
                self.dis[nm][t].UB = bid["discharge_quantity"][t]
        self._set_objective()

    def configure(self, spec, bids, original_price):
        self.price = np.asarray(original_price, dtype=float) * spec["price_scale"]
        self.set_cap(spec["cap_mw"])
        limit = spec["export_limit_mw"]
        for t in range(T):
            self.pcc[t].LB = -GRB.INFINITY if limit is None else -float(limit)
        self.set_quotes(bids, spec["price_upper"])

    def close(self):
        self.m.dispose()

    def solve(self):
        m = self.m
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            return {"status": int(m.Status)}
        return self._extract()

    def _extract(self):
        lam = np.zeros((T, len(self.buses)))
        for t in range(T):
            for j, b in enumerate(self.buses):
                lam[t, j] = -self.bal[(t, b)].Pi / DT
        pcc = np.array([self.pcc[t].X for t in range(T)])
        return {
            "status": 2,
            "objective": float(self.m.ObjVal),
            "lmp": lam,
            "pcc_mw": pcc,
            "qg_mvar": np.array([self.qg[t].X for t in range(T)]),
            "line_p_mw": np.array([[self.P[li, t].X for li in range(len(self.line_from_to))]
                                   for t in range(T)]),
            "line_q_mvar": np.array([[self.Q[li, t].X for li in range(len(self.line_from_to))]
                                     for t in range(T)]),
            "line_i2": np.array([[self.I2[li, t].X for li in range(len(self.line_from_to))]
                                 for t in range(T)]),
            "voltage": np.array([[self.v[b, t].X for b in self.buses]
                                 for t in range(T)]),
            "line_util": np.array([[np.sqrt(max(self.I2[li, t].X, 0.0))
                                    / self.limit[li]
                                    for li in range(len(self.line_from_to))]
                                   for t in range(T)]),
            "served": {a.name: np.array([self.served[a.name][t].X
                                         for t in range(T)]) for a in self.agents},
            "unserved": {a.name: np.array([self.unserved[a.name][t].X
                                           for t in range(T)]) for a in self.agents},
            "ch": {nm: np.array([self.ch[nm][t].X for t in range(T)])
                   for nm in self.storage},
            "dis": {nm: np.array([self.dis[nm][t].X for t in range(T)])
                    for nm in self.storage},
            "soc": {nm: np.array([self.soc[nm][t].X for t in range(T + 1)])
                    for nm in self.storage},
        }


def _line_params(net, config):
    scale = float(config.network.line_impedance_scale)
    v_base = float(net.bus.at[int(net.ext_grid.at[0, "bus"]), "vn_kv"])
    z_base = v_base ** 2
    from_to, r, x, limit = [], [], [], []
    for idx in net.line.index:
        if not bool(net.line.at[idx, "in_service"]):
            continue
        if ((net.switch.et == "l") & (net.switch.element == idx) & ~net.switch.closed).any():
            continue
        f = int(net.line.at[idx, "from_bus"])
        to = int(net.line.at[idx, "to_bus"])
        r_ohm = net.line.at[idx, "r_ohm_per_km"] * net.line.at[idx, "length_km"]
        x_ohm = net.line.at[idx, "x_ohm_per_km"] * net.line.at[idx, "length_km"]
        from_to.append((f, to))
        r.append(r_ohm * scale / z_base)
        x.append(x_ohm * scale / z_base)
        i_base = 1.0 / (np.sqrt(3.0) * v_base)
        limit.append(net.line.at[idx, "max_i_ka"] / i_base)
    return from_to, r, x, limit


def served_of(served, agents, agent_bus, bus, t, q_ratio):
    """Total reactive load served at one bus in one period."""
    expr = gp.LinExpr()
    for a in agents:
        if agent_bus[a.name] == bus:
            expr += served[a.name][t] * q_ratio
    return expr


def ledger(market: LocalMarket, res: dict, voll=VOLL):
    """The nine lines the M1E brief requires, plus the identities that test them."""
    lmp = res["lmp"]
    price = market.price
    dt = DT

    import_mwh = float(np.sum(np.maximum(res["pcc_mw"], 0.0)) * dt)
    export_mwh = float(np.sum(np.maximum(-res["pcc_mw"], 0.0)) * dt)
    external_cost = float(np.sum(price * res["pcc_mw"]) * dt)
    unserved_mwh = float(sum(np.sum(v) for v in res["unserved"].values()) * dt)
    consumer_payment = 0.0
    for a in market.agents:
        j = market.bus_pos[market.agent_bus[a.name]]
        consumer_payment += float(np.sum(lmp[:, j] * res["served"][a.name]) * dt)

    units = {}
    for nm in market.storage:
        j = market.bus_pos[market.agent_bus[nm]]
        ch = res["ch"][nm]
        dis = res["dis"][nm]
        revenue = float(np.sum(lmp[:, j] * dis) * dt)
        purchase = float(np.sum(lmp[:, j] * ch) * dt)
        ch_mwh = float(np.sum(ch) * dt)
        dis_mwh = float(np.sum(dis) * dt)
        cycle = market.cycle_rate * (ch_mwh + dis_mwh)
        units[nm] = {
            "revenue_cny": revenue,
            "purchase_cny": purchase,
            "cycle_cost_cny": cycle,
            "net_cash_cny": revenue - purchase,
            "net_after_cycle_cny": revenue - purchase - cycle,
            "charge_mwh": ch_mwh,
            "discharge_mwh": dis_mwh,
            "terminal_soc": float(res["soc"][nm][-1]),
            "initial_soc": float(res["soc"][nm][0]),
            "simultaneous_max_mw": float(np.max(np.minimum(ch, dis))),
            "terminal_mwh": float((res["soc"][nm][-1] - res["soc"][nm][0])
                                  * market.storage[nm].e_max),
            "terminal_basis_lmp": float(lmp[-1, j]),
        }
    fleet_revenue = sum(u["revenue_cny"] for u in units.values())
    fleet_purchase = sum(u["purchase_cny"] for u in units.values())
    fleet_cycle = sum(u["cycle_cost_cny"] for u in units.values())

    welfare = -voll * unserved_mwh - external_cost - fleet_cycle
    storage_cash = fleet_revenue - fleet_purchase
    merchant = consumer_payment - storage_cash - external_cost
    j0 = market.bus_pos[market.slack]
    pcc_rent = float(np.sum((lmp[:, j0] - price) * res["pcc_mw"]) * dt)

    return {
        "clearing_objective_cny": float(res["objective"]),
        "ess_charge_mwh": sum(u["charge_mwh"] for u in units.values()),
        "ess_discharge_mwh": sum(u["discharge_mwh"] for u in units.values()),
        "ess_terminal_mwh": sum(u["terminal_mwh"] for u in units.values()),
        "loss_mwh": float(np.sum(res["line_i2"] * np.asarray(market.r)) * dt),
        "generation_offer_cost_cny": sum(float(market.offer[a.name]) * float(np.sum(
            market.pv[a.name] + market.wind[a.name])) * dt for a in market.agents),
        "external_cost_cny": external_cost,
        "import_mwh": import_mwh,
        "export_mwh": export_mwh,
        "consumer_payment_cny": consumer_payment,
        "ess_revenue_cny": fleet_revenue,
        "ess_purchase_cny": fleet_purchase,
        "ess_cycle_cost_cny": fleet_cycle,
        "ess_net_cash_cny": storage_cash,
        "ess_net_after_cycle_cny": storage_cash - fleet_cycle,
        "unserved_mwh": unserved_mwh,
        "voll_cost_cny": voll * unserved_mwh,
        "welfare_cny": welfare,
        "merchant_balance_cny": merchant,
        "pcc_rent_cny": pcc_rent,
        "lmp_mean": float(np.mean(lmp)),
        "lmp_max": float(np.max(lmp)),
        "lmp_pcc_mean": float(np.mean(lmp[:, j0])),
        "price_mean": float(np.mean(price)),
        "lmp_above_price_periods": int(np.sum(lmp[:, j0] > price + 1e-6)),
        "voltage_min_pu": float(np.min(np.sqrt(res["voltage"]))),
        "voltage_max_pu": float(np.max(np.sqrt(res["voltage"]))),
        "line_util_max": float(np.max(res["line_util"])),
        "units": units,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-index", type=int, default=0)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()

    pairs = train_pairs()
    pair_key = pairs[args.pair_index]
    t0 = time.time()
    config, net, agents, price, _load = load_day(pair_key, "line50_q2.0")
    market = LocalMarket(net, agents, price, config)
    t_build = time.time() - t0
    from experiment_spec import bid_curves
    market.set_quotes(bid_curves({}))

    times = []
    for cap in (8.0, 6.0, 5.0, 4.0):
        t1 = time.time()
        market.set_cap(cap)
        res = market.solve()
        times.append((cap, time.time() - t1))
        rec = ledger(market, res)
        print("cap %.1f  lmp_mean %7.2f  import %6.2f  bind %3d  cash %8.1f  welfare %10.1f"
              % (cap, rec["lmp_mean"], rec["import_mwh"],
                 int(np.sum(res["pcc_mw"] >= cap - 1e-6)),
                 rec["ess_net_after_cycle_cny"], rec["welfare_cny"]))
    print("build %.2fs" % t_build)
    for cap, el in times:
        print("  solve cap %.1f: %.2fs" % (cap, el))
    market.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
