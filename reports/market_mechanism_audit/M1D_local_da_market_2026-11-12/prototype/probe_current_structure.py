"""Diagnostic: how much price formation the CURRENT clearing already has.

This is a probe, not a market design. It calls the unmodified clearing engine
through `market.clear_market` and reports three things the M1 audit could not
measure without running a clear:

  1. does the feeder bind at all (voltage band, line ampacity) on a real
     metered day, and where does the nodal price separate from the PCC price;
  2. does perturbing one storage unit's declared prices move the nodal price
     at its own bus, and by how much (finite difference, no learning);
  3. does the same perturbation move that unit's settled cash.

It does not modify `src/`, does not write a replay buffer, and does not touch
any checkpoint. The output is a JSON record beside it.

Usage (from the repository root):

    PYTHONPATH=src python reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/prototype/probe_current_structure.py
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

import config_loader  # noqa: E402
import wholesale_price  # noqa: E402
from market import clear_market  # noqa: E402
from screen_v2_cy_jn_2025 import (PRICE_CURVES, build_agents,  # noqa: E402
                                  build_config)

RL_NAMES = ("ESS9", "ESS14", "ESS17", "ESS27")
SPLIT = ROOT / "data/processed/v2_cy_jn_2025/common_split.json"
LOADS = ROOT / "data/processed/v2_cy_jn_2025/bus_loads_96x33.npz"


def load_pair(index: int = 0) -> dict:
    """One training pair. Validation and test days are never read here."""
    split = json.load(io.open(SPLIT, encoding="utf-8"))
    pair_key = split["near"]["train"][index]
    load_date, price_date = pair_key.split("|")
    return {"pair_key": pair_key, "load_date": load_date,
            "price_date": price_date}


def build(pair: dict, cycle_cost: float):
    cycles = np.load(PRICE_CURVES)
    loads = np.load(LOADS)
    price = np.asarray(cycles[f"south/{pair['price_date']}"], dtype=float)
    load = np.asarray(loads[f"load/{pair['load_date']}"], dtype=float)
    config = build_config(cycle_cost)
    net, agents = build_agents(config, load, price, [9, 14, 17, 27])
    config_loader.set_default("wholesale_market.source", "jn2025")
    config_loader.set_default("wholesale_market.day_id", pair["price_date"])
    wholesale_price.reset_cache()
    return config, net, agents, load, price


def quotes(**overrides) -> dict:
    """Truthful declarations for every unit, with the named ones replaced."""
    base = {name: {"charge_price": 0.0, "discharge_price": 0.0}
            for name in RL_NAMES}
    for name, pair in overrides.items():
        base[name] = {"charge_price": pair[0], "discharge_price": pair[1]}
    return base


def clear(agents, config, price, action_params, T=96):
    return clear_market(agents, T, "DA", action_params, config,
                        wholesale=price, horizon_type="day_end")


def diagnose(result: dict, price: np.ndarray, agents) -> dict:
    lmp = np.asarray(result["lmp"], dtype=float)
    vol = result.get("bus_voltage")
    util = result.get("line_utilization")
    swing = lmp - price[:, None]
    record = {
        "price_mean": float(np.mean(price)),
        "price_min": float(np.min(price)),
        "price_max": float(np.max(price)),
        "lmp_mean": float(np.mean(lmp)),
        "lmp_min": float(np.min(lmp)),
        "lmp_max": float(np.max(lmp)),
        "swing_vs_pcc_max_abs": float(np.max(np.abs(swing))),
        "swing_vs_pcc_mean_abs": float(np.mean(np.abs(swing))),
        "lmp_spread_across_buses_mean": float(np.mean(lmp.max(axis=1) - lmp.min(axis=1))),
        "lmp_fallbacks": int(result.get("lmp_fallbacks", 0) or 0),
        "clearing_objective": float(result.get("clearing_objective", np.nan)),
    }
    if vol is not None:
        vol = np.asarray(vol, dtype=float)
        record.update({
            "voltage_min_pu": float(np.min(vol)),
            "voltage_max_pu": float(np.max(vol)),
            "periods_at_lower_band": int(np.sum(vol <= 0.9305)),
            "periods_at_upper_band": int(np.sum(vol >= 1.0495)),
        })
    if util is not None:
        util = np.asarray(util, dtype=float)
        record.update({
            "line_util_max": float(np.max(util)),
            "line_periods_over_0_99": int(np.sum(util >= 0.99)),
        })
    grid = result.get("grid_import_mw")
    if grid is not None:
        grid = np.asarray(grid, dtype=float)
        record.update({
            "pcc_import_max_mw": float(np.max(grid)),
            "pcc_import_mean_mw": float(np.mean(grid)),
            "pcc_export_max_mw": float(np.max(-grid)),
        })
    cash = {}
    for a in agents:
        if getattr(a, "storage", None) is None:
            continue
        sched = (result.get("schedules") or {}).get(a.name)
        if sched is None:
            continue
        dis = np.asarray(sched["p_dis"], dtype=float)
        ch = np.asarray(sched["p_ch"], dtype=float)
        bus = int(a.bus)
        dt = 0.25
        cash[a.name] = float(np.sum(dt * lmp[:, bus] * (dis - ch)))
    record["cash_by_unit"] = cash
    record["cash_total"] = float(sum(cash.values()))
    return record


def perturbation(agents, config, price, name: str, delta: float,
                 base_record: dict) -> dict:
    """Bump one unit's discharge price by `delta` and re-clear.

    The finite difference is taken on the cleared day, so it measures the
    price effect of the declaration and not of any schedule the policy learned.
    """
    result = clear(agents, config, price, quotes(**{name: (0.0, delta)}))
    lmp = np.asarray(result["lmp"], dtype=float)
    base_lmp = np.asarray(base_record["_lmp"], dtype=float)
    bus = next(int(a.bus) for a in agents if a.name == name)
    own = lmp[:, bus] - base_lmp[:, bus]
    sched = (result.get("schedules") or {}).get(name) or {}
    base_sched = (base_record["_schedules"] or {}).get(name) or {}
    dis = np.asarray(sched.get("p_dis", np.zeros(96)), dtype=float)
    base_dis = np.asarray(base_sched.get("p_dis", np.zeros(96)), dtype=float)
    return {
        "unit": name,
        "delta_cny_per_mwh": delta,
        "own_bus": bus,
        "own_bus_lmp_delta_max_abs": float(np.max(np.abs(own))),
        "own_bus_lmp_delta_mean_abs": float(np.mean(np.abs(own))),
        "fleet_lmp_delta_max_abs": float(np.max(np.abs(lmp - base_lmp))),
        "discharge_delta_mwh": float(np.sum(0.25 * (dis - base_dis))),
        "periods_discharging_changed": int(np.sum(np.abs(dis - base_dis) > 1e-6)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-index", type=int, default=0)
    parser.add_argument("--cycle-cost", type=float, default=100.0)
    parser.add_argument("--deltas", type=float, nargs="+",
                        default=[30.0, 100.0, 300.0])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    pair = load_pair(args.pair_index)
    config, net, agents, load, price = build(pair, args.cycle_cost)

    base = clear(agents, config, price, quotes())
    record = diagnose(base, price, agents)
    record.update({
        "pair": pair,
        "cycle_cost": args.cycle_cost,
        "load_peak_mw": float(np.max(np.sum(load, axis=1))),
        "note": ("current structure: PCC import is unbounded at the exogenous "
                 "price; terminal SOC pinned (horizon_type=day_end)"),
    })

    # Keep the arrays the finite difference needs; they are dropped before
    # the record is written.
    base["_lmp"] = base["lmp"]
    records = []
    for name in RL_NAMES:
        for delta in args.deltas:
            records.append(perturbation(agents, config, price, name, delta,
                                        {"_lmp": base["_lmp"],
                                         "_schedules": base.get("schedules")}))
    record["perturbations"] = records

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "probe_current_structure_result.json")
    with io.open(out, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
