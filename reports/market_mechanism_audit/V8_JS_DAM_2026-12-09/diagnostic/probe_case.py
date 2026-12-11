"""Read-only rule-consistency probe for the V8 Jiangsu DAM audit.

Clears one library day as a single static 96-period window at the truthful
quote, applies the V8 settlement ledger, and reports the measured quantities a
rule mapping needs: floor-lifted purchase volume, raw-versus-settled unit cash,
secondary-limit trigger, and the physical/legality checks. It does not train,
select, or write any run artifact.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))

import grid  # noqa: F401  ortools must load before pandas on this platform

from local_da_accounting import unit_cash
from local_da_days import TRUTHFUL_QUOTE, load_pair
from local_da_days_v8 import window_day_v8
from local_da_settlement_v8 import (NODAL_HIGH, NODAL_LOW, SECONDARY_HIGH,
                                    SECONDARY_LOW, settle_day_v8,
                                    settlement_prices_v8)
from rl_da_env import E_MAX_MWH, GAP_TOLERANCE, SOC0
from rl_da_env_v8 import clear_window_v8


def _stats(values):
    values = np.asarray(values, dtype=float)
    return {"min": float(values.min()), "mean": float(values.mean()),
            "max": float(values.max())}


def _legality(day, pricing, dispatch):
    checks = {}
    for unit in day.storage:
        name = unit.name
        bid = day.bids[name]
        ch = np.asarray(pricing["charge"][name], float)
        dis = np.asarray(pricing["discharge"][name], float)
        checks[name] = {
            "truthful_min_discharge_gt_max_charge": bool(
                np.min(bid.discharge_price_cny_mwh)
                > np.max(bid.charge_price_cny_mwh)),
            "declared_quantity_below_25pct_rated": bool(
                (np.asarray(bid.charge_quantity_mw) < .25 * unit.power_mw).any()
                or (np.asarray(bid.discharge_quantity_mw) < .25 * unit.power_mw).any()),
            "positive_leg_below_25pct_rated": bool(
                ((ch > 1e-9) & (ch < .25 * unit.power_mw)).any()
                or ((dis > 1e-9) & (dis < .25 * unit.power_mw)).any()),
            "simultaneous_max_mw": float(np.minimum(ch, dis).max()),
            "terminal_soc": float(dispatch["energy"][name][-1] / unit.energy_mwh),
            "initial_soc": float(dispatch["energy"][name][0] / unit.energy_mwh),
            "transitions": int((np.diff((ch > 1e-9).astype(int)
                                        - (dis > 1e-9).astype(int)) != 0).sum()),
            "cycles": float((ch + dis).sum() * day.dt_hours / (2 * unit.energy_mwh)),
        }
    return checks


def _ledger(day, pricing, price_mode):
    lmp = np.asarray(pricing["lmp_cny_mwh"], float)
    generation = {g.name: np.asarray(pricing["generation"][g.name], float)
                  for g in day.generators}
    if price_mode == "settlement":
        prices = settlement_prices_v8(day, lmp=lmp, generation=generation)
        nodal = np.asarray(prices["nodal_post"], float)
        inventory = float(day.external_price_cny_mwh[-1])
        units = {}
        for unit in day.storage:
            units[unit.name] = unit_cash(
                day, unit, charge=np.asarray(pricing["charge"][unit.name], float),
                discharge=np.asarray(pricing["discharge"][unit.name], float),
                price=nodal[:, unit.bus],
                energy=np.asarray(pricing["energy"][unit.name], float),
                inventory_price_cny_mwh=inventory)
        return prices, units
    units = {}
    for unit in day.storage:
        units[unit.name] = unit_cash(
            day, unit, charge=np.asarray(pricing["charge"][unit.name], float),
            discharge=np.asarray(pricing["discharge"][unit.name], float),
            price=lmp[:, unit.bus],
            energy=np.asarray(pricing["energy"][unit.name], float),
            inventory_price_cny_mwh=float(day.external_price_cny_mwh[-1]))
    return None, units


def run(date, seconds):
    pair = load_pair(date)
    day = window_day_v8(pair, 0, 96, soc={f"ESS{b}": SOC0 for b in (9, 14, 17, 27)},
                        quotes={f"ESS{b}": np.array(TRUTHFUL_QUOTE, float)
                                for b in (9, 14, 17, 27)})
    out = clear_window_v8(day, seconds=seconds, gap_tolerance=GAP_TOLERANCE)
    record = {
        "load_date": date, "price_date": pair["price_date"],
        "scope": "static 96-period window, truthful quote, one clear",
        "status": "cleared" if out["failure"] is None else "aborted",
        "failure": out["failure"],
        "price_status": out.get("price_status"),
        "price_qualification": out.get("price_qualification"),
        "physical_audit": out.get("physical_audit"),
        "ac_replay": out.get("ac_replay"),
        "seconds": seconds,
    }
    if out["failure"] is not None:
        return record
    pricing = out["pricing"]
    dispatch = out["dispatch"]
    lmp = np.asarray(pricing["lmp_cny_mwh"], float)
    _, raw_units = _ledger(day, pricing, "raw")
    prices, settled_units = _ledger(day, pricing, "settlement")
    nodal = np.asarray(prices["nodal_post"], float)
    dt = day.dt_hours
    floors = {}
    for unit in day.storage:
        name, bus = unit.name, unit.bus
        ch = np.asarray(pricing["charge"][name], float)
        dis = np.asarray(pricing["discharge"][name], float)
        raw_p, post_p = lmp[:, bus], nodal[:, bus]
        charge_mwh = float(ch.sum() * dt)
        discharge_mwh = float(dis.sum() * dt)
        floors[name] = {
            "charge_mwh": charge_mwh,
            "charge_mwh_raw_below_floor": float(ch[raw_p < NODAL_LOW].sum() * dt),
            "charge_avg_price_raw": float((raw_p * ch).sum() / ch.sum())
            if ch.sum() > 0 else None,
            "charge_avg_price_settled": float((post_p * ch).sum() / ch.sum())
            if ch.sum() > 0 else None,
            "discharge_mwh": discharge_mwh,
            "discharge_avg_price_raw": float((raw_p * dis).sum() / dis.sum())
            if dis.sum() > 0 else None,
            "discharge_avg_price_settled": float((post_p * dis).sum() / dis.sum())
            if dis.sum() > 0 else None,
        }
    record.update({
        "lmp": _stats(lmp),
        "nodal_raw": _stats(lmp),
        "nodal_post": _stats(nodal),
        "node_periods_below_floor": int((lmp < NODAL_LOW).sum()),
        "node_periods_above_ceiling": int((lmp > NODAL_HIGH).sum()),
        "secondary": {k: prices["secondary"][k] for k in
                      ("triggered", "direction", "target", "replaced_count",
                       "hitting_value", "mean_before", "mean_after", "status")},
        "secondary_band": [SECONDARY_LOW, SECONDARY_HIGH],
        "floor": floors,
        "raw_units": raw_units,
        "settled_units": settled_units,
        "legality": _legality(day, pricing, dispatch),
    })
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", required=True)
    parser.add_argument("--seconds", type=float, default=180.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    records = []
    for date in args.days.split(","):
        print(f"clearing {date} ...", flush=True)
        records.append(run(date.strip(), args.seconds))
        print(f"  {records[-1]['status']} {records[-1].get('failure') or ''}",
              flush=True)
    Path(args.out).write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
