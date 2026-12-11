"""Measure the charge leg's clearing term against the cleared nodal price.

The clearing objective prices a unit's charging at `(degradation - charge_price)`
per MWh of charge, while the energy is worth the cleared nodal LMP. This clears
one window under two quote sets and reports both on the energy each unit
actually charged, plus the periods it charged and discharged at once. The
comparison uses the clearing LMP, not the settlement's adjusted storage price,
so it measures the clearing side; it changes no formula and no frozen file, and
a correction needs its own decision record.

Run: PYTHONPATH=src python tools/measure_charge_leg_v8.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from local_da_audit import SCREEN
from local_da_days import STORAGE_BUSES, load_pair, train_pairs
from local_da_days_v8 import window_day_v8
from rl_da_env import BLOCK_SIZE, ROLL_HORIZON, SOC0
from rl_da_env_v8 import clear_window_v8
from rl_spec_v8 import REWARD_REFERENCE_QUOTE

TRUTHFUL = (0.0, 0.4, 0.0, 0.4)


def measure(pair, *, block=11, quotes=TRUTHFUL, seconds=60.0):
    # `block=None` clears the whole day, the only horizon long enough for a
    # unit to value charging by the discharge it enables later.
    t_start = 0 if block is None else block * BLOCK_SIZE
    t_end = (len(pair["active"]) if block is None
             else min(t_start + ROLL_HORIZON, len(pair["active"])))
    soc = {f"ESS{bus}": SOC0 for bus in STORAGE_BUSES}
    day = window_day_v8(pair, t_start, t_end, soc=soc,
                        quotes={name: np.array(quotes, dtype=float)
                                for name in soc})
    result = clear_window_v8(day, seconds=seconds)
    if result["failure"] is not None:
        return {"failure": result["failure"], "block": block,
                "quotes": list(quotes)}
    dt = day.dt_hours
    lmp = np.asarray(result["pricing"]["lmp_cny_mwh"], dtype=float)
    rows = []
    for unit in day.storage:
        bid = day.bids[unit.name]
        charge = np.asarray(result["dispatch"]["charge"][unit.name], float)
        discharge = np.asarray(result["dispatch"]["discharge"][unit.name],
                               float)
        nodal = lmp[:len(charge), unit.bus]
        rows.append({
            "unit": unit.name,
            "charge_mwh": float(charge.sum() * dt),
            "discharge_mwh": float(discharge.sum() * dt),
            "simultaneous_periods": int(
                np.sum((charge > 1e-9) & (discharge > 1e-9))),
            "clearing_charge_term_cny": float(
                ((unit.degradation_cny_mwh - bid.charge_price_cny_mwh)
                 * charge * dt).sum()),
            "nodal_charge_cost_cny": float((nodal * charge * dt).sum()),
        })
    for row in rows:
        row["difference_cny"] = (row["nodal_charge_cost_cny"]
                                 - row["clearing_charge_term_cny"])
    return {"failure": None, "block": block, "quotes": list(quotes),
            "price_status": result["price_status"], "units": rows,
            "simultaneous_total": int(
                sum(row["simultaneous_periods"] for row in rows)),
            "difference_total_cny": float(
                sum(row["difference_cny"] for row in rows))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=int, default=11)
    parser.add_argument("--full-day", action="store_true")
    parser.add_argument("--seconds", type=float, default=60.0)
    args = parser.parse_args()
    block = None if args.full_day else args.block
    pair = load_pair(train_pairs(SCREEN)[0][0]["load_date"])
    report = {"date": pair["load_date"], "block": block,
              "truthful": measure(pair, block=block, quotes=TRUTHFUL,
                                  seconds=args.seconds),
              "reference_375": measure(pair, block=block,
                                       quotes=REWARD_REFERENCE_QUOTE,
                                       seconds=args.seconds)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
