"""Is a storage unit ever the marginal unit that sets the LMP?

The marginal source is identified at the slack bus, where the gateway variable
enters the balance equation: its dual is the price of one more MW at the PCC,
i.e. either the external price (scheduled tranche marginal) or the external
price plus the emergency premium (emergency tranche marginal). A storage unit
can set the price only in a period whose slack-bus price exceeds both, because
in such a period the marginal increment is a network shadow price and a locally
required unit can be the buyer of last resort.

The second measurement is the pivotal test itself: re-clear the same day with
one unit's discharge price at the box ceiling and compare the bus LMP path with
the truthful one. An inframarginal unit cannot move the price it is paid; a
pivotal one does.

Read-only. Writes only the JSON the caller names.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from local_da_days import STORAGE_BUSES, load_pair, window_day
from m2_window_replica import NAMES, TRUTHFUL, clear_window

TOLERANCE_CNY = 0.5


def day_prices(pair, quotes):
    day = window_day(pair, 0, 96, soc={nm: 0.5 for nm in NAMES}, quotes=quotes)
    output, dispatch, pricing = clear_window(day, seconds=300.0)
    if output["failure"]:
        raise SystemExit(f"{pair['load_date']}: {output['failure']}")
    return day, dispatch, pricing


def classify(day, pricing):
    lmp = np.asarray(pricing["lmp_cny_mwh"], float)
    ext = np.asarray(day.external_price_cny_mwh, float)
    emerg = np.asarray(pricing["pcc_emergency_mw"], float)
    premium = float(day.emergency_import_premium_cny_mwh)
    slack = day.network.slack
    rows = []
    for t in range(lmp.shape[0]):
        at_slack = float(lmp[t, slack])
        if abs(at_slack - ext[t]) <= TOLERANCE_CNY:
            source = "external"
        elif abs(at_slack - (ext[t] + premium)) <= TOLERANCE_CNY:
            source = "emergency"
        else:
            source = "shadow"
        rows.append({"t": t, "external": float(ext[t]),
                     "emergency_mw": float(emerg[t]),
                     "lmp_slack": at_slack,
                     "lmp_storage_buses": lmp[t, list(STORAGE_BUSES)].tolist(),
                     "source": source})
    return rows


def main(argv):
    dates = argv[1].split(",") if len(argv) > 1 else ["2021-12-04", "2021-10-18"]
    out = Path(argv[2]) if len(argv) > 2 else Path("tmp/m2_marginality.json")
    report = {}
    for date in dates:
        pair = load_pair(date)
        truthful_day, truthful_dispatch, truthful_pricing = day_prices(
            pair, {nm: TRUTHFUL.copy() for nm in NAMES})
        rows = classify(truthful_day, truthful_pricing)
        counts = {key: sum(1 for r in rows if r["source"] == key)
                  for key in ("external", "emergency", "shadow")}
        # Pivotal test: one unit at the box ceiling on the discharge leg.
        quotes = {"ESS17": np.array([0.0, 0.4, 300.0, 0.4])}
        day, dispatch, pricing = day_prices(pair, quotes)
        a = np.asarray(truthful_pricing["lmp_cny_mwh"], float)
        b = np.asarray(pricing["lmp_cny_mwh"], float)
        moved = np.abs(a - b).max(axis=1)
        out_delta = float(sum(dispatch["discharge"][nm].sum() for nm in NAMES)
                          - sum(truthful_dispatch["discharge"][nm].sum()
                                for nm in NAMES)) * 0.25
        report[date] = {
            "period_sources": counts,
            "shadow_periods": [r["t"] for r in rows if r["source"] == "shadow"],
            "max_lmp_move_from_one_unit_at_ceiling_cny": float(moved.max()),
            "periods_moving_more_than_1cny": int((moved > 1.0).sum()),
            "fleet_discharge_mwh_delta_from_that_declaration": out_delta,
            "rows": rows,
        }
        worst = int(np.argmax(moved))
        print(date, counts,
              "max_lmp_move", round(float(moved.max()), 4),
              "at t", worst,
              "periods>1cny", int((moved > 1.0).sum()),
              "discharge_mwh_delta", round(out_delta, 4), flush=True)
    out.write_text(json.dumps(report, indent=1, allow_nan=False),
                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
