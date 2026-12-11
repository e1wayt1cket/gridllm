"""Diagnostic: the whole fleet quoting one common offer, per interface capacity.

`probe_bid_impact.py` moves one unit at a time. This moves all four together.
The symmetric path is a monopoly-style upper bound and is NOT an equilibrium;
it says how far the fleet could push the local price if it acted as one.

Same reduced model and diagnostic day as `probe_pcc_capacity.py`.

No learning, no replay, no checkpoint.

Usage (from the repository root):

    PYTHONPATH=src python reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/prototype/probe_fleet_common_offer.py
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from probe_current_structure import RL_NAMES, build, load_pair  # noqa: E402
from probe_pcc_capacity import bus_profiles, solve  # noqa: E402

OFFERS = (0.0, 25.0, 50.0, 100.0, 150.0, 300.0, 600.0)
CAPS = (6.0, 5.0, 4.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-index", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    pair = load_pair(args.pair_index)
    _config, net, agents, _load, price = build(pair, 100.0)
    load, renew = bus_profiles(agents, 96)

    records = {}
    for cap in CAPS:
        rows = []
        base_cash = None
        base_lmp_mean = None
        for offer in OFFERS:
            res = solve(net, load, renew, price, pcc_cap_mw=cap, voll=1500.0,
                        quotes={n: (0.0, offer) for n in RL_NAMES})
            summary = res["summary"]
            if base_cash is None:
                base_cash = summary["cash_total"]
                base_lmp_mean = summary["lmp_mean"]
            rows.append({
                "common_offer": offer,
                "lmp_mean": summary["lmp_mean"],
                "lmp_max": summary["lmp_max"],
                "dLMP_mean": summary["lmp_mean"] - base_lmp_mean,
                "fleet_discharge_mwh": summary["storage_discharge_mwh"],
                "fleet_charge_mwh": summary["storage_charge_mwh"],
                "cash_total": summary["cash_total"],
                "dcash": summary["cash_total"] - base_cash,
                "periods_at_cap": summary["periods_at_cap"],
                "unserved_mwh": summary["total_unserved_mwh"],
            })
        records[str(cap)] = {"base_cash": base_cash, "rows": rows}
        print("cap %s: %d offers" % (cap, len(rows)))

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "probe_fleet_common_offer_result.json")
    with io.open(out, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"pair": pair, "records": records},
                                ensure_ascii=False, indent=2) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
