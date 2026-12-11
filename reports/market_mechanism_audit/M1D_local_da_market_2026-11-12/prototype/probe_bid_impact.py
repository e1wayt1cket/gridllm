"""Diagnostic: how far one storage unit's declaration moves the local price.

Finite difference on the reduced local model from `probe_pcc_capacity.py`: bump
one unit's discharge offer and re-clear, at several interface capacities. The
question is whether a price-maker channel exists at all, and where it is large
enough to be worth learning.

No learning, no replay, no checkpoint. The numbers are a design probe.

Usage (from the repository root):

    PYTHONPATH=src python reports/market_mechanism_audit/M1D_local_da_market_2026-11-12/prototype/probe_bid_impact.py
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

from probe_current_structure import RL_NAMES, build, load_pair  # noqa: E402
from probe_pcc_capacity import ESS_BUS, bus_profiles, solve  # noqa: E402

OFFERS = (50.0, 150.0, 400.0)
CAPS = (6.0, 5.0, 4.0)


def run(cap: float, unit: str, offer: float, net, load, renew, price, base):
    quotes = {name: (0.0, 0.0) for name in RL_NAMES}
    quotes[unit] = (0.0, offer)
    res = solve(net, load, renew, price, pcc_cap_mw=cap, voll=1500.0,
                quotes=quotes)
    lmp = np.asarray(res["lmp"], dtype=float)
    base_lmp = np.asarray(base["lmp"], dtype=float)
    j = res["buses"].index(ESS_BUS[unit])
    own = np.abs(lmp[:, j] - base_lmp[:, j])
    return {
        "pcc_cap_mw": cap,
        "unit": unit,
        "offer_cny_per_mwh": offer,
        "own_bus_lmp_delta_max": float(own.max()),
        "own_bus_lmp_delta_mean": float(own.mean()),
        "fleet_lmp_delta_max": float(np.abs(lmp - base_lmp).max()),
        "own_discharge_mwh_before": base["dispatch"][unit]["discharge_mwh"],
        "own_discharge_mwh_after": res["dispatch"][unit]["discharge_mwh"],
        "fleet_cash_delta_cny": float(res["summary"]["cash_total"]
                                      - base["summary"]["cash_total"]),
        "own_cash_after_cny": float(res["cash"][unit]),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-index", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    pair = load_pair(args.pair_index)
    _config, net, agents, _load, price = build(pair, 100.0)
    load, renew = bus_profiles(agents, 96)

    records = []
    for cap in CAPS:
        base = solve(net, load, renew, price, pcc_cap_mw=cap, voll=1500.0,
                     quotes={n: (0.0, 0.0) for n in RL_NAMES})
        perturbations = [run(cap, unit, offer, net, load, renew, price, base)
                         for unit in RL_NAMES for offer in OFFERS]
        records.append({
            "pcc_cap_mw": cap,
            "base": {
                "periods_at_cap": base["summary"]["periods_at_cap"],
                "lmp_mean": base["summary"]["lmp_mean"],
                "cash_total": base["summary"]["cash_total"],
                "cash_by_unit": base["cash"],
            },
            "perturbations": perturbations,
        })
        print("cap %s: %d perturbations" % (cap, len(perturbations)))

    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parent / "probe_bid_impact_result.json")
    with io.open(out, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"pair": pair, "records": records},
                                ensure_ascii=False, indent=2) + "\n")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
