"""What a raised cap does to the quote map's resolution and reachable set.

The map is `quote = gate * high * g(z)` with `g` from `da_quote_map` (linear
core of slope 0.196, quadratic tails). Raising `high` multiplies the whole map,
so every price-space quantity scales with the cap: the core's span, the CNY
moved per logit, and the CNY moved per unit of exploration noise. This script
reports those numbers and the share of the core that lies above the highest
price the measured days actually clear.

Imports the map's own numpy functions rather than restating them. Needs a
python with torch installed because `da_quote_map` imports it at module level.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from da_quote_map import (Q_HI, SLOPE, Z_CORE, map_derivative_np,
                          map_fraction_np)

CAPS = (300, 400, 600, 900, 1200, 1500)
#: `rl_da_gate.DAExperimentConfig.price_noise_std`, frozen for v7.
PRICE_NOISE_STD = 0.5
#: Highest storage-bus LMP the measured days clear; replaced by the sweep's
#: own measurement when it is available.
USEFUL_PRICE = 450.0


def main(argv):
    out = Path(argv[1]) if len(argv) > 1 else Path("tmp/m3_map.json")
    useful = float(argv[2]) if len(argv) > 2 else USEFUL_PRICE
    rows = []
    for cap in CAPS:
        low = cap * float(map_fraction_np(np.array([-Z_CORE]))[0])
        high = cap * float(map_fraction_np(np.array([Z_CORE]))[0])
        per_logit = SLOPE * cap
        z_top = ((min(useful, high) / cap) - 0.5) / SLOPE
        rows.append({
            "cap": cap,
            "core_price_span": [round(low, 2), round(high, 2)],
            "cny_per_logit": round(per_logit, 2),
            "cny_per_noise_sigma": round(PRICE_NOISE_STD * per_logit, 2),
            "distinguishable_levels_over_useful_band": round(
                min(useful, high) / (PRICE_NOISE_STD * per_logit), 1),
            "useful_band_share_of_core": round(
                min(useful, high) / (high - low), 3),
            "logit_to_reach_useful_top": round(z_top, 3),
            "price_at_z3": round(cap * float(map_fraction_np(np.array([3.0]))[0]), 3),
            "price_at_z4": round(cap * float(map_fraction_np(np.array([4.0]))[0]), 3),
            "tail_slope_at_z3_cny": round(
                cap * float(map_derivative_np(np.array([3.0]))[0]), 4),
        })
    payload = {"price_noise_std": PRICE_NOISE_STD, "useful_price": useful,
               "slope": SLOPE, "z_core": Z_CORE, "q_hi": Q_HI, "rows": rows}
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
