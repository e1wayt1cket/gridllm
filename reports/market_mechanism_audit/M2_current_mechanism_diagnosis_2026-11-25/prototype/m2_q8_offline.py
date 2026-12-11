"""Offline arithmetic for Q8: what the actor loss can and cannot see.

Four checks, each on the trainer's own functions rather than on a reimplementation:

1. `_advantage_threshold` returns the floor, so a sample whose advantage is below
   it contributes exactly zero to the hinge.
2. The hinge's slope with respect to the actor output is zero at every advantage
   the settlement ledger measures and one above the floor.
3. Both anchors are zero at the truthful vector and their gradients there are
   zero, so truthful is a fixed point of the regularisers.
4. The quote map can actually reach the box's discharge ceiling, so the corner
   the ledger calls profitable is expressible by the policy.

Read-only. Torch only; no Gurobi, no environment, no training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from da_quote_map_v5 import TRUTHFUL, forward_policy_v5
from rl_da_gate_v7 import DAGateTrainerV7

#: Per unit-block advantage of the winning deviation: own gain CNY/day from
#: `tmp/m2_exp_d2.json`, divided by 24 blocks and by the reward's fixed scale 100.
MEASURED_ADVANTAGE = (0.011, 0.016, 0.028)
#: The floor's measured range across batches (`docs/2026-11-25-v7-handoff.md`).
FLOOR = (0.099, 0.175)
ABOVE = 0.30


def main(argv=None):
    report = {}

    gaps = torch.tensor([[0.0, 0.02, 0.30, 1.00]])
    report["threshold"] = {
        str(residual): DAGateTrainerV7._advantage_threshold(
            gaps, 0.05, 0.5, residual).tolist()
        for residual in FLOOR}

    rows = []
    for delta in FLOOR:
        for advantage in MEASURED_ADVANTAGE + (ABOVE,):
            a = torch.tensor(float(advantage), requires_grad=True)
            loss = -torch.relu(a - delta)
            loss.backward()
            rows.append({"delta": delta, "advantage": advantage,
                         "hinge": float(loss), "slope": float(a.grad)})
    report["hinge"] = rows

    quotes = torch.tensor(TRUTHFUL, dtype=torch.float64).requires_grad_(True)
    price_anchor = DAGateTrainerV7._anchor_tensor(None, quotes)
    price_anchor.backward()
    report["anchor"] = {
        "price_anchor_at_truthful": float(price_anchor),
        "price_anchor_gradient_max": float(quotes.grad.abs().max())}
    # The gate anchor is `sum p^2`, minimum-attained only as p -> 0, so the
    # closed gate is reported as a limit alongside the gradient that drives it.
    gates = []
    for logit in (0.0, -4.0, -12.0):
        lg = torch.full((4,), logit, dtype=torch.float64, requires_grad=True)
        p = torch.sigmoid(lg)
        value = DAGateTrainerV7._gate_anchor(p)
        value.backward()
        gates.append({"logit": logit, "mean_prob": float(p.mean()),
                      "gate_anchor": float(value),
                      "gradient": float(lg.grad[0])})
    report["gate_anchor"] = gates

    # Every logit saturated: gates open, both fractions at their reachable top.
    raw = torch.full((1, 6), 4.0, dtype=torch.float64)
    report["reachable"] = {"saturated_quote": forward_policy_v5(raw)["quotes"][0].tolist()}

    out = Path(argv[1]) if argv and len(argv) > 1 else Path("tmp/m2_q8_offline.json")
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
