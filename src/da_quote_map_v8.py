"""V8: a dense quote box with an independent search band up to the legal ceiling.

The v5 map multiplies the logit fraction by `(150, 0.4, 300, 0.4)`, so the
discharge price cannot leave `[0, 300]` even though the rule's declaration band
reaches 1500 (`第四十五条`, `附件六 第六节 说明 5`). The M3 sweep measured what
that costs: on ten days a cap of 400 beat 300 on the fleet's own payoff and 900
was never reachable at all (`reports/market_mechanism_audit/M3_bid_cap_sensitivity.md`).

This map splits one logit into two jobs:

* the **dense box** `(150, 0.4, 900, 0.4)` -- where the policy explores at the
  resolution the M3 sweep showed is worth having;
* a **saturating tail** past `Z_CORE` that carries the price towards the legal
  ceiling, so a high logit can search 900-1500 without the dense zone losing
  resolution. The tail is coarse by construction and its derivative decays; it
  is a search branch, not a second dense zone.

Neither number is a rule: 900 and 150 are this map's exploration ranges, and
1500 is the declaration ceiling of `第四十五条`. The rule's own, separate
question -- how the two legs order -- is handled by `quote_curve_legal`, which
applies `附件六 说明 3`'s `min(discharge) > max(charge)` to whichever legs are
open; the truthful point (both legs closed at price 0) passes untouched.

The gate estimator, the fraction map and the straight-through estimator are the
ones in `da_quote_map` and `da_quote_map_v5`; only the price branch extends.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from da_quote_map import Z_CORE, bound_gate_logits, map_fraction
from da_quote_map_v5 import GATES_PER_UNIT, POLICY_DIM, QUOTE_DIM
from local_da_settlement_v8 import ORDERING_EPS, legal_quote_order

#: `第四十五条`: the declaration band is 0-1500 CNY/MWh for every energy price.
LEGAL_CEILING = 1500.0
#: Dense exploration box. The charge leg's 150 and the discharge leg's 900 are
#: this map's exploration ranges, not regulatory limits.
DENSE_BOX_HIGH = (150.0, 0.4, 900.0, 0.4)
#: The closed-gate quote, and the point a truthful declaration sits at.
TRUTHFUL = (0.0, 0.4, 0.0, 0.4)
#: Logits past the dense top at which the tail covers half the legal headroom.
TAIL_T = 2.0


def _split(policy_out: torch.Tensor):
    if policy_out.shape[-1] != POLICY_DIM:
        raise ValueError(
            f"policy output must end in {POLICY_DIM}; got "
            f"{tuple(policy_out.shape)}")
    return policy_out[..., :GATES_PER_UNIT], policy_out[..., GATES_PER_UNIT:]


def _price(z: torch.Tensor, dense_high: float) -> torch.Tensor:
    """Dense fraction, then the saturating stretch to the legal ceiling.

    The tail leaves the dense top with zero slope, so the price's derivative is
    continuous where the two branches meet; it approaches the ceiling
    asymptotically and never reaches it in finite logit.
    """
    beyond = torch.clamp(z - Z_CORE, min=0.0)
    tail = beyond ** 2 / (beyond ** 2 + TAIL_T ** 2)
    return dense_high * map_fraction(z) + (LEGAL_CEILING - dense_high) * tail


def quote_curve_legal(quotes: torch.Tensor) -> torch.Tensor:
    """Apply `附件六 说明 3`'s ordering to whichever legs carry a price."""
    charge, charge_qty, discharge, discharge_qty = quotes.unbind(-1)
    both_open = (charge > 0.0) & (discharge > 0.0)
    ordered = torch.maximum(discharge, charge + ORDERING_EPS)
    discharge = torch.where(both_open, ordered, discharge)
    return torch.stack([charge, charge_qty, discharge, discharge_qty], -1)


def forward_policy_v8(policy_out: torch.Tensor, *, train: bool = False,
                      generator: Optional[torch.Generator] = None,
                      gate_temperature: float = 1.0,
                      straight_through: bool = True) -> Dict[str, torch.Tensor]:
    """Map the six policy logits to a legal single-segment quote curve."""
    if gate_temperature <= 0:
        raise ValueError("gate_temperature must be positive")
    gate_logits, quote_logits = _split(policy_out)
    gate_logits = bound_gate_logits(gate_logits)
    probs = torch.sigmoid(gate_logits / gate_temperature)
    if train:
        draw = torch.rand(probs.shape, generator=generator,
                          dtype=probs.dtype)
        hard = (draw < probs).to(probs.dtype)
        gate = hard + (probs - probs.detach()) if straight_through else hard
    else:
        gate = (gate_logits > 0.0).to(policy_out.dtype)
    frac = map_fraction(quote_logits)
    charge_price = gate[..., 0] * _price(quote_logits[..., 0],
                                         DENSE_BOX_HIGH[0])
    charge_qty = DENSE_BOX_HIGH[1] * (1.0 - gate[..., 0] * (1.0 - frac[..., 1]))
    discharge_price = gate[..., 1] * _price(quote_logits[..., 2],
                                            DENSE_BOX_HIGH[2])
    discharge_qty = DENSE_BOX_HIGH[3] * (
        1.0 - gate[..., 1] * (1.0 - frac[..., 3]))
    quotes = quote_curve_legal(torch.stack(
        [charge_price, charge_qty, discharge_price, discharge_qty], -1))
    mode = (gate[..., 0] + 2.0 * gate[..., 1]).to(torch.long)
    return {
        "quotes": quotes,
        "gates": gate,
        "probs": probs,
        "gate_logits": gate_logits,
        "quote_logits": quote_logits,
        "mode": mode,
    }


def target_quotes_v8(policy_out: torch.Tensor) -> torch.Tensor:
    """Deterministic target/evaluation action: hard gate at 0, gate tau = 1."""
    return forward_policy_v8(policy_out, train=False)["quotes"]


def explore_legal_tail(quotes, gates, rng, fraction):
    """Dense exploration plus an independent draw over the legal band.

    The trainer's own exploration moves inside the dense box. This adds a
    separate event: with probability `fraction` per open leg, the leg's price is
    redrawn over `(dense_high, LEGAL_CEILING]` -- the region the map reaches only
    with a large logit, so the replay buffer keeps signal there before the actor
    learns to climb.
    """
    out = np.array(quotes, dtype=float, copy=True)
    for leg in (1, 0):
        if gates[leg] > 0.0 and rng.random() < fraction:
            dense = DENSE_BOX_HIGH[2 * leg]
            out[2 * leg] = dense + (LEGAL_CEILING - dense) * rng.random()
    return np.asarray(legal_quote_order(out))


def anchor_deviation(quotes) -> object:
    """Sum of squared box-normalised deviations from the truthful declaration.

    The denominator is the dense box's width, so an action in the legal tail
    reads above 1 by design: the regularizer prices distance, not direction,
    and a tail action really is further from truthful than the dense box.
    """
    if torch.is_tensor(quotes):
        low = torch.zeros_like(quotes)
        high = torch.as_tensor(DENSE_BOX_HIGH, dtype=quotes.dtype,
                               device=quotes.device)
        truthful = torch.as_tensor(TRUTHFUL, dtype=quotes.dtype,
                                   device=quotes.device)
        return (((quotes - truthful) / (high - low)) ** 2).sum(-1).mean()
    q = np.asarray(quotes, dtype=float)
    return (((q - np.asarray(TRUTHFUL)) /
             (np.asarray(DENSE_BOX_HIGH) - 0.0)) ** 2).sum(-1).mean()
