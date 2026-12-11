"""The V8 quote map: dense box, legal tail, ordering and gradients."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from da_quote_map_v8 import (DENSE_BOX_HIGH, LEGAL_CEILING, TAIL_T, TRUTHFUL,
                             anchor_deviation, explore_legal_tail,
                             forward_policy_v8, quote_curve_legal,
                             target_quotes_v8)
from da_quote_map import map_fraction, Z_CORE


def _policy(charge_price_z=0.0, charge_qty_z=0.0,
            discharge_price_z=0.0, discharge_qty_z=0.0, *, open_charge=True,
            open_discharge=True):
    gates = [4.0 if open_charge else -4.0, 4.0 if open_discharge else -4.0]
    return torch.tensor([[gates[0], gates[1], charge_price_z,
                          charge_qty_z, discharge_price_z, discharge_qty_z]],
                        dtype=torch.float32)


def test_the_dense_zone_is_the_v5_map_scaled_to_the_v8_box():
    z = 1.2
    quotes = target_quotes_v8(_policy(charge_price_z=z, discharge_price_z=z))
    frac = float(map_fraction(torch.tensor(z)))
    assert float(quotes[0, 0]) == pytest.approx(DENSE_BOX_HIGH[0] * frac,
                                                rel=1e-5)
    assert float(quotes[0, 2]) == pytest.approx(DENSE_BOX_HIGH[2] * frac,
                                                rel=1e-5)


def test_a_closed_leg_declares_truthfully():
    quotes = target_quotes_v8(_policy(discharge_price_z=2.0,
                                      open_charge=False))
    assert float(quotes[0, 0]) == 0.0
    assert float(quotes[0, 1]) == pytest.approx(0.4)


def test_the_price_never_leaves_the_legal_band_and_the_tail_is_reachable():
    zs = torch.linspace(-8.0, 20.0, 141)
    for leg, dense in ((0, DENSE_BOX_HIGH[0]), (2, DENSE_BOX_HIGH[2])):
        prices = []
        for z in zs:
            args = {"charge_price_z": float(z)} if leg == 0 \
                else {"discharge_price_z": float(z)}
            prices.append(float(target_quotes_v8(_policy(**args))[0, leg]))
        prices = np.array(prices)
        assert prices.min() >= 0.0
        assert prices.max() <= LEGAL_CEILING + 1e-3
        assert prices.max() > dense           # the tail is reachable
        assert np.all(np.diff(prices) >= -1e-4)  # monotone non-decreasing


def test_the_far_tail_moves_less_per_logit_than_the_core():
    core = float(target_quotes_v8(_policy(discharge_price_z=1.0))[0, 2]
                 - target_quotes_v8(_policy(discharge_price_z=0.9))[0, 2])
    tail = float(target_quotes_v8(_policy(discharge_price_z=10.0))[0, 2]
                 - target_quotes_v8(_policy(discharge_price_z=9.9))[0, 2])
    assert tail < core


def test_the_quantity_stays_inside_the_unit_and_falls_with_withholding():
    full = float(target_quotes_v8(_policy(discharge_qty_z=3.0))[0, 3])
    part = float(target_quotes_v8(_policy(discharge_qty_z=-3.0))[0, 3])
    assert 0.0 <= part <= full <= 0.4


def test_an_open_curve_is_ordered_and_the_truthful_point_is_untouched():
    quotes = target_quotes_v8(_policy(charge_price_z=2.0,
                                      discharge_price_z=0.0))
    assert float(quotes[0, 2]) > float(quotes[0, 0])
    closed = target_quotes_v8(_policy(open_charge=False,
                                      open_discharge=False))
    assert np.allclose(closed.numpy().ravel(), np.array(TRUTHFUL))


def test_the_ordering_projection_never_moves_an_already_ordered_curve():
    ordered = torch.tensor([[10.0, 0.4, 300.0, 0.4]])
    assert torch.allclose(quote_curve_legal(ordered), ordered)


def test_the_price_gradient_is_positive_and_finite():
    for leg, z in ((0, -2.0), (0, 0.0), (0, 2.0), (2, -2.0), (2, 2.0), (2, 5.0)):
        args = {"charge_price_z": z} if leg == 0 else {"discharge_price_z": z}
        out = _policy(**args).requires_grad_(True)
        quotes = forward_policy_v8(out, train=False)["quotes"]
        grad = torch.autograd.grad(quotes[0, leg], out)[0]
        assert torch.isfinite(grad).all()
        # Quote logits start after the two gate logits: price leg `leg` is
        # column `leg + 2` of the policy output.
        assert float(grad[0, leg + 2]) > 0.0


def test_the_anchor_is_zero_at_truthful_and_counts_the_tail_beyond_the_box():
    assert float(anchor_deviation(torch.tensor([TRUTHFUL]))) == pytest.approx(0.0)
    dense_top = torch.tensor([[0.0, 0.4, DENSE_BOX_HIGH[2], 0.4]])
    assert float(anchor_deviation(dense_top)) == pytest.approx(1.0)
    tail = torch.tensor([[0.0, 0.4, LEGAL_CEILING, 0.4]])
    assert float(anchor_deviation(tail)) > 1.0


def test_the_tail_sampler_draws_above_the_dense_box_and_stays_legal():
    rng = np.random.default_rng(7)
    quotes = np.array(TRUTHFUL)
    quotes[2] = 300.0
    out = explore_legal_tail(quotes, gates=np.array([0.0, 1.0]), rng=rng,
                             fraction=1.0)
    assert out[2] > DENSE_BOX_HIGH[2]
    assert out[2] <= LEGAL_CEILING
    untouched = explore_legal_tail(quotes, gates=np.array([0.0, 1.0]), rng=rng,
                                   fraction=0.0)
    assert np.allclose(untouched, quotes)
    both = np.array([200.0, 0.4, 300.0, 0.4])
    out = explore_legal_tail(both, gates=np.array([1.0, 1.0]), rng=rng,
                             fraction=1.0)
    assert out[2] > out[0]
