"""The V8 economic benchmarks: cost floor, water value, hindsight bound."""

from __future__ import annotations

import numpy as np
import pytest

from local_da_benchmark_v8 import (cost_basis_ask, perfect_foresight,
                                   round_trip, water_values)
from local_da_contracts import StorageUnit

UNIT = StorageUnit("ESS", bus=9)
ETA = 0.92 * 0.92


def test_the_cost_basis_charges_purchase_loss_and_both_legs_of_wear():
    ask = cost_basis_ask(UNIT, 200.0)
    assert ask == pytest.approx(200.0 / ETA + 100.0 * (1.0 + 1.0 / ETA))


def test_the_round_trip_is_the_efficiency_product():
    assert round_trip(UNIT) == pytest.approx(ETA)


def test_with_a_worthless_terminal_stock_the_water_value_is_what_selling_nets():
    price = np.full(96, 400.0)
    energy = np.full(97, 0.8)
    lam = water_values(price, UNIT, energy, inventory_price_cny_mwh=0.0)
    # One stored MWh delivers ETA_D MWh, each wearing 100 CNY/MWh.
    assert np.median(lam) == pytest.approx(0.92 * (400.0 - 100.0), rel=0.05)


def test_a_valued_terminal_stock_holds_energy_so_the_water_value_rises():
    price = np.full(96, 400.0)
    energy = np.full(97, 0.8)
    worthless = water_values(price, UNIT, energy, inventory_price_cny_mwh=0.0)
    held = water_values(price, UNIT, energy, inventory_price_cny_mwh=400.0)
    assert np.median(held) > np.median(worthless) + 50.0


def test_hindsight_charges_before_a_spike_and_discharges_into_it():
    price = np.full(96, 100.0)
    price[40:44] = 600.0
    out = perfect_foresight(price, UNIT, inventory_price_cny_mwh=0.0,
                            soc_initial=UNIT.soc_min)
    assert out["net_revenue_cny"] > 0.0
    assert out["discharge_mw"][40:44].sum() > 0.0
    assert out["charge_mw"][:40].sum() > 0.0
    # The schedule honours the cleared transition exactly.
    delta = np.diff(out["energy_mwh"])
    expected = 0.25 * (UNIT.eta_charge * out["charge_mw"]
                       - out["discharge_mw"] / UNIT.eta_discharge)
    assert np.allclose(delta, expected)


def test_a_flat_curve_offers_no_arbitrage_so_the_unit_idles():
    # Holding the stock is worth as much as selling it, so nothing moves.
    price = np.full(96, 300.0)
    out = perfect_foresight(price, UNIT, inventory_price_cny_mwh=300.0)
    assert out["net_revenue_cny"] == pytest.approx(0.0, abs=1.0)
    assert out["discharge_mw"].sum() == pytest.approx(0.0, abs=0.1)


def test_the_battery_stays_inside_its_soc_bounds():
    price = np.linspace(100.0, 900.0, 96)
    out = perfect_foresight(price, UNIT, inventory_price_cny_mwh=0.0)
    energy = out["energy_mwh"]
    assert energy.min() >= UNIT.soc_min * UNIT.energy_mwh - 1e-9
    assert energy.max() <= UNIT.soc_max * UNIT.energy_mwh + 1e-9
