"""The V8 settlement layer: limits, adjustment ratio, ledger closure."""

from __future__ import annotations

import numpy as np
import pytest

from local_da_settlement_v8 import (
    NODAL_HIGH, NODAL_LOW, SECONDARY_HIGH, SECONDARY_LOW,
    generation_side_names, legal_quote_order, secondary_limited,
    settle_day_v8, settlement_prices_v8, unified_settlement_price)

PERIODS = 96


class _Generator:
    def __init__(self, name, bus, available):
        self.name = name
        self.bus = bus
        self.available_mw = np.asarray(available, dtype=float)


class _Unit:
    def __init__(self, name, bus):
        self.name = name
        self.bus = bus
        self.degradation_cny_mwh = 100.0


class _Day:
    def __init__(self, *, periods=PERIODS, buses=5):
        self.periods = periods
        self.dt_hours = 0.25
        self.generators = (
            _Generator("G1", 1, np.ones(periods)),
            _Generator("G2", 2, np.ones(periods)),
            _Generator("REACTIVE", 3, np.zeros(periods)),
        )
        self.active_load_mw = np.ones((periods, buses))
        self.storage = (_Unit("ESS", 4),)
        self.external_price_cny_mwh = np.full(periods, 300.0)


def _lmp(periods=PERIODS, buses=5, value=300.0):
    return np.full((periods, buses), value)


def test_generation_side_excludes_assets_without_real_power():
    day = _Day()
    assert generation_side_names(day) == ("G1", "G2")


def test_the_unified_price_is_output_weighted_across_generation_buses():
    day = _Day()
    lmp = _lmp()
    lmp[:, 1] = 100.0
    lmp[:, 2] = 300.0
    lmp[:, 3] = 9999.0
    generation = {"G1": np.full(PERIODS, 1.0), "G2": np.full(PERIODS, 3.0),
                  "REACTIVE": np.zeros(PERIODS)}
    series, fallback, weight = unified_settlement_price(day, lmp, generation)
    assert not fallback.any()
    assert np.allclose(series, (100.0 * 1.0 + 300.0 * 3.0) / 4.0)
    assert np.allclose(weight, 4.0)


def test_a_period_without_generation_falls_back_to_the_load_mean():
    day = _Day()
    lmp = _lmp()
    lmp[:, 1] = 100.0
    lmp[:, 2] = 200.0
    for bus in (0, 3, 4):
        lmp[:, bus] = 400.0
    generation = {"G1": np.zeros(PERIODS), "G2": np.zeros(PERIODS),
                  "REACTIVE": np.zeros(PERIODS)}
    series, fallback, _ = unified_settlement_price(day, lmp, generation)
    assert fallback.all()
    assert np.allclose(series, (100.0 + 200.0 + 3 * 400.0) / 5.0)


def test_the_secondary_limit_lifts_a_low_mean_to_the_floor():
    series = np.full(PERIODS, 200.0)
    series[-8:] = 400.0  # mean 216.7, below the floor; max well above it
    adjusted, info = secondary_limited(series)
    assert info["triggered"] and info["direction"] == "up"
    assert adjusted.mean() == pytest.approx(SECONDARY_LOW, abs=1e-9)
    replaced = np.zeros(PERIODS, dtype=bool)
    replaced[info["replaced_periods"]] = True
    assert np.allclose(adjusted[replaced], info["hitting_value"])
    # Only the lowest points move; the untouched high points stay put.
    assert np.allclose(adjusted[~replaced], series[~replaced])
    assert np.all(adjusted >= series - 1e-9)


def test_the_secondary_limit_caps_a_high_mean_at_the_ceiling():
    series = np.full(PERIODS, 500.0)
    series[-16:] = 900.0  # mean 566.7, above the ceiling
    adjusted, info = secondary_limited(series)
    assert info["triggered"] and info["direction"] == "down"
    assert adjusted.mean() == pytest.approx(SECONDARY_HIGH, abs=1e-9)
    replaced = np.zeros(PERIODS, dtype=bool)
    replaced[info["replaced_periods"]] = True
    assert np.allclose(adjusted[replaced], info["hitting_value"])
    assert np.all(adjusted <= series + 1e-9)


def test_a_series_whose_extreme_is_past_the_bound_moves_as_one_block():
    # The highest point is still below the lower bound, so no replacement can
    # cross it; the substitute-value step then lifts every point to the bound.
    adjusted, info = secondary_limited(np.linspace(150.0, 200.0, PERIODS))
    assert info["status"] == "all_replaced"
    assert adjusted.mean() == pytest.approx(SECONDARY_LOW, abs=1e-9)


def test_an_inside_series_is_left_alone():
    series = np.linspace(250.0, 500.0, PERIODS)
    adjusted, info = secondary_limited(series)
    assert not info["triggered"]
    assert np.array_equal(adjusted, series)


def test_a_constant_out_of_band_series_collapses_to_the_bound():
    adjusted, info = secondary_limited(np.full(PERIODS, 100.0))
    assert info["status"] == "constant_series"
    assert np.allclose(adjusted, SECONDARY_LOW)


def test_nodal_prices_are_clamped_before_the_unified_series_is_built():
    day = _Day()
    lmp = _lmp(value=100.0)
    lmp[0, 1] = 1000.0
    generation = {"G1": np.full(PERIODS, 1.0), "G2": np.full(PERIODS, 0.0),
                  "REACTIVE": np.zeros(PERIODS)}
    prices = settlement_prices_v8(day, lmp=lmp, generation=generation)
    assert prices["nodal"].min() == NODAL_LOW
    assert prices["nodal"].max() <= NODAL_HIGH
    assert prices["nodal_low_periods"] == PERIODS * 5 - 1


def test_the_ratio_moves_only_adjusted_periods():
    day = _Day()
    lmp = _lmp(value=200.0)
    lmp[-2:, 1] = 800.0  # a mean below the floor with a high tail
    generation = {"G1": np.full(PERIODS, 1.0), "G2": np.zeros(PERIODS),
                  "REACTIVE": np.zeros(PERIODS)}
    prices = settlement_prices_v8(day, lmp=lmp, generation=generation)
    replaced = np.zeros(PERIODS, dtype=bool)
    replaced[prices["secondary"]["replaced_periods"]] = True
    assert replaced.any() and not replaced.all()
    assert np.all(prices["ratio"][replaced] > 1.0)
    assert np.allclose(prices["ratio"][~replaced], 1.0)
    assert np.allclose(prices["nodal_post"][replaced],
                       prices["nodal"][replaced]
                       * prices["ratio"][replaced][:, None])
    assert np.array_equal(prices["nodal_post"][~replaced],
                          prices["nodal"][~replaced])


def test_the_ledger_closes_on_the_adjusted_prices():
    day = _Day()
    lmp = _lmp(value=200.0)
    generation = {"G1": np.full(PERIODS, 0.2), "G2": np.full(PERIODS, 0.3),
                  "REACTIVE": np.zeros(PERIODS)}
    zeros = np.zeros(PERIODS)
    ledger = settle_day_v8(
        day, lmp=lmp, generation=generation,
        charge={"ESS": zeros}, discharge={"ESS": zeros},
        energy={"ESS": np.full(PERIODS, 0.8)},
        pcc_mw=np.full(PERIODS, 3.5),
        inventory_price_cny_mwh=300.0)
    assert abs(ledger["cash_closure_residual_cny"]) < 1e-6
    assert ledger["consumer_payment_cny"] > 0.0
    assert abs(ledger["ess_payoff_cny"]) < 1e-6


def test_the_ordering_projection_leaves_the_truthful_vector_alone():
    truthful = np.array([0.0, 0.4, 0.0, 0.4])
    assert np.array_equal(legal_quote_order(truthful), truthful)


def test_the_ordering_projection_raises_a_crossing_discharge_price():
    projected = legal_quote_order(np.array([300.0, 0.4, 300.0, 0.4]))
    assert projected[2] > projected[0]
    # Already-ordered and single-leg vectors are untouched.
    assert np.array_equal(legal_quote_order(np.array([100.0, 0.4, 300.0, 0.4])),
                          np.array([100.0, 0.4, 300.0, 0.4]))
    assert np.array_equal(legal_quote_order(np.array([0.0, 0.4, 300.0, 0.4])),
                          np.array([0.0, 0.4, 300.0, 0.4]))


@pytest.mark.slow
def test_a_cleared_low_price_window_settles_above_its_own_dual():
    """One real window: the clamp lifts the dual and the ledger still closes."""
    import grid  # noqa: F401  -- native load order before pandapower
    from local_da_clearing import clear_day
    from local_da_days import load_pair, window_day

    day = window_day(load_pair("2021-12-21"), 0, 20,
                     soc={"ESS9": 0.5, "ESS14": 0.5, "ESS17": 0.5,
                          "ESS27": 0.5},
                     quotes={nm: np.array([0., .4, 0., .4])
                             for nm in ("ESS9", "ESS14", "ESS17", "ESS27")})
    output = clear_day(day, price_probes=False)
    assert "failure" not in output
    dispatch, pricing = output["dispatch"], output["pricing"]
    generation = {g.name: dispatch["generation"][g.name] for g in day.generators}
    charge = {u.name: dispatch["charge"][u.name] for u in day.storage}
    discharge = {u.name: dispatch["discharge"][u.name] for u in day.storage}
    energy = {u.name: dispatch["energy"][u.name] for u in day.storage}
    ledger = settle_day_v8(
        day, lmp=pricing["lmp_cny_mwh"], generation=generation,
        charge=charge, discharge=discharge, energy=energy,
        pcc_mw=dispatch["pcc_mw"],
        inventory_price_cny_mwh=float(day.external_price_cny_mwh[-1]))
    prices = ledger["prices"]
    assert prices["nodal"].min() >= NODAL_LOW - 1e-9
    assert prices["nodal"].max() <= NODAL_HIGH + 1e-9
    assert abs(ledger["cash_closure_residual_cny"]) < 1e-6
    assert prices["nodal_post"].min() > prices["nodal_raw"].min()
