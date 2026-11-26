"""The v8 clearing window accepts `第四十五条`'s [0, 1500] declaration band."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import da_quote_map_v8
from local_da_clearing import clear_day
from local_da_contracts import (DayAheadInput, RadialNetwork, StorageBid,
                                StorageUnit, validate_day)
from local_da_days import STORAGE_BUSES, load_pair, window_day
from local_da_days_v8 import CLEARING_BID_BAND_CNY_MWH, window_day_v8
from local_da_settlement_v8 import settlement_prices_v8

#: The ten validation days the settlement and benchmark records measured.
TEN_DAYS = ("2021-10-18", "2021-11-12", "2021-12-04", "2021-12-06",
            "2021-12-07", "2021-12-08", "2021-12-14", "2021-12-21",
            "2021-12-25", "2021-12-30")


def ask_day(ask, *, external=1200.0, band=CLEARING_BID_BAND_CNY_MWH,
            periods=2):
    """One storage unit at the slack bus, asking `ask` on the discharge leg."""
    unit = StorageUnit("ESS", 0, energy_mwh=1, eta_charge=1, eta_discharge=1,
                       degradation_cny_mwh=10)
    bid = StorageBid(np.full(periods, .4), np.full(periods, .4),
                     np.full(periods, 0.), np.full(periods, ask))
    return DayAheadInput(RadialNetwork(1, 0, (), np.array([]), np.array([])),
                         np.ones((periods, 1)), np.zeros((periods, 1)),
                         np.full(periods, external), (unit,), (), {"ESS": bid},
                         band[0], band[1])


def synthetic_pair(periods=96, buses=33):
    """A library-shaped pair, so the window construction needs no archive."""
    return {"load_date": "synthetic", "price_date": "synthetic",
            "active": np.full((periods, buses), .05),
            "reactive": np.zeros((periods, buses)),
            "external_price": np.full(periods, 300.)}


def test_the_band_endpoints_are_accepted_and_the_outside_is_refused():
    for value in (0.0, 200.0, 600.0, 900.0, 1200.0, 1499.0, 1500.0):
        validate_day(ask_day(value))
    for value in (-0.01, 1500.01, 2000.0):
        with pytest.raises(ValueError):
            validate_day(ask_day(value))


def test_the_band_matches_the_quote_map_ceiling():
    assert CLEARING_BID_BAND_CNY_MWH[1] == da_quote_map_v8.LEGAL_CEILING


def test_the_v8_window_differs_from_the_frozen_one_only_in_the_band():
    soc = {f"ESS{bus}": .5 for bus in STORAGE_BUSES}
    pair = synthetic_pair()
    quoted = {f"ESS{bus}": np.array([0., .4, 900., .4]) for bus in STORAGE_BUSES}
    legacy = window_day(pair, 0, 20, soc=soc, quotes=quoted)
    v8 = window_day_v8(pair, 0, 20, soc=soc, quotes=quoted)
    # The v7 builder keeps its own research interval; a run it produced must
    # stay reproducible, so the band is widened beside it, never in place.
    assert (legacy.bid_price_lower, legacy.bid_price_upper) == (0., 600.)
    assert (v8.bid_price_lower, v8.bid_price_upper) == CLEARING_BID_BAND_CNY_MWH
    assert (v8.network.buses, v8.network.branches) == (legacy.network.buses,
                                                       legacy.network.branches)
    assert np.array_equal(v8.active_load_mw, legacy.active_load_mw)
    assert np.array_equal(v8.external_price_cny_mwh,
                          legacy.external_price_cny_mwh)


def test_an_ask_above_600_enters_the_dispatch_and_a_closed_market_leaves_it_idle():
    dear = clear_day(ask_day(900.0, external=1200.0), price_probes=False)
    assert dear.get("failure") is None
    assert dear["dispatch"]["discharge"]["ESS"].sum() > 0.0
    cheap = clear_day(ask_day(900.0, external=300.0), price_probes=False)
    assert cheap.get("failure") is None
    # A legal declaration is not an award: the gateway at 300 undercuts the ask.
    assert cheap["dispatch"]["discharge"]["ESS"].sum() == pytest.approx(0.0)


def test_the_gateway_still_serves_a_load_the_tail_ask_cannot_reach():
    day = ask_day(1500.0, external=300.0)
    output = clear_day(day, price_probes=False)
    assert output.get("failure") is None
    # `pcc_mw` is a power series, so the sum is MW over periods, not MWh: the
    # gateway carries the whole load it cannot be undercut on.
    assert float(output["dispatch"]["pcc_mw"].sum()) == pytest.approx(
        float(day.active_load_mw.sum()))


def test_the_settlement_series_does_not_read_the_band():
    pair = synthetic_pair()
    soc = {f"ESS{bus}": .5 for bus in STORAGE_BUSES}
    quotes = {f"ESS{bus}": np.array([0., .4, 300., .4]) for bus in STORAGE_BUSES}
    lmp = np.full((96, 33), 300.0)
    generation = {}
    narrow = window_day(pair, 0, 96, soc=soc, quotes=quotes)
    wide = window_day_v8(pair, 0, 96, soc=soc, quotes=quotes)
    for name in [g.name for g in narrow.generators]:
        generation[name] = np.zeros(96)
    a = settlement_prices_v8(narrow, lmp=lmp, generation=generation)
    b = settlement_prices_v8(wide, lmp=lmp, generation=generation)
    assert np.array_equal(a["unified"], b["unified"])
    assert np.array_equal(a["nodal_post"], b["nodal_post"])
    assert a["secondary"] == b["secondary"]


@pytest.mark.slow
def test_every_measured_validation_day_clears_under_the_rule_band():
    """The protocol's rolling walk, truthful quotes, one window per block."""
    truthful = {f"ESS{bus}": np.array([0., .4, 0., .4]) for bus in STORAGE_BUSES}
    failures = {}
    for date in TEN_DAYS:
        pair = load_pair(date)
        soc = {name: .5 for name in truthful}
        for block in range(24):
            start = block * 4
            day = window_day_v8(pair, start, min(start + 20, 96),
                                soc=soc, quotes=truthful)
            output = clear_day(day, price_probes=False)
            if output.get("failure") is not None:
                failures[date] = f"{output['failure']} block {block}"
                break
            final = {name: float(output["dispatch"]["energy"][name][4])
                     for name in truthful}
            soc = {name: min(max(final[name] / 1.6, .1), .9)
                   for name in truthful}
    assert failures == {}
