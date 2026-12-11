"""Fast checks for the M9-A audit helpers (no Gurobi, no clear)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import audit_paired_clears_m9a as m9a  # noqa: E402

from local_da_contracts import (DayAheadInput, Generator, RadialNetwork,  # noqa: E402
                                StorageBid, StorageUnit)


def _day(discharge_price=375.0, external=1.0, opponent_price=10.0):
    net = RadialNetwork(buses=3, slack=0,
                        branches=((0, 1), (1, 2)),
                        r_mw_base=np.array([0.01, 0.01]),
                        x_mw_base=np.array([0.01, 0.01]))
    units = (StorageUnit("ESS9", 1), StorageUnit("ESS14", 2))
    bids = {
        "ESS9": StorageBid(np.full(2, 0.4), np.full(2, 0.4),
                           np.zeros(2), np.full(2, float(discharge_price))),
        "ESS14": StorageBid(np.full(2, 0.4), np.full(2, 0.4),
                            np.zeros(2), np.full(2, float(opponent_price))),
    }
    generators = (Generator("G", 2, np.zeros(2)),)
    return DayAheadInput(net, np.zeros((2, 3)), np.zeros((2, 3)),
                         np.full(2, float(external)), units, generators, bids,
                         0.0, 1500.0)


def test_classify_boundaries():
    assert m9a.classify(0.0) == "EXACT_ZERO"
    assert m9a.classify(m9a.TOLERANCE) == "EXACT_ZERO"
    assert m9a.classify(m9a.TOLERANCE * 1.01) == "SMALL_POSITIVE"
    assert m9a.classify(-m9a.TOLERANCE * 1.01) == "SMALL_NEGATIVE"
    assert m9a.classify(m9a.FLOOR) == "MATERIAL_POSITIVE"
    assert m9a.classify(-m9a.FLOOR) == "MATERIAL_NEGATIVE"
    assert m9a.classify(0.05) == "SMALL_POSITIVE"
    assert m9a.classify(None) == "MISSING"


def test_classify_secondary_makes_small_band_empty():
    # The literal 0.10 CNY floor equals the tie band, so SMALL is unreachable.
    assert m9a.classify(m9a.TOLERANCE, m9a.SECONDARY_FLOOR,
                        m9a.TOLERANCE) == "EXACT_ZERO"
    assert m9a.classify(m9a.TOLERANCE * 1.01, m9a.SECONDARY_FLOOR,
                        m9a.TOLERANCE) == "MATERIAL_POSITIVE"


def test_pair_deltas_signs_and_zero_reference():
    gaps = m9a.pair_deltas({325.0: -0.02, 375.0: 0.0, 484.0: 0.01})
    assert gaps[(325.0, 375.0)] == pytest.approx(0.02)
    assert gaps[(375.0, 484.0)] == pytest.approx(0.01)
    assert gaps[(325.0, 484.0)] == pytest.approx(0.03)
    with pytest.raises(ValueError):
        m9a.pair_deltas({325.0: 0.0, 375.0: 0.5, 484.0: 0.0})


def test_pair_deltas_missing_quote_is_none():
    gaps = m9a.pair_deltas({325.0: None, 375.0: 0.0, 484.0: 0.01})
    assert gaps[(325.0, 375.0)] is None
    assert gaps[(375.0, 484.0)] == pytest.approx(0.01)


def test_diff_paths_identical_is_empty():
    day = _day()
    assert m9a.diff_paths(day, day) == []


def test_diff_paths_flags_only_the_probed_leg():
    a, b = _day(discharge_price=375.0), _day(discharge_price=325.0)
    assert m9a.diff_paths(a, b) == ["bids.ESS9.discharge_price_cny_mwh"]


def test_diff_paths_flags_an_opponent_or_state_change():
    a = _day()
    assert "bids.ESS14.discharge_price_cny_mwh" in m9a.diff_paths(
        a, _day(opponent_price=11.0))
    assert "external_price_cny_mwh" in m9a.diff_paths(
        a, _day(external=2.0))


def test_gap_columns_are_populated():
    row = {"target": 0.05}
    gaps = {(325.0, 375.0): 0.02, (375.0, 484.0): 0.01,
            (325.0, 484.0): 0.03}
    cols = m9a._gap_columns(row["target"], gaps)
    assert cols["class_target_primary"] == "SMALL_POSITIVE"
    assert cols["class_325_375_primary"] == "SMALL_POSITIVE"
    assert cols["gap_325_484"] == pytest.approx(0.03)
