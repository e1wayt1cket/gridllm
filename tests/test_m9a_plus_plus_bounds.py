"""Fast checks for the M9-A++ bound helpers (no Gurobi, no clear)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import audit_profit_bounds_m9a_pp as m  # noqa: E402


def test_classify_interval_never_forces_a_sign_across_zero():
    assert m._classify_interval(-0.05, 0.05) == "ZERO_CONFIRMED"
    assert m._classify_interval(-5.0, 5.0) == "UNCERTAIN_LABEL"
    assert m._classify_interval(0.0, 5.0) == "UNCERTAIN_LABEL"
    assert m._classify_interval(-20.0, -15.0) == "MATERIAL_CONFIRMED"
    assert m._classify_interval(15.0, 20.0) == "MATERIAL_CONFIRMED"
    assert m._classify_interval(-9.0, -1.0) == "SMALL_CONFIRMED"
    assert m._classify_interval(-20.0, -5.0) == "DIRECTION_CONFIRMED"
    assert m._classify_interval(-0.2, -0.05) == "DIRECTION_CONFIRMED"


def _arm(quote, payoff, lo, hi, reprice_lo=None, reprice_hi=None):
    return {
        "date": "2021-01-01", "block": 2, "split": "fit", "agent": "ESS9",
        "quote": quote, "payoff_observed_cny": payoff,
        "min": {"bound_value": lo, "certified": True, "feasible": True},
        "max": {"bound_value": hi, "certified": True, "feasible": True},
        "reprice_min": None if reprice_lo is None else {"profit_cny": reprice_lo},
        "reprice_max": None if reprice_hi is None else {"profit_cny": reprice_hi},
    }


def test_pair_gap_sign_matches_the_lower_and_higher_quote():
    ref = _arm(375.0, 100.0, 90.0, 110.0)
    low = _arm(325.0, 90.0, 80.0, 100.0)
    row = m._pair(low, ref, "X", "Y")
    assert row["pair"] == "325_vs_375"
    assert row["gap_observed_cny"] == 10.0
    assert row["gap_lo_cny"] == -10.0
    assert row["gap_hi_cny"] == 30.0
    high = _arm(484.0, 120.0, 110.0, 130.0)
    row = m._pair(high, ref, "X", "Y")
    assert row["pair"] == "375_vs_484"
    assert row["gap_observed_cny"] == 20.0
    assert row["gap_lo_cny"] == 0.0
    assert row["gap_hi_cny"] == 40.0


def test_pair_repriced_sensitivity_widens_but_stays_uncertain():
    ref = _arm(375.0, 100.0, 90.0, 110.0, reprice_lo=85.0, reprice_hi=115.0)
    low = _arm(325.0, 90.0, 80.0, 100.0, reprice_lo=70.0, reprice_hi=105.0)
    row = m._pair(low, ref, "X", "Y")
    assert row["gap_lo_repriced_cny"] == -20.0
    assert row["gap_hi_repriced_cny"] == 45.0
    assert row["bound_class_repriced"] == "UNCERTAIN_LABEL"


def test_pair_fixed_reference_holds_the_reference_at_its_observed_payoff():
    ref = _arm(375.0, 100.0, 90.0, 110.0)
    low = _arm(325.0, 90.0, 80.0, 100.0)
    row = m._pair(low, ref, "X", "Y")
    assert row["gap_lo_fixed_ref_cny"] == 0.0
    assert row["gap_hi_fixed_ref_cny"] == 20.0
    assert row["bound_class_fixed_ref"] == "UNCERTAIN_LABEL"
    high = _arm(484.0, 120.0, 110.0, 130.0)
    row = m._pair(high, ref, "X", "Y")
    assert row["gap_lo_fixed_ref_cny"] == 10.0
    assert row["gap_hi_fixed_ref_cny"] == 30.0
    assert row["bound_class_fixed_ref"] == "SMALL_CONFIRMED"


def test_sens_range_returns_none_without_a_bound():
    arm = _arm(375.0, 100.0, 90.0, 110.0)
    arm["min"] = None
    assert m._sens_range(arm) == (None, None)
