"""Fast checks for the M9-C Stage A cap and pair helpers (no Gurobi)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import audit_m9c_stage_a as m  # noqa: E402


def test_cap_v2_branches_and_the_negative_tightening():
    assert m.cap_cny(0.0, "v2") == 0.001
    assert m.cap_cny(100.0, "v1") == 101.0
    assert abs(m.cap_cny(100.0, "v2") - 100.0 / 0.99) < 1e-12
    assert m.cap_cny(-100.0, "v1") == -99.0
    assert abs(m.cap_cny(-100.0, "v2") - (-100.0 / 1.01)) < 1e-12
    # A smaller upper bound on a negative target is tighter, not missing.
    assert m.cap_cny(-100.0, "v2") < m.cap_cny(-100.0, "v1")
    # The absolute path takes over below the crossover.
    assert m.cap_cny(0.05, "v2") == 0.05 + m.EPS
    assert m.cap_cny(-0.05, "v2") == -0.05 + m.EPS


def test_branch_rows_keep_each_path_inside_the_union():
    for row in m.branch_rows():
        assert row["award_inside"]
        assert row["abs_inside"]
        if row["cap_rel_cny"] is not None:
            assert row["rel_inside"]
        assert row["cap_diff_cny"] == row["cap_v2_cny"] - row["cap_v1_cny"]


def _arm(quote, a0, payoff, lo, hi, valid=True, certified=True):
    return {
        "date": "2021-01-01", "block": 2, "split": "fit", "agent": "ESS9",
        "quote": float(quote), "payoff_observed_cny": payoff,
        "clearing_objective_cny": a0,
        "min": {"bound_value": lo, "feasible": True,
                "bound_valid": valid, "certified": certified},
        "max": {"bound_value": hi, "feasible": True,
                "bound_valid": valid, "certified": certified},
    }


def test_pair_row_signs_the_observed_gap_by_quote_side():
    ref = _arm(375.0, 100.0, 100.0, 90.0, 110.0)
    low = _arm(325.0, 90.0, 90.0, 80.0, 100.0)
    row = m._pair_row(low, ref, low, ref)
    assert row["gap_observed_cny"] == 10.0
    assert row["gap_lo_v2_cny"] == -10.0
    assert row["gap_hi_v2_cny"] == 30.0
    high = _arm(484.0, 120.0, 120.0, 110.0, 130.0)
    row = m._pair_row(high, ref, high, ref)
    assert row["gap_observed_cny"] == 20.0
    assert row["gap_lo_v2_cny"] == 0.0
    assert row["endpoints_valid"]
