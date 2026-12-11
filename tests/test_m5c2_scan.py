"""The one-dimensional scan is a grid and a summary before it is a result."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reports" / "v8"
                          / "prototype"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                          / "reports" / "market_mechanism_audit"
                          / "M2_current_mechanism_diagnosis_2026-11-25"
                          / "prototype"))

import m5c2_scan as scan  # noqa: E402
import m5c_objective as objective  # noqa: E402


def test_the_grid_is_the_declared_one():
    levels = scan.levels()
    assert len(levels) == 27
    assert levels[0] == 0.0 and levels[-1] == 1500.0
    assert {400.0, 900.0, 1200.0, 1499.0, 1500.0} <= set(levels)
    assert list(levels) == sorted(levels)


def test_only_the_discharge_ask_moves():
    assert scan.scan_quote(400.0) == [0.0, 0.4, 400.0, 0.4]
    assert scan.scan_quote(1500.0)[:2] == [0.0, 0.4]
    assert scan.scan_quote(1500.0)[3] == 0.4


def cleared(unit, theta, day, payoff):
    return {"unit": unit, "theta": float(theta), "day": day, "status": "cleared",
            "payoff_cny": payoff, "traded_mwh": {"charge": 0.0, "discharge": 0.0},
            "declared_mwh": {"charge": 0.0, "discharge": 0.0},
            "fill_rate": {"charge": None, "discharge": None},
            "soc_start": 0.5, "soc_end": 0.5, "degradation_cny": 0.0,
            "gap_blocks": 0}


def test_the_best_level_and_the_truthful_delta_come_from_the_same_rows():
    date = scan.DATES[0]
    records = [cleared("ESS17", 0.0, date, 10.0), cleared("ESS17", 400.0, date, 40.0),
               {"unit": "ESS17", "theta": 1500.0, "day": date,
                "status": "failed", "failure": "PRICE_SOLVE_FAILED block 17"}]
    summary = scan.summarize(records, {})["units"]["ESS17"]["days"][date]
    assert summary["best"]["theta"] == 400.0
    assert summary["truthful"]["theta"] == 0.0
    assert summary["control_400"]["delta_vs_truthful_cny"] == pytest.approx(30.0)
    assert summary["failures"] == ["PRICE_SOLVE_FAILED block 17"]


def test_a_level_that_failed_one_day_has_no_three_day_mean():
    records = [cleared("ESS17", 400.0, date, 20.0) for date in scan.DATES]
    records[1] = {"unit": "ESS17", "theta": 400.0, "day": scan.DATES[1],
                  "status": "failed", "failure": "CLEAR_INFEASIBLE block 3"}
    summary = scan.summarize(records, {})["units"]["ESS17"]
    curve = {row["theta"]: row for row in summary["mean_curve"]}
    assert curve[400.0]["value"] is None
    assert curve[400.0]["cleared_days"] == 2


@pytest.mark.slow
def test_the_400_control_reproduces_the_recorded_day_payoff():
    """2021-12-04, ESS17 at the 400 control: the M5-C record's 255.29 CNY."""
    low, high = objective.quote_bounds("ESS17")
    record = objective.day_record("2021-12-04", "ESS17",
                                  np.array([0.0, 0.4, 400.0, 0.4]), low, high)
    assert record["status"] == "cleared"
    assert record["payoff_cny"] == pytest.approx(255.287, abs=0.1)
