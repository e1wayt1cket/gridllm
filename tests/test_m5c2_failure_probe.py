"""The recorded PRICE_SOLVE_FAILED window is pinned by its own solve records."""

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

import m5c2_failure_probe as probe  # noqa: E402
from local_da_days import load_pair  # noqa: E402


def test_the_solve_record_keeps_scalars_and_drops_arrays():
    record = probe.plain({"optimal": True, "runtime_seconds": 1.5,
                          "charge": {"ESS17": np.zeros(4)},
                          "lmp_cny_mwh": np.zeros((2, 3)), "note": "x"})
    assert record == {"optimal": True, "runtime_seconds": 1.5, "note": "x"}


@pytest.mark.slow
def test_the_recorded_window_is_a_pricing_certification_failure(tmp_path):
    """Exact dispatch certifies, the direction-fixed price solve does not.

    The price vector is present and its objective is inside `clear_window`'s own
    tolerance, so the failure is the certification flag rather than an
    infeasible or economically inconsistent price.
    """
    pair = load_pair(probe.DAY)
    walked = probe.walk_to(pair, probe.quotes_for("ESS17", probe.FAILING),
                           probe.BLOCK)
    assert walked["blocks"][-1]["block"] == probe.BLOCK
    assert walked["blocks"][-1]["failure"] == "PRICE_SOLVE_FAILED"
    record = probe.inspect(walked["day"], "regression", tmp_path)
    assert record["classification"] == "PRICE_CERTIFICATION"
    assert record["exact"]["optimal"] is True
    assert record["pricing"]["optimal"] is False
    assert record["pricing"]["solution_count"] >= 1
    assert record["lmp_present"] is True
    assert abs(record["objective_diff"]) <= record["tolerance"]
    assert record["cone_residual"]["max_abs"] <= 1e-5


@pytest.mark.slow
def test_a_four_micro_mwh_change_clears_the_same_window():
    """0.3412 instead of 0.3413639677 clears block 17 at the same SOC."""
    pair = load_pair(probe.DAY)
    quote = probe.FAILING.copy()
    quote[1] = 0.3412
    walked = probe.walk_to(pair, probe.quotes_for("ESS17", quote), probe.BLOCK)
    assert walked["blocks"][-1]["block"] == probe.BLOCK
    assert walked["blocks"][-1]["failure"] is None
