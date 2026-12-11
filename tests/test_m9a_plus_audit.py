"""Fast checks for the M9-A+ solver-precision helpers (no Gurobi, no clear)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import audit_solver_precision_m9a_plus as m  # noqa: E402


def test_label_plus_certified_and_uncertain_layers():
    assert m.label_plus(0.0, True) == "ZERO_CONFIRMED"
    assert m.label_plus(0.0, False) == "UNCERTAIN_LABEL"
    assert m.label_plus(0.05, True) == "SMALL_CONFIRMED"
    assert m.label_plus(0.05, False) == "SMALL_UNCERTAIN"
    assert m.label_plus(0.2, True) == "MATERIAL_CONFIRMED"
    assert m.label_plus(-0.2, False) == "MATERIAL_UNCERTAIN"
    assert m.label_plus(None, True) == "MISSING"


def test_label_boundaries_use_the_frozen_bands():
    assert m.label_plus(m.TOLERANCE, True) == "ZERO_CONFIRMED"
    assert m.label_plus(m.TOLERANCE * 1.01, False) == "SMALL_UNCERTAIN"
    assert m.label_plus(m.FLOOR, True) == "MATERIAL_CONFIRMED"


def test_band_margin_distance_to_nearest_edge():
    assert m.band_margin_cny(0.0) == 0.1
    assert m.band_margin_cny(0.05) == 4.9
    assert m.band_margin_cny(0.2) == 10.0


def test_sum_optional_keeps_zero_and_propagates_none():
    assert m._sum_optional(0.0, 0.0) == 0.0
    assert m._sum_optional(1.5, None) is None


def test_arm_row_carries_its_target_class():
    row = m._arm_row(
        {"load_date": "2021-01-01"}, "fit", {"block": 2}, "ESS9", 325.0,
        {"payoffs": {"ESS9": 1000.0}}, {"result": {}}, 980.0)
    assert row["target"] == -0.2
    assert row["class_target_primary"] == "MATERIAL_NEGATIVE"


def _csv_pair(state, agent, lo, hi, lo_pay, hi_pay):
    return {"state_id": state, "agent": agent, "pair": f"{lo:g}_vs_{hi:g}",
            "date": "2021-01-01", "block": 2, "month": "2021-01",
            "split": "fit", "lo_quote": lo, "hi_quote": hi,
            "lo_payoff_cny": lo_pay, "hi_payoff_cny": hi_pay,
            "gap_cny": hi_pay - lo_pay, "lo_gap_solved": False,
            "hi_gap_solved": True, "lo_optimality_gap": 0.0,
            "hi_optimality_gap": 0.005, "lo_clearing_objective_cny": 1.0,
            "hi_clearing_objective_cny": 1.0, "lo_objective_bound_cny": 1.0,
            "hi_objective_bound_cny": 0.99, "lo_absolute_objective_gap_cny": 0.0,
            "hi_absolute_objective_gap_cny": 0.01,
            "lo_price_status": "OPTIMAL", "hi_price_status": "OPTIMAL"}


def test_arms_from_pairs_rebuilds_the_three_arms():
    rows = [_csv_pair("D|2", "ESS9", 325.0, 375.0, 1000.0, 1000.0),
            _csv_pair("D|2", "ESS9", 375.0, 484.0, 1000.0, 980.0),
            _csv_pair("D|2", "ESS9", 325.0, 484.0, 1000.0, 980.0)]
    by_quote = {a["quote"]: a for a in m._arms_from_pairs(rows)}
    assert set(by_quote) == {325.0, 375.0, 484.0}
    assert by_quote[375.0]["target"] == 0.0
    assert by_quote[325.0]["target"] == 0.0
    assert by_quote[484.0]["target"] == -0.2
    assert by_quote[484.0]["class_target_primary"] == "MATERIAL_NEGATIVE"
    assert by_quote[325.0]["gap_solved"] is False
    assert by_quote[484.0]["gap_solved"] is True


def test_attach_pair_with_375_matches_both_quote_legs():
    arms = [
        {"state_id": "D|2", "agent": "ESS9", "quote": 325.0},
        {"state_id": "D|2", "agent": "ESS9", "quote": 484.0},
        {"state_id": "D|2", "agent": "ESS9", "quote": 375.0},
    ]
    pairs = [
        {"state_id": "D|2", "agent": "ESS9", "pair": "325_vs_375",
         "pair_certified": True, "label_plus": "ZERO_CONFIRMED"},
        {"state_id": "D|2", "agent": "ESS9", "pair": "375_vs_484",
         "pair_certified": False, "label_plus": "UNCERTAIN_LABEL"},
    ]
    m._attach_pair_with_375(arms, pairs)
    assert arms[0]["pair_with_375_label"] == "ZERO_CONFIRMED"
    assert arms[1]["pair_with_375_label"] == "UNCERTAIN_LABEL"
    assert arms[2]["pair_with_375_certified"] is None


def _arm(state, quote, solved, target=0.0):
    return {"state_id": state, "agent": "ESS9", "quote": quote,
            "gap_solved": solved, "target": target,
            "class_target_primary": "EXACT_ZERO"}


def _pair(state, agent, pair, gap, certified, label, cls="EXACT_ZERO"):
    return {"state_id": state, "agent": agent, "pair": pair,
            "gap_reward": gap, "class_primary": cls,
            "pair_certified": certified, "label_plus": label,
            "lo_objective_bound_cny": 0.0, "hi_objective_bound_cny": 0.0}


def test_summarize_separates_confirmed_from_uncertain():
    arms = [_arm("A|2", q, False) for q in (325.0, 375.0, 484.0)]
    arms += [_arm("B|2", 375.0, False), _arm("B|2", 325.0, True),
             _arm("B|2", 484.0, False)]
    pairs = [
        _pair("A|2", "ESS9", "325_vs_375", 0.0, True, "ZERO_CONFIRMED"),
        _pair("A|2", "ESS9", "375_vs_484", 0.2, True, "MATERIAL_CONFIRMED",
              "MATERIAL_POSITIVE"),
        _pair("B|2", "ESS9", "325_vs_375", 0.0, False, "UNCERTAIN_LABEL"),
        _pair("B|2", "ESS14", "325_vs_375", -0.2, False,
              "MATERIAL_UNCERTAIN", "MATERIAL_NEGATIVE"),
    ]
    summary = m.summarize(arms, pairs, [], {"status": "TEST"})
    assert summary["strict_certified"]["arms_total"] == 5
    assert summary["strict_certified"]["off_reference_arms"] == 3
    assert summary["material"] == {
        "total": 2, "confirmed": 1, "uncertain": 1,
        "by_pair": {"325_vs_375": 1, "375_vs_484": 1}}
    direction = summary["direction_325_vs_375"]
    assert direction["pair_certified_rows"] == 1
    assert direction["pair_certified_nonzero_rows"] == 0
    assert direction["verdict"] == "NOT_TESTED_NO_CERTIFIED_NONZERO_PAIR"
    ess14 = summary["ess14_325_vs_375"]
    assert ess14["usable_states"] == 1
    assert ess14["sign_set"] == [-1]
    assert ess14["pair_certified"] == 0
    assert summary["delta_interval"]["objective_gap_recorded"] is True
