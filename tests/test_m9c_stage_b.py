"""Fast checks for the M9-C Stage B input gates and coverage helpers (no Gurobi)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import audit_m9c_stage_b as m  # noqa: E402


def test_input_states_are_the_frozen_126():
    states, split = m.load_states()
    assert len(states) == 126
    assert len({state["date"] for state in states}) == 18
    assert sorted({state["block"] for state in states}) == list(m.BLOCKS)
    counts = {"fit": 0, "select": 0, "holdout": 0}
    for state in states:
        counts[state["split"]] += 1
        assert len(state["rows"]) == 12
        assert len(state["soc"]) == 4
    assert counts == {"fit": 84, "select": 14, "holdout": 28}
    assert len(states) * 4 * 2 == 1008
    assert {name: len(split[name]) for name in m.SPLITS} == {
        "fit": 12, "select": 2, "holdout": 4}


def test_pair_interval_follows_the_quote_direction():
    assert m.pair_interval(10.0, 12.0, 5.0, 7.0, 325.0) == (3.0, 7.0)
    assert m.pair_interval(10.0, 12.0, 13.0, 15.0, 484.0) == (1.0, 5.0)


def test_four_class_rollup():
    assert m.four_class("MATERIAL_CONFIRMED") == "MATERIAL"
    assert m.four_class("DIRECTION_CONFIRMED") == "DIRECTION"
    assert m.four_class("SMALL_CONFIRMED") == "DIRECTION"
    assert m.four_class("ZERO_CONFIRMED") == "ZERO"
    assert m.four_class("UNCERTAIN_LABEL") == "UNIDENTIFIABLE"
    assert m.four_class("") is None


def _row(cls, *, valid=True, certified=True, split="fit", agent="ESS9",
         pair="325_vs_375", block=2, lo=1.0, hi=2.0, reason=""):
    labels = {"MATERIAL": "MATERIAL_CONFIRMED", "DIRECTION":
              "DIRECTION_CONFIRMED", "ZERO": "ZERO_CONFIRMED",
              "UNIDENTIFIABLE": "UNCERTAIN_LABEL"}
    return {
        "state_id": f"2021-01-01|{block}", "date": "2021-01-01",
        "block": block, "split": split, "agent": agent, "pair": pair,
        "endpoints_valid": valid, "endpoints_certified": valid and certified,
        "class_four": cls if valid else m.NO_VALID,
        "label_five": labels.get(cls, "") if valid else "",
        "gap_lo_cny": lo if valid else None,
        "gap_hi_cny": hi if valid else None,
        "width_cny": (hi - lo) if valid else None,
        "no_valid_reason": "" if valid else reason,
    }


def test_coverage_keeps_the_fixed_denominator_and_separates_no_bound():
    rows = [_row("MATERIAL"), _row("ZERO", certified=False),
            _row("UNIDENTIFIABLE", certified=False, lo=-1.0, hi=1.0),
            _row("", valid=False, reason="BOUND_INVALID")]
    stats = m._block_stats(rows)
    assert stats["attempted"] == 4
    assert stats["valid"] == 3
    assert stats["certified"] == 1
    assert stats["pairs_no_valid_bound"] == 1
    assert stats["valid_uncertified"] == 2
    assert stats["by_class_attempted"] == {
        "MATERIAL": 1, "DIRECTION": 0, "ZERO": 1,
        "UNIDENTIFIABLE": 1, m.NO_VALID: 1}
    assert stats["fraction_of_attempted"]["MATERIAL"] == 0.25
    assert stats["fraction_of_valid"]["MATERIAL"] == 1 / 3
    assert stats["by_label_valid"] == {
        "MATERIAL_CONFIRMED": 1, "ZERO_CONFIRMED": 1,
        "UNCERTAIN_LABEL": 1}


def test_direction_distribution_is_signed():
    rows = [_row("MATERIAL", lo=1.0, hi=2.0),
            _row("DIRECTION", lo=-3.0, hi=-2.0),
            _row("ZERO", lo=-0.05, hi=0.05)]
    stats = m._direction_stats(rows)
    assert stats["total"] == 2
    assert stats["positive"] == 1
    assert stats["negative"] == 1
    assert stats["undetermined"] == 0


def test_main_denominator_is_always_1008():
    rows = [_row("MATERIAL"), _row("ZERO"),
            _row("UNIDENTIFIABLE", lo=-1.0, hi=1.0),
            _row("", valid=False, reason="BOUND_INVALID")]
    cov = m.coverage(rows, {"claim": False})
    main = cov["main_denominator_1008"]
    assert main["denominator"] == 1008
    assert main["counts"][m.NO_VALID] == 1
    assert main["counts"]["UNCLASSIFIED_NOT_ATTEMPTED"] == 1004
    assert abs(sum(main["fractions"].values()) - 1.0) < 1e-12


def test_expected_ledger_closes_at_4788():
    ledger = m.expected_ledger()
    assert ledger["bounds"]["total"] == 3024
    assert ledger["awarded_clears"]["total"] == 1134
    assert ledger["non_bound_total"] == 1764
    assert (ledger["bounds"]["total"] + ledger["non_bound_total"]
            == ledger["grand_total"] == 4788)
