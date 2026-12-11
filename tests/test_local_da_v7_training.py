"""The v7 training entry's selection, budget and record rules."""

import math

import pytest

import train_local_da_v7 as t


def test_a_round_that_aborts_is_charged_for_the_day_and_not_excused_by_it():
    # Measured on the minimal run: round 2 cleared every day at -417.41, round
    # 3 cleared seven of eight at +59.38 and aborted the eighth. Comparing the
    # abort counts first selected round 2. Charging the aborted day at the
    # round's own worst cleared delta keeps round 3 ahead.
    clean = {"aborted_days": 0, "mean_fleet_delta": -417.41,
             "worst_case_mean_fleet_delta": -454.32}
    aborted = {"aborted_days": 1, "mean_fleet_delta": 59.38,
               "worst_case_mean_fleet_delta": 49.60}
    assert t.selection_key(aborted) < t.selection_key(clean)


def test_an_aborted_day_enters_the_block_score_at_the_worst_cleared_delta():
    # Two cleared days of +40 and -10 with one abort over a three-day block:
    # (40 - 10 + (-10)) / 3, below the cleared-day mean of 15.
    assert t.worst_case_mean([40.0, -10.0], 1, 3) == pytest.approx(20.0 / 3)
    assert t.worst_case_mean([40.0, -10.0], 0, 2) == pytest.approx(15.0)
    assert t.worst_case_mean([], 2, 2) == -math.inf


def test_an_unscored_round_ranks_below_every_scored_one():
    # The manifest default and a record read back from disk both carry a
    # non-finite score; neither may crash the comparison.
    assert t.selection_key({"aborted_days": None, "value": None}) > \
        t.selection_key({"aborted_days": 0, "mean_fleet_delta": -50.0})
    assert t.selection_key({"aborted_days": math.inf, "value": -math.inf}) > \
        t.selection_key({"aborted_days": 0, "mean_fleet_delta": -50.0})


def test_the_run_best_is_selected_by_the_same_key_as_the_streak():
    # The best round is the one with the highest block score even when it
    # aborted a day, and the streak counts the rounds after it.
    evaluations = [
        {"aborted_days": 1, "mean_fleet_delta": 50.0,
         "worst_case_mean_fleet_delta": 40.0},
        {"aborted_days": 0, "mean_fleet_delta": 10.0,
         "worst_case_mean_fleet_delta": 10.0},
        {"aborted_days": 0, "mean_fleet_delta": 5.0,
         "worst_case_mean_fleet_delta": 5.0},
    ]
    assert t.no_improvement_streak(evaluations) == 2


def test_the_budget_refuses_fewer_exposures_than_rounds():
    assert "min_rounds must be at least 1" in t.budget_problems(0, 15, 15)
    assert "exposures must be at least min_rounds" in t.budget_problems(
        10, 15, 9)
    assert "rounds must satisfy min_rounds <= exposures <= max_rounds" in \
        t.budget_problems(10, 5, 5)
    assert t.budget_problems(10, 15, 15) == []


def test_a_resume_refuses_a_changed_environment():
    saved = {"early_stop_patience": 2, "min_rounds": 10, "max_rounds": 15,
             "exposures": 15, "max_episodes": 1350,
             "env": {"seconds": 300.0}}
    checks = t.resume_rule_checks(saved, 2, 10, 15, 15, 1350, 300.0)
    assert all(checks.values())
    changed = t.resume_rule_checks(saved, 2, 10, 15, 15, 1350, 120.0)
    assert changed["seconds"] is False
    assert changed["min_rounds"] is True


def test_a_non_finite_record_is_written_as_null(tmp_path):
    path = tmp_path / "record.json"
    t.write_json(path, {"value": -math.inf, "days": [math.nan, 1.0]})
    text = path.read_text(encoding="utf-8")
    assert "Infinity" not in text and "NaN" not in text
    assert '"value": null' in text
