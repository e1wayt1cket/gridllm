"""CEM and CMA-ES are optimizers before they are used to judge a market."""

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

import m5c_objective as objective  # noqa: E402
import m5c_optimizers as optimizers  # noqa: E402

LOW = np.array([0.0, 0.0])
HIGH = np.array([10.0, 10.0])
TARGET = np.array([3.0, 7.5])
INITIAL = np.array([5.0, 5.0])


def quadratic(points):
    """Negative squared distance: the optimizers maximize."""
    return -np.sum((np.asarray(points) - TARGET) ** 2, axis=1)


def test_cem_recovers_the_quadratic_optimum():
    result = optimizers.cem(quadratic, INITIAL, np.array([3.0, 3.0]), LOW, HIGH,
                            population=32, generations=30, seed=0)
    assert np.allclose(result["best_x"], TARGET, atol=0.05)
    assert result["best_value"] == pytest.approx(0.0, abs=1e-3)
    assert result["evaluations"] == 32 * 30


def test_cmaes_recovers_the_quadratic_optimum():
    result = optimizers.cmaes(quadratic, INITIAL, 3.0, LOW, HIGH,
                              population=32, generations=30, seed=0)
    assert np.allclose(result["best_x"], TARGET, atol=0.05)
    assert result["best_value"] == pytest.approx(0.0, abs=1e-3)


@pytest.mark.parametrize("optimizer", [optimizers.cem, optimizers.cmaes])
def test_neither_optimizer_leaves_the_box(optimizer):
    seen = []

    def record(points):
        points = np.atleast_2d(points)
        seen.append(points.copy())
        return quadratic(points)

    start = {"mean": INITIAL, "std": np.array([5.0, 5.0]), "sigma": 5.0}
    optimizer(record, start["mean"], start["std"] if optimizer is optimizers.cem
              else start["sigma"], LOW, HIGH, population=16, generations=5)
    points = np.vstack(seen)
    assert np.all(points >= LOW - 1e-12) and np.all(points <= HIGH + 1e-12)


@pytest.mark.parametrize("optimizer", [optimizers.cem, optimizers.cmaes])
def test_one_seed_reproduces_the_same_run(optimizer):
    kwargs = dict(population=16, generations=6, seed=3)
    first = optimizer(quadratic, INITIAL,
                      np.array([3.0, 3.0]) if optimizer is optimizers.cem else 3.0,
                      LOW, HIGH, **kwargs)
    second = optimizer(quadratic, INITIAL,
                       np.array([3.0, 3.0]) if optimizer is optimizers.cem else 3.0,
                       LOW, HIGH, **kwargs)
    assert np.array_equal(first["best_x"], second["best_x"])
    assert first["best_value"] == second["best_value"]


def test_a_bound_optimum_is_reached_through_the_clipped_edge():
    """The quadratic's true maximum sits outside the box; the edge must win."""
    def outward(points):
        return np.sum(np.asarray(points), axis=1)

    result = optimizers.cem(outward, INITIAL, np.array([3.0, 3.0]), LOW, HIGH,
                            population=32, generations=25, seed=0)
    assert np.allclose(result["best_x"], HIGH, atol=0.05)


def test_a_quote_is_projected_into_the_declared_band_and_ordered():
    low, high = objective.quote_bounds("ESS17")
    corner = objective.to_quote(np.array([1500.0, 0.4, 2000.0, 0.4]), low, high)
    assert corner[0] <= 1499.0 and corner[2] <= 1500.0
    assert corner[2] > corner[0]
    unordered = objective.to_quote(np.array([600.0, 0.4, 300.0, 0.4]), low, high)
    assert unordered[2] > unordered[0]
    negative = objective.to_quote(np.array([-5.0, 9.0, -1.0, -9.0]), low, high)
    assert negative[0] == 0.0 and negative[2] == 0.0
    assert negative[1] == 0.4 and negative[3] == 0.0


def test_a_candidate_that_fails_one_day_is_ranked_below_a_cleared_one(monkeypatch):
    """A mean over the days that cleared would rank a broken quote by one day."""
    def fake_day(date, unit, x, low, high):
        if date == "bad":
            return {"status": "failed", "day": date,
                    "failure": "PRICE_SOLVE_FAILED block 17"}
        return {"status": "cleared", "day": date, "payoff_cny": 10.0}

    monkeypatch.setattr(objective, "day_record", fake_day)
    low, high = objective.quote_bounds("ESS17")
    assert objective.evaluate(np.zeros(4), "ESS17", ["good"], low,
                              high)["value"] == 10.0
    only_bad = objective.evaluate(np.zeros(4), "ESS17", ["good", "bad"], low, high)
    assert only_bad["value"] == -1e6
    assert only_bad["status"] == "partial"


@pytest.mark.slow
def test_the_truthful_quote_reproduces_the_recorded_day_payoff():
    """2021-12-04, ESS17 at the truthful vector: the M4 record's 144.9 CNY."""
    low, high = objective.quote_bounds("ESS17")
    record = objective.day_record("2021-12-04", "ESS17",
                                  np.array([0.0, 0.4, 0.0, 0.4]), low, high)
    assert record["status"] == "cleared"
    assert record["payoff_cny"] == pytest.approx(144.9, abs=0.1)
    assert record["gap_blocks"] >= 0
