"""The v8 window's pricing acceptance and its fixed-375 reference arm."""

import types

import numpy as np
import pytest

import rl_da_env_v8
from da_quote_map_v8 import DENSE_BOX_HIGH
from local_da_days import load_pair
from rl_da_env import EpisodeClearingError
from rl_da_env_v8 import (LocalDABiddingEnvV8, REFERENCE_FAILURE,
                          price_acceptance)
from rl_spec_v8 import REWARD_REFERENCE_QUOTE

PAIR = "2021-06-04"
TRUTHFUL = np.array([0., 0.4, 0., 0.4])


def dispatch(objective):
    return {"clearing_objective": objective}


def pricing(objective, *, optimal=False, solution_count=1, prices=True):
    out = {"clearing_objective": objective, "optimal": optimal,
           "solver_status": 3 if optimal else 8,
           "solution_count": solution_count}
    if prices:
        out["lmp_cny_mwh"] = np.zeros((1, 33))
    return out


def test_the_objective_exactly_at_the_tolerance_is_accepted():
    # objective 1000 -> tolerance max(0.01, 1000*1e-6) = 0.01
    verdict = price_acceptance(dispatch(1000.), pricing(1000.01),
                               gap_solved=False, gap_tolerance=0.0)
    assert verdict["accept"] is True
    assert verdict["objective_delta"] == pytest.approx(0.01)


def test_the_objective_just_outside_the_tolerance_is_refused():
    verdict = price_acceptance(dispatch(1000.), pricing(1000.010001),
                               gap_solved=False, gap_tolerance=0.0)
    assert verdict["accept"] is False
    assert verdict["reason"] == "OBJECTIVE_MISMATCH"


def test_a_solve_without_a_price_vector_is_refused():
    verdict = price_acceptance(dispatch(1000.), pricing(1000., prices=False),
                               gap_solved=False, gap_tolerance=0.0)
    assert verdict["accept"] is False
    assert verdict["reason"] == "NO_PRICE_VECTOR"


def test_a_solve_without_a_solution_is_refused():
    verdict = price_acceptance(
        dispatch(1000.), pricing(1000., solution_count=0),
        gap_solved=False, gap_tolerance=0.0)
    assert verdict["accept"] is False
    assert verdict["reason"] == "NO_SOLUTION"


def test_the_gap_tolerance_widens_the_objective_bound_only_when_used():
    # objective 1e4 -> tolerance 0.01 unsigned, 100 signed at gap 0.01
    loose = price_acceptance(dispatch(1e4), pricing(1e4 + 50.),
                             gap_solved=True, gap_tolerance=0.01)
    strict = price_acceptance(dispatch(1e4), pricing(1e4 + 50.),
                              gap_solved=False, gap_tolerance=0.01)
    assert loose["accept"] is True
    assert strict["accept"] is False


def fake_window(**overrides):
    result = {
        "failure": None, "gap_solved": False, "price_retried": False,
        "price_accepted_suboptimal": False, "price_status": "OPTIMAL",
        "dispatch": dispatch(0.0),
        "pricing": pricing(0.0, optimal=True),
        "directions": {"u": np.array([0.])},
        "idle": {"u": np.array([True])},
    }
    result.update(overrides)
    return result


def install_window(monkeypatch, result):
    """Fake the window solve and skip certification, which has its own tests."""
    monkeypatch.setattr(rl_da_env_v8, "clear_window",
                        lambda day, **kw: dict(result))
    monkeypatch.setattr(rl_da_env_v8, "_certify_window",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr(rl_da_env_v8, "physical_audit",
                        lambda day, pricing: {"passed": True})
    monkeypatch.setattr(rl_da_env_v8, "ac_replay",
                        lambda day, pricing: {"passed": True})


def test_a_suboptimal_price_inside_the_tolerance_is_accepted_and_recorded(
        monkeypatch):
    install_window(monkeypatch, fake_window(
        failure="PRICE_SOLVE_FAILED", price_status=None,
        dispatch=dispatch(1000.),
        pricing={**pricing(1000.005),
                 "charge": {"u": np.zeros(1)},
                 "discharge": {"u": np.zeros(1)}}))
    out = rl_da_env_v8.clear_window_v8({}, gap_tolerance=0.0)
    assert out["failure"] is None
    assert out["price_status"] == "SUBOPTIMAL"
    assert out["price_accepted_suboptimal"] is True
    assert out["price_solver_status"] == 8


def test_a_suboptimal_price_outside_the_tolerance_still_fails(monkeypatch):
    install_window(monkeypatch, fake_window(
        failure="PRICE_SOLVE_FAILED", price_status=None,
        dispatch=dispatch(1000.),
        pricing={**pricing(1001.),
                 "charge": {"u": np.zeros(1)},
                 "discharge": {"u": np.zeros(1)}}))
    out = rl_da_env_v8.clear_window_v8({}, gap_tolerance=0.0)
    assert out["failure"] == "PRICE_SOLVE_FAILED"
    assert out["price_accepted_suboptimal"] is False
    assert out["price_reject_reason"] == "OBJECTIVE_MISMATCH"


def test_a_non_pricing_failure_is_left_alone(monkeypatch):
    install_window(monkeypatch, fake_window(failure="CLEAR_UNPROVEN"))
    out = rl_da_env_v8.clear_window_v8({}, gap_tolerance=0.0)
    assert out["failure"] == "CLEAR_UNPROVEN"
    assert out["price_accepted_suboptimal"] is False


def honest_clear(day, **kw):
    """One fabricated cleared window for both the policy and reference clears."""
    names = ["ESS9", "ESS14", "ESS17", "ESS27"]
    periods = 20
    return {
        "failure": None, "gap_solved": False, "price_retried": False,
        "price_accepted_suboptimal": False, "price_status": "OPTIMAL",
        "direction_unstable": False,
        "directions": {nm: np.zeros(periods) for nm in names},
        "idle": {nm: np.ones(periods, dtype=bool) for nm in names},
        "dispatch": {
            "clearing_objective": 0.0,
            "energy": {nm: np.full(periods + 1, 0.8) for nm in names},
            "charge": {nm: np.zeros(periods) for nm in names},
            "discharge": {nm: np.zeros(periods) for nm in names},
        },
        "pricing": {**pricing(0.0, optimal=True),
                    "lmp_cny_mwh": np.full((periods, 33), 300.),
                    "charge": {nm: np.zeros(periods) for nm in names},
                    "discharge": {nm: np.zeros(periods) for nm in names},
                    "energy": {nm: np.full(periods + 1, 0.8)
                               for nm in names},
                    "generation": {}, "pcc_mw": np.zeros(periods)},
    }


def test_the_reference_arm_posts_375_on_every_unit(monkeypatch):
    seen = []

    def window(pair, start, end, *, soc, quotes):
        seen.append({nm: np.array(q, dtype=float)
                     for nm, q in quotes.items()})
        return types.SimpleNamespace(quotes=quotes, generators=(), storage=())

    monkeypatch.setattr(rl_da_env_v8, "window_day_v8", window)
    monkeypatch.setattr(rl_da_env_v8, "clear_window_v8", honest_clear)
    monkeypatch.setattr(rl_da_env_v8, "carried_soc",
                        lambda energy, agent: 0.5)
    monkeypatch.setattr(
        rl_da_env_v8, "block_payoffs",
        lambda *a, **k: {nm: {"economic_payoff_cny": 0.0, "charge_mwh": 0.0,
                              "discharge_mwh": 0.0, "degradation_cny": 0.0}
                         for nm in ("ESS9", "ESS14", "ESS17", "ESS27")})
    env = LocalDABiddingEnvV8()
    env.reset(load_pair(PAIR))
    actions = {nm: TRUTHFUL.copy() for nm in env.agent_names}
    _, _, _, info = env.step(actions)

    policy_quotes, reference_quotes = seen[0], seen[1]
    assert all(np.array_equal(q, TRUTHFUL) for q in policy_quotes.values())
    assert all(np.array_equal(q, np.array(REWARD_REFERENCE_QUOTE))
               for q in reference_quotes.values())
    assert info["reference_quote"] == list(REWARD_REFERENCE_QUOTE)
    assert set(info["reference_payoff"]) == set(env.agent_names)
    # The reward is not the reported KPI.
    assert "pi_ai" not in info


def test_the_action_spec_is_the_dense_v8_box():
    env = LocalDABiddingEnvV8()
    assert env.action_spec.name == "storage_quote_v8"
    assert tuple(env.action_spec.bounds[n][1]
                 for n in env.action_spec.action_names) == pytest.approx(
                     DENSE_BOX_HIGH)
    assert env.obs_spec.name == "v7_12d"


def test_a_failed_reference_clear_is_its_own_failure(monkeypatch):
    calls = []

    def clear(day, **kw):
        calls.append(day)
        if len(calls) == 1:
            return honest_clear(day)
        return {**honest_clear(day), "failure": "CLEAR_UNPROVEN"}

    monkeypatch.setattr(rl_da_env_v8, "window_day_v8",
                        lambda *a, **k: types.SimpleNamespace(
                            quotes={}, generators=(), storage=()))
    monkeypatch.setattr(rl_da_env_v8, "clear_window_v8", clear)
    env = LocalDABiddingEnvV8()
    env.reset(load_pair(PAIR))
    with pytest.raises(EpisodeClearingError) as caught:
        env.step({nm: TRUTHFUL.copy() for nm in env.agent_names})
    assert caught.value.failure_code == REFERENCE_FAILURE
