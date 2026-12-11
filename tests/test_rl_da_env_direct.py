"""The direct environment clears the policy window once and drops the reference."""

import types

import numpy as np
import pytest

import rl_da_env_direct
from local_da_days import load_pair
from rl_da_env import EpisodeClearingError
from rl_da_env_direct import LocalDABiddingEnvDirect

PAIR = "2021-06-04"
NAMES = ("ESS9", "ESS14", "ESS17", "ESS27")
PERIODS = 20


def honest_clear(day, **kw):
    names = list(NAMES)
    return {
        "failure": None, "gap_solved": False, "price_retried": False,
        "price_accepted_suboptimal": False, "price_status": "OPTIMAL",
        "direction_unstable": False,
        "directions": {nm: np.zeros(PERIODS) for nm in names},
        "idle": {nm: np.ones(PERIODS, dtype=bool) for nm in names},
        "dispatch": {
            "clearing_objective": 0.0,
            "energy": {nm: np.full(PERIODS + 1, 0.8) for nm in names},
            "charge": {nm: np.zeros(PERIODS) for nm in names},
            "discharge": {nm: np.zeros(PERIODS) for nm in names},
        },
        "pricing": {"clearing_objective": 0.0, "optimal": True,
                    "solver_status": 3, "solution_count": 1,
                    "lmp_cny_mwh": np.full((PERIODS, 33), 300.),
                    "charge": {nm: np.zeros(PERIODS) for nm in names},
                    "discharge": {nm: np.zeros(PERIODS) for nm in names},
                    "generation": {}, "pcc_mw": np.zeros(PERIODS)},
    }


def _install(monkeypatch):
    calls = []

    def clear(day, **kw):
        calls.append(day)
        return honest_clear(day)

    monkeypatch.setattr(rl_da_env_direct, "window_day_v8",
                        lambda *a, **k: types.SimpleNamespace(
                            quotes=k["quotes"], generators=(), storage=()))
    monkeypatch.setattr(rl_da_env_direct, "clear_window_v8", clear)
    monkeypatch.setattr(rl_da_env_direct, "carried_soc",
                        lambda energy, agent: 0.5)
    monkeypatch.setattr(
        rl_da_env_direct, "block_payoffs",
        lambda *a, **k: {nm: {"economic_payoff_cny": 0.0, "charge_mwh": 0.0,
                              "discharge_mwh": 0.0, "degradation_cny": 0.0}
                         for nm in NAMES})
    env = LocalDABiddingEnvDirect()
    env.reset(load_pair(PAIR))
    return env, calls


def test_a_block_clears_once_and_reports_no_reference(monkeypatch):
    env, calls = _install(monkeypatch)
    actions = {nm: np.array([0.0, 0.4, 0.0, 0.4]) for nm in NAMES}
    _, _, _, info = env.step(actions)
    assert len(calls) == 1
    assert "baseline_payoff" not in info
    assert "reference_payoff" not in info
    assert "reference_quote" not in info


def test_the_declared_band_is_executed(monkeypatch):
    env, _ = _install(monkeypatch)
    actions = {nm: np.array([1200.0, 0.4, 900.0, 0.4]) for nm in NAMES}
    env.step(actions)
    for nm in NAMES:
        filed = env._prev_block_actions[nm]
        assert filed["charge_price"].max() == 1200.0
        assert filed["discharge_price"].max() == 900.0


def test_a_quote_past_the_band_edge_is_projected_to_it(monkeypatch):
    env, _ = _install(monkeypatch)
    actions = {nm: np.array([5000.0, 0.9, 5000.0, 0.9]) for nm in NAMES}
    env.step(actions)
    for nm in NAMES:
        filed = env._prev_block_actions[nm]
        assert filed["charge_price"].max() == 1500.0
        assert filed["discharge_price"].max() == 1500.0
        assert filed["charge_quantity"].max() == 0.4
        assert filed["discharge_quantity"].max() == 0.4


def test_a_wrong_action_shape_is_refused(monkeypatch):
    env, _ = _install(monkeypatch)
    actions = {nm: np.zeros(3) for nm in NAMES}
    with pytest.raises(ValueError):
        env.step(actions)


@pytest.mark.parametrize("code", ["PHYSICAL_AUDIT_FAILED", "AC_REPLAY_FAILED",
                                  "PRICE_UNQUALIFIED_MAGNITUDE",
                                  "CLEAR_INFEASIBLE"])
def test_a_refused_window_raises_before_any_reward(monkeypatch, code):
    env, _ = _install(monkeypatch)
    monkeypatch.setattr(rl_da_env_direct, "clear_window_v8",
                        lambda day, **kw: {"failure": code})
    actions = {nm: np.array([0.0, 0.4, 0.0, 0.4]) for nm in NAMES}
    with pytest.raises(EpisodeClearingError) as caught:
        env.step(actions)
    assert caught.value.failure_code == code
    assert env.day_settlement is None


def _real_ledger_clear(day, **kw):
    """A fabricated award priced at 300, through the real settlement ledger."""
    periods = len(day.external_price_cny_mwh)
    names = [unit.name for unit in day.storage]
    return {
        "failure": None, "gap_solved": False, "price_retried": False,
        "price_accepted_suboptimal": False, "price_status": "OPTIMAL",
        "direction_unstable": False,
        "directions": {nm: np.zeros(periods) for nm in names},
        "idle": {nm: np.ones(periods, dtype=bool) for nm in names},
        "dispatch": {
            "clearing_objective": 0.0,
            "energy": {nm: np.concatenate([[0.8], np.full(periods, 0.9)])
                       for nm in names},
            "charge": {nm: np.full(periods, 0.1) for nm in names},
            "discharge": {nm: np.full(periods, 0.1) for nm in names},
        },
        "pricing": {"clearing_objective": 0.0, "optimal": True,
                    "solver_status": 3, "solution_count": 1,
                    "lmp_cny_mwh": np.full((periods, 33), 300.),
                    "charge": {nm: np.full(periods, 0.1) for nm in names},
                    "discharge": {nm: np.full(periods, 0.1) for nm in names},
                    "energy": {nm: np.concatenate([[0.8],
                                                   np.full(periods, 0.9)])
                               for nm in names},
                    "generation": {g.name: np.zeros(periods)
                                   for g in day.generators},
                    "pcc_mw": np.zeros(periods)},
    }


def test_the_day_payoff_is_the_settlement_ledger_and_inventory_is_added_once(
        monkeypatch):
    monkeypatch.setattr(rl_da_env_direct, "PROBE_BLOCK", -1)
    monkeypatch.setattr(rl_da_env_direct, "clear_window_v8", _real_ledger_clear)
    env = LocalDABiddingEnvDirect()
    env.reset(load_pair(PAIR))
    actions = {nm: np.array([0.0, 0.4, 0.0, 0.4]) for nm in NAMES}
    for _ in range(24):
        env.step(actions)
    # 24 blocks: 4 committed periods at dt=0.25, charge = discharge = 0.1 MW,
    # settlement price 300, wear 100. Each block pays -20; the stock ends
    # 0.1 MWh above the day-start 0.8 and is valued once, on the last block.
    ledger = env.day_settlement
    assert ledger is not None
    for nm in NAMES:
        assert all(block[nm]["inventory_value_cny"] == 0.0
                   for block in env.block_settlement[:-1])
        inventory = float(ledger["units"][nm]["inventory_value_cny"])
        assert inventory == pytest.approx(
            (0.9 - 0.8) * float(env.pair["external_price"][-1]))
        assert ledger["units"][nm]["economic_payoff_cny"] == pytest.approx(
            -480.0 + inventory, abs=1e-6)
        assert sum(block[nm]["economic_payoff_cny"]
                   for block in env.block_settlement) == pytest.approx(
            ledger["units"][nm]["economic_payoff_cny"], abs=1e-6)
