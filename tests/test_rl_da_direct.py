"""Direct MATD3 rewards the settled payoff and nothing else."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import rl_da_direct
from da_quote_map_v8 import DENSE_BOX_HIGH, LEGAL_CEILING
from rl_da_direct import DAV8DirectExperimentConfig, DirectMATD3Trainer
from rl_spec_direct import ACTION_STORAGE_QUOTE_DIRECT

HEX64 = "0" * 64
NAMES = ("ESS9", "ESS14", "ESS17", "ESS27")
BLOCKS = 24


class _FakeEnv:
    """A day of constant observations and caller-supplied payoffs.

    It projects every price onto `[0, price_cap]`, so a test can tell the
    actor's raw quote from the one the market executed.
    """

    T = 96

    def __init__(self, payoff_by_block, *, price_cap=LEGAL_CEILING,
                 settlement_shift=0.0):
        self.rl_agents = [SimpleNamespace(name=nm) for nm in NAMES]
        self.action_spec = ACTION_STORAGE_QUOTE_DIRECT
        self.obs_dim = 12
        self.payoff_by_block = payoff_by_block
        self.price_cap = float(price_cap)
        self.settlement_shift = float(settlement_shift)
        self.block = 0
        self.prev_soc = {nm: 0.5 for nm in NAMES}
        self._prev_block_actions = {}
        self.executed = []
        self.probe_records = []
        self.block_settlement = None
        self.day_settlement = None
        self.day_activity = {nm: {"trading_periods": 0, "charge_periods": 0,
                                  "discharge_periods": 0} for nm in NAMES}

    def get_state_dim(self):
        return self.obs_dim

    def reset(self, pair):
        self.block = 0
        self.prev_soc = {nm: 0.5 for nm in NAMES}
        self.executed = []
        self.block_settlement = []
        self.day_settlement = None
        return {nm: np.zeros(self.obs_dim, dtype=np.float32) for nm in NAMES}

    def _project(self, action):
        out = np.asarray(action, dtype=float).copy()
        for i, name in enumerate(self.action_spec.action_names):
            low, high = self.action_spec.bounds[name]
            out[i] = min(max(out[i], low), high)
            if "price" in name:
                out[i] = min(out[i], self.price_cap)
        return out

    def step(self, actions):
        projected = {nm: self._project(actions[nm]) for nm in NAMES}
        self.executed.append(projected)
        self._prev_block_actions = {
            nm: {name: np.full(self.T, projected[nm][i])
                 for i, name in enumerate(self.action_spec.action_names)}
            for nm in NAMES}
        block = self.block
        self.block += 1
        done = self.block >= BLOCKS
        payoff = dict(self.payoff_by_block[block])
        settled = {nm: payoff[nm] + self.settlement_shift for nm in NAMES}
        self.block_settlement.append(
            {nm: {"economic_payoff_cny": settled[nm],
                  "net_cash_cny": settled[nm],
                  "degradation_cny": 0.0,
                  "inventory_value_cny": 0.0} for nm in NAMES})
        self.day_settlement = {
            "units": {nm: {"economic_payoff_cny": sum(
                env_payoff[nm] + self.settlement_shift
                for env_payoff in self.payoff_by_block),
                "net_cash_cny": sum(
                    env_payoff[nm] + self.settlement_shift
                    for env_payoff in self.payoff_by_block),
                "degradation_cny": 0.0,
                "inventory_value_cny": 0.0} for nm in NAMES}}
        info = {"payoff": payoff,
                "raw_payoff": payoff,
                "charge_mwh": {nm: 0.0 for nm in NAMES},
                "discharge_mwh": {nm: 0.0 for nm in NAMES},
                # Deliberately unrelated: the direct reward must ignore it.
                "baseline_payoff": {nm: 999.0 for nm in NAMES}}
        obs = {nm: np.zeros(self.obs_dim, dtype=np.float32) for nm in NAMES}
        return obs, payoff, done, info


def _payoffs():
    return [{nm: float(t * 10 + j) for j, nm in enumerate(NAMES)}
            for t in range(BLOCKS)]


def _trainer(env, **overrides):
    settings = dict(start_steps=10 ** 9, batch_size=4)
    settings.update(overrides)
    return DirectMATD3Trainer(env, DAV8DirectExperimentConfig(**settings))


def test_the_config_removes_every_old_reward_path():
    cfg = DAV8DirectExperimentConfig()
    assert cfg.reward_mode == "B"
    assert cfg.gamma == 1.0
    assert cfg.anchor_weight == 0.0
    assert cfg.advantage_hinge_delta == 0.0
    assert cfg.action_schema == "storage_quote_direct_v8"


def test_the_d4e_order_is_charge_then_discharge():
    """The action vector order is the one D4-e records, component by component.

    D4-e writes `(900 discharge, 0.4, 150 charge, 0.4)`; this interface is
    `(charge_price, charge_quantity, discharge_price, discharge_quantity)`, so
    the discharge price is index 2 and the charge price index 0.
    """
    import torch
    from da_quote_map_v8 import forward_policy_v8

    assert ACTION_STORAGE_QUOTE_DIRECT.action_names == (
        "charge_price", "charge_quantity", "discharge_price",
        "discharge_quantity")
    assert DENSE_BOX_HIGH == (150.0, 0.4, 900.0, 0.4)

    base = torch.zeros(1, 6)
    base[0, 0] = 3.0  # charge gate open
    base[0, 1] = 3.0  # discharge gate open
    quotes = forward_policy_v8(base)["quotes"][0]
    assert float(quotes[0]) == pytest.approx(150.0 * 0.5)
    assert float(quotes[2]) == pytest.approx(900.0 * 0.5)
    assert float(quotes[1]) == pytest.approx(0.4 * 0.5)
    assert float(quotes[3]) == pytest.approx(0.4 * 0.5)

    # Actor output is [charge gate, discharge gate, charge price,
    # charge qty, discharge price, discharge qty].
    for index, component, lift in ((4, 2, 5.0), (2, 0, 1.0),
                                   (3, 1, 5.0), (5, 3, 5.0)):
        lifted = base.clone()
        # The charge price stays below the discharge price, so the legal
        # ordering does not bump the other leg and hide a swapped index.
        lifted[0, index] = lift
        moved = forward_policy_v8(lifted)["quotes"][0]
        assert float(moved[component]) > float(quotes[component])
        for j in range(4):
            if j != component:
                assert float(moved[j]) == pytest.approx(float(quotes[j]))


def test_the_dense_box_stays_the_map_and_the_band_is_the_spec():
    bounds = ACTION_STORAGE_QUOTE_DIRECT.bounds
    assert bounds["charge_price"] == (0.0, LEGAL_CEILING)
    assert bounds["discharge_price"] == (0.0, LEGAL_CEILING)
    assert bounds["charge_quantity"] == (0.0, DENSE_BOX_HIGH[1])
    assert bounds["discharge_quantity"] == (0.0, DENSE_BOX_HIGH[3])


def test_the_reward_sum_is_the_day_payoff_and_ignores_the_reference():
    env = _FakeEnv(_payoffs())
    trainer = _trainer(env)
    out = trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    scale = trainer.experiment.fixed_scale
    for j, nm in enumerate(NAMES):
        stored = sum(trainer.buffer.buffer[t][2][j] for t in range(BLOCKS))
        expected = sum(env.payoff_by_block[t][nm] for t in range(BLOCKS))
        assert float(stored) * scale == pytest.approx(expected, abs=1e-3)
        assert sum(out["per_block"][nm]) * scale == pytest.approx(
            expected, abs=1e-3)


def test_the_reward_is_the_settlement_not_the_raw_lmp():
    """Raw-LMP payoff and settled payoff differ; the buffer keeps the latter."""
    env = _FakeEnv(_payoffs(), settlement_shift=7.5)
    trainer = _trainer(env)
    out = trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    scale = trainer.experiment.fixed_scale
    for j, nm in enumerate(NAMES):
        stored = sum(trainer.buffer.buffer[t][2][j] for t in range(BLOCKS))
        raw = sum(env.payoff_by_block[t][nm] for t in range(BLOCKS))
        assert float(stored) * scale == pytest.approx(raw + 7.5 * BLOCKS,
                                                      abs=1e-3)
        assert out["raw_lmp_counterfactual_profit"][nm] == pytest.approx(raw)


def test_replay_stores_the_executed_quote_not_the_raw_output():
    env = _FakeEnv(_payoffs(), price_cap=1.0)
    trainer = _trainer(env)
    diag = {"quotes": np.array([0.0, 0.4, 700.0, 0.4]),
            "gates": np.array([0.0, 1.0]),
            "probs": np.array([0.0, 1.0]),
            "gate_logits": np.zeros(2),
            "price_logits": np.zeros(4),
            "raw_gate_logits": np.zeros(2),
            "raw_price_logits": np.zeros(4),
            "price_quotes": np.array([0.0, 0.4, 700.0, 0.4]),
            "sampled": np.array([0.0, 1.0]),
            "explored": np.zeros(2),
            "exploration_source": np.zeros(2),
            "mode": 2}
    trainer._fleet_action = lambda obs, *, train: (
        {nm: np.array([0.0, 0.4, 700.0, 0.4]) for nm in NAMES},
        {nm: dict(diag) for nm in NAMES})
    trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    for t in range(BLOCKS):
        stored = np.asarray(trainer.buffer.buffer[t][1])
        executed = np.stack([env.executed[t][nm] for nm in NAMES])
        assert np.allclose(stored, executed)
        # The raw action asked for 700; the environment executed 1.
        assert np.all(stored[:, 2] <= 1.05)


def test_the_day_reports_its_losses_quotes_and_throughput():
    env = _FakeEnv(_payoffs())
    trainer = _trainer(env, start_steps=0)
    out = trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    assert out["critic_loss"] is not None and np.isfinite(out["critic_loss"])
    assert out["actor_loss"] is not None and np.isfinite(out["actor_loss"])
    assert len(out["mean_quotes"]["ESS9"]) == 4
    assert set(out["charge_mwh"]) == set(NAMES)


def test_the_day_reports_per_block_quote_diagnostics():
    env = _FakeEnv(_payoffs(), price_cap=1.0)
    trainer = _trainer(env)
    out = trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    rows = out["quote_diagnostics"]
    assert [row["block"] for row in rows] == list(range(BLOCKS))
    for t, row in enumerate(rows):
        assert set(row["agents"]) == set(NAMES)
        for nm, record in row["agents"].items():
            assert len(record["raw_price_logits"]) == 4
            assert len(record["map_price_logits"]) == 4
            assert len(record["quotes_mapped"]) == 4
            assert record["quotes_executed"] == pytest.approx(
                list(env.executed[t][nm]))
            assert len(record["boundary_hit"]) == 4
            assert record["payoff_cny"] == pytest.approx(
                env.payoff_by_block[t][nm])
            assert record["soc_before"] == pytest.approx(0.5)


def test_the_last_transition_is_terminal():
    env = _FakeEnv(_payoffs())
    trainer = _trainer(env)
    trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    done = [trainer.buffer.buffer[t][4] for t in range(BLOCKS)]
    assert done[-1] == 1.0
    assert all(value == 0.0 for value in done[:-1])


def test_no_anchor_is_called_when_the_weight_is_zero():
    env = _FakeEnv(_payoffs())
    trainer = _trainer(env, start_steps=0)

    def refuse(_quotes):
        raise AssertionError("the anchor ran on a direct-payoff update")

    trainer._anchor_tensor = refuse
    trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    assert trainer.updates > 0


def test_the_checkpoint_names_the_direct_reward(tmp_path):
    env = _FakeEnv(_payoffs())
    trainer = _trainer(env)
    trainer.save(tmp_path, level="inference", dataset="d", seed=1,
                 config_hash_value=HEX64)
    manifest = json.loads((tmp_path / "manifest.json").read_text("utf-8"))
    assert manifest["specs"]["action_spec"]["name"] == \
        "storage_quote_direct_v8"
    # `definition` stays the reward family so `load` accepts a resume.
    assert manifest["reward"]["definition"] == "B"
    assert manifest["reward"]["b1_source"] == "none; settled day payoff"
    assert "reference_quote" not in manifest["reward"]


def test_a_saved_checkpoint_resumes(tmp_path):
    env = _FakeEnv(_payoffs())
    trainer = _trainer(env)
    trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    trainer.save(tmp_path, level="resume", dataset="d", seed=1,
                 config_hash_value=HEX64)
    fresh = _trainer(env)
    fresh.load(tmp_path)
    assert fresh.episodes == trainer.episodes
    assert fresh.total_steps == trainer.total_steps


def test_the_trainer_refuses_the_v8_box():
    env = _FakeEnv(_payoffs())
    with pytest.raises(ValueError):
        DirectMATD3Trainer(env, rl_da_direct.DAV8ExperimentConfig())


def test_the_actor_is_local_and_the_critic_is_joint():
    import torch
    from da_quote_map_v5 import QUOTE_DIM

    env = _FakeEnv(_payoffs())
    trainer = _trainer(env)
    out = trainer.actors["ESS9"](torch.zeros(trainer.obs_dim))
    assert out.shape == (6,)
    q1, q2 = trainer.critics["ESS9"](
        torch.zeros(1, len(NAMES) * trainer.obs_dim),
        torch.zeros(1, len(NAMES) * QUOTE_DIM))
    assert q1.shape == (1, 1) and q2.shape == (1, 1)


def test_updates_produce_finite_losses():
    env = _FakeEnv(_payoffs())
    trainer = _trainer(env, start_steps=0)
    seen = []
    original = trainer.update

    def spy():
        stats = original()
        seen.append(stats)
        return stats

    trainer.update = spy
    trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    critic_losses = [s["critic_loss"] for s in seen
                     if s["critic_loss"] is not None]
    actor_losses = [s["actor_loss"] for s in seen
                    if s["actor_loss"] is not None]
    assert critic_losses and actor_losses
    assert all(np.isfinite(loss) for loss in critic_losses + actor_losses)


def test_an_aborted_day_still_advances_the_step_counter():
    from rl_da_env import EpisodeClearingError

    env = _FakeEnv(_payoffs())
    original = env.step

    def step(actions):
        if env.block == 4:
            raise EpisodeClearingError("CLEAR_UNPROVEN", "d", 4)
        return original(actions)

    env.step = step
    trainer = _trainer(env)
    with pytest.raises(EpisodeClearingError):
        trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    # Nothing reached the buffer, but the checkpoint counter moved, so a
    # resumed round cannot collide with the previous round's directory.
    assert trainer.total_steps == 4
    assert len(trainer.buffer) == 0


def test_the_budget_rule_refuses_a_zero_round_floor():
    from train_local_da_v8 import budget_problems

    assert budget_problems(0, 5, 1)
    assert budget_problems(3, 5, 1)
    assert not budget_problems(2, 5, 3)
