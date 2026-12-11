"""TensorBoard is a view of a direct-MATD3 run, never an input to it.

The tests drive the real launcher against a fake market: one round produces
event files, --check produces nothing, a resume continues the step axis, and an
exception still closes the writer.
"""

from __future__ import annotations

import random
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch

torch.set_num_threads(1)

import train_local_da_direct as launch
from direct_tensorboard import DirectTensorBoard
from rl_da_direct import (_update_tap, DAV8DirectExperimentConfig,
                          DirectMATD3Trainer)
from rl_spec_direct import ACTION_STORAGE_QUOTE_DIRECT

NAMES = ("ESS9", "ESS14", "ESS17", "ESS27")
BLOCKS = 24


class FakeEnv:
    """A day of constant observations and caller-supplied payoffs."""

    T = 96

    def __init__(self, *, fail_runtime_at_episode=None, fail_block=3,
                 fail_episode=None, failure_code="CLEAR_UNPROVEN"):
        self.rl_agents = [SimpleNamespace(name=nm) for nm in NAMES]
        self.action_spec = ACTION_STORAGE_QUOTE_DIRECT
        self.obs_dim = 12
        self.block = 0
        self.episode_starts = 0
        self.prev_soc = {nm: 0.5 for nm in NAMES}
        self._prev_block_actions = {}
        self.probe_records = []
        self.block_settlement = None
        self.day_settlement = None
        self.day_activity = {nm: {"trading_periods": 0, "charge_periods": 0,
                                  "discharge_periods": 0} for nm in NAMES}
        self.gap_solved_blocks = 0
        self.price_retried_blocks = 0
        self.suboptimal_price_blocks = 0
        self.fail_runtime_at_episode = fail_runtime_at_episode
        self.fail_block = fail_block
        self.fail_episode = fail_episode
        self.failure_code = failure_code

    def get_state_dim(self):
        return self.obs_dim

    def reset(self, pair):
        self.episode_starts += 1
        self.block = 0
        self.prev_soc = {nm: 0.5 for nm in NAMES}
        self.block_settlement = []
        self.day_settlement = None
        return {nm: np.zeros(self.obs_dim, dtype=np.float32) for nm in NAMES}

    def step(self, actions):
        if (self.fail_runtime_at_episode == self.episode_starts
                and self.block == self.fail_block):
            raise RuntimeError("simulated interruption")
        if (self.fail_episode == self.episode_starts
                and self.block == self.fail_block):
            from rl_da_env import EpisodeClearingError
            raise EpisodeClearingError(self.failure_code, "d", self.block)
        projected = {}
        for nm in NAMES:
            act = np.asarray(actions[nm], dtype=float).copy()
            for i, name in enumerate(self.action_spec.action_names):
                low, high = self.action_spec.bounds[name]
                act[i] = min(max(act[i], low), high)
            projected[nm] = act
        self._prev_block_actions = {
            nm: {name: np.full(self.T, projected[nm][i])
                 for i, name in enumerate(self.action_spec.action_names)}
            for nm in NAMES}
        block = self.block
        self.block += 1
        done = self.block >= BLOCKS
        payoff = {nm: float(block * 10 + j) for j, nm in enumerate(NAMES)}
        self.block_settlement.append(
            {nm: {"economic_payoff_cny": payoff[nm],
                  "net_cash_cny": payoff[nm],
                  "degradation_cny": 0.0,
                  "inventory_value_cny": 0.0} for nm in NAMES})
        self.day_settlement = {
            "units": {nm: {"economic_payoff_cny": float(sum(
                (b * 10 + j) for b in range(BLOCKS))),
                "net_cash_cny": float(sum(
                    (b * 10 + j) for b in range(BLOCKS))),
                "degradation_cny": 0.0,
                "inventory_value_cny": 0.0,
                "charge_mwh": 0.0,
                "discharge_mwh": 0.0} for j, nm in enumerate(NAMES)}}
        info = {"payoff": payoff,
                "raw_payoff": payoff,
                "charge_mwh": {nm: 0.0 for nm in NAMES},
                "discharge_mwh": {nm: 0.0 for nm in NAMES}}
        obs = {nm: np.zeros(self.obs_dim, dtype=np.float32) for nm in NAMES}
        return obs, dict(payoff), done, info


def _pairs(count):
    return [{"load_date": f"L{i}", "price_date": f"P{i}"}
            for i in range(count)]


def _small_trainer(env, experiment, device=None):
    return DirectMATD3Trainer(
        env, DAV8DirectExperimentConfig(batch_size=4, start_steps=0),
        device=device)


def _install(monkeypatch, tmp_path, *, env, train=2, validation=2,
             trainer_factory=_small_trainer):
    monkeypatch.setattr(launch, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(launch, "SNAPSHOTS", tmp_path / "snapshots")
    monkeypatch.setattr(launch, "train_days", lambda: _pairs(train))
    monkeypatch.setattr(launch, "block_days", lambda block: _pairs(validation))
    monkeypatch.setattr(launch, "library_blocks", lambda: {
        "validation": _pairs(validation), "test": [], "holiday": []})
    monkeypatch.setattr(launch, "bundle_data", lambda: {
        key: "0" * 64 for key in
        ("pairing", "bus_loads", "price_curves", "common_split")})
    monkeypatch.setattr(launch, "LocalDABiddingEnvDirect",
                        lambda seconds=300.0, **kwargs: env)
    monkeypatch.setattr(launch, "DirectMATD3Trainer", trainer_factory)
    return env


def _args(run_id="t", exposures=1, rounds=1, patience=1):
    return ["--seed", "7", "--exposures", str(exposures),
            "--min-rounds", str(rounds), "--max-rounds", str(rounds),
            "--early-stop-patience", str(patience), "--run-id", run_id]


def _scalars(path):
    from tensorboard.backend.event_processing.event_accumulator \
        import EventAccumulator
    accumulator = EventAccumulator(str(path))
    accumulator.Reload()
    return {tag: accumulator.Scalars(tag)
            for tag in accumulator.Tags()["scalars"]}


def test_a_finished_round_writes_the_required_tags(tmp_path, monkeypatch):
    _install(monkeypatch, tmp_path, env=FakeEnv())
    assert launch.main(_args()) == 0
    events = _scalars(tmp_path / "runs" / "t" / "tensorboard")
    for tag in ("train/progress/global_step",
                "train/progress/replay_size",
                "train/progress/critic_updates",
                "train/progress/actor_updates",
                "train/econ/fleet/day_payoff",
                "train/econ/unit/ESS9/day_payoff",
                "train/loss/actor/ESS9",
                "train/loss/critic1/ESS9",
                "train/loss/critic2/ESS9",
                "train/value/q1/ESS9",
                "train/td_error/ESS9",
                "train/grad_norm/actor/ESS9",
                "train/grad_norm/critic/ESS9",
                "train/quotes/ESS9/charge/p50",
                "train/quotes/ESS9/charge/quantity/p50",
                "train/quotes/ESS9/discharge/boundary_hit_ratio",
                "train/quotes/ESS9/charge/soc_bucket_5/p50",
                "train/quotes/ESS9/discharge/time_bucket_0/p50",
                "train/run/clearing_seconds",
                "train/run/rss_mb",
                "validation/fleet/mean_payoff",
                "validation/unit/ESS9/mean_payoff",
                "validation/day/L0_P0/fleet_payoff"):
        assert tag in events, tag
    assert not any(tag.startswith(("test/", "holiday/")) for tag in events)


def test_an_aborted_day_is_counted_in_its_own_namespace(tmp_path, monkeypatch):
    _install(monkeypatch, tmp_path,
             env=FakeEnv(fail_episode=1, failure_code="CLEAR_UNPROVEN"))
    assert launch.main(_args(exposures=2, rounds=2)) == 0
    events = _scalars(tmp_path / "runs" / "t" / "tensorboard")
    latest = events["train/run/clear_unproven_total"][-1].value
    assert latest == 1.0
    assert events["train/run/clearing_aborted_total"][-1].value == 1.0


def test_each_run_id_has_its_own_directory(tmp_path, monkeypatch):
    _install(monkeypatch, tmp_path, env=FakeEnv())
    assert launch.main(_args(run_id="a")) == 0
    assert launch.main(_args(run_id="b")) == 0
    first = list((tmp_path / "runs" / "a" / "tensorboard").iterdir())
    second = list((tmp_path / "runs" / "b" / "tensorboard").iterdir())
    assert first and second
    assert {path.name for path in first}.isdisjoint(
        {path.name for path in second})


def test_check_creates_no_run_directory_or_event_file(tmp_path, monkeypatch):
    _install(monkeypatch, tmp_path, env=FakeEnv())
    assert launch.main(["--check"]) == 0
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "snapshots").exists()


def test_a_resume_continues_the_global_step_axis(tmp_path, monkeypatch):
    # The first launch dies during the third training day; the two training
    # days and the two validation days of round 1 come first, so the round's
    # checkpoint is already on disk when it dies.
    _install(monkeypatch, tmp_path,
             env=FakeEnv(fail_runtime_at_episode=5))
    with pytest.raises(RuntimeError):
        launch.main(_args(exposures=2, rounds=2))
    tb_dir = tmp_path / "runs" / "t" / "tensorboard"
    before = set(tb_dir.iterdir())
    first = _scalars(tb_dir)
    last_step = max(record.step for record in
                    first["train/progress/global_step"])
    assert last_step == 48

    _install(monkeypatch, tmp_path, env=FakeEnv())
    assert launch.main(_args(exposures=2, rounds=2) + ["--resume"]) == 0
    added = [path for path in tb_dir.iterdir() if path not in before]
    assert len(added) == 1
    solo = tmp_path / "solo"
    solo.mkdir()
    shutil.copy(added[0], solo)
    resumed = _scalars(solo)
    steps = [record.step for record in
             resumed["train/progress/global_step"]]
    assert steps and min(steps) > last_step
    assert min(steps) == 72


def test_an_exception_still_closes_the_writer(tmp_path, monkeypatch):
    recorded = []

    class RecordingWriter(DirectTensorBoard):
        def __init__(self, run_dir):
            super().__init__(run_dir)
            self.closed = False
            recorded.append(self)

        def close(self):
            self.closed = True
            super().close()

    _install(monkeypatch, tmp_path,
             env=FakeEnv(fail_runtime_at_episode=2))
    monkeypatch.setattr(launch, "DirectTensorBoard", RecordingWriter)
    with pytest.raises(RuntimeError):
        launch.main(_args(exposures=1, rounds=1))
    assert len(recorded) == 1 and recorded[0].closed
    assert _scalars(tmp_path / "runs" / "t" / "tensorboard")


def test_the_tap_passes_the_loss_through_and_restores_the_functions():
    original_loss = torch.nn.functional.mse_loss
    original_clip = torch.nn.utils.clip_grad_norm_
    with _update_tap() as (losses, clips):
        prediction = torch.ones(2, 1)
        value = torch.nn.functional.mse_loss(prediction, torch.zeros(2, 1))
    assert float(value) == pytest.approx(1.0)
    assert len(losses) == 1 and losses[0]["loss"] == pytest.approx(1.0)
    assert clips == []
    assert torch.nn.functional.mse_loss is original_loss
    assert torch.nn.utils.clip_grad_norm_ is original_clip
    with pytest.raises(RuntimeError):
        with _update_tap():
            raise RuntimeError("interrupted update")
    assert torch.nn.functional.mse_loss is original_loss
    assert torch.nn.utils.clip_grad_norm_ is original_clip


def test_the_tapped_twin_losses_sum_to_the_reported_critic_loss():
    env = FakeEnv()
    trainer = DirectMATD3Trainer(
        env, DAV8DirectExperimentConfig(batch_size=4, start_steps=0))
    out = trainer.train_day(env, {"load_date": "d", "price_date": "p"})
    diagnostics = out["update_diagnostics"]
    summed = [diagnostics["critic1_loss_by_agent"][nm]
              + diagnostics["critic2_loss_by_agent"][nm] for nm in NAMES]
    assert sum(summed) / len(NAMES) == pytest.approx(out["critic_loss"])


def test_logging_does_not_touch_the_training_state(tmp_path):
    def run(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        env = FakeEnv()
        trainer = DirectMATD3Trainer(
            env, DAV8DirectExperimentConfig(batch_size=4, start_steps=0))
        out = trainer.train_day(env, {"load_date": "d", "price_date": "p"})
        return env, trainer, out

    _, plain, plain_out = run(11)
    _, logged, logged_out = run(11)
    assert plain_out["per_block"] == logged_out["per_block"]
    assert plain.total_steps == logged.total_steps
    assert plain.updates == logged.updates
    assert np.allclose(np.asarray(plain.buffer.buffer[0][1]),
                       np.asarray(logged.buffer.buffer[0][1]))

    parameters = [p.detach().clone() for net in list(logged.actors.values())
                  + list(logged.critics.values())
                  for p in net.parameters()]
    with DirectTensorBoard(tmp_path) as writer:
        writer.log_episode(logged.total_steps, logged_out, trainer=logged,
                           seconds=0.0, unproven_total=0, aborted_total=0,
                           rss_mb=1.0)
    after = [p.detach().clone() for net in list(logged.actors.values())
             + list(logged.critics.values()) for p in net.parameters()]
    assert all(torch.equal(a, b) for a, b in zip(parameters, after))
    assert logged.total_steps == plain.total_steps
    assert logged.updates == plain.updates
    assert np.allclose(np.asarray(plain.buffer.buffer[0][1]),
                       np.asarray(logged.buffer.buffer[0][1]))
