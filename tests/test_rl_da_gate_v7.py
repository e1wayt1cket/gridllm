"""The v7 trainer: the four-dimension quote, its anchor and its checkpoint."""

import json

import numpy as np
import pytest
import torch
import torch.nn as nn

from checkpoint_writer_v2 import save_checkpoint
from da_quote_map_v5 import ACTION_BOX_HIGH, QUOTE_DIM, TRUTHFUL
from local_da_days import load_pair
from rl_da_env import EpisodeClearingError, LocalDABiddingEnv
from rl_da_gate_v7 import DAGateTrainerV7, DAV7ExperimentConfig, GateActorV5
from rl_spec import ACTION_STORAGE_QUOTE_V4
from rl_spec_v7 import ACTION_STORAGE_QUOTE_V5, OBS_V7

HEX64 = "a" * 64


def trainer():
    env = LocalDABiddingEnv()
    return DAGateTrainerV7(env, DAV7ExperimentConfig()), env


def test_the_actor_emits_six_logits_with_a_four_wide_box():
    env = LocalDABiddingEnv()
    trainer = DAGateTrainerV7(env, DAV7ExperimentConfig())
    assert trainer.act_dim == QUOTE_DIM == 4
    assert list(trainer.actors["ESS9"](torch.zeros(1, 12)).shape) == [1, 6]
    assert isinstance(trainer.actors["ESS9"], GateActorV5)
    assert trainer.action_spec.name == "storage_quote_v5"
    assert trainer.obs_spec.name == "v7_12d"
    assert trainer.critics["ESS9"].critic_in == 12 * 4 + 4 * 4


def test_the_anchor_is_zero_at_the_declared_point_and_one_at_the_far_corner():
    t, _ = trainer()
    truth = torch.tensor([list(TRUTHFUL)], dtype=torch.float32)
    corner = torch.tensor([[ACTION_BOX_HIGH[0], 0., ACTION_BOX_HIGH[2], 0.]])
    assert t._anchor_tensor(truth).item() == 0.
    assert t._anchor_tensor(corner).item() == 4.


def test_the_gate_anchor_is_zero_at_the_closed_gate_and_reaches_a_saturated_leg():
    """The quote anchor's pull dies at a saturated price logit; this one does not."""
    assert DAGateTrainerV7._gate_anchor(torch.tensor([[0., 0.]])).item() == 0.
    assert DAGateTrainerV7._gate_anchor(torch.tensor([[1., 1.]])).item() == 2.
    # Saturated price logits carry no gradient through the map; the gate leg
    # keeps its own, which is the whole point of the term.
    logits = torch.tensor([[0., 0., 40., 40., 40., 40.]], requires_grad=True)
    DAGateTrainerV7._gate_anchor(torch.sigmoid(logits[..., :2])).backward()
    grad = logits.grad[0]
    assert grad[:2].abs().min() > 0.1
    assert grad[2:].abs().max() == 0.


def test_the_hinge_floor_is_the_worst_of_the_delta_gap_and_residual():
    gap = torch.tensor([0.01, 0.5])
    floor = DAGateTrainerV7._advantage_threshold
    assert floor(gap, 0.10, 1.0, 0.05).tolist() == pytest.approx([0.10, 0.5])
    # A critic that has not settled raises the floor above its own twin gap.
    assert floor(gap, 0.02, 1.0, 0.30).tolist() == pytest.approx([0.30, 0.5])


def test_the_v7_anchor_rule_guards_the_quantity_leg_not_the_deviation():
    """A fall in quantity deviation is the anchor working, not narrowing.

    The parent rule rejects a weight that moves the probed policy closer to
    truthful. In the v5 box a quantity's truthful point is the full offer, so
    the probe is read per leg: the price legs keep the spread test and the
    quantity legs are held above half of rated power.
    """
    from calibrate_dev_penalty_v7 import select_v7

    def row(lam, spread, quantity, share):
        return {"lambda": lam, "action_spread": spread,
                "mean_quantity_mw": quantity, "grad_ratio": share,
                "price_deviation_after_probe": 0.0,
                "quantity_deviation_after_probe": 0.0,
                "corner_fraction": 0.0}

    rows = [row(0.0, 30.0, 0.29, 0.0),     # no anchor: withholds quantity
            row(0.01, 44.0, 0.40, 0.11),   # rescues it, keeps the spread
            row(0.05, 31.0, 0.40, 0.54),   # claims too much gradient
            row(0.10, 5.0, 0.40, 1.0)]     # pins the price spread
    assert select_v7({"rows": rows})["selected_lambda"] == 0.01

    rows[1] = row(0.01, 44.0, 0.05, 0.11)
    assert select_v7({"rows": rows})["selected_lambda"] == 0.0


def test_one_day_writes_every_block_to_the_buffer():
    # A deterministic near-truthful day: the exact clearing of a window with
    # four units freely quoted on both legs can consume its whole solve
    # budget, which would measure the solver rather than the trainer. Gates
    # below the map's bound with the draw seeded keep the quotes at the
    # truthful declaration.
    torch.manual_seed(0)
    np.random.seed(0)
    env = LocalDABiddingEnv()
    t = DAGateTrainerV7(env, DAV7ExperimentConfig(
        exploration_epsilon_start=0.0, exploration_epsilon_end=0.0,
        price_noise_std=0.0, gate_temperature_start=1.0,
        gate_temperature_end=1.0))
    for actor in list(t.actors.values()) + list(t.actor_targets.values()):
        nn.init.constant_(actor.net[-1].weight, 0.0)
        nn.init.constant_(actor.net[-1].bias, -100.0)
    record = t.train_day(env, load_pair("2021-06-04"), blocks=2)
    assert len(t.buffer) == 2
    assert len(record["per_block"]["ESS9"]) == 2
    assert t.episodes == 1


class _FixedPolicy(nn.Module):
    """A policy output fixed by the test, so the map sees an extreme logit."""

    def __init__(self, row):
        super().__init__()
        self.row = torch.as_tensor([row], dtype=torch.float32)

    def forward(self, obs):
        return self.row.expand(obs.shape[0], -1)


def test_the_train_mode_map_keeps_the_quotes_in_the_box_and_the_gate_hard():
    t, _ = trainer()
    # Gate logits far beyond the map's bound: a raw sigmoid would saturate to
    # exactly 1 and 0, and the four quote logits decide price and quantity.
    policy = _FixedPolicy([100., -100., 0.5, -0.5, 0.5, -0.5])
    diag = t._policy_action(policy, np.zeros(12, dtype=np.float32),
                            train=True)
    quotes = np.asarray(diag["quotes"], dtype=float)
    assert quotes.shape == (QUOTE_DIM,)
    assert np.all(quotes >= 0.0)
    # The map runs in float32, where 0.4 is not exact; the box is compared at
    # the precision the quote is evaluated in.
    assert np.all(quotes <= np.asarray(ACTION_BOX_HIGH, dtype=float) + 1e-6)
    assert set(np.unique(diag["gates"])) <= {0.0, 1.0}
    probs = np.asarray(diag["probs"], dtype=float)
    assert np.all((probs > 0.0) & (probs < 1.0))
    # Episode 0 runs the warmup at tau=4, so the bounded +/-(4) logits read
    # sigmoid(+/-1). At the evaluation tau=1 the same logits would read
    # sigmoid(+/-4), so these pins are what make the temperature visible.
    assert abs(probs[0] - 0.7310586) < 1e-6
    assert abs(probs[1] - 0.2689414) < 1e-6


def test_a_checkpoint_states_the_terminal_treatment_the_day_uses(tmp_path):
    t, _ = trainer()
    t.save(tmp_path, level="inference", dataset="d", seed=1,
           config_hash_value=HEX64)
    manifest = json.loads((tmp_path / "manifest.json").read_text("utf-8"))
    assert manifest["reward"]["terminal_rule"] == \
        "terminal_soc_free_inventory_at_last_external_price"


def test_the_config_names_the_quote_map_it_actually_builds():
    assert DAV7ExperimentConfig().quote_map == "storage_quote_v5"
    assert DAV7ExperimentConfig().action_schema == "storage_quote_v5"


def test_the_inherited_validation_refuses_the_parent_box():
    with pytest.raises(ValueError):
        DAV7ExperimentConfig(action_schema="storage_quote_v4")


def test_a_trainer_refuses_a_config_or_spec_for_another_box():
    env = LocalDABiddingEnv()
    from rl_da_gate import DAExperimentConfig
    with pytest.raises(ValueError):
        DAGateTrainerV7(env, DAExperimentConfig())
    with pytest.raises(ValueError):
        DAGateTrainerV7(env, DAV7ExperimentConfig(),
                        action_spec=ACTION_STORAGE_QUOTE_V4)


def test_a_failed_day_still_consumes_its_episode_and_exposure(monkeypatch):
    env = LocalDABiddingEnv()
    t = DAGateTrainerV7(env, DAV7ExperimentConfig())
    pair = load_pair("2021-06-04")
    pair_id = f"{pair['load_date']}|{pair['price_date']}"

    def fail(actions):
        raise EpisodeClearingError("CLEAR_INFEASIBLE", pair["load_date"], 0)

    monkeypatch.setattr(env, "step", fail)
    with pytest.raises(EpisodeClearingError):
        t.train_day(env, pair)
    assert t.episodes == 1
    assert t.exposure[pair_id] == 1
    assert len(t.buffer) == 0


def test_a_v4_checkpoint_is_refused(tmp_path):
    t, _ = trainer()
    save_checkpoint(
        tmp_path, level="inference", run_id="v4", dataset="d", seed=1,
        code_revision="rev", config_hash=HEX64,
        specs={"obs_spec": {"name": "v6_12d", "version": 6},
               "action_spec": {"name": "storage_quote_v4", "version": 4}},
        actors=t.actors, actor_targets=t.actor_targets, critics=t.critics,
        critic_targets=t.critic_targets,
        optimizers={}, counters={"total_steps": 0, "episode": 0, "updates": 0},
        reward={"definition": "B_C2", "gamma": 0.99, "scale": 100.})
    try:
        t.load(tmp_path)
    except ValueError as error:
        assert "storage_quote_v5" in str(error)
    else:
        raise AssertionError("a v4 checkpoint must not load into a v7 trainer")
