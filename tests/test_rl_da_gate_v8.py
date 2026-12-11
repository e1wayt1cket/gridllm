"""The v8 trainer keeps the anchor truthful and the hinge referenced to 375."""

import json

import numpy as np
import pytest
import torch

from da_quote_map_v8 import DENSE_BOX_HIGH, TRUTHFUL
from rl_da_env_v8 import LocalDABiddingEnvV8
from rl_da_gate_v7 import DAV7ExperimentConfig
from rl_da_gate_v8 import (DAGateTrainerV8, DAV8ExperimentConfig,
                           hinge_reference)
from rl_spec_v7 import ACTION_STORAGE_QUOTE_V5
from rl_spec_v8 import ACTION_STORAGE_QUOTE_V8, REWARD_REFERENCE_QUOTE

HEX64 = "0" * 64


@pytest.fixture(scope="module")
def trainer():
    env = LocalDABiddingEnvV8()
    return DAGateTrainerV8(env, DAV8ExperimentConfig())


def test_the_config_names_the_v8_box_and_its_reference():
    cfg = DAV8ExperimentConfig()
    assert cfg.experiment_id == "MATD3_DA_GATE_v8"
    assert cfg.action_schema == "storage_quote_v8"
    assert cfg.quote_map == "storage_quote_v8"


def test_the_default_weight_is_the_calibration_record():
    from pathlib import Path
    record = (Path(__file__).resolve().parents[1] / "reports" / "v8"
              / "calibration" / "anchor_weight_v8.json")
    if not record.exists():
        pytest.skip("no calibration record in the tree")
    weight = json.loads(record.read_text(encoding="utf-8"))["weight"]
    assert DAV8ExperimentConfig().anchor_weight == pytest.approx(weight)


def test_the_hinge_replaces_only_the_anchored_agent(trainer):
    actions = torch.rand(2, len(trainer.agent_names), 4)
    before = actions.clone()
    reference = hinge_reference(actions, 2)
    assert not reference.requires_grad
    assert torch.equal(actions, before)
    for j in range(len(trainer.agent_names)):
        if j == 2:
            assert torch.equal(
                reference[:, j, :],
                torch.as_tensor(REWARD_REFERENCE_QUOTE,
                                dtype=reference.dtype).expand_as(
                                    reference[:, j, :]))
        else:
            assert torch.equal(reference[:, j, :], before[:, j, :])


def test_the_anchor_is_truthful_and_not_the_reference(trainer):
    at_truth = trainer._anchor_tensor(
        torch.as_tensor([TRUTHFUL], dtype=torch.float32))
    at_reference = trainer._anchor_tensor(
        torch.as_tensor([REWARD_REFERENCE_QUOTE], dtype=torch.float32))
    assert float(at_truth) == pytest.approx(0.0)
    # Only the discharge price leaves truthful, by 375 of its 900-wide leg.
    assert float(at_reference) == pytest.approx((375. / 900.) ** 2)


def test_the_dense_box_is_the_action_box(trainer):
    assert trainer.action_spec.name == ACTION_STORAGE_QUOTE_V8.name
    bounds = trainer.action_spec.bounds
    for name, high in zip(trainer.action_spec.action_names, DENSE_BOX_HIGH):
        assert bounds[name] == (0.0, high)


def test_the_hinge_floor_is_the_worst_of_delta_gap_and_residual():
    twin_gap = torch.tensor([0.1])
    assert float(DAGateTrainerV8._advantage_threshold(
        twin_gap, 2.0, 1.0, 0.0)) == pytest.approx(2.0)
    assert float(DAGateTrainerV8._advantage_threshold(
        twin_gap, 0.0, 3.0, 0.5)) == pytest.approx(0.5)
    assert float(DAGateTrainerV8._advantage_threshold(
        twin_gap, 0.0, 3.0, 0.0)) == pytest.approx(0.3)


def test_the_evaluated_action_stays_inside_the_dense_box(trainer):
    actor = trainer.actors[trainer.agent_names[0]]
    out = trainer._policy_action(actor, np.zeros(trainer.obs_dim),
                                 train=False)
    quotes = np.asarray(out["quotes"], dtype=float)
    assert quotes.shape == (4,)
    assert np.all(quotes >= 0.0)
    # Float32 in the actor, float64 here: the box edge can read one ulp over.
    assert np.all(quotes <= np.asarray(DENSE_BOX_HIGH) + 1e-6)
    assert np.asarray(out["probs"]).shape == (2,)


def test_a_checkpoint_records_the_375_reference_and_the_dense_box(
        trainer, tmp_path):
    trainer.save(tmp_path, level="inference", dataset="d", seed=1,
                 config_hash_value=HEX64)
    manifest = json.loads((tmp_path / "manifest.json").read_text("utf-8"))
    assert manifest["reward"]["reference_quote"] == list(REWARD_REFERENCE_QUOTE)
    assert manifest["reward"]["gate"]["leg_highs"] == list(DENSE_BOX_HIGH)
    assert manifest["reward"]["b1_source"] == \
        "local_da_env_v8_fixed_375_window"


def test_the_trainer_refuses_the_parent_boxes():
    env = LocalDABiddingEnvV8()
    with pytest.raises(ValueError):
        DAGateTrainerV8(env, DAV7ExperimentConfig())
    with pytest.raises(ValueError):
        DAGateTrainerV8(env, DAV8ExperimentConfig(),
                        action_spec=ACTION_STORAGE_QUOTE_V5)
