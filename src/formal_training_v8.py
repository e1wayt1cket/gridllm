"""The v8 protocol's values and the overrides applied to the pinned modules.

The sealed v7 generator and launcher are in
`formal_training_code_manifest.json`'s `source_sha256`, so editing either makes
the v7 `--check` report `code_sources_match: false`. This module carries the v8
values and applies them to the pinned modules' globals at call time; the pinned
files stay byte-identical. Every field the v8 config may change is named in
`OVERRIDDEN`, and a test asserts nothing else drifts.
"""

from __future__ import annotations

from pathlib import Path

OUT = Path("reports/v2_cy_jn_2025/formal_training_v8")
CANDIDATE = "V8_candidate_009"
PROTOCOL = 8
EXPERIMENT_ID = "FORMAL_LOCAL_DA_V8_DIRECT"
TRAINER = "src/train_local_da_direct.py"
TRAINER_SPLIT = "local_da_direct_v8"

#: Dotted config fields the v8 protocol changes. A field outside this set that
#: differs from the v7 generator's output is drift, not a v8 edit.
OVERRIDDEN = (
    "formal_training.experiment_id",
    "formal_training.protocol_version",
    "formal_training.accepted_candidate",
    "formal_training.trainer",
    "formal_training.trainer_split",
    "formal_training.reward_mode",
    "formal_training.gamma",
    "formal_training.action",
    "formal_training.anchor.weight",
    "formal_training.anchor.form",
    "formal_training.anchor.calibrated_by",
    "formal_training.anchor.note",
    "formal_training.hinge.advantage_hinge_delta",
    "formal_training.hinge.twin_gap_weight",
    "formal_training.hinge.floor",
    "formal_training.reward_reference",
    "formal_training.clearing_bid_band_cny_mwh",
    "formal_training.settlement",
    "formal_training.optimizer.lr",
    "formal_training.optimizer.actor_lr",
    "formal_training.optimizer.critic_lr",
    "formal_training.optimizer.batch_size",
    "formal_training.optimizer.buffer_capacity",
    "formal_training.optimizer.start_steps",
    "formal_training.target.policy_noise",
    "formal_training.target.noise_clip",
    "formal_training.budget.minimum_rounds",
    "formal_training.budget.exposures_per_day_min",
    "formal_training.budget.exposures_per_day_max",
    "formal_training.budget.episodes_per_seed_min",
    "formal_training.budget.episodes_per_seed_max",
    "formal_training.budget.block_steps_per_seed_min",
    "formal_training.budget.block_steps_per_seed_max",
    "formal_training.budget.block_steps_effective_floor",
)

#: The action the v8 environment clips to. It must equal
#: `rl_spec_direct.ACTION_STORAGE_QUOTE_DIRECT`; the test pins the two together.
ACTION_BLOCK = {
    "name": "storage_quote_direct_v8",
    "version": 8,
    "quote_map": "storage_quote_v8",
    "dimensions_per_unit": 4,
    "quote_order": ["charge_price", "charge_quantity",
                    "discharge_price", "discharge_quantity"],
    "bounds": {"charge_price": [0.0, 1500.0],
               "charge_quantity": [0.0, 0.4],
               "discharge_price": [0.0, 1500.0],
               "discharge_quantity": [0.0, 0.4]},
    "truthful": {"charge_price": 0.0,
                 "charge_quantity": 0.4,
                 "discharge_price": 0.0,
                 "discharge_quantity": 0.4},
    "ess_order": ["ESS9", "ESS14", "ESS17", "ESS27"],
}

#: The reward is the day's own settled payoff; there is no reference clear,
#: differential reward, anchor or advantage hinge.
REFERENCE_BLOCK = {
    "name": "settled_day_payoff",
    "role": "actor and critics learn the day's settled payoff; no reference "
            "clear, no differential reward, no anchor and no hinge",
    "kpi": "counterfactual_eval paired day clear; a training payoff never "
           "replaces it",
}

SOURCE_FILES = (
    # v8 direct environment, actor stack and launcher
    "rl_da_env_v8.py", "rl_da_gate_v8.py", "train_local_da_v8.py",
    "rl_da_env_direct.py", "rl_da_direct.py", "rl_spec_direct.py",
    "train_local_da_direct.py", "direct_tensorboard.py",
    "da_quote_map_v8.py", "rl_spec_v8.py",
    "local_da_days_v8.py", "local_da_settlement_v8.py",
    "local_da_benchmark_v8.py", "calibrate_dev_penalty_v8.py",
    "local_da_price_certification.py", "audit_run.py",
    "formal_training_v8.py", "make_formal_training_manifests_v8.py",
    "run_formal_training_v8.py",
    # shared with v7 and unchanged
    "rl_da_env.py", "rl_da_gate.py", "rl_da_gate_v7.py",
    "da_quote_map.py", "da_quote_map_v5.py", "rl_spec.py", "rl_spec_v7.py",
    "rl_env.py", "rl_td3.py", "rl_bidding.py", "rl_b_c2_gate.py",
    "truthful_gate_actor_adapter.py", "da_replay.py",
    "c2_reward.py", "daily_reward_b.py", "price_forecaster.py",
    "participant_payoff.py", "money.py",
    "local_da_days.py", "local_da_contracts.py", "local_da_clearing.py",
    "local_da_operating.py", "local_da_accounting.py", "local_da_audit.py",
    "run_local_da.py",
    "checkpoint_writer_v2.py", "checkpoint_loader_v2.py",
    "validate_checkpoint_schema.py",
    "training_contract.py", "training_contract_v7.py",
    "run_formal_training.py", "make_formal_training_manifests.py",
)

TESTS = (
    "tests/test_formal_training_v8.py",
    "tests/test_rl_da_env_v8.py",
    "tests/test_rl_da_gate_v8.py",
    "tests/test_reward_separation_v8.py",
    "tests/test_calibrate_dev_penalty_v8.py",
    "tests/test_da_quote_map_v8.py",
    "tests/test_rl_spec_v8.py",
    "tests/test_local_da_band_v8.py",
    "tests/test_local_da_benchmark_v8.py",
    "tests/test_local_da_settlement_v8.py",
    "tests/test_rl_da_direct.py",
    "tests/test_rl_da_env_direct.py",
    "tests/test_direct_tensorboard.py",
    "tests/test_price_certification_v8.py",
    "tests/test_settlement_callgraph.py",
    "tests/test_audit_run_v8.py",
    "tests/test_training_contract_v7.py",
    "tests/test_frozen_guard.py",
)


def config_payload(orig, data: dict, code: dict, calibration=None) -> dict:
    """The pinned payload with the v8 direct protocol's fields replaced."""
    config = orig(data, code)
    formal = config["formal_training"]
    formal.update({
        "experiment_id": EXPERIMENT_ID,
        "protocol_version": PROTOCOL,
        "accepted_candidate": CANDIDATE,
        "trainer": TRAINER,
        "trainer_split": TRAINER_SPLIT,
        "reward_mode": "B",
        "gamma": 1.0,
        "action": {key: value for key, value in ACTION_BLOCK.items()},
        "reward_reference": dict(REFERENCE_BLOCK),
        "clearing_bid_band_cny_mwh": [0.0, 1500.0],
        "settlement": "local day-ahead settlement ledger v8",
    })
    anchor = dict(formal["anchor"])
    anchor.update({
        "weight": 0.0,
        "form": "disabled: the direct protocol has no anchor term",
        "calibrated_by": "not applicable: the direct protocol has no anchor",
        "note": "disabled; the direct actor learns only the settled payoff",
    })
    formal["anchor"] = anchor
    hinge = dict(formal["hinge"])
    hinge.update({
        "advantage_hinge_delta": 0.0,
        "twin_gap_weight": 0.0,
        "floor": "not applicable: the direct protocol has no advantage hinge",
    })
    formal["hinge"] = hinge
    optimizer = dict(formal["optimizer"])
    optimizer.pop("lr", None)
    optimizer.update({
        "actor_lr": 1e-4,
        "critic_lr": 3e-4,
        "batch_size": 256,
        "buffer_capacity": 100_000,
        "start_steps": 96,
    })
    formal["optimizer"] = optimizer
    formal["target"] = {"policy_noise": 0.10, "noise_clip": 0.30}
    # The 136-day certificate qualifies 80 of the 90 training days, so a pass
    # yields at worst 80 * 24 = 1920 effective block steps and the 21600 floor
    # needs 12 rounds. The ceiling stays the frozen 15; a run that cannot reach
    # the floor inside it is an execution shortfall, not a longer run.
    budget = dict(formal["budget"])
    budget.update({
        "minimum_rounds": 12,
        "exposures_per_day_min": 12,
        "exposures_per_day_max": 15,
        "episodes_per_seed_min": 1080,
        "episodes_per_seed_max": 1350,
        "block_steps_per_seed_min": 25920,
        "block_steps_per_seed_max": 32400,
        # The floor is the exposure floor the certificate was measured
        # against; a 12-round pass loses up to 2880 blocks and still clears it.
        "block_steps_effective_floor": 21600,
    })
    formal["budget"] = budget
    return config


def install_generator(mfm) -> None:
    """Point the pinned generator at the v8 constants and payload."""
    if getattr(mfm, "_v8_installed", False):
        return
    mfm._v7_config_payload = mfm.config_payload
    mfm.OUT = OUT
    mfm.CANDIDATE = CANDIDATE
    mfm.SOURCE_FILES = SOURCE_FILES
    mfm.TESTS = TESTS
    mfm.config_payload = lambda data, code: config_payload(
        mfm._v7_config_payload, data, code)
    mfm._v8_installed = True


def install_launcher(rt) -> None:
    """Point the pinned gate at the v8 directory and the v7 contract.

    Protocol 8 changes the environment and the action box, not the episode,
    block or terminal-SOC rules, so it reuses `training_contract_v7`.
    """
    if getattr(rt, "_v8_installed", False):
        return
    rt._v7_contract_for = rt.contract_for

    def contract_for(protocol):
        return rt.tc7 if protocol == PROTOCOL else rt._v7_contract_for(protocol)

    rt.contract_for = contract_for
    rt.DATA_CHECKS[PROTOCOL] = {"library_counts": rt.tc7.EXPECTED_COUNTS}
    rt.OUT = OUT
    rt._v8_installed = True
