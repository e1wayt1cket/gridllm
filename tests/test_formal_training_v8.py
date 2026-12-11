"""The v8 wrappers change the pinned modules' values without editing them."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def python(script: str, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    return subprocess.run(
        [sys.executable, "-c", script, *args], cwd=ROOT, env=env,
        check=True, capture_output=True, text=True)


def entrypoint(module: str, *args: str,
               check: bool = True) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    return subprocess.run(
        [sys.executable, f"src/{module}", *args], cwd=ROOT, env=env,
        check=check, capture_output=True, text=True)


def test_the_pinned_generator_keeps_its_v7_values_without_the_wrapper():
    out = python(
        "import json, make_formal_training_manifests as m; print(json.dumps("
        "{'candidate': m.CANDIDATE, 'out': str(m.OUT)}))").stdout
    values = json.loads(out)
    assert values["candidate"] == "V7_candidate_009"
    assert values["out"].endswith("formal_training_v7")


def test_the_wrapper_installs_the_v8_values():
    out = python(
        "import json, formal_training_v8 as v8, "
        "make_formal_training_manifests as m; v8.install_generator(m); "
        "print(json.dumps({'candidate': m.CANDIDATE, 'out': str(m.OUT), "
        "'sources': 'rl_spec_v8.py' in m.SOURCE_FILES}))").stdout
    values = json.loads(out)
    assert values["candidate"] == "V8_candidate_009"
    assert values["out"].endswith("formal_training_v8")
    assert values["sources"] is True


def test_the_launcher_maps_protocol_8_to_the_v7_contract():
    out = python(
        "import json, run_formal_training_v8, run_formal_training as rt; "
        "print(json.dumps({'p8': rt.contract_for(8).__name__, "
        "'p7': rt.contract_for(7).__name__, 'p6': rt.contract_for(6).__name__, "
        "'out': str(rt.OUT), 'd8': 8 in rt.DATA_CHECKS}))").stdout
    values = json.loads(out)
    assert values["p8"] == "training_contract_v7"
    assert values["p7"] == "training_contract_v7"
    assert values["p6"] == "training_contract"
    assert values["out"].endswith("formal_training_v8")
    assert values["d8"] is True


def strip(config: dict) -> dict:
    copy = json.loads(json.dumps(config))
    import formal_training_v8 as v8
    for dotted in v8.OVERRIDDEN:
        *parents, leaf = dotted.split(".")
        node = copy
        for parent in parents:
            node = node[parent]
        node.pop(leaf, None)
    return copy


def test_the_config_differs_only_at_the_declared_fields():
    import formal_training_v8 as v8
    import make_formal_training_manifests as mfm
    data = mfm.data_payload()
    code = mfm.code_payload()
    v7 = mfm.config_payload(data, code)
    v8cfg = v8.config_payload(mfm.config_payload, data, code)
    formal = v8cfg["formal_training"]
    assert formal["protocol_version"] == 8
    assert formal["trainer"] == "src/train_local_da_direct.py"
    assert formal["trainer_split"] == "local_da_direct_v8"
    assert formal["reward_mode"] == "B"
    assert formal["gamma"] == 1.0
    assert formal["action"]["name"] == "storage_quote_direct_v8"
    assert formal["action"]["bounds"]["discharge_price"] == [0.0, 1500.0]
    assert formal["action"]["bounds"]["charge_price"] == [0.0, 1500.0]
    assert formal["reward_reference"]["name"] == "settled_day_payoff"
    assert formal["clearing_bid_band_cny_mwh"] == [0.0, 1500.0]
    assert formal["anchor"]["weight"] == 0.0
    assert formal["hinge"]["advantage_hinge_delta"] == 0.0
    assert formal["observation"] == v7["formal_training"]["observation"]
    assert strip(v8cfg) == strip(v7)


def test_the_budget_is_refrozen_from_the_certificate():
    """80 of 90 training days qualify, so 12 rounds are needed for 21600."""
    import formal_training_v8 as v8
    import make_formal_training_manifests as mfm
    data = mfm.data_payload()
    code = mfm.code_payload()
    v7 = mfm.config_payload(data, code)
    v8cfg = v8.config_payload(mfm.config_payload, data, code)
    budget = v8cfg["formal_training"]["budget"]
    train = data["counts"]["train"]
    assert budget["minimum_rounds"] == 12
    assert budget["exposures_per_day_min"] == budget["minimum_rounds"]
    assert budget["exposures_per_day_max"] == 15
    assert budget["episodes_per_seed_min"] == budget["minimum_rounds"] * train
    assert budget["episodes_per_seed_max"] == \
        budget["exposures_per_day_max"] * train
    assert budget["block_steps_per_seed_min"] == \
        budget["episodes_per_seed_min"] * 24
    assert budget["block_steps_per_seed_max"] == \
        budget["episodes_per_seed_max"] * 24
    # A nominal pass loses the certificate's unqualified days; the floor the
    # audit grades against is lower than the nominal minimum, not equal to it.
    assert budget["block_steps_effective_floor"] == 21600
    qualified = 80
    assert (budget["block_steps_per_seed_min"]
            - budget["minimum_rounds"] * (train - qualified) * 24) >= 21600
    assert v8cfg["formal_training"]["data"] == v7["formal_training"]["data"]


def test_the_action_block_matches_the_direct_spec():
    import formal_training_v8 as v8
    from rl_spec_direct import ACTION_STORAGE_QUOTE_DIRECT as spec
    assert v8.ACTION_BLOCK["name"] == spec.name
    assert v8.ACTION_BLOCK["version"] == spec.version
    for name, bounds in spec.bounds.items():
        assert v8.ACTION_BLOCK["bounds"][name] == list(bounds)
    for name, value in spec.truthful.items():
        assert v8.ACTION_BLOCK["truthful"][name] == value


def test_the_v8_manifests_round_trip_through_the_gate(tmp_path):
    out = tmp_path / "v8"
    entrypoint("make_formal_training_manifests_v8.py", "--out", str(out))
    state = json.loads(entrypoint("run_formal_training_v8.py", "--check",
                                  "--config-dir", str(out)).stdout)
    assert state["protocol_version"] == 8
    assert state["accepted_candidate"] == "V8_candidate_009"
    assert state["checks"]["all_pass"] is True
    assert state["checks"]["budget_contract_ok"] is True
    assert state["status"] is None  # declared only by --finalize


def test_the_v8_gate_runs_the_v7_contract_on_the_v8_config(tmp_path):
    out = tmp_path / "v8"
    entrypoint("make_formal_training_manifests_v8.py", "--out", str(out))
    config_path = out / "formal_training_config.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config["formal_training"]["terminal_soc"]["final"] = 0.5
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = entrypoint("run_formal_training_v8.py", "--check",
                        "--config-dir", str(out), check=False)
    assert result.returncode == 1
    state = json.loads(result.stdout)
    codes = {item["code"] for item in state["contract_violations"]}
    assert state["checks"]["budget_contract_ok"] is False
    assert "terminal_soc_final_declared" in codes
