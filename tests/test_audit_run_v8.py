"""The local-DA audit keeps the protocol ledger and the execution ledger apart.

A run can complete its configured episodes and still deliver fewer block
transitions than the floor because an aborted day loses its remaining blocks.
That is an execution shortfall, not a protocol violation.

The fixture reads the frozen budget instead of hard-coding it, so a re-freeze
does not turn a ledger test into a budget test.
"""

import json

import audit_run
import yaml

BLOCKS_PER_DAY = 24


def frozen_budget():
    """The budget `audit` grades this protocol against."""
    path = (audit_run._local_protocol_dir("local_da_direct_v8")
            / "formal_training_config.yaml")
    return yaml.safe_load(path.read_text(encoding="utf-8"))[
        "formal_training"]["budget"]


def make_run(tmp_path, *, total_steps, episodes=None):
    budget = frozen_budget()
    episodes = int(budget["episodes_per_seed_min"]) if episodes is None else episodes
    rounds = int(budget["minimum_rounds"])
    best = tmp_path / "best" / "checkpoints" / "step_00000007"
    final = tmp_path / "final" / "checkpoints" / f"step_{total_steps:08d}"
    for path in (best, final):
        path.mkdir(parents=True)
    (final / "counters.json").write_text(json.dumps(
        {"episode": episodes, "total_steps": total_steps, "updates": 1}))
    (tmp_path / "run_manifest.json").write_text(json.dumps({
        "run_id": "FORMAL_test", "protocol": "local_da_direct_v8", "seed": 11,
        "episodes": episodes, "aborted_days": 38, "rounds_completed": rounds,
        "stop_reason": "early_stop", "test_evaluated": False,
        "holiday_evaluated": False,
        "best": {"round": 7, "value": -9.8, "checkpoint": str(best)},
        "final_checkpoint": str(final),
    }))
    days = [{"pair_id": f"2020-01-{index:02d}|2025-01-{index:02d}",
             "status": "cleared" if index < 13 else "aborted",
             "failure": "" if index < 13 else "CLEAR_UNPROVEN"}
            for index in range(18)]
    (tmp_path / "eval_history.json").write_text(json.dumps(
        [{"round": 7, "worst_case_mean_fleet_payoff": -9.8, "days": days}]))
    (tmp_path / "episodes.csv").write_text(
        "episode,round,status,failure,total_steps\n"
        "1,0,cleared,,24\n"
        "2,0,aborted,DIRECTIONS_FAILED on 2022-09-20 block 2,"
        f"{episodes * BLOCKS_PER_DAY}\n")
    return tmp_path


def test_an_abort_shortfall_is_not_a_protocol_violation(tmp_path):
    budget = frozen_budget()
    total_steps = int(budget["block_steps_effective_floor"]) - 573
    result = audit_run.audit(make_run(tmp_path, total_steps=total_steps))
    assert result["protocol_verdict"] == "PASS"
    assert result["execution_verdict"] == "FAIL"
    assert result["verdict"] == "NO_GO_EXECUTION_SHORTFALL"
    assert result["block_steps_nominal"] == \
        int(budget["episodes_per_seed_min"]) * BLOCKS_PER_DAY
    assert result["abort_loss_block_steps"] == \
        result["block_steps_nominal"] - total_steps
    # The shortfall has to name its cause: the episodes were completed, so the
    # lost blocks are aborts and not a missing round budget.
    assert result["shortfall_cause"] == "aborted_days"
    assert result["validation_rounds"] == [
        {"round": 7, "days": 18, "cleared": 13}]


def test_a_run_that_stopped_short_of_its_episodes_is_named_as_such(tmp_path):
    budget = frozen_budget()
    short = int(budget["episodes_per_seed_min"]) - 200
    result = audit_run.audit(make_run(tmp_path, total_steps=0, episodes=short))
    assert result["shortfall_cause"] == "too_few_episodes"


def test_a_full_ledger_passes_with_its_untested_items_named(tmp_path):
    budget = frozen_budget()
    # The certificate's worst case: every unqualified calendar day loses all
    # of its blocks, at the minimum round count.
    worst_case_loss = int(budget["minimum_rounds"]) * 10 * BLOCKS_PER_DAY
    total_steps = int(budget["block_steps_per_seed_min"]) - worst_case_loss
    result = audit_run.audit(make_run(tmp_path, total_steps=total_steps))
    assert result["execution_verdict"] == "PASS"
    assert result["verdict"] == "PASS_WITH_NOT_TESTED"
    assert result["shortfall_cause"] == "no_shortfall"
    assert result["validation_rounds"] == [
        {"round": 7, "days": 18, "cleared": 13}]
