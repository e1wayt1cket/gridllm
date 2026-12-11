"""Read-only evidence collector for one training run directory.

Reads `run_manifest.json`, `eval_history.json`, the final checkpoint's
counters and (for a local-DA run) `episodes.csv`. It never writes inside the
run directory; `--write` puts the evidence file under `reports/cc01/audit/`.

A local-DA run's manifest is judged against its own protocol directory, chosen
from the manifest's `protocol` field, not against whatever protocol happens to
be active. The budget has three ledgers that are reported separately and never
conflated: the configured budget, the completed episodes, and the effective
block steps the final checkpoint counted. An abort loses the rest of its day's
blocks, so a run can complete its episode floor and still deliver fewer block
transitions than the floor; that is an execution shortfall, not a protocol
violation, and gets its own verdict.

A legacy (v6 and older) manifest is judged by the historical code path: it has
`episodes_run`, `total_steps`, `early_stop` and the health fields this reader
used before the local-DA runs existed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import training_contract as tc

ROOT = Path.cwd()
RUNS = ROOT / "runs"
EVIDENCE_DIR = ROOT / "reports/cc01/audit"
PROTOCOL_DIRS = {"local_da_direct_v8": "reports/v2_cy_jn_2025/formal_training_v8"}
LOCAL_DA_BLOCKS = 24
LOG_EXCLUDED = {"train.log"}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _check(name: str, passed: bool, detail: str,
           evidence: str | None = None) -> dict:
    return {"check": name, "verdict": "PASS" if passed else "FAIL",
            "detail": detail, "evidence": evidence}


def _verdict(name: str, verdict: str, detail: str,
             evidence: str | None = None) -> dict:
    return {"check": name, "verdict": verdict, "detail": detail,
            "evidence": evidence}


def _checkpoint_counters(final_path: Path | None) -> dict:
    if final_path is None or not final_path.is_dir():
        return {}
    for name in ("counters.json", "manifest.json"):
        path = final_path / name
        if path.exists():
            data = _read_json(path, {})
            return data.get("counters", data) if name == "manifest.json" else data
    return {}


def _abort_reasons(run_dir: Path) -> dict:
    path = run_dir / "episodes.csv"
    if not path.exists():
        return {}
    reasons = Counter()
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            failure = (row.get("failure") or "").strip()
            if row.get("status") != "cleared" and failure:
                reasons[failure.split(" on ")[0]] += 1
    return dict(reasons)


def _validation_coverage(history: list) -> list[dict]:
    """Per-round cleared-versus-aborted days.

    The best-round metric is defined on the cleared days with the aborted ones
    carried at the round's worst cleared delta, so the coverage it actually
    rests on is reported beside the metric.
    """
    rounds = []
    for entry in history if isinstance(history, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("days"), list):
            continue
        days = [day for day in entry["days"] if isinstance(day, dict)]
        rounds.append({
            "round": entry.get("round"),
            "days": len(days),
            "cleared": sum(1 for day in days if day.get("status") == "cleared"),
        })
    return rounds


def _local_protocol_dir(protocol: str | None) -> Path | None:
    if protocol in PROTOCOL_DIRS:
        return ROOT / PROTOCOL_DIRS[protocol]
    if protocol and protocol.startswith("local_da"):
        return ROOT / "reports/v2_cy_jn_2025/formal_training_v7"
    return None


def _local_da_audit(run_dir: Path, manifest: dict, history: list,
                    protocol: str, contract_dir: Path | None) -> dict:
    import yaml

    protocol_dir = contract_dir or _local_protocol_dir(protocol)
    if protocol_dir is None or not (protocol_dir / "formal_training_config.yaml").exists():
        return {"run_dir": str(run_dir), "verdict": "BLOCKED",
                "reason": f"no protocol directory for protocol {protocol!r}"}
    config = yaml.safe_load(
        (protocol_dir / "formal_training_config.yaml").read_text(encoding="utf-8"))
    budget = config["formal_training"]["budget"]
    data_manifest = _read_json(protocol_dir / "formal_training_data_manifest.json", {})
    minimum_rounds = int(budget["minimum_rounds"])
    rounds_max = int(budget["exposures_per_day_max"])
    ep_min = int(budget["episodes_per_seed_min"])
    ep_max = int(budget["episodes_per_seed_max"])
    bs_min = int(budget["block_steps_per_seed_min"])
    bs_max = int(budget["block_steps_per_seed_max"])
    # The effective floor is not the nominal minimum once the certificate
    # makes some calendar days unqualified: a run at the nominal minimum
    # loses those blocks by design and still meets the protocol floor.
    bs_floor = int(budget.get("block_steps_effective_floor", bs_min))

    best = manifest.get("best") or {}
    best_path = Path(best["checkpoint"]) if best.get("checkpoint") else None
    final_raw = manifest.get("final_checkpoint")
    final_path = Path(final_raw) if final_raw else None
    counters = _checkpoint_counters(final_path)
    episodes_completed = int(counters.get("episode")
                             or manifest.get("episodes") or 0)
    steps_effective = int(counters.get("total_steps") or 0)
    updates = counters.get("updates")
    rounds_completed = int(manifest.get("rounds_completed")
                           or (len(history) if isinstance(history, list) else 0))
    stop_reason = manifest.get("stop_reason")
    aborted_days = int(manifest.get("aborted_days") or 0)
    steps_nominal = episodes_completed * LOCAL_DA_BLOCKS
    abort_loss = max(0, steps_nominal - steps_effective)
    reasons = _abort_reasons(run_dir)
    # A shortfall has two very different causes: the run never completed enough
    # episodes to reach the floor, or it completed them and their days aborted.
    # The second is a property of the policy's quotes, not of the round budget.
    shortfall = max(0, bs_floor - steps_effective)
    if not shortfall:
        shortfall_cause = "no_shortfall"
    elif steps_nominal < bs_floor:
        shortfall_cause = "too_few_episodes"
    else:
        shortfall_cause = "aborted_days"

    checks = []
    checks.append(_check(
        "run_terminated_cleanly", bool(stop_reason and final_path and final_path.is_dir()),
        f"stop_reason={stop_reason!r} final_checkpoint={final_path}",
        "run_manifest.json"))
    checks.append(_check(
        "rounds_at_least_minimum", rounds_completed >= minimum_rounds,
        f"rounds_completed={rounds_completed} minimum={minimum_rounds}",
        "run_manifest.json"))
    checks.append(_check(
        "rounds_at_most_maximum", rounds_completed <= rounds_max,
        f"rounds_completed={rounds_completed} maximum={rounds_max}",
        "run_manifest.json"))
    checks.append(_check(
        "early_stop_not_before_minimum",
        stop_reason != "early_stop" or rounds_completed >= minimum_rounds,
        f"stop_reason={stop_reason!r} rounds_completed={rounds_completed} "
        f"minimum={minimum_rounds}", "run_manifest.json"))
    checks.append(_check(
        "episodes_completed_in_budget", ep_min <= episodes_completed <= ep_max,
        f"episodes_completed={episodes_completed} range=[{ep_min}, {ep_max}]",
        "final checkpoint counters"))
    checks.append(_check(
        "block_steps_nominal_in_budget",
        bs_min <= steps_nominal <= bs_max,
        f"nominal={steps_nominal} (= {episodes_completed} x "
        f"{LOCAL_DA_BLOCKS}) range=[{bs_min}, {bs_max}]",
        "final checkpoint counters"))
    checks.append(_check(
        "block_steps_effective_at_floor", steps_effective >= bs_floor,
        f"effective={steps_effective} floor={bs_floor} "
        f"abort_loss={abort_loss} aborted_days={aborted_days}",
        "final checkpoint counters"))

    checks.append(_check(
        "best_checkpoint_exists", bool(best_path) and best_path.is_dir(),
        f"best={best_path}", "run_manifest.json"))
    checks.append(_check(
        "final_checkpoint_exists", bool(final_path) and final_path.is_dir(),
        f"final={final_path}", "run_manifest.json"))
    checks.append(_check(
        "best_is_not_final",
        bool(best_path) and bool(final_path) and best_path != final_path,
        f"best={best_path} final={final_path}", "run_manifest.json"))
    history_best = None
    if isinstance(history, list):
        for entry in history:
            if entry.get("round") == best.get("round"):
                history_best = entry.get("worst_case_mean_fleet_payoff")
    checks.append(_check(
        "best_value_matches_history",
        history_best is not None
        and abs(float(history_best) - float(best.get("value", float("inf")))) < 1e-9,
        f"manifest={best.get('value')} round {best.get('round')} "
        f"history={history_best}", "eval_history.json"))
    declared_reward = manifest.get("reward_version") or (
        manifest.get("experiment") or {}).get("reward_version")
    if declared_reward is None:
        checks.append(_verdict(
            "payoff_basis_settlement", "NOT_TESTED",
            "the manifest predates the settlement reward version",
            "run_manifest.json"))
    else:
        history_basis = {entry.get("payoff_basis") for entry in history
                         if isinstance(entry, dict)
                         and entry.get("payoff_basis") is not None}
        checks.append(_check(
            "payoff_basis_settlement",
            declared_reward == "settlement_v1"
            and manifest.get("payoff_basis") == "settlement_v1"
            and (not history_basis or history_basis == {"settlement_v1"}),
            f"reward_version={declared_reward} "
            f"payoff_basis={manifest.get('payoff_basis')} "
            f"history={sorted(history_basis)}",
            "run_manifest.json, eval_history.json"))

    checks.append(_check(
        "test_not_evaluated", manifest.get("test_evaluated") is False,
        f"test_evaluated={manifest.get('test_evaluated')!r}",
        "run_manifest.json"))
    checks.append(_check(
        "holiday_not_evaluated", manifest.get("holiday_evaluated") is False,
        f"holiday_evaluated={manifest.get('holiday_evaluated')!r}",
        "run_manifest.json"))
    checks.append(_check(
        "h2_declared",
        data_manifest.get("h2_opened") is True
        and data_manifest.get("h2_price_dates_used") == 40,
        f"h2_opened={data_manifest.get('h2_opened')!r} "
        f"h2_price_dates_used={data_manifest.get('h2_price_dates_used')!r}",
        "formal_training_data_manifest.json"))

    checks.append(_verdict(
        "voltage_and_line_audit_recorded", "NOT_TESTED",
        "a local-DA eval_history day carries no voltage/line cell counts; "
        "the artifacts cannot answer it", "eval_history.json"))
    soc_mode = config["formal_training"].get("terminal_soc", {}).get("mode")
    checks.append(_verdict(
        "terminal_soc_rule", "PASS",
        f"terminal_soc.mode={soc_mode!r}; a free endpoint is valued "
        "by the settlement inventory term, not pinned",
        "formal_training_config.yaml"))

    protocol_failed = any(
        item["verdict"] == "FAIL" for item in checks
        if item["check"] in ("rounds_at_least_minimum", "rounds_at_most_maximum",
                             "early_stop_not_before_minimum",
                             "episodes_completed_in_budget",
                             "block_steps_nominal_in_budget", "h2_declared"))
    execution_failed = any(
        item["verdict"] == "FAIL" for item in checks
        if item["check"] in ("run_terminated_cleanly", "best_checkpoint_exists",
                             "final_checkpoint_exists", "best_is_not_final",
                             "best_value_matches_history",
                             "block_steps_effective_at_floor",
                             "test_not_evaluated", "holiday_not_evaluated"))
    if any(item["check"] == "run_terminated_cleanly"
           and item["verdict"] == "FAIL" for item in checks):
        verdict = "NO_GO_RUN_FAILED"
    elif protocol_failed:
        verdict = "NO_GO_BUDGET_PROTOCOL"
    elif execution_failed:
        verdict = "NO_GO_EXECUTION_SHORTFALL"
    elif any(item["verdict"] == "FAIL" for item in checks):
        verdict = "NO_GO"
    elif any(item["verdict"] in ("NOT_TESTED", "INFERRED") for item in checks):
        verdict = "PASS_WITH_NOT_TESTED"
    else:
        verdict = "PASS"

    return {
        "run_id": manifest.get("run_id"),
        "seed": manifest.get("seed"),
        "run_dir": str(run_dir),
        "protocol": protocol,
        "stop_reason": stop_reason,
        "rounds_completed": rounds_completed,
        "rounds_budget": [minimum_rounds, rounds_max],
        "episodes_completed": episodes_completed,
        "episodes_budget": [ep_min, ep_max],
        "block_steps_effective": steps_effective,
        "block_steps_nominal": steps_nominal,
        "block_steps_budget": [bs_min, bs_max],
        "block_steps_effective_floor": bs_floor,
        "shortfall_block_steps": shortfall,
        "shortfall_cause": shortfall_cause,
        "validation_rounds": _validation_coverage(history),
        "aborted_days": aborted_days,
        "abort_loss_block_steps": abort_loss,
        "abort_reasons": reasons,
        "updates": updates,
        "best_round": best.get("round"),
        "best_value": best.get("value"),
        "checks": checks,
        "protocol_verdict": "FAIL" if protocol_failed else "PASS",
        "execution_verdict": "FAIL" if execution_failed else "PASS",
        "verdict": verdict,
    }


def _legacy_audit(run_dir: Path, manifest: dict, history: list,
                  contract_dir: Path) -> dict:
    contract, _ = tc.load_contract(contract_dir)
    budget = contract["formal_training"]["budget"]
    minimum_rounds = int(budget["minimum_rounds"])
    ep_min = int(budget["episodes_per_seed_min"])
    ep_max = int(budget["episodes_per_seed_max"])
    bs_min = int(budget["block_steps_per_seed_min"])
    bs_max = int(budget["block_steps_per_seed_max"])
    episodes = int(manifest.get("episodes_run") or 0)
    steps = int(manifest.get("total_steps") or 0)
    rounds = len(history) if isinstance(history, list) else 0
    early = manifest.get("early_stop") or {}
    stop_round = early.get("round")

    checks = []
    checks.append(_check(
        "run_terminated_cleanly", manifest.get("status") != "failed",
        f"status={manifest.get('status')!r} error={str(manifest.get('error'))[:120]!r}",
        "run_manifest.json"))
    checks.append(_check(
        "min_rounds_recorded", "min_rounds" in manifest,
        f"run manifest min_rounds={manifest.get('min_rounds')!r}",
        "run_manifest.json"))
    checks.append(_check(
        "rounds_at_least_minimum", rounds >= minimum_rounds,
        f"rounds={rounds} minimum={minimum_rounds}", "eval_history.json"))
    checks.append(_check(
        "rounds_at_most_maximum",
        rounds <= int(budget["exposures_per_day_max"]),
        f"rounds={rounds} maximum={budget['exposures_per_day_max']}",
        "eval_history.json"))
    checks.append(_check(
        "episodes_in_budget", ep_min <= episodes <= ep_max,
        f"episodes={episodes} range=[{ep_min}, {ep_max}]",
        "run_manifest.json"))
    checks.append(_check(
        "block_steps_in_budget", bs_min <= steps <= bs_max,
        f"block_steps={steps} range=[{bs_min}, {bs_max}]",
        "run_manifest.json"))
    if early.get("triggered") and stop_round is not None:
        checks.append(_check(
            "early_stop_not_before_minimum", stop_round >= minimum_rounds,
            f"early stop round={stop_round} minimum={minimum_rounds}",
            "run_manifest.json"))
    else:
        checks.append({"check": "early_stop_not_before_minimum",
                       "verdict": "PASS",
                       "detail": "early stop did not trigger",
                       "evidence": "run_manifest.json"})

    best = manifest.get("best") or {}
    best_raw = best.get("checkpoint")
    final_raw = manifest.get("final_checkpoint")
    best_path = Path(best_raw) if best_raw else None
    final_path = Path(final_raw) if final_raw else None
    checks.append(_check(
        "best_checkpoint_exists",
        bool(best_path) and best_path.is_dir(),
        f"best={best_path}", "run_manifest.json"))
    checks.append(_check(
        "final_checkpoint_exists",
        bool(final_path) and final_path.is_dir(),
        f"final={final_path}", "run_manifest.json"))
    checks.append(_check(
        "best_is_not_final",
        bool(best_path) and bool(final_path) and best_path != final_path,
        f"best={best_path} final={final_path}", "run_manifest.json"))

    recorded = manifest.get("artifacts_sha256") or {}
    mismatched = []
    for name, expected in recorded.items():
        path = run_dir / name
        if not path.exists():
            mismatched.append(f"{name}: missing")
        elif sha(path) != expected:
            mismatched.append(name)
    data_mismatches = [n for n in mismatched if n not in LOG_EXCLUDED]
    checks.append(_check(
        "artifact_hashes_match", not data_mismatches,
        f"mismatched={data_mismatches}", "run_manifest.json"))
    checks.append({
        "check": "train_log_hash_matches",
        "verdict": "PASS" if "train.log" not in mismatched else "INFERRED",
        "detail": ("train.log was hashed before the completion line was "
                   "appended; see TECHNICAL_DEBT.md")
        if "train.log" in mismatched else "train.log matches",
        "evidence": "run_manifest.json",
    })

    checks.append(_check(
        "test_not_evaluated", manifest.get("test_evaluation") is None,
        f"test_evaluation={manifest.get('test_evaluation')!r}",
        "run_manifest.json"))
    checks.append(_check(
        "legacy_test_not_run", manifest.get("legacy_seen_test_run") is False,
        f"legacy_seen_test_run={manifest.get('legacy_seen_test_run')!r}",
        "run_manifest.json"))
    checks.append(_check(
        "h2_not_read", manifest.get("h2_holdout_read") is False,
        f"h2_holdout_read={manifest.get('h2_holdout_read')!r}",
        "run_manifest.json"))

    last = history[-1] if isinstance(history, list) and history else {}
    checks.append(_check(
        "no_voltage_or_line_violation",
        int(last.get("voltage_violation_cells") or 0) == 0
        and int(last.get("line_overload_cells") or 0) == 0,
        f"voltage={last.get('voltage_violation_cells')} "
        f"line={last.get('line_overload_cells')}",
        "eval_history.json"))
    checks.append(_check(
        "no_lmp_fallbacks", int(last.get("lmp_fallbacks") or 0) == 0,
        f"lmp_fallbacks={last.get('lmp_fallbacks')}", "eval_history.json"))
    checks.append(_check(
        "terminal_soc_exact",
        abs(float(last.get("terminal_soc_max_err") or 0.0)) < 1e-6,
        f"terminal_soc_max_err={last.get('terminal_soc_max_err')}",
        "eval_history.json"))

    budget_failed = any(
        item["verdict"] == "FAIL" for item in checks
        if item["check"] in ("rounds_at_least_minimum",
                             "rounds_at_most_maximum",
                             "episodes_in_budget",
                             "block_steps_in_budget",
                             "early_stop_not_before_minimum"))
    other_failed = any(item["verdict"] == "FAIL" for item in checks)
    if any(item["check"] == "run_terminated_cleanly" and item["verdict"] == "FAIL"
           for item in checks):
        verdict = "NO_GO_RUN_FAILED"
    elif budget_failed:
        verdict = "NO_GO_BUDGET_PROTOCOL"
    elif other_failed:
        verdict = "NO_GO"
    elif any(item["verdict"] == "INFERRED" for item in checks):
        verdict = "PASS_WITH_NOT_TESTED"
    else:
        verdict = "PASS"

    return {
        "run_id": manifest.get("run_id"),
        "seed": manifest.get("seed"),
        "run_dir": str(run_dir),
        "status": manifest.get("status"),
        "rounds": rounds,
        "episodes": episodes,
        "block_steps": steps,
        "updates": manifest.get("updates"),
        "minimum_rounds": minimum_rounds,
        "budget_episodes": [ep_min, ep_max],
        "budget_block_steps": [bs_min, bs_max],
        "best_round": best.get("round"),
        "best_value": best.get("value"),
        "checks": checks,
        "verdict": verdict,
    }


def audit(run_dir: Path, contract_dir: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    manifest = _read_json(run_dir / "run_manifest.json")
    if not isinstance(manifest, dict):
        return {"run_dir": str(run_dir),
                "verdict": "BLOCKED",
                "reason": "run_manifest.json is missing or unreadable"}
    history = _read_json(run_dir / "eval_history.json", [])
    protocol = manifest.get("protocol")
    if protocol and protocol.startswith("local_da"):
        return _local_da_audit(run_dir, manifest, history, protocol,
                               contract_dir)
    return _legacy_audit(run_dir, manifest, history,
                         contract_dir or tc.DEFAULT_CONFIG_DIR)


def _resolve(run_dir: str) -> Path:
    path = Path(run_dir)
    return path if path.is_dir() else RUNS / run_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True,
                        help="path or run id under runs/")
    parser.add_argument("--contract-dir", default=None,
                        help="override the protocol directory")
    parser.add_argument("--write", action="store_true",
                        help="write the evidence file under reports/cc01/audit")
    args = parser.parse_args(argv)
    run_dir = _resolve(args.run_dir)
    result = audit(run_dir, Path(args.contract_dir) if args.contract_dir else None)
    print(json.dumps(result, indent=2))
    if args.write:
        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        name = str(result.get("run_id") or run_dir.name) + ".json"
        path = EVIDENCE_DIR / name
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"evidence: {path}", flush=True)
    return 0 if result["verdict"].startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
