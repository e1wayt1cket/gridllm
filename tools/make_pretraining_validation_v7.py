"""Assemble the v7 pretraining validation record and its evidence hashes.

Reads the artifacts the v7 acceptance evidence already names and writes
`pretraining_validation_results.json` beside the v7 manifests, where
`make_formal_training_manifests.py --finalize` then reads its `all_pass`. It
does not train, re-clear a day or modify a run.

`all_pass` is computed from the booleans below. The one substantive judgement
it encodes is the declared exception: a day whose price label qualifies but
whose settlement audit does not is a failure unless it is named here and
carries the measurement that explains it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from training_contract_v7 import EXPECTED_COUNTS

V7 = Path("reports/v2_cy_jn_2025/formal_training_v7")
REPORT = Path("reports/local_da_v7_2026-11-23")
AUDIT = Path("reports/local_da_v7_2026-11-24/audit/summary.json")
QUALIFICATION = Path("reports/local_da_v7_2026-11-23/qualification_cone_tol")
SMOKE_RUN = Path("runs/SMOKE_local_da_v7_c005")
SMOKE_ROUND = Path("snapshots/SMOKE_local_da_v7_c005/round_001.json")
QUALIFIED_LABELS = ("SMOOTH_PASS", "SUBGRADIENT_PASS")
EXCEPTION_MEASUREMENT = Path(
    "reports/local_da_v7_2026-11-23/qualification/cone_exceptions.json")
DECLARED_EXCEPTIONS = {
    "2022-10-02": "pricing-model cone residual 1.32e-5 against a 1e-5 bound; "
                  "the exact model's audit passes (cone 1.5e-7), every other "
                  "item on both models at or below 2.7e-8, ac_replay 7.4e-9 pu. "
                  "In the holiday block.",
    "2021-12-05": "pricing-model cone residual 1.33e-5 against a 1e-5 bound; "
                  "the exact model's audit passes (cone 1.2e-6, inside the 1e-5 "
                  "cone bound), every other item at or below 2.8e-9, ac_replay "
                  "3.3e-9 pu. In the training block.",
    "2022-11-04": "pricing-model cone residual 1.51e-5 against a 1e-5 bound; "
                  "the exact model's audit passes (cone 3.3e-7), every other "
                  "item at or below 8.5e-9, ac_replay 1.9e-9 pu. In the "
                  "training block.",
    "2022-12-02": "pricing-model cone residual 6.03e-5 against a 1e-5 bound; "
                  "the exact model's audit passes (cone 1.8e-7), every other "
                  "item at or below 1.7e-9, ac_replay 3.7e-9 pu. In the "
                  "training block.",
    "2021-12-25": "pricing-model cone residual 1.05e-5 against a 1e-5 bound; "
                  "the exact model's audit passes (cone 4.0e-7), every other "
                  "item at or below 2.3e-9, ac_replay 1.7e-9 pu. In the "
                  "validation block.",
    "2021-12-08": "pricing-model cone residual 1.15e-5 against a 1e-5 bound; "
                  "the exact model's audit passes (cone 8.2e-7), every other "
                  "item at or below 8.4e-10, ac_replay 2.7e-9 pu. In the "
                  "validation block.",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def flag_values(value):
    """Every boolean at any depth. A nested false must reach `all_pass`.

    The evidence groups nest at different depths (a check's dict, a per-day
    record, a per-split comparison), so a two-level walk would silently drop
    the deepest failures.
    """
    if isinstance(value, bool):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from flag_values(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from flag_values(item)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def qualification() -> dict:
    rows = {}
    for path in sorted(QUALIFICATION.glob("library_*.json")):
        for row in load(path)["sample"]:
            rows[row["date"]] = row
    labels = Counter(row["price_qualification"] for row in rows.values())
    labelled = {date for date, row in rows.items()
                if row["price_qualification"] in QUALIFIED_LABELS}
    settled = {date for date, row in rows.items()
               if row["qualified_for_settlement"]}
    exceptions = labelled - settled
    return {
        "days_measured": len(rows),
        "all_days_measured": len(rows) == sum(EXPECTED_COUNTS.values()),
        "smooth_pass": labels["SMOOTH_PASS"],
        "subgradient_pass": labels["SUBGRADIENT_PASS"],
        "nonsmooth_or_failed": labels["NONSMOOTH_OR_FAILED"],
        "label_qualified": len(labelled),
        "settle_qualified": len(settled),
        "settle_qualified_without_label": sorted(settled - labelled),
        "declared_exceptions": sorted(exceptions & DECLARED_EXCEPTIONS.keys()),
        "no_undeclared_exception": not (exceptions - DECLARED_EXCEPTIONS.keys()),
    }


def exceptions() -> dict:
    """The declared days, checked against their own measurement.

    A declaration is only worth its file: the exact model must audit clean and
    the nonlinear replay must pass, so the pricing model's cone residual is the
    one item standing between the day and settlement qualification.
    """
    rows = {row["date"]: row for row in load(EXCEPTION_MEASUREMENT)["days"]}
    return {
        "measured": sorted(rows),
        "covers_declared": set(rows) == set(DECLARED_EXCEPTIONS),
        "pricing_audit_failed": {date: not row["pricing_audit_passed"]
                                 for date, row in sorted(rows.items())},
        "exact_audit_passed": {date: row["exact_audit_passed"]
                               for date, row in sorted(rows.items())},
        "ac_replay_passed": {date: row["ac_replay_passed"]
                             for date, row in sorted(rows.items())},
    }


def acceptance(summary: dict, manifest: dict) -> dict:
    counts = summary["acceptance_8"]["counts"]
    return {
        "block_vs_day_price_verdict": summary["acceptance_4"]["verdict"],
        "block_vs_day_price_pass":
            summary["acceptance_4"]["verdict"] == "PASS",
        "block_vs_day_price_criterion": summary["acceptance_4"]["criterion"],
        "deviation_weight_verdict": summary["acceptance_6"]["verdict"],
        "deviation_weight_pass": summary["acceptance_6"]["verdict"] == "PASS",
        "deviation_weight_gradient_share":
            summary["acceptance_6"]["gradient_share"],
        "deviation_weight_criterion": summary["acceptance_6"]["criterion"],
        "smoke_flags_verdict": summary["acceptance_7"]["verdict"],
        "smoke_flags_pass": summary["acceptance_7"]["verdict"] == "PASS",
        "block_vs_day_gap": "recorded, no criterion",
        "feasibility_counts": counts,
        "feasibility_matches_manifest":
            {key: counts[key] == manifest["counts"][key]
             for key in ("train", "validation", "test", "holiday")},
        "feasibility_no_day_dropped": not summary["acceptance_8"]["dropped"],
    }


def launcher(bundle: dict) -> dict:
    manifest = bundle.get("manifest") or {}
    best = (SMOKE_RUN / "best" / "manifest.json")
    checks = {
        "eval_history_written": (SMOKE_RUN / "eval_history.json").exists(),
        "round_snapshot_written": SMOKE_ROUND.exists(),
        "best_checkpoint_written": best.exists(),
        "final_bundle_written": (SMOKE_RUN / "final" / "manifest.json").exists(),
        "bundle_reloaded": bool((manifest.get("data") or {}).get("pairing")),
        "bundle_level": manifest.get("level") == "bundle",
    }
    return checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-passed", action="store_true",
                        help="the full default test suite passed apart from "
                             "the named pre-existing failure")
    parser.add_argument("--tests-summary", default="")
    parser.add_argument("--manifests", type=Path, default=V7,
                        help="manifest directory the record is written beside")
    parser.add_argument("--audit", type=Path, default=AUDIT,
                        help="the audit summary the acceptance flags read")
    args = parser.parse_args(argv)
    manifests, audit = args.manifests, args.audit

    from run_formal_training import verify
    from checkpoint_loader_v2 import load_checkpoint

    manifest = load(manifests / "formal_training_manifest.json")
    data_manifest = load(manifests / "formal_training_data_manifest.json")
    summary = load(audit)
    smoke = load(REPORT / "smoke.json")
    bundle = load_checkpoint(SMOKE_RUN / "final")

    gate = verify(manifests)["checks"]
    checks = {
        # The gate already carries the data checks: payload and manifest
        # hashes, split counts, disjointness, the legacy label and the H2
        # declaration. Re-deriving them here would be a second opinion on the
        # same file, not a second check.
        "gate": dict(gate),
        "qualification": qualification(),
        "declared_exceptions_measured": exceptions(),
        "acceptance": acceptance(summary, data_manifest),
        "launcher": launcher(bundle),
        "tests": {
            "full_default_suite": bool(args.tests_passed),
            "summary": args.tests_summary or "not recorded",
        },
    }
    booleans = list(flag_values(checks))
    all_pass = bool(booleans) and all(booleans)

    evidence = [manifests / "formal_training_manifest.json",
                manifests / "formal_training_data_manifest.json",
                REPORT / "smoke.json",
                audit,
                REPORT / "RESULTS.md",
                EXCEPTION_MEASUREMENT,
                *sorted(QUALIFICATION.glob("library_*.json")),
                SMOKE_ROUND]
    payload = {
        "all_pass": all_pass,
        "training_readiness_status": (
            "GO_FORMAL_TRAINING" if all_pass else "NO_GO"),
        "scope": (
            "formal training under protocol_version 7 on the 90-day training "
            "block of the frozen library; the Test and holiday blocks are "
            "legacy-seen and never enter training or model selection; the H2 "
            "price-date holdout stays sealed; no independent-generalisation "
            "claim"),
        "protocol_version": 7,
        "candidate": manifest.get("accepted_candidate"),
        "config_sha256": manifest.get("config_sha256"),
        "checks": checks,
        "declared_exceptions": DECLARED_EXCEPTIONS,
        "residual_risks": [
            "The load is 2022 metered and the price is a 2025 Jiangnan curve: "
            "a cross-year controlled simulation, not same-period settlement.",
            "The cone bound is 1e-5, looser than the 1e-6 it replaced. It is "
            "justified by the nonlinear replay passing to 3e-11 pu on every "
            "sampled day, and it is a measured limit rather than a proof that "
            "no claimed clearance is a slack relaxation.",
            "The launcher's reduced-round path is exercised on two training "
            "days; `run_formal_training.py --seed` itself has not started a "
            "formal run, because the status gate is what this record sets.",
            "The full suite has one failure, `matplotlib.use` raising in "
            "`make_rot_comparison_figures` under the energy_env interpreter, "
            "whose matplotlib is a namespace package with no module: the same "
            "test passes under the base interpreter, so it is the environment "
            "rather than the tree.",
            "The pricing solve retries once at a relaxed barrier tolerance "
            "when a barrier stops short of its certificate while holding a "
            "point. On the final sources the 136-day measurement needed no "
            "retry, while the launcher smoke needed one block in one training "
            "episode and two in one validation day. The retry is not "
            "sufficient: a 60-episode run on the same sources lost one of 16 "
            "evaluated validation days to a pricing solve that stayed at "
            "Gurobi status 13 after the retry, with its own bounds 1.5e-7 apart "
            "and the objective within 1.4e-7 of the award's "
            "(reports/local_da_v7_2026-11-23/MIN_training_report.md).",
            "`wall_clock` is a projection from one measured day, not a "
            "bounded cost.",
        ],
        "evidence": {str(path): sha(path) for path in evidence
                     if path.exists()},
        "manifest": str(manifests / "formal_training_manifest.json"),
        "config": str(manifests / "formal_training_config.yaml"),
        "notes": {
            "split_counts": data_manifest["counts"],
            "h2_opened": data_manifest.get("h2_opened"),
            "h2_use": data_manifest.get("h2_use"),
            "smoke_days": smoke["days"],
            "day_failure": summary.get("day_failure")},
    }
    out = manifests / "pretraining_validation_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    failed = [key for group, values in checks.items() for key, value in
              values.items() if value is False]
    print(json.dumps({"all_pass": all_pass,
                      "status": payload["training_readiness_status"],
                      "failed": failed}, indent=2))
    print(f"wrote {out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
