"""Assemble the v8 direct pretraining validation record and its evidence.

Reads the artifacts the direct pre-training checks already wrote and writes
`pretraining_validation_results.json` beside the v8 manifests, where
`make_formal_training_manifests_v8.py --finalize` reads its `all_pass`. It does
not train, re-clear a day or modify a run.

`all_pass` is computed from the booleans below. Known gaps that carry no
boolean stay in `known_gaps`; none of them may be dropped to make the record
green.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from make_pretraining_validation_v7 import flag_values, load, sha
from training_contract_v7 import EXPECTED_COUNTS

V8 = Path("reports/v2_cy_jn_2025/formal_training_v8")
V7 = Path("reports/v2_cy_jn_2025/formal_training_v7")
REPORTS = Path("reports/v8")
CERTIFIED = REPORTS / "qualification_certified"
QUALIFIED_LABELS = ("SMOOTH_PASS", "SUBGRADIENT_PASS")
CERTIFICATION_VERSION = "per_period_v1"

#: Sources that decide the cleared day and its price. The v8 window changes
#: only the accepted bid band, so a byte-identical pin carries the v7
#: qualification forward; a changed pin breaks the inheritance.
SHARED_CLEARING = (
    "local_da_clearing.py", "local_da_days.py", "local_da_contracts.py",
    "local_da_accounting.py", "local_da_operating.py", "run_local_da.py",
)


def gate() -> dict:
    import run_formal_training_v8  # installs the v8 launcher mapping

    from run_formal_training import verify

    return verify(V8)["checks"]


def direct_update_path() -> dict:
    report = load(REPORTS / "direct_update_gate.json")
    return {
        "all_checks": all(report["checks"].values()),
        "checks": dict(report["checks"]),
    }


def direct_day_ledger() -> dict:
    report = load(REPORTS / "direct_day_ledger.json")
    return {
        "all_checks": all(report["checks"].values()),
        "checks": dict(report["checks"]),
    }


def direct_pairs() -> dict:
    report = load(REPORTS / "direct_pairs_plumbing.json")
    days = report.get("days") or []
    cleared = [
        all(arm.get("status") == "cleared" for arm in day["arms"].values())
        for day in days
    ]
    return {
        "days": len(days),
        "all_arms_cleared": bool(cleared) and all(cleared),
    }


def quote_diagnostics() -> dict:
    report = load(REPORTS / "quote_diagnostics_smoke.json")
    units = report.get("units") or {}
    return {
        "units": len(units),
        "records": int(report.get("records") or 0),
        "complete": len(units) == 4 and int(report.get("records") or 0) == 96,
    }


def certified_qualification() -> dict:
    """Day qualification from a per-period certificate, not the peak probe.

    The artifact is the acceptance record itself: a missing or short artifact
    measures fewer days than the frozen library and cannot pass, and a version
    other than the per-period certificate is not accepted.
    """
    rows, versions, artifact_sha = {}, set(), {}
    for path in sorted(CERTIFIED.glob("library_*.json")):
        payload = load(path)
        artifact_sha[path.name] = sha(path)
        versions.add((payload.get("certification") or {}).get("version"))
        for row in payload["sample"]:
            rows[row["date"]] = row
    v7_code = load(V7 / "formal_training_code_manifest.json")["source_sha256"]
    v8_code = load(V8 / "formal_training_code_manifest.json")["source_sha256"]
    shared = [name for name in SHARED_CLEARING
              if name in v7_code and name in v8_code]
    identity = {name: v8_code[name] == v7_code[name] for name in shared}
    labelled = {date for date, row in rows.items()
                if row["price_qualification"] in QUALIFIED_LABELS}
    settled = {date for date, row in rows.items()
               if row["qualified_for_settlement"]}
    # Settlement eligibility is the conjunction: a passing price, both physical
    # audits and the AC replay. A day failing any of them is a declared
    # unqualified day, not an exception; a settled day failing one is the
    # inconsistency the old single-period probe allowed.
    def eligible(row: dict) -> bool:
        return (row["price_qualification"] in QUALIFIED_LABELS
                and bool(row.get("physical_audit_passed"))
                and bool(row.get("exact_physical_audit_passed"))
                and bool(row.get("ac_replay_passed")))

    ineligible_settled = sorted(date for date in settled
                                if not eligible(rows[date]))
    # Which split an unqualified day falls in decides the abort loss a formal
    # run pays: a training-block day aborts on every pass over the block.
    data = load(V8 / "formal_training_data_manifest.json")
    unqualified = set(rows) - settled
    unqualified_by_split = {}
    for name in ("train", "validation", "test", "holiday"):
        loads = {pair.split("|")[0] for pair in data[f"{name}_pairs"]}
        unqualified_by_split[name] = sorted(unqualified & loads)
    return {
        "artifact": str(CERTIFIED),
        "artifact_sha256": artifact_sha,
        "tool_sha256": sha(Path("tools/qualify_days_certified.py")),
        "shared_sources": shared,
        "shared_sources_identical": bool(identity) and all(identity.values()),
        "certification_version": sorted(version or "" for version in versions),
        "per_period_certified": versions == {CERTIFICATION_VERSION},
        "days_measured": len(rows),
        "all_days_measured": len(rows) == sum(EXPECTED_COUNTS.values()),
        "label_qualified": len(labelled),
        "settle_qualified": len(settled),
        "unqualified_by_split": unqualified_by_split,
        "ineligible_settled_days": ineligible_settled,
        "settled_days_are_eligible": not ineligible_settled,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tests-passed", action="store_true",
                        help="the full default test suite passed under the "
                             "v8 direct sources")
    parser.add_argument("--tests-summary", default="")
    parser.add_argument("--manifests", type=Path, default=V8)
    args = parser.parse_args(argv)

    manifests = args.manifests
    manifest = load(manifests / "formal_training_manifest.json")
    data_manifest = load(manifests / "formal_training_data_manifest.json")

    checks = {
        "gate": gate(),
        "direct_update_path": direct_update_path(),
        "direct_day_ledger": direct_day_ledger(),
        "direct_pairs_plumbing": direct_pairs(),
        "quote_diagnostics": quote_diagnostics(),
        "clearing_qualification_certified": certified_qualification(),
        "tests": {
            "full_default_suite": bool(args.tests_passed),
            "summary": args.tests_summary or "not recorded",
        },
    }
    booleans = list(flag_values(checks))
    all_pass = bool(booleans) and all(booleans)

    evidence = [
        manifests / "formal_training_manifest.json",
        manifests / "formal_training_data_manifest.json",
        REPORTS / "direct_update_gate.json",
        REPORTS / "direct_day_ledger.json",
        REPORTS / "direct_pairs_plumbing.json",
        REPORTS / "quote_diagnostics_smoke.json",
        REPORTS / "M8_phase4b_acceptance.md",
        REPORTS / "D_direct_matd3_design.md",
        *sorted(CERTIFIED.glob("library_*.json")),
    ]
    payload = {
        "all_pass": all_pass,
        "training_readiness_status": (
            "GO_FORMAL_TRAINING" if all_pass else "NO_GO"),
        "scope": (
            "formal training under protocol_version 8, direct MATD3 on the "
            "settled day payoff, on the 90-day training block of the frozen "
            "library; Test and holiday are legacy-seen and never enter "
            "training or model selection; the H2 price-date holdout is open "
            "for price-date adaptation only; no independent-generalisation "
            "claim"),
        "protocol_version": 8,
        "candidate": manifest.get("accepted_candidate"),
        "config_sha256": manifest.get("config_sha256"),
        "checks": checks,
        "settlement_kpi": {
            "definition": "counterfactual_eval paired day clear (legacy "
                          "GridLLM engine), not the v8 certified clearing",
            "price_certification": "UNCERTIFIED_KPI: the reporting KPI has no "
                                   "per-period price certificate",
            "enters_model_selection": False,
            "enters_candidate_acceptance": False,
            "evidence": "tests/test_settlement_callgraph.py asserts the "
                        "import graph",
        },
        "certificate_scope": {
            "measured_at": "truthful quote",
            "covers": "the day clears at the truthful quote over 96 periods at "
                      "the gateway and the four storage buses (480 probes)",
            "does_not_cover": "that a policy's own quotes clear the day; only "
                              "the first formal seed's abort counters measure "
                              "that",
            "sampling_limit": "a nonsmooth region between probe points is not "
                              "detected",
        },
        "known_gaps": [
            {
                "id": "critic-quote-stability",
                "verdict": "FAIL",
                "evidence": "reports/v8/M8_phase4b_acceptance.md section 2.2",
                "carried": (
                    "the gate trainer's critic cannot stably separate the "
                    "adjacent quotes 325/375/484 on a supervised fit; the "
                    "direct protocol removes the differential reward but not "
                    "the critic architecture, so the same instability is "
                    "unmeasured here, not disproved"),
                "authority": "user decision D-015: authorise anyway",
            },
            {
                "id": "settlement-qualification-above-600",
                "verdict": "NOT_TESTED",
                "evidence": "reports/v8/qualification_certified and "
                            "reports/local_da_v7_2026-11-23/"
                            "qualification_cone_tol",
                "carried": (
                    "both 136-day records clear the settlement day at the "
                    "truthful quote on the day builder's 0-600 research "
                    "band; the v8 execution band is 0-1500 and the shared "
                    "clearing sources are byte-identical, so the measured "
                    "range carries and the above-600 quote range is not "
                    "measured"),
            },
            {
                "id": "profit-space",
                "verdict": "NOT_TESTED",
                "evidence": "reports/v8/D_direct_matd3_design.md section "
                            "Risks",
                "carried": (
                    "no run measures whether direct MATD3 earns more than the "
                    "baselines; the measured fleet headroom is +9.3/+8.6 "
                    "CNY/day for fixed-375 over truthful"),
            },
            {
                "id": "kpi-equality",
                "verdict": "NOT_TESTED",
                "evidence": "reports/v8/D_direct_matd3_design.md NOT_TESTED",
                "carried": (
                    "the training ledger is the rolling-window settlement; "
                    "counterfactual_eval clears the whole day once; the two "
                    "are not claimed to agree"),
            },
            {
                "id": "learned-policy-diagnostics",
                "verdict": "NOT_TESTED",
                "evidence": "reports/v8/D_direct_matd3_design.md NOT_TESTED",
                "carried": (
                    "quote diagnostics were read on an untrained actor; "
                    "whether quotes collapse after training is what the "
                    "first formal seed answers"),
            },
            {
                "id": "formal-run",
                "verdict": "NOT_TESTED",
                "evidence": "no run directory exists under the new candidate's "
                            "config hash; FORMAL_1e8b9f3b_seed11 belongs to "
                            "the superseded candidate 003 and is evidence only",
                "carried": "this record authorises a launch; it is not one",
            },
            {
                "id": "certificate-truthful-quote-only",
                "verdict": "NOT_TESTED",
                "evidence": "reports/v8/qualification_report.md",
                "carried": (
                    "the certificate bounds the day at the truthful quote; a "
                    "policy whose quotes abort qualified days spends the round "
                    "budget without an effective step, and the audit's "
                    "shortfall_cause names that cause rather than calling it "
                    "undertraining"),
            },
            {
                "id": "pretraining-artifacts-partial-settlement-v1",
                "verdict": "NOT_TESTED",
                "evidence": "reports/v8/direct_update_gate.json (2026-12-03), "
                            "reports/v8/direct_pairs_plumbing.json "
                            "(2026-12-03), "
                            "reports/v8/quote_diagnostics_smoke.json "
                            "(2026-12-03); the day ledger "
                            "reports/v8/direct_day_ledger.json is "
                            "settlement_v1 (2026-12-09)",
                "carried": (
                    "three of the four pretraining artifacts predate the "
                    "settlement_v1 reward change. They are read as written and "
                    "not regenerated: the update gate and pairs plumbing "
                    "exercise the optimizer and evaluation paths rather than "
                    "the reward definition, and the day ledger plus the M12 "
                    "trial measure the reward identity under settlement_v1. "
                    "Their booleans are therefore carried evidence, not a "
                    "measurement of the current reward"),
            },
            {
                "id": "v7-v8-exposure-not-comparable",
                "verdict": "NOT_TESTED",
                "evidence": "reports/v8/qualification_report.md",
                "carried": (
                    "v8 runs 12-15 rounds and 1080-1350 episodes; v7 ran 10-15 "
                    "and 900-1350, so no round, episode or step count is "
                    "comparable across the two protocols"),
            },
        ],
        "residual_risks": [
            "The load is 2022 metered and the price is a 2025 Jiangnan curve: "
            "a cross-year controlled simulation, not same-period settlement.",
            "The cone bound is 1e-5, looser than the 1e-6 it replaced; a "
            "measured limit, not a proof that no clearance is a relaxation.",
            "A day that fails CLEAR_UNPROVEN can take minutes of retries; "
            "the training order keeps it, so a formal seed pays that cost.",
            "One seed at a time: each seed holds its own buffer, networks "
            "and solver process.",
            "A populated run directory for the same id is a refusal, not a "
            "prompt to delete.",
        ],
        "user_decisions": {
            "D-015": (
                "the user authorised formal training under the direct MATD3 "
                "protocol on 2026-12-02, with M8's critic FAIL recorded as an "
                "accepted residual risk"),
        },
        "evidence": {str(path): sha(path) for path in evidence
                     if path.exists()},
        "manifest": str(manifests / "formal_training_manifest.json"),
        "config": str(manifests / "formal_training_config.yaml"),
        "notes": {
            "split_counts": data_manifest["counts"],
            "h2_opened": data_manifest.get("h2_opened"),
            "h2_use": data_manifest.get("h2_use"),
        },
    }
    out = manifests / "pretraining_validation_results.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    failed = [key for group, values in checks.items() for key, value in
              values.items() if isinstance(value, bool) and value is False]
    print(json.dumps({"all_pass": all_pass,
                      "status": payload["training_readiness_status"],
                      "failed": failed}, indent=2))
    print(f"wrote {out}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
