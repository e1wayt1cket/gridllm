"""Assembles the acceptance record from the audit tables on disk."""

import collections
import csv
import json
import pathlib

D = pathlib.Path(__file__).resolve().parents[1]
TABLES = [
    "Jiangsu_Rule_Source_Register.csv",
    "independent_storage_eligibility_audit.csv",
    "independent_storage_bid_rule_audit.csv",
    "dam_mip_rule_mapping.csv",
    "ess_physical_constraint_audit.csv",
    "settlement_rule_mapping.csv",
    "price_parameter_provenance.csv",
    "rule_consistency_case_results.csv",
]
verdicts = collections.Counter()
statuses = collections.Counter()
row_counts = {}
blocked, untested = [], []
for name in TABLES:
    rows = list(csv.DictReader((D / name).open(encoding="utf-8-sig")))
    row_counts[name] = len(rows)
    for row in rows:
        item = row.get("item_id") or row.get("parameter_id") or row.get("source_id")
        if row.get("verdict"):
            verdicts[row["verdict"]] += 1
        if row.get("status"):
            statuses[row["status"]] += 1
            if row["status"] == "BLOCKED":
                blocked.append(f"{name}:{item}")
            elif row["status"] in {"NOT_TESTED", "INFERRED"}:
                untested.append(f"{name}:{item}:{row['status']}")

checks = [
    ["AC-01", "No frozen file, candidate manifest, settlement module, trainer, "
     "actor, critic, replay buffer or historical run was modified",
     "PASS", "The only writes are this audit directory; build_tables_*.py and "
     "normalize.py write inside it and probe_case.py writes its own JSON"],
    ["AC-02", "No training was started and no candidate was finalised", "PASS",
     "No trainer was invoked; no manifest file is touched"],
    ["AC-03", "Rule sources are separated by year and by evidence level",
     "PASS", "Jiangsu_Rule_Source_Register.csv: S1/S1T/S3 OFFICIAL_PRIMARY, "
     "S4/S5/S5B OFFICIAL_SECONDARY, S7 LOCAL_EXTRACTION_UNVERIFIED, S6 leads only"],
    ["AC-04", "Every storage-specific numeric rule used by V8 traces to a named "
     "clause and is flagged for provenance", "PASS",
     "price_parameter_provenance.csv rows P1-P7, P19-P24 carry evidence_level "
     "LOCAL_EXTRACTION_UNVERIFIED and the report states the consequence"],
    ["AC-05", "V2.2-based conclusions are never presented as official primary rule",
     "PASS", "Report section 1 and every LOCAL_EXTRACTION_UNVERIFIED row"],
    ["AC-06", "A storage subject is never asserted eligible for the Jiangsu "
     "day-ahead energy market", "PASS",
     "independent_storage_eligibility_audit.csv A1 is UNVERIFIED/BLOCKED; "
     "report section 2 gives the permitted wording"],
    ["AC-07", "The 96-period structure and the [0, 1500] band are exercised",
     "PASS", "Three probe days cleared on 96 periods; band asserted in "
     "dam_mip C11 and bid B3"],
    ["AC-08", "Charge/discharge exclusivity is measured, not assumed", "PASS",
     "rule_consistency_case_results.csv simultaneous_mw = 0.0 on all 12 unit rows"],
    ["AC-09", "Physical-rule violations are measured, not inferred", "PASS",
     "ess_physical_constraint_audit.csv F2/F7/F9/F10 carry measured columns for "
     "2021-06-04, 2021-12-02 and 2022-12-14"],
    ["AC-10", "Settlement floor impact on storage cash is measured", "PASS",
     "rule_consistency_case_results.csv: fleet raw payoff versus settled payoff "
     "on three days; every charge below the floor lifted to 200.0-203.1"],
    ["AC-11", "Secondary limit trigger is exercised", "PASS",
     "2022-12-14 mean_before 232.70 below the 234.6 lower bound, triggered upward"],
    ["AC-12", "Degradation and inventory are not double counted", "PASS",
     "M11 ledger identity cash - degradation + inventory = reward, max error "
     "2.3e-13 over 40 cleared unit rows"],
    ["AC-13", "AC replay is distinguished from real-time market clearing", "PASS",
     "Report section 5; dam_mip C21 and settlement E15"],
    ["AC-14", "The 2022-12-14 training-path abort is distinguished from a static "
     "clear", "PASS", "M11 replay aborts at block 8; the static 96-period window "
     "clears and passes both audits; the contrast is recorded in section 7"],
    ["AC-15", "Every finding carries exactly one permitted category", "PASS",
     "normalize.py rejects any verdict outside the five categories"],
    ["AC-16", "Every row carries an evidence status", "PASS",
     "status column present on all mapping tables"],
    ["AC-17", "No finding was fixed", "PASS",
     "Report section 9 lists six recommendations and states none is applied"],
    ["AC-18", "Formal training status is unchanged", "PASS",
     "V8_candidate_008 remains PENDING_PRETRAINING_VALIDATION; no gate was run "
     "and no launch was attempted"],
]

record = {
    "audit_id": "V8-JS-DAM-2026-12-09",
    "date": "2026-12-09",
    "object": "Every project storage unit, treated as a grid-side independent "
              "new-type storage station, against Jiangsu day-ahead energy market "
              "rules in V8_candidate_008 (config hash fb77ed15)",
    "read_only_guarantee": {
        "modified": [],
        "created": ["reports/market_mechanism_audit/V8_JS_DAM_2026-12-09/"],
        "not_touched": ["V7_candidate_009", "V8_candidate_001",
                        "V8_candidate_002 (not finalised)",
                        "V8_candidate_008 (not finalised)",
                        "local_da_clearing.py", "local_da_settlement_v8.py",
                        "local_da_accounting.py", "rl_da_env_direct.py",
                        "rl_da_direct.py", "da_quote_map_v8.py",
                        "rl_spec_direct.py", "actor/critic/replay buffers",
                        "all runs/ and snapshots/ trees"],
    },
    "checks": [{"id": c[0], "claim": c[1], "status": c[2], "evidence": c[3]}
               for c in checks],
    "verdict_counts": dict(verdicts),
    "status_counts": dict(statuses),
    "row_counts": row_counts,
    "blocked_items": blocked,
    "not_tested_or_inferred_items": untested,
    "case_results": {
        "scope": "static 96-period window, truthful quote, one clear per day, "
                 "no training and no selection",
        "days": ["2021-06-04/2025-06-02", "2021-12-02/2025-12-01",
                 "2022-12-14/2025-12-21"],
        "all_cleared": True,
        "all_price_qualification_SMOOTH_PASS": True,
        "all_physical_audit_passed": True,
        "all_ac_replay_passed": True,
    },
    "publication_limits": [
        "No row resting on the V2.2 local extraction may be cited as an "
        "official Jiangsu rule; its download chain is unverified.",
        "No result here supports an eligibility claim for a real storage station.",
        "A training reward is not a payoff; unit_cash is an economic evaluation, "
        "not market revenue.",
        "A distribution nodal dual is not a Jiangsu provincial node price.",
    ],
    "stop_condition": "MET: rule evidence collected, code mapped, small "
                      "consistency experiment run, no model or candidate touched",
}

path = D / "V8_Jiangsu_Independent_Storage_DAM_Acceptance.json"
path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
print(path.name, len(record["checks"]), "checks",
      "fail:", [c["id"] for c in record["checks"] if c["status"] != "PASS"])
print("verdicts", dict(verdicts))
print("statuses", dict(statuses))
