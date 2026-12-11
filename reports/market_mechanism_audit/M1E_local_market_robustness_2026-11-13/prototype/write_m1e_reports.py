"""Render evidence-limited reports from a frozen run and its acceptance gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_io import read_day


def write_reports(run_dir):
    run_dir = Path(run_dir).resolve()
    m1e = Path(__file__).resolve().parent.parent
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    gate = json.loads((run_dir / "gate.json").read_text(encoding="utf-8"))
    ids = [s["id"] for s in config["scenarios"]]
    days = []
    for network in config["networks"]:
        for pair in config["pairs"]:
            path = run_dir / network / (pair.replace("|", "__") + ".json")
            if path.exists():
                day = read_day(path, config["fingerprint"], ids)
                reasons = {}
                for row in day["rows"]:
                    if row["status"] != "optimal":
                        reasons["solver_failure"] = reasons.get("solver_failure", 0) + 1
                    else:
                        for name, value in row["checks"].items():
                            if name.endswith("_pass") and not value:
                                reasons[name] = reasons.get(name, 0) + 1
                days.append((network, pair, day, reasons))
    relative = run_dir.relative_to(m1e).as_posix()
    full = config["sample"] == "full53" and gate["passed"]
    multi = config["sample"] in ("stratified12", "full53") and gate["passed"]
    count = sum(d["success_count"] for _, _, d, _ in days)
    review = sum(d["review_count"] for _, _, d, _ in days)
    summary = ["# M1E Local Market Robustness", "",
               "Status: " + ("COMPLETE" if full else "INCOMPLETE"), "",
               f"Evidence: `{relative}`; fingerprint `{config['fingerprint']}`.", "",
               f"Sample: {config['sample']}; selected train pairs: {len(config['pairs'])}; "
               f"archived day/network combinations: {len(days)}; optimal scenarios: {count}; "
               f"optimal scenarios requiring review: {review}.", "",
               f"Acceptance passed: {gate['passed']}. Reason: {gate['reason']}", "",
               "No historical smoke number is adopted without archived evidence. "
               "No single-day result establishes multi-day robustness.", "",
               "## Archived daily evidence", "",
               "| Network | Training pair | Expected | Optimal | Failed | Review | Peak RSS MB | Failed checks |",
               "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for network, pair, day, reasons in days:
        summary.append(f"| {network} | {pair.replace('|', ' / ')} | {day['expected_count']} | "
                       f"{day['success_count']} | {day['failure_count']} | {day['review_count']} | "
                       f"{day['peak_rss_mb']:.1f} | {json.dumps(reasons)} |")
    summary += ["", "## Ten verification items", "",
                "| Item | Status | Evidence and limit |", "| --- | --- | --- |"]
    items = [("1. Multi-day capacity", "fleet and baseline groups"),
             ("2. Capacity / offer surface", "pcc_capacity_offer_surface.csv"),
             ("3. Individual bids", "individual_storage_price_impact.csv"),
             ("4. Fleet and opposing bids", "fleet_price_impact.csv and opposed group"),
             ("5. Nodal LMP and cash attribution", "per-clear NPZ archives, price probes and ledgers"),
             ("6. Private payoff / system welfare", "social_welfare_attribution.csv"),
             ("7. Network comparison", "network_version_comparison.csv"),
             ("8. Cycle-cost accounting", "cycle_cost_audit.md; source and algebra only"),
             ("9. Terminal inventory", "terminal_inventory_sensitivity.csv; accounting sensitivity only"),
             ("10. Capacity assumption attribution", "unlimited-import and export boundary controls")]
    for index, (name, evidence) in enumerate(items, 1):
        status = "PASS_SOURCE_AND_ALGEBRA" if index == 8 else ("MEASURED" if multi else "NOT_ESTABLISHED")
        summary.append(f"| {name} | {status} | {evidence} |")
    summary += ["", "## Accounting and limitations", "",
                "All six CSVs are under `" + relative + "/tables/`. Rows retain solve status and eligibility. "
                "Fleet summaries use eligible paired outcomes only and expose their sample denominator.", "",
                "The market maximizes declared load/charging value minus external energy and declared supply cost. "
                "The clearing objective is distinct from cash payoff and system net welfare. "
                "System welfare uses VOLL-based served-load value relative to fixed total load, external net energy cost, "
                "the existing generation offer cost proxy and physical storage degradation. "
                "Consumer and storage settlement payments are transfers, not extra system resource costs.", "",
                "Main inventory accounting uses the same external last price for initial and final energy. "
                "Endogenous nodal-price valuations are labeled sensitivities. Cycle-rate and inventory changes "
                "are post-settlement revaluations, not new dispatch or learned-policy experiments.", "",
                "PCC import capacities and the 2.5 MW export limit are unsupported engineering assumptions. "
                "Canceled export limits retain network constraints. No fictitious external supply curve is introduced.", "",
                "Historical load/price inputs establish diagnostic behavior only. D-1 forecast-error evaluation remains BLOCKED. "
                "SOCP clears with simultaneous charging/discharging, material cone slack or invalid dual prices "
                "are ineligible for claims of physical feasibility or market power. No integer model is introduced.", "",
                "## Release boundaries", "",
                "M1D is frozen. M2 and training are NOT_APPROVED. A failed single-day gate prohibits expansion "
                "to 12 days. The 53-day run additionally requires explicit authorization and a passing 12-day gate.", ""]
    (m1e / "m1e_multi_day_robustness.md").write_text("\n".join(summary), encoding="utf-8")
    decisions = ["# M1E Decision Report", "", "Status: " + ("EVIDENCE_COMPLETE" if full else "INCOMPLETE"), "",
                 f"Source run: `{relative}`. Acceptance passed: {gate['passed']}.", "",
                 "| Question | Current determination |", "| --- | --- |",
                 "| Q-E1: Finite import capacity | Research hypothesis only; production acceptance requires eligible multi-day evidence. |",
                 "| Q-E2: Cycle cost | Diagnostic clearing excludes private degradation; participant ledger uses throughput rate once. Production changes remain unapproved. |",
                 "| Q-E3: Reference bids | Zero-price reference, explicitly not a truthful-cost bid. A cost-based bid requires a separate justified economic definition. |",
                 "| Q-E4: Inventory basis | External last price is the main basis, fixed across paired bids. Four alternate bases are post-settlement sensitivities. |",
                 "| Q-E5: Production network | Standard IEEE33 is the design target, with existing load mapping. Production switch remains unapproved. |",
                 "| Q-E6: Market power | Report eligible paired price, private payoff, consumer payment and welfare changes separately. A higher LMP alone establishes neither profitable market power nor efficiency improvement. |",
                 "", "## Outstanding evidence", "",
                 f"12-day robustness established: {multi}. Full 53-day evidence established: {full}.", "",
                 "Gate failures and missing stages must be resolved before any M2 recommendation. "
                 "Evidence coverage is an acceptance criterion; positive price impact or positive profit is not.", "",
                 "M3 must represent one D-1 submission followed by 96 delivery periods, without recasting it as "
                 "96 rolling rebids. Forecast information availability and forecast-error tests remain unresolved.", ""]
    (m1e / "M1E_decision_report.md").write_text("\n".join(decisions), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    write_reports(parser.parse_args().run)
