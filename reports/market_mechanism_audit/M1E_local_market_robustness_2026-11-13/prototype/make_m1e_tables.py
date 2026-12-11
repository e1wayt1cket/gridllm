"""Rebuild six CSVs from exactly one frozen run, without market solves."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import statistics

from audit_io import atomic_json, read_day
from audit_checks import inventory_metrics
from experiment_spec import BASES, RATES

METRICS = ("clearing_objective_cny", "ess_charge_mwh", "ess_discharge_mwh",
           "ess_terminal_mwh", "ess_revenue_cny", "ess_purchase_cny", "ess_cycle_cost_cny",
           "ess_net_cash_cny", "ess_net_after_cycle_cny", "terminal_value_cny", "net_economic_cny",
           "welfare_no_cycle_cny", "welfare_cny", "welfare_total_cny", "external_cost_cny",
           "generation_offer_cost_cny", "consumer_payment_cny", "merchant_balance_cny",
           "pcc_rent_cny", "import_mwh", "export_mwh", "loss_mwh", "unserved_mwh",
           "voll_cost_cny", "lmp_mean", "lmp_max", "lmp_pcc_mean", "price_mean", "price_last",
           "periods_at_cap", "bind_share", "voltage_min_pu", "voltage_max_pu", "line_util_max",
           "break_even_cycle_rate_cash_only", "break_even_cycle_rate_economic")
IDS = ("sample", "network", "pair_key", "id", "group", "reference_id", "cap_mw",
       "export_limit_mw", "price_scale", "price_upper", "common_offer", "unit", "status",
       "eligible", "reference_eligible", "reason")
DELTAS = tuple("d_" + name for name in ("lmp_mean", "ess_net_cash_cny", "net_economic_cny",
                "welfare_cny", "welfare_total_cny", "consumer_payment_cny", "pcc_rent_cny",
                "ess_discharge_mwh", "ess_charge_mwh"))
UNIT_FIELDS = ("own_cash_base", "own_cash_after", "own_net_economic_base", "own_net_economic_after")


class CsvArtifact:
    def __init__(self, path, fields):
        self.path, self.fields = Path(path), list(fields)
        self.temporary = self.path.with_suffix(".csv.tmp")
        self.handle = self.temporary.open("w", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.fields, extrasaction="raise")
        self.writer.writeheader()
        self.count = 0

    def write(self, row):
        self.writer.writerow({k: row.get(k, "") for k in self.fields})
        self.count += 1

    def finish(self):
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        os.replace(self.temporary, self.path)


def build(run_dir):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    output = run_dir / "tables"
    output.mkdir(exist_ok=True)
    fields = IDS + METRICS + DELTAS
    artifacts = {
        "surface": CsvArtifact(output / "pcc_capacity_offer_surface.csv", fields),
        "individual": CsvArtifact(output / "individual_storage_price_impact.csv", fields + UNIT_FIELDS),
        "welfare": CsvArtifact(output / "social_welfare_attribution.csv", fields),
        "inventory": CsvArtifact(output / "terminal_inventory_sensitivity.csv", IDS + (
            "basis", "endogenous_valuation", "cycle_rate", "terminal_value_cny",
            "ess_net_after_cycle_cny", "net_economic_cny", "welfare_cny", "d_net_economic_cny")),
        "fleet": CsvArtifact(output / "fleet_price_impact.csv", (
            "sample", "network", "cap_mw", "common_offer", "n_expected_days", "n_observed_days",
            "n_eligible_days", "d_lmp_mean", "d_net_cash_mean", "d_net_economic_mean",
            "d_net_economic_median", "d_net_economic_p10", "d_net_economic_p90", "share_days_economic_up")),
        "network": CsvArtifact(output / "network_version_comparison.csv", (
            "sample", "pair_key", "id", "cap_mw", "pair_complete", "pair_eligible",
            "standard_lmp_mean", "legacy_lmp_mean", "d_lmp_mean", "d_net_economic_cny",
            "d_welfare_cny")),
    }
    counts = dict(expected_day_networks=len(config["pairs"]) * len(config["networks"]),
                  observed_day_networks=0, expected_scenarios=0, successful_scenarios=0,
                  failed_scenarios=0, review_scenarios=0)
    cells, paired = {}, {}
    ids = [s["id"] for s in config["scenarios"]]
    for network in config["networks"]:
        for pair in config["pairs"]:
            path = run_dir / network / (pair.replace("|", "__") + ".json")
            if not path.exists():
                continue
            day = read_day(path, config["fingerprint"], ids)
            if day["network"] != network or day["pair_key"] != pair:
                raise ValueError("Daily identity mismatch")
            counts["observed_day_networks"] += 1
            for key, source in (("expected_scenarios", "expected_count"),
                                ("successful_scenarios", "success_count"),
                                ("failed_scenarios", "failure_count"), ("review_scenarios", "review_count")):
                counts[key] += day[source]
            by_id = {r["id"]: r for r in day["rows"]}
            for row in day["rows"]:
                reference = by_id.get(row["reference_id"]) if row["reference_id"] else row
                success = row["status"] == "optimal"
                ref_success = reference is not None and reference["status"] == "optimal"
                reference_eligible = ref_success and reference["eligible"]
                record = {k: row.get(k, "") for k in IDS}
                record.update(sample=config["sample"], network=network, pair_key=pair,
                              cap_mw="unlimited" if row["cap_mw"] is None else row["cap_mw"],
                              export_limit_mw="unlimited" if row["export_limit_mw"] is None else row["export_limit_mw"],
                              reference_eligible=bool(reference_eligible))
                if success:
                    missing = set(METRICS) - row["metrics"].keys()
                    if missing:
                        raise ValueError(f"Missing required table fields: {sorted(missing)}")
                    record.update(row["metrics"])
                    if ref_success:
                        for key in DELTAS:
                            metric = key[2:]
                            record[key] = row["metrics"][metric] - reference["metrics"][metric]
                artifacts["surface"].write(record)
                artifacts["welfare"].write(record)
                if row["group"] == "individual":
                    if success and ref_success:
                        own, base = row["units"][row["unit"]], reference["units"][row["unit"]]
                        record.update(own_cash_base=base["net_cash_cny"], own_cash_after=own["net_cash_cny"],
                                      own_net_economic_base=base["net_economic_cny"],
                                      own_net_economic_after=own["net_economic_cny"])
                    artifacts["individual"].write(record)
                if success:
                    for rate in RATES:
                        for basis in BASES:
                            economic = inventory_metrics(row["metrics"], row["units"], rate, basis)
                            detail = dict(record, basis=basis, cycle_rate=rate,
                                          endogenous_valuation=basis in ("own_bus_last_lmp", "fleet_day_mean_lmp"))
                            detail.update(economic)
                            if ref_success:
                                other = inventory_metrics(reference["metrics"], reference["units"], rate, basis)
                                detail["d_net_economic_cny"] = economic["net_economic_cny"] - other["net_economic_cny"]
                            artifacts["inventory"].write(detail)
                if row["group"] == "fleet":
                    key = (network, record["cap_mw"], row["common_offer"])
                    cell = cells.setdefault(key, {"observed": 0, "deltas": []})
                    cell["observed"] += 1
                    if success and row["eligible"] and reference_eligible:
                        cell["deltas"].append(tuple(record[k] for k in (
                            "d_lmp_mean", "d_ess_net_cash_cny", "d_net_economic_cny")))
                if row["group"] == "baseline":
                    paired.setdefault((pair, row["id"], record["cap_mw"]), {})[network] = (
                        row.get("metrics"), bool(success and row["eligible"]))
    for (network, cap, offer), cell in sorted(cells.items(), key=lambda x: str(x[0])):
        values = cell["deltas"]
        row = dict(sample=config["sample"], network=network, cap_mw=cap, common_offer=offer,
                   n_expected_days=len(config["pairs"]), n_observed_days=cell["observed"], n_eligible_days=len(values))
        if values:
            economic = sorted(v[2] for v in values)
            row.update(d_lmp_mean=statistics.fmean(v[0] for v in values),
                       d_net_cash_mean=statistics.fmean(v[1] for v in values),
                       d_net_economic_mean=statistics.fmean(economic),
                       d_net_economic_median=statistics.median(economic),
                       d_net_economic_p10=economic[int(0.1 * (len(economic) - 1))],
                       d_net_economic_p90=economic[int(0.9 * (len(economic) - 1))],
                       share_days_economic_up=sum(v > 0 for v in economic) / len(economic))
        artifacts["fleet"].write(row)
    for (pair, scenario, cap), networks in paired.items():
        legacy = networks.get("line50_q2.0")
        standard = networks.get("ieee33_standard")
        complete = legacy is not None and standard is not None and legacy[0] is not None and standard[0] is not None
        row = dict(sample=config["sample"], pair_key=pair, id=scenario, cap_mw=cap,
                   pair_complete=bool(complete), pair_eligible=bool(complete and legacy[1] and standard[1]))
        if complete:
            row.update(standard_lmp_mean=standard[0]["lmp_mean"], legacy_lmp_mean=legacy[0]["lmp_mean"],
                       **{"d_" + k: standard[0][k] - legacy[0][k]
                          for k in ("lmp_mean", "net_economic_cny", "welfare_cny")})
        artifacts["network"].write(row)
    for artifact in artifacts.values():
        artifact.finish()
    counts.update(fingerprint=config["fingerprint"], sample=config["sample"],
                  complete=counts["observed_day_networks"] == counts["expected_day_networks"],
                  csv_rows={a.path.name: a.count for a in artifacts.values()})
    atomic_json(output / "table_manifest.json", counts)
    print(json.dumps(counts))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    build(parser.parse_args().run)
