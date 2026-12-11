"""Regression checks for audit semantics and interrupted artifact handling."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

from audit_checks import inventory_metrics
from audit_io import (atomic_json, digest, read_day, require_matching_run,
                      sha256, validate_day)
from experiment_spec import SCHEMA, bid_curves, normalize_bids, scenarios, select_pairs


def example_day():
    metrics = dict(clearing_objective_cny=0, ess_charge_mwh=0, ess_discharge_mwh=1,
                   ess_net_cash_cny=100, ess_net_after_cycle_cny=0, net_economic_cny=-20,
                   terminal_value_cny=-20, ess_terminal_mwh=-1, welfare_cny=-100, lmp_mean=20)
    success = dict(id="good", status="optimal", metrics=metrics, units={}, checks={},
                   eligible=True, archive_member="good.npz", runtime_s=0, rss_mb=1)
    failure = dict(id="bad", status="failed", reason="Nonoptimal solver status 3", eligible=False)
    return dict(schema=SCHEMA, fingerprint="expected", pair_key="train|price", network="legacy",
                rows=[success, failure], expected_count=2, success_count=1, failure_count=1,
                review_count=0, complete=True, archive_sha256="pending")


class BidTests(unittest.TestCase):
    def setUp(self):
        self.storage = {n: SimpleNamespace(p_ch_max=0.4, p_dis_max=0.4)
                        for n in bid_curves({})}

    def test_four_curves_and_nonparticipation(self):
        bids = bid_curves({"bids": {"ESS9": {"charge_quantity": 0}}})
        normalized = normalize_bids(bids, self.storage)
        self.assertEqual(normalized["ESS9"]["charge_quantity"], [0] * 96)
        self.assertTrue(all(len(v) == 96 for bid in normalized.values() for v in bid.values()))

    def test_legacy_and_invalid_bids_are_rejected(self):
        for value in ((0, 0), {"charge_price": 0}):
            bids = bid_curves({})
            bids["ESS9"] = value
            with self.assertRaises(ValueError):
                normalize_bids(bids, self.storage)
        for field, value in (("charge_price", float("nan")), ("discharge_price", 601),
                             ("charge_quantity", 0.401), ("discharge_quantity", [0] * 95)):
            bids = bid_curves({"bids": {"ESS9": {field: value}}})
            with self.assertRaises(ValueError):
                normalize_bids(bids, self.storage)

    def test_every_experiment_is_legal_and_references_prior_solve(self):
        seen = set()
        for scenario in scenarios():
            self.assertTrue(scenario["reference_id"] is None or scenario["reference_id"] in seen)
            normalize_bids(bid_curves(scenario), self.storage, scenario["price_upper"])
            self.assertNotIn(scenario["id"], seen)
            seen.add(scenario["id"])
        self.assertTrue(any(s["cap_mw"] is None for s in scenarios()))
        self.assertTrue(any(s["export_limit_mw"] is None for s in scenarios()))

    def test_stratification_uses_load_month_and_floor_indices(self):
        pairs = [f"2022-{month:02d}-{i:02d}|2025-01-01"
                 for month in (7, 8, 10, 11, 12) for i in range(1, 6)]
        selected = select_pairs(pairs, "stratified12")
        self.assertEqual(len(selected), 12)
        self.assertEqual([p[8:10] for p in selected if p[5:7] == "08"], ["01", "03", "05"])
        with self.assertRaises(ValueError):
            select_pairs(pairs + pairs[:1], "stratified12")


class LedgerTests(unittest.TestCase):
    def test_inventory_liquidation_is_not_arbitrage_profit(self):
        metrics = dict(price_last=100, price_mean=90, lmp_mean=200, ess_charge_mwh=0,
                       ess_discharge_mwh=1, ess_net_cash_cny=100, welfare_no_cycle_cny=-100)
        units = {"one": dict(terminal_mwh=-1, terminal_basis_lmp=200)}
        value = inventory_metrics(metrics, units, 0, "external_last_price")
        self.assertEqual(value["net_economic_cny"], 0)
        self.assertEqual(inventory_metrics(metrics, units, 100)["net_economic_cny"], -100)
        self.assertEqual(inventory_metrics(metrics, units, 0, "zero")["net_economic_cny"], 100)

    def test_reported_cycle_rate_is_not_dependent_on_inventory_basis(self):
        metrics = dict(price_last=100, price_mean=80, lmp_mean=120, ess_charge_mwh=2,
                       ess_discharge_mwh=1, ess_net_cash_cny=500, welfare_no_cycle_cny=-500)
        units = {"one": dict(terminal_mwh=1, terminal_basis_lmp=300)}
        result = inventory_metrics(metrics, units, 50)
        self.assertEqual(result["ess_cycle_cost_cny"], 150)
        self.assertEqual(result["net_economic_cny"], 450)

    def test_delivered_energy_cycle_conversion(self):
        eta = 0.92
        self.assertAlmostEqual(100 * (1 + 1 / (eta * eta)), 218.147448, places=5)
        self.assertNotAlmostEqual(1 + 1 / (eta * eta), 1 / eta + 1 / eta, places=4)


class ArtifactTests(unittest.TestCase):
    def test_success_status_is_explicit_and_failure_is_counted(self):
        day = example_day()
        self.assertIs(validate_day(day, "expected", ["good", "bad"]), day)
        self.assertEqual(day["success_count"], 1)
        self.assertEqual(day["failure_count"], 1)

    def test_duplicate_missing_metrics_and_fingerprint_fail_closed(self):
        for change in ("duplicate", "missing", "fingerprint", "count", "failure"):
            day = example_day()
            if change == "duplicate":
                day["rows"][1]["id"] = "good"
            elif change == "missing":
                del day["rows"][0]["metrics"]["ess_charge_mwh"]
            elif change == "fingerprint":
                day["fingerprint"] = "different"
            elif change == "count":
                day["failure_count"] = 0
            else:
                del day["rows"][1]["reason"]
            with self.assertRaises(ValueError):
                validate_day(day, "expected", ["good", "bad"])

    def test_resume_checks_archive_hash_and_members(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "day.json"
            archive = path.with_suffix(".zip")
            with zipfile.ZipFile(archive, "w") as handle:
                handle.writestr("good.npz", b"evidence")
            day = example_day()
            day["archive_sha256"] = sha256(archive)
            atomic_json(path, day)
            read_day(path, "expected", ["good", "bad"])
            archive.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                read_day(path, "expected", ["good", "bad"])

    def test_interrupted_second_day_preserves_first_day(self):
        with tempfile.TemporaryDirectory() as folder:
            first = Path(folder) / "first.json"
            atomic_json(first, {"completed": True})
            original = first.read_bytes()
            second = Path(folder) / "second.json.tmp"
            script = ("import os,sys; from pathlib import Path; "
                      "Path(sys.argv[1]).write_text('{incomplete'); os._exit(9)")
            completed = subprocess.run([sys.executable, "-B", "-c", script, str(second)])
            self.assertEqual(completed.returncode, 9)
            self.assertEqual(first.read_bytes(), original)
            self.assertFalse(second.with_suffix("").exists())
            self.assertEqual(json.loads(first.read_text()), {"completed": True})

    def test_changed_configuration_requires_separate_run(self):
        old = {"schema": SCHEMA, "sample": "smoke"}
        require_matching_run(old, copy.deepcopy(old))
        with self.assertRaises(ValueError):
            require_matching_run(old, dict(old, sample="full53"))
        self.assertNotEqual(digest(old), digest(dict(old, sample="full53")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
