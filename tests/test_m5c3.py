"""The proven-gap summary and the one-dimensional family are testable offline."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reports" / "v8"
                          / "prototype"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]
                          / "reports" / "market_mechanism_audit"
                          / "M2_current_mechanism_diagnosis_2026-11-25"
                          / "prototype"))

import m5c3_optimize_1d as opt  # noqa: E402
import m5c3_proven_gap as gap  # noqa: E402


def record(unit, day, arm, payoff, blocks_optimal=24):
    return {"unit": unit, "day": day, "arm": arm, "status": "cleared",
            "payoff_cny": payoff, "blocks_total": 24,
            "blocks_optimal": blocks_optimal, "absolute_gap_blocks": 0,
            "max_achieved_gap": 0.0}


def test_a_candidate_ask_is_named_by_its_value():
    assert gap.arms_for([528.0]) == {"truthful": 0.0, "control_400": 400.0,
                                     "ask_528": 528.0}


def test_the_family_moves_only_the_discharge_ask_and_clips():
    assert list(opt.quote_for(0.0)) == [0.0, 0.4, 0.0, 0.4]
    assert list(opt.quote_for(0.5)) == [0.0, 0.4, 750.0, 0.4]
    assert list(opt.quote_for(1.0)) == [0.0, 0.4, 1500.0, 0.4]
    assert opt.quote_for(1.7)[2] == 1500.0


def test_the_means_and_deltas_come_from_the_same_days():
    values = {"truthful": (40.0, 50.0, 60.0),
              "control_400": (70.0, 80.0, 90.0),
              "peak_475": (90.0, 100.0, 110.0)}
    records = [record("ESS17", date, arm, value)
               for arm, day_values in values.items()
               for date, value in zip(gap.DATES, day_values)]
    summary = gap.summarize(records)["units"]["ESS17"]
    assert summary["mean"]["truthful"] == pytest.approx(50.0)
    assert summary["mean"]["peak_475"] == pytest.approx(100.0)
    assert summary["delta_vs_400"]["peak_475"] == pytest.approx(20.0)
    assert summary["delta_vs_truthful"]["peak_475"] == pytest.approx(50.0)
    assert summary["proven"]


def test_the_summary_takes_a_non_default_date_set():
    dates = ("2022-06-18", "2022-07-12")
    values = {"truthful": (40.0, 50.0), "control_400": (70.0, 80.0)}
    records = [record("ESS17", date, arm, value)
               for arm, day_values in values.items()
               for date, value in zip(dates, day_values)]
    summary = gap.summarize(records, dates=dates)["units"]["ESS17"]
    assert summary["mean"]["truthful"] == pytest.approx(45.0)
    assert list(summary["per_day"]) == list(dates)
    assert summary["proven"]


def test_a_failed_day_and_an_unproven_window_deny_the_comparison():
    records = [record("ESS9", date, arm, 1.0)
               for date in gap.DATES for arm in gap.arms_for([475.0])]
    records[0] = {"unit": "ESS9", "day": gap.DATES[0], "arm": "truthful",
                  "status": "failed", "failure": "PRICE_SOLVE_FAILED block 17"}
    records[1]["blocks_optimal"] = 22
    summary = gap.summarize(records)["units"]["ESS9"]
    assert summary["mean"]["truthful"] is None
    assert not summary["all_days_cleared"]
    assert not summary["proven"]


def test_an_absolute_gap_window_is_reported_and_still_proven():
    records = [record("ESS9", date, arm, 1.0)
               for date in gap.DATES for arm in gap.arms_for([475.0])]
    records[1]["absolute_gap_blocks"] = 2
    records[1]["max_achieved_gap"] = 2e-4
    summary = gap.summarize(records)["units"]["ESS9"]
    assert summary["proven"]
    assert summary["absolute_gap_blocks"] == 2
    assert summary["max_achieved_gap"] == pytest.approx(2e-4)


def scan_record(day, theta, payoff, status="cleared"):
    record = {"unit": "ESS17", "day": day, "theta": theta, "status": status}
    if status != "cleared":
        record["failure"] = "PRICE_SOLVE_FAILED block 17"
        return record
    record.update(payoff_cny=payoff,
                  traded_mwh={"charge": 0.0, "discharge": 0.1},
                  declared_mwh={"charge": 9.6, "discharge": 9.6},
                  fill_rate={"charge": None, "discharge": 0.01},
                  soc_start=0.5, soc_end=0.5, degradation_cny=1.0,
                  gap_blocks=22)
    return record


def test_the_scan_takes_a_day_and_level_subset():
    import m5c2_scan as scan

    records = [scan_record(day, theta, 1.0)
               for day in ("2021-06-04", "2021-07-18")
               for theta in (400.0, 484.0)]
    summary = scan.summarize(records, {},
                             dates=("2021-06-04", "2021-07-18"),
                             grid=(400.0, 484.0))
    assert summary["levels"] == [400.0, 484.0]
    assert set(summary["units"]["ESS17"]["days"]) == {"2021-06-04", "2021-07-18"}
    assert [m["theta"] for m in summary["units"]["ESS17"]["mean_curve"]] == [400.0, 484.0]


def test_a_failed_day_leaves_the_cleared_only_mean_visible():
    import m5c2_scan as scan

    records = [scan_record("2021-06-04", 400.0, 10.0),
               scan_record("2021-07-18", 400.0, 0.0, status="failed")]
    mean = scan.summarize(records, {}, dates=("2021-06-04", "2021-07-18"),
                          grid=(400.0,))["units"]["ESS17"]["mean_curve"][0]
    assert mean["value"] is None
    assert mean["value_cleared_only"] == pytest.approx(10.0)
    assert mean["cleared_days"] == 1


def test_the_merge_rejoins_day_chunks(tmp_path, monkeypatch):
    import json

    import m5c3_merge_scan as merge

    chunks = []
    for index, days in enumerate((("2021-06-04",), ("2021-07-18",))):
        path = tmp_path / f"chunk_c{index}.json"
        path.write_text(json.dumps({"records": [scan_record(day, 400.0, 2.0)
                                                for day in days]}), encoding="utf-8")
        chunks.append(path)
    monkeypatch.chdir(tmp_path)
    merge.main(["--chunks", "chunk_c*.json", "--out", "merged.json"])
    payload = json.loads((tmp_path / "merged.json").read_text(encoding="utf-8"))
    assert payload["dates"] == ["2021-06-04", "2021-07-18"]
    assert len(payload["records"]) == 2
    assert payload["summary"]["units"]["ESS17"]["mean_curve"][0]["value"] == pytest.approx(2.0)


def test_a_grid_without_the_anchor_levels_reports_none_means():
    import m5c2_scan as scan

    summary = scan.summarize([scan_record("2021-06-04", 325.0, 1.0)], {},
                             dates=("2021-06-04",), grid=(325.0,))
    unit = summary["units"]["ESS17"]
    assert unit["truthful_mean"] is None
    assert unit["control_400_mean"] is None
    assert unit["mean_curve"][0]["value"] == pytest.approx(1.0)
