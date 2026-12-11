"""Reconcile the revised mapping independently of its aggregation helper."""

import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "reports/multi_user_load_2026-11-13"
OUTPUT = TASK / "evidence"
OLD = ROOT / "reports/load_selection_2026-11-13"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def main():
    manifest = json.loads((OUTPUT / "manifest.json").read_text())
    for name, expected in manifest["inputs"].items():
        assert sha(ROOT / name) == expected, name
    for name, expected in manifest["outputs"].items():
        assert sha(OUTPUT / name) == expected, name
    old_delivery = json.loads((OLD / "delivery_manifest.json").read_text())
    for name, record in old_delivery["files"].items():
        assert sha(ROOT / name) == record["sha256"], name
    split = json.loads((ROOT / "data/processed/v2_cy_jn_2025/common_split.json").read_text())
    allowed = {row.split("|")[0] for row in split["near"]["train"]}
    assert allowed == set(manifest["allowed_train_dates"])
    mapping = read_rows(OUTPUT / "source_bus_mapping.csv")
    ids = [r["source_id"] for r in mapping]
    assert len(ids) == len(set(ids)) == len({r["user_id"] for r in mapping})
    assert len(ids) >= 32 and set(int(r["bus_zero_based"]) for r in mapping) == set(range(1, 33))
    assert ids == sorted(ids)
    assert all(int(r["bus_zero_based"]) == 1 + index % 32 for index, r in enumerate(mapping))
    counts = collections.Counter(int(r["bus_zero_based"]) for r in mapping)
    assert sum(c > 1 for c in counts.values()) == manifest["actual_multi_user_bus_count"]
    assert manifest["maximum_sources_in_model"] is None
    pool_rows = read_rows(OLD / "evidence/source_pool/meter_sources.csv")
    metadata = {(r["date"], r["source_id"]): r for r in pool_rows}
    bounds = read_rows(OUTPUT / "source_count_bounds.csv")
    assert len(bounds) == 53 and {r["date"] for r in bounds} == allowed
    for row in bounds:
        assert int(row["maximum_distinct_sources_or_upper_bound"]) <= 32
    metrics = read_rows(OUTPUT / "date_coverage.csv")
    assert len(metrics) == len(allowed) and {r["date"] for r in metrics} == allowed
    checked_curves = 0
    same_as_previous = True
    with np.load(OLD / "evidence/source_pool/meter_curves_train.npz", allow_pickle=False) as pool:
        with np.load(OUTPUT / "bus_active_load_mw.npz", allow_pickle=False) as buses:
            with np.load(OLD / "evidence/selection_extended/bus_active_load_mw.npz", allow_pickle=False) as previous:
                assert set(buses.files) == set(manifest["retained_dates"]) <= allowed
                for row in metrics:
                    date = row["date"]
                    assert date in allowed
                    missing = [key for key in ids if (date, key) not in metadata]
                    assert missing == list(filter(None, row["missing_sources"].split(";")))
                    if missing:
                        assert row["retained"] == "False" and row["reason"] == "missing_sources"
                        continue
                    expected = np.zeros((96, 33))
                    raw_sum = np.zeros(96)
                    for item in mapping:
                        key = item["source_id"]
                        curve = pool[f"{date}|{key}"]
                        assert curve.shape == (96,) and curve.min() >= 0 and np.isfinite(curve).all()
                        assert metadata[(date, key)]["user_id"] == item["user_id"]
                        expected[:, int(item["bus_zero_based"])] += curve
                        raw_sum += curve
                    assert np.max(abs(expected.sum(axis=1) - raw_sum)) < 1e-12
                    peak = float(raw_sum.max())
                    keep = 3.52925 <= peak <= 3.90075
                    assert (row["retained"] == "True") == keep
                    assert abs(peak - float(row["peak_mw"])) < 1e-12
                    if keep:
                        assert np.array_equal(expected, buses[date])
                        assert (expected[:, 0] == 0).all()
                        assert (expected[:, 1:].sum(axis=0) > 0).all()
                        same_as_previous &= date in previous.files and np.array_equal(expected, previous[date])
                        checked_curves += len(ids)
    previous_verified = json.loads((OLD / "evidence/verification_final.json").read_text())
    assert previous_verified["verdict"] == "PASS_DATA_ONLY"
    if same_as_previous:
        assert sha(OUTPUT / "selected_meter_days.csv") == sha(OLD / "evidence/selection_extended/selected_meter_days.csv")
    result = {
        "verdict": "PASS_MULTI_USER_DATA_REVISION", "prior_delivery_unchanged": True,
        "checked_source_days": checked_curves, "checked_slots": checked_curves * 96,
        "all_53_date_decisions_checked": True, "full_32_bus_coverage": True,
        "actual_multi_user_bus_count": manifest["actual_multi_user_bus_count"],
        "same_bus_arrays_and_raw_source_metadata_as_previously_verified": bool(same_as_previous),
        "raw_value_verification_reused_by_exact_identity": bool(same_as_previous),
        "multi_user_acceptance_tests_required": "test_multi_user.py",
        "market_clearing_tested": False, "new_power_flow_required_for_changed_arrays": not bool(same_as_previous),
        "manifest_sha256": sha(OUTPUT / "manifest.json"), "verifier_sha256": sha(__file__),
    }
    output = OUTPUT / "verification.json"
    if output.exists():
        assert json.loads(output.read_text()) == result
    else:
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
