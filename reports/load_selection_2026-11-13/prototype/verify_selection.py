"""Reconcile selected bus loads with raw workbook cells independently."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "reports/load_selection_2026-11-13/evidence"
SELECTION = EVIDENCE / "selection_extended"
POOL = EVIDENCE / "source_pool"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def validate_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    for group in ["inputs", "outputs"]:
        for name, expected in manifest[group].items():
            target = ROOT / name if group == "inputs" else Path(path).parent / name
            assert sha(target) == expected, f"Hash mismatch: {target}"
    return manifest


def value(cell, strings):
    text = cell.findtext(NS + "v")
    return strings[int(text)] if cell.get("t") == "s" else text


def column_index(reference):
    result = 0
    for letter in reference.rstrip("0123456789"):
        result = result * 26 + ord(letter) - 64
    return result


def main():
    output = EVIDENCE / "verification_final.json"
    selection = validate_manifest(SELECTION / "manifest.json")
    pool = validate_manifest(POOL / "manifest.json")
    validate_manifest(EVIDENCE / "selection/manifest.json")
    split = json.loads((ROOT / "data/processed/v2_cy_jn_2025/common_split.json").read_text(encoding="utf-8"))
    allowed = {p.split("|")[0] for p in split["near"]["train"]}
    assert allowed == set(selection["allowed_train_dates"])
    assert set(pool["materialized_sample_dates"]) <= allowed
    mapping = rows(SELECTION / "source_bus_mapping.csv")
    ids = [r["source_id"] for r in mapping]
    assert len(mapping) == len(set(ids)) == len({r["user_id"] for r in mapping}) == 32
    assert ids == sorted(ids)
    assert [int(r["bus_zero_based"]) for r in mapping] == list(range(1, 33))
    selected_rows = rows(SELECTION / "selected_meter_days.csv")
    chosen = {(r["date"], r["source_id"]): r for r in selected_rows}
    assert len(chosen) == len(selected_rows) == 32 * len(selection["retained_dates"])
    assert {d for d, _ in chosen} == set(selection["retained_dates"]) <= allowed
    source_metadata = {(r["date"], r["source_id"]): r
                       for r in rows(POOL / "meter_sources.csv")}
    metrics = rows(SELECTION / "date_coverage.csv")
    assert {r["date"] for r in metrics} == allowed and len(metrics) == len(allowed)
    checked_slots, checked_matrices, max_difference = 0, 0, 0.
    with np.load(POOL / "meter_curves_train.npz", allow_pickle=False) as curves:
        assert {k.split("|")[0] for k in curves.files} <= allowed
        with np.load(SELECTION / "bus_active_load_mw.npz", allow_pickle=False) as buses:
            assert set(buses.files) == set(selection["retained_dates"])
            for day in metrics:
                date = day["date"]
                assert date in allowed
                missing = [key for key in ids if (date, key) not in source_metadata]
                assert missing == list(filter(None, day["missing_sources"].split(";")))
                if missing:
                    assert day["retained"] == "False" and day["reason"] == "missing_sources"
                    continue
                matrix = np.zeros((96, 33))
                for item in mapping:
                    curve = curves[f"{date}|{item['source_id']}"]
                    assert curve.shape == (96,) and np.isfinite(curve).all() and curve.min() >= 0
                    matrix[:, int(item["bus_zero_based"])] = curve
                peak = float(matrix.sum(axis=1).max())
                keep = 3.52925 <= peak <= 3.90075
                assert (day["retained"] == "True") == keep
                assert math.isclose(float(day["peak_mw"]), peak, abs_tol=1e-12)
                assert math.isclose(float(day["energy_mwh"]), matrix.sum() * .25, abs_tol=1e-10)
                if keep:
                    assert np.array_equal(matrix, buses[date])
                    assert (matrix[:, 0] == 0).all()
                    assert (matrix[:, 1:].sum(axis=0) > 0).all()
                    checked_matrices += 1

            workbook_name = next(name for name in pool["inputs"] if name.endswith(".xlsx"))
            raw_rows_seen = set()
            with ZipFile(ROOT / workbook_name) as archive:
                strings = ["".join(node.itertext()) for node in
                           etree.fromstring(archive.read("xl/sharedStrings.xml"))]
                with archive.open("xl/worksheets/sheet1.xml") as sheet:
                    for _, raw in etree.iterparse(sheet, events=("end",), tag=NS + "row"):
                        cells = {column_index(c.get("r")): c for c in raw}
                        if raw.get("r") == "1":
                            assert all(abs(float(value(cells[13 + t], strings)) - t / 96) < 1e-12
                                       for t in range(96)), "Unverified time-axis order"
                        date = value(cells[12], strings) if 12 in cells else None
                        if date in selection["retained_dates"]:
                            assert date in allowed
                            account = value(cells[2], strings).strip()
                            meter = value(cells[9], strings).strip()
                            source_id = "M" + hashlib.sha256(f"{account}|{meter}".encode()).hexdigest()[:12]
                            key = (date, source_id)
                            if key in chosen and int(raw.get("r")) == int(chosen[key]["excel_row"]):
                                meta = chosen[key]
                                user_id = "U" + hashlib.sha256(account.encode()).hexdigest()[:12]
                                assert user_id == meta["user_id"]
                                assert value(cells[11], strings).strip() == "\u6709\u529f\u529f\u7387"
                                multiplier = float(value(cells[10], strings))
                                assert multiplier > 0 and multiplier == float(meta["ratio"])
                                raw_power = np.array([float(value(cells[13 + t], strings))
                                                      * multiplier * .001 for t in range(96)])
                                expected = curves[f"{date}|{source_id}"]
                                assert np.array_equal(raw_power, expected), f"Raw curve mismatch: {key}"
                                assert hashlib.sha256(np.asarray(raw_power, dtype="<f8").tobytes()).hexdigest() == meta["curve_sha256"]
                                assert meta["quality_flags"] == ""
                                assert value(cells[5], strings).strip() == meta["industry"]
                                assert key not in raw_rows_seen
                                raw_rows_seen.add(key)
                                max_difference = max(max_difference, float(abs(raw_power - expected).max()))
                                checked_slots += 96
                        raw.clear()
                        while raw.getprevious() is not None:
                            del raw.getparent()[0]
            assert raw_rows_seen == set(chosen), "Selected raw rows were not all reconciled"
    result = {
        "verdict": "PASS_DATA_ONLY", "raw_meter_days_reconciled": len(chosen),
        "raw_slots_reconciled": checked_slots, "bus_matrices_checked": checked_matrices,
        "date_coverage_rows_checked": len(metrics), "unique_selected_users": 32,
        "max_raw_to_output_difference_mw": max_difference, "all_32_load_buses_covered": True,
        "no_non_train_arrays_materialized": True,
        "no_rescaling_duplication_imputation_or_synthetic_background": True,
        "reactive_power_verified": False, "power_flow_verified": False,
        "market_clearing_verified": False, "unit_status": selection["unit_status"],
        "unit_external_verification": False,
        "method": "Independent raw XML conversion and source-to-bus reconciliation; no extraction conversion helper",
        "verifier_sha256": sha(__file__), "selection_manifest_sha256": sha(SELECTION / "manifest.json"),
    }
    if output.exists():
        assert json.loads(output.read_text(encoding="utf-8")) == result, "Verification evidence changed"
    else:
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
