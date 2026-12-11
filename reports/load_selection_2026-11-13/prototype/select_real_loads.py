"""Select unscaled real loads using train-only source access."""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lxml import etree

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import industry_load as il

TARGET = 3.715
LOWER = TARGET * 0.95
UPPER = TARGET * 1.05
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
SPLIT = ROOT / "data/processed/v2_cy_jn_2025/common_split.json"
WORKBOOK = ROOT / "docs" / "16\u7c7b\u884c\u4e1a\u7528\u6237.xlsx"
SCREENING = ROOT / "data/processed/industry_block_screening.csv"
OUT = ROOT / "reports/load_selection_2026-11-13/evidence"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def array_digest(array):
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload, ensure_ascii=True, indent=2,
                                    sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refuse an unlabelled empty table")
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def allowed_dates():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    return sorted({pair.split("|")[0] for pair in split["near"]["train"]})


def require_train(date, allowed):
    if date not in allowed:
        raise ValueError(f"Sample access refused outside train: {date}")


def cell_value(cell, strings):
    value = cell.find(NS + "v")
    if value is None:
        return None
    return strings[int(value.text)] if cell.get("t") == "s" else value.text


def extract():
    output = OUT / "source_pool"
    output.mkdir(parents=True, exist_ok=False)
    dates = allowed_dates()
    allowed = set(dates)
    il.require_unit_basis()
    admissible = {}
    with SCREENING.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["date"] not in allowed:
                continue
            flags = set(row["flags"].split(";"))
            if (row["qualified_B"] == "True"
                    and row["industry"] != il.PV_INDUSTRY
                    and not flags.intersection({"negative_load", "duplicate_conflict",
                                                "capacity_inconsistent"})):
                admissible[(row["date"], row["meter_id"])] = row
    curves = {}
    metadata = {}
    rejected = collections.Counter()
    conflicts = set()
    visited = 0
    started = time.monotonic()
    with ZipFile(WORKBOOK) as archive:
        strings = ["".join(item.itertext()) for item in
                   etree.fromstring(archive.read("xl/sharedStrings.xml"))]
        with archive.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in etree.iterparse(sheet, events=("end",), tag=NS + "row"):
                visited += 1
                cells = {cell.get("r").rstrip("0123456789"): cell for cell in row}
                date = cell_value(cells["L"], strings) if "L" in cells else None
                if date in allowed:
                    require_train(date, allowed)
                    account = cell_value(cells["B"], strings) or ""
                    meter = cell_value(cells["I"], strings) or ""
                    user_id = il.anon_id("U", account)
                    meter_id = il.anon_id("M", f"{account}|{meter}")
                    key = (date, meter_id)
                    if key in admissible:
                        raw = [None] * 108
                        for col, cell in cells.items():
                            index = 0
                            for letter in col:
                                index = index * 26 + ord(letter) - ord("A") + 1
                            if index <= len(raw):
                                raw[index - 1] = cell_value(cell, strings)
                        md = il.flag_meter_day(il._make_meter_day(raw, int(row.get("r"))))
                        curve = il.reading_to_mw(md)
                        excluded = {"missing_slots", "all_zero", "placeholder", "other_phase",
                                    "negative_load", "capacity_inconsistent", "ratio_missing"}
                        if (curve is None or excluded.intersection(md.flags)
                                or not np.isfinite(curve).all() or (curve < 0).any()):
                            rejected["raw_quality"] += 1
                        else:
                            name = f"{date}|{meter_id}"
                            if name in curves and not np.array_equal(curves[name], curve):
                                conflicts.add(name)
                            elif name not in curves:
                                curves[name] = curve
                                metadata[name] = {
                                    "date": date, "source_id": meter_id, "user_id": user_id,
                                    "industry": md.industry, "excel_row": md.excel_row,
                                    "ratio": md.ratio, "running_capacity": md.running_capacity,
                                    "peak_mw": float(curve.max()),
                                    "energy_mwh": float(curve.sum() * 0.25),
                                    "curve_sha256": array_digest(curve),
                                    "quality_flags": ";".join(sorted(set(md.flags))),
                                    "source_kind": "individual_meter",
                                }
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
                if visited % 20000 == 0:
                    print(f"Scanned {visited} workbook rows; retained {len(curves)} train meter-days",
                          flush=True)
    for key in conflicts:
        curves.pop(key, None)
        metadata.pop(key, None)
    np.savez_compressed(output / "meter_curves_train.npz", **curves)
    rows = [metadata[key] for key in sorted(metadata)]
    write_csv(output / "meter_sources.csv", rows)
    inventory = []
    for date in dates:
        eligible = [r for r in rows if r["date"] == date and 0 < r["peak_mw"] <= UPPER]
        inventory.append({"date": date, "eligible_meters": len(eligible),
                          "eligible_distinct_users": len({r["user_id"] for r in eligible})})
    write_csv(output / "meter_inventory.csv", inventory)
    write_json(output / "manifest.json", {
        "status": "SOURCE_POOL_ONLY", "allowed_dates": dates,
        "materialized_sample_dates": sorted({r["date"] for r in rows}),
        "unit": "MW", "unit_basis": il.READING_UNIT_EVIDENCE,
        "unit_status": il.unit_status(), "external_unit_verified": il.is_externally_verified(),
        "unit_source": il.READING_UNIT_SOURCE,
        "transform": "original slot reading * original ratio * 0.001",
        "zero_imputation": False, "rescaled": False,
        "meter_exclusivity": "At most one selected meter per user",
        "rows_scanned": visited, "train_meter_days": len(curves),
        "conflict_keys_removed": sorted(conflicts), "rejected": dict(rejected),
        "seconds": time.monotonic() - started,
        "inputs": {str(p.relative_to(ROOT)): digest(p)
                   for p in [WORKBOOK, SCREENING, SPLIT, Path(il.__file__)]},
        "outputs": {p.name: digest(p) for p in output.iterdir() if p.is_file()},
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
    })
    print(json.dumps({"extracted_meter_days": len(curves), "inventory": inventory},
                     ensure_ascii=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["extract"])
    args = parser.parse_args()
    if args.command == "extract":
        extract()


if __name__ == "__main__":
    main()
