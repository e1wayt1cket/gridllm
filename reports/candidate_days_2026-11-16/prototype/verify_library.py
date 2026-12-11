"""Independent re-derivation of the day library from the frozen source pool.

The verifier duplicates the writer's file formats and hashing instead of
importing the writer: a verifier that shares the code under test cannot detect
a defect in that code. It reads only artifacts on disk and writes nothing
outside the library directory. A broken or unreadable library yields a stored
FAIL_LIBRARY verdict rather than an exception.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ANCHOR_MW = 3.715
TOLERANCE = 0.10
# anchor * (1 -/+ tolerance) at six decimals, the resolution the CSV records.
BAND_LOW_MW = 3.3435
BAND_HIGH_MW = 4.0865
BUS_COUNT = 33
PERIODS = 96
DT_HOURS = 0.25
# The CSV stores peak_mw at six decimals, so the matrix figure is rounded to
# the same resolution before the two are compared.
PEAK_TOLERANCE_MW = 1e-9
# The flat CSV is a six-decimal rounding of the NPZ; the measured maximum
# deviation is 5e-7, so equality would be wrong and 1e-6 is the bound.
FLAT_TOLERANCE_MW = 1e-6
# gap_percent is rounded to four decimals and energy_mwh to six before storage,
# so both round-trip exactly; a small tolerance guards float formatting.
METADATA_TOLERANCE = 1e-9

OUTPUT_FILES = (
    "day_selection.csv",
    "source_bus_mapping.csv",
    "bus_active_load_mw.npz",
    "bus_active_load_mw.csv",
)
POOL_INPUT_FILES = (
    "meter_curves_train.npz",
    "meter_inventory.csv",
    "meter_sources.csv",
    "manifest.json",
)

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LIBRARY = _ROOT / "reports/candidate_days_2026-11-16/evidence"
DEFAULT_POOL = _ROOT / "reports/load_selection_2026-11-13/evidence/source_pool"
DEFAULT_SPLIT = _ROOT / "data/processed/v2_cy_jn_2025/common_split.json"
V1_LIBRARY_MANIFEST = _ROOT / "reports/multi_user_load_2026-11-13/evidence/manifest.json"


def _read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_curve(curve: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(curve, dtype="<f8").tobytes()).hexdigest()


def _sha256_npz_content(arrays: dict) -> str:
    """Hash the key-sorted arrays, so the archive container cannot change the digest."""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        digest.update(key.encode("utf-8"))
        digest.update(np.asarray(arrays[key], dtype="<f8").tobytes())
    return digest.hexdigest()


def _train_dates(split_path: Path) -> set[str]:
    with open(split_path, encoding="utf-8") as fh:
        split = json.load(fh)
    return {pair.split("|")[0] for pair in split["near"]["train"]}


def _season(month: int) -> str:
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


def _fill_state(date: str, pool_curves: dict, pool_user_of: dict) -> tuple[float, int]:
    """Re-derive the no-swap fill peak and the distinct users from the pool.

    The declared fill step keeps the smallest-peak meter per user (ties by the
    smaller source_id), adds them in ascending peak order while the coincident
    peak stays at or below the upper edge, and never swaps. Re-deriving that
    peak distinguishes initial_in_band from the swap reasons without importing
    the writer.
    """
    prefix = date + "|"
    peaks = {
        k: float(curve.max())
        for k, curve in pool_curves.items()
        if k.startswith(prefix) and float(curve.max()) > 0
    }
    best_of_user: dict[str, str] = {}
    for k in peaks:
        user = pool_user_of[k]
        if user not in best_of_user or (peaks[k], k) < (
            peaks[best_of_user[user]],
            best_of_user[user],
        ):
            best_of_user[user] = k
    high = (1.0 + TOLERANCE) * ANCHOR_MW
    total = np.zeros(PERIODS, dtype=np.float64)
    fill_peak = 0.0
    for _, k in sorted((peaks[k], k) for k in best_of_user.values()):
        trial = total + pool_curves[k]
        if float(trial.max()) <= high:
            total = trial
            fill_peak = float(trial.max())
    return fill_peak, len(best_of_user)


def verify(library_dir: Path, pool_root: Path, split_path: Path) -> dict:
    """Re-derive every library claim from the pool and write verification.json."""
    library_dir = Path(library_dir)
    pool_root = Path(pool_root)
    split_path = Path(split_path)

    checks: dict[str, bool] = {}
    failures: dict[str, str] = {}
    observed: dict[str, object] = {}
    try:
        day_rows = _read_csv(library_dir / "day_selection.csv")
        mapping_rows = _read_csv(library_dir / "source_bus_mapping.csv")
        with np.load(library_dir / "bus_active_load_mw.npz") as npz:
            matrices = {name: np.asarray(npz[name], dtype=np.float64) for name in npz.files}
        with np.load(pool_root / "meter_curves_train.npz") as npz:
            pool_curves = {name: np.asarray(npz[name], dtype=np.float64) for name in npz.files}
        pool_curve_sha = {}
        pool_user_of = {}
        for row in _read_csv(pool_root / "meter_sources.csv"):
            key = f"{row['date']}|{row['source_id']}"
            pool_curve_sha[key] = row["curve_sha256"]
            pool_user_of[key] = row["user_id"]
        train_dates = _train_dates(split_path)
        with open(library_dir / "manifest.json", encoding="utf-8") as fh:
            manifest = json.load(fh)
        outputs = manifest.get("outputs")
        inputs = manifest.get("inputs")
        checks["library_artifacts_readable"] = True

        observed.update(
            {
                "day_selection_rows": len(day_rows),
                "split_train_dates": len(train_dates),
                "mapping_rows": len(mapping_rows),
                "matrix_days": len(matrices),
            }
        )
        mapped_count: dict[str, int] = {}
        for row in mapping_rows:
            mapped_count[row["date"]] = mapped_count.get(row["date"], 0) + 1

        def record(name: str, problems: list[str]) -> None:
            checks[name] = not problems
            if problems:
                failures[name] = problems[0]

        # 1. The day table covers exactly the split's training dates, once each.
        problems = []
        dates = [row["date"] for row in day_rows]
        if len(day_rows) != len(train_dates):
            problems.append(f"{len(day_rows)} day rows, expected {len(train_dates)}")
        if set(dates) != train_dates:
            missing = sorted(train_dates - set(dates))
            extra = sorted(set(dates) - train_dates)
            problems.append(f"dates differ from the split: missing {missing[:3]}, extra {extra[:3]}")
        record("day_selection_rows_and_dates_match_split", problems)

        # 2. Every day row agrees with its matrix and with the manifest: the
        # reported peak is the matrix row-sum maximum at six decimals, the flag
        # is that peak's band membership, a day has a matrix and its mapped
        # sources unless nothing was selectable, and retained_dates / status
        # follow the flags. An out-of-band day is valid here and must still be
        # listed with its own peak, so no all-in-band requirement is imposed.
        problems = []
        max_peak_diff = 0.0
        for row in day_rows:
            date = row["date"]
            peak = float(row["peak_mw"])
            matrix = matrices.get(date)
            if matrix is None or matrix.shape != (PERIODS, BUS_COUNT):
                problems.append(f"{date}: no {PERIODS}x{BUS_COUNT} matrix for the day")
                continue
            row_max = round(float(matrix.sum(axis=1).max()), 6)
            diff = abs(peak - row_max)
            max_peak_diff = max(max_peak_diff, diff)
            if diff > PEAK_TOLERANCE_MW:
                problems.append(f"{date}: csv peak {peak} != matrix row-sum max {row_max:.6f}")
            in_band = BAND_LOW_MW <= peak <= BAND_HIGH_MW
            if (row["in_band"] == "true") != in_band:
                problems.append(f"{date}: in_band={row['in_band']} but the peak is inside={in_band}")
            if row["reason"] != "nothing_selectable" and mapped_count.get(date, 0) == 0:
                problems.append(f"{date}: no mapped source for a day with reason {row['reason']}")
        in_band_dates = {row["date"] for row in day_rows if row["in_band"] == "true"}
        retained = manifest.get("retained_dates")
        if (
            not isinstance(retained, list)
            or len(retained) != len(in_band_dates)
            or set(retained) != in_band_dates
        ):
            problems.append("manifest retained_dates does not equal the in-band rows")
        expected_status = (
            "LOAD_ONLY_PASS"
            if day_rows and all(row["in_band"] == "true" for row in day_rows)
            else "PARTIAL"
        )
        if manifest.get("status") != expected_status:
            problems.append(f"manifest status {manifest.get('status')!r} != {expected_status!r}")
        observed["max_peak_diff_mw"] = max_peak_diff
        record("day_rows_match_matrix_and_manifest", problems)

        # The day table's metadata columns are re-derived from the pool and the
        # matrix, never read back as trusted claims.
        problems = []
        band_low = (1.0 - TOLERANCE) * ANCHOR_MW
        band_high = (1.0 + TOLERANCE) * ANCHOR_MW
        for row in day_rows:
            date = row["date"]
            matrix = matrices.get(date)
            if matrix is None or matrix.shape != (PERIODS, BUS_COUNT):
                continue
            unrounded_peak = float(matrix.sum(axis=1).max())
            loaded = int(np.count_nonzero(np.any(matrix != 0, axis=0)))
            fill_peak, available = _fill_state(date, pool_curves, pool_user_of)
            if int(row["nodes_loaded"]) != loaded:
                problems.append(f"{date}: nodes_loaded {row['nodes_loaded']} != {loaded}")
            if int(row["sources_used"]) != loaded:
                problems.append(f"{date}: sources_used {row['sources_used']} != {loaded}")
            if int(row["users_available"]) != available:
                problems.append(f"{date}: users_available {row['users_available']} != {available}")
            if int(row["users_excluded"]) != available - loaded:
                problems.append(
                    f"{date}: users_excluded {row['users_excluded']} != {available - loaded}"
                )
            energy = round(float(matrix.sum(axis=1).sum()) * DT_HOURS, 6)
            if abs(float(row["energy_mwh"]) - energy) > METADATA_TOLERANCE:
                problems.append(f"{date}: energy_mwh {row['energy_mwh']} != {energy:.6f}")
            gap = round((unrounded_peak / ANCHOR_MW - 1.0) * 100.0, 4)
            if abs(float(row["gap_percent"]) - gap) > METADATA_TOLERANCE:
                problems.append(f"{date}: gap_percent {row['gap_percent']} != {gap:.4f}")
            month = int(date[5:7])
            if int(row["month"]) != month:
                problems.append(f"{date}: month {row['month']} != {month}")
            if row["season"] != _season(month):
                problems.append(f"{date}: season {row['season']!r} != {_season(month)!r}")
            status = "IN_BAND" if band_low <= unrounded_peak <= band_high else "OUT_OF_BAND"
            if row["status"] != status:
                problems.append(f"{date}: status {row['status']!r} != {status!r}")
            if loaded == 0:
                reason = "nothing_selectable"
            elif fill_peak >= band_low:
                reason = "initial_in_band"
            elif unrounded_peak >= band_low:
                reason = "raised_in_band"
            else:
                reason = "no_swap_below_band"
            if row["reason"] != reason:
                problems.append(f"{date}: reason {row['reason']!r} != {reason!r}")
        record("day_metadata_columns_match_pool_and_matrix", problems)

        # 3. Each mapped curve is placed at its own bus into a zero matrix; the
        # placement is a copy, so a correct library reproduces the stored matrix
        # bit for bit and any arithmetic-free difference is exactly zero.
        problems = []
        rebuilt = {date: np.zeros((PERIODS, BUS_COUNT), dtype=np.float64) for date in matrices}
        for row in mapping_rows:
            date = row["date"]
            key = f"{date}|{row['source_id']}"
            bus = int(row["bus_zero_based"])
            if date not in rebuilt:
                problems.append(f"{key}: mapped on a day the matrix does not hold")
            elif key not in pool_curves:
                problems.append(f"{key}: curve absent from the pool")
            elif not 0 <= bus < BUS_COUNT:
                problems.append(f"{key}: bus {bus} outside 0..{BUS_COUNT - 1}")
            else:
                rebuilt[date][:, bus] = pool_curves[key]
        max_abs_diff = 0.0
        for date, matrix in matrices.items():
            if np.array_equal(rebuilt[date], matrix):
                continue
            if rebuilt[date].shape == matrix.shape:
                max_abs_diff = max(max_abs_diff, float(np.abs(rebuilt[date] - matrix).max()))
            problems.append(f"{date}: stored matrix differs from the mapped curves")
        observed["max_abs_matrix_diff_mw"] = max_abs_diff
        record("matrix_equals_mapped_curves_elementwise", problems)

        # The declared mapping rule assigns zero-based buses 1..N in source_id
        # order; the bus column is re-derived instead of trusted.
        problems = []
        by_date: dict[str, list[dict]] = {}
        for row in mapping_rows:
            by_date.setdefault(row["date"], []).append(row)
        for date, entries in by_date.items():
            for position, row in enumerate(
                sorted(entries, key=lambda item: item["source_id"]), start=1
            ):
                if int(row["bus_zero_based"]) != position:
                    problems.append(
                        f"{date}: {row['source_id']} on bus {row['bus_zero_based']}, "
                        f"expected {position}"
                    )
        record("mapping_bus_assignment_matches_source_order", problems)

        # 4. The recorded curve hash must agree with the pool's own record and
        # with the curve recomputed from the pool archive.
        problems = []
        for row in mapping_rows:
            key = f"{row['date']}|{row['source_id']}"
            recorded = row["curve_sha256"]
            if key not in pool_curves:
                problems.append(f"{key}: curve absent from the pool")
                continue
            if recorded != pool_curve_sha.get(key):
                problems.append(
                    f"{key}: mapping hash {recorded[:12]} != pool record "
                    f"{str(pool_curve_sha.get(key))[:12]}"
                )
            actual = _sha256_curve(pool_curves[key])
            if recorded != actual:
                problems.append(f"{key}: mapping hash {recorded[:12]} != curve {actual[:12]}")
        record("curve_hashes_match_pool_and_computed", problems)

        # 5. Every mapped user is the pool's own user for that meter, and no day
        # repeats a source or a user. A fabricated user would make the one-meter
        # rule trivially true, so the pool's user column is the reference.
        problems = []
        seen: dict[str, dict[str, list[str]]] = {}
        for row in mapping_rows:
            key = f"{row['date']}|{row['source_id']}"
            pool_user = pool_user_of.get(key)
            if row["user_id"] != pool_user:
                problems.append(f"{key}: mapping user {row['user_id']!r} != pool {pool_user!r}")
            entry = seen.setdefault(row["date"], {"source_id": [], "user_id": []})
            entry["source_id"].append(row["source_id"])
            entry["user_id"].append(row["user_id"])
        for date in sorted(seen):
            for column in ("source_id", "user_id"):
                values = seen[date][column]
                if len(values) != len(set(values)):
                    problems.append(f"{date}: duplicate {column}")
        record("sources_users_unique_and_match_pool", problems)

        # 6. Bus 0 and every bus above the day's source count carry no load, and
        # the number of loaded buses equals the mapped source count.
        problems = []
        loaded_min = BUS_COUNT
        loaded_max = -1
        for date, matrix in matrices.items():
            if matrix.shape != (PERIODS, BUS_COUNT):
                problems.append(f"{date}: matrix shape {matrix.shape} != ({PERIODS}, {BUS_COUNT})")
                continue
            count = mapped_count.get(date, 0)
            if np.any(matrix[:, 0] != 0):
                problems.append(f"{date}: the slack bus 0 carries load")
            if count + 1 < BUS_COUNT and np.any(matrix[:, count + 1:] != 0):
                problems.append(f"{date}: a bus above {count} carries load")
            loaded = int(np.count_nonzero(np.any(matrix != 0, axis=0)))
            loaded_min = min(loaded_min, loaded)
            loaded_max = max(loaded_max, loaded)
            if loaded != count:
                problems.append(f"{date}: {loaded} loaded buses for {count} mapped sources")
        observed["loaded_bus_min"] = loaded_min if loaded_max >= 0 else None
        observed["loaded_bus_max"] = loaded_max if loaded_max >= 0 else None
        record("bus_layout_zero_outside_selected", problems)

        # The flat CSV is a six-decimal view of the NPZ; re-derive it element
        # by element at the rounding tolerance.
        problems = []
        flat_rows = _read_csv(library_dir / "bus_active_load_mw.csv")
        flat_values: dict[tuple, float] = {}
        for row in flat_rows:
            flat_values[(row["date"], int(row["period"]), int(row["bus"]))] = float(
                row["load_mw"]
            )
        if len(flat_values) != len(flat_rows):
            problems.append(
                f"flat CSV: {len(flat_rows) - len(flat_values)} duplicate "
                "(date, period, bus) keys"
            )
        expected_keys = {
            (date, period, bus)
            for date in matrices
            for period in range(PERIODS)
            for bus in range(BUS_COUNT)
        }
        extra = set(flat_values) - expected_keys
        if extra:
            problems.append(f"flat CSV: {len(extra)} keys absent from the matrices")
        max_flat_diff = 0.0
        for date, matrix in matrices.items():
            if matrix.shape != (PERIODS, BUS_COUNT):
                continue
            missing = 0
            for period in range(PERIODS):
                for bus in range(BUS_COUNT):
                    key = (date, period, bus)
                    recorded = flat_values.get(key)
                    if recorded is None:
                        missing += 1
                        continue
                    diff = abs(recorded - float(matrix[period, bus]))
                    max_flat_diff = max(max_flat_diff, diff)
                    if diff > FLAT_TOLERANCE_MW:
                        problems.append(
                            f"{date}: flat load differs by {diff:.2e} at "
                            f"period {period} bus {bus}"
                        )
            if missing:
                problems.append(f"{date}: {missing} (period, bus) keys missing from the flat CSV")
        observed["max_flat_diff_mw"] = max_flat_diff
        record("flat_csv_matches_npz", problems)

        # 7. Every recorded output digest still equals the file on disk; the NPZ
        # content digest is recomputed from the arrays as well.
        problems = []
        for name in OUTPUT_FILES:
            entry = outputs.get(name) if isinstance(outputs, dict) else None
            if not isinstance(entry, dict):
                problems.append(f"{name}: no manifest output entry")
                continue
            actual = _sha256_file(library_dir / name)
            if entry.get("sha256") != actual:
                problems.append(
                    f"{name}: manifest sha256 {str(entry.get('sha256'))[:12]} != disk {actual[:12]}"
                )
        npz_entry = outputs.get("bus_active_load_mw.npz") if isinstance(outputs, dict) else None
        recorded_content = npz_entry.get("content_sha256") if isinstance(npz_entry, dict) else None
        content = _sha256_npz_content(matrices)
        if recorded_content != content:
            problems.append(
                f"bus_active_load_mw.npz: manifest content_sha256 {str(recorded_content)[:12]} "
                f"!= arrays {content[:12]}"
            )
        observed["output_files_checked"] = len(OUTPUT_FILES)
        record("output_hashes_match_disk", problems)

        # 8. The pool, the split and the earlier v1 day library still hold the
        # bytes this library was built from.
        problems = []
        for name in POOL_INPUT_FILES:
            recorded = inputs.get(name) if isinstance(inputs, dict) else None
            if recorded != _sha256_file(pool_root / name):
                problems.append(f"source pool {name}: recorded input hash != disk")
        recorded_split = inputs.get("common_split.json") if isinstance(inputs, dict) else None
        if recorded_split != _sha256_file(split_path):
            problems.append("common_split.json: recorded input hash != disk")
        v1_dir = V1_LIBRARY_MANIFEST.parent
        with open(V1_LIBRARY_MANIFEST, encoding="utf-8") as fh:
            v1_outputs = json.load(fh).get("outputs")
        if not isinstance(v1_outputs, dict) or not v1_outputs:
            problems.append("v1 day library manifest carries no outputs")
        else:
            for name, recorded in sorted(v1_outputs.items()):
                if recorded != _sha256_file(v1_dir / name):
                    problems.append(f"v1 day library {name}: recorded output hash != disk")
        observed["v1_outputs_checked"] = len(v1_outputs) if isinstance(v1_outputs, dict) else 0
        record("input_hashes_and_v1_evidence_still_match", problems)
    except Exception as exc:
        # A library that cannot be read or parsed is a verdict, not a crash, and
        # this path still overwrites any earlier PASS stored beside it.
        checks["library_artifacts_readable"] = False
        failures["library_artifacts_readable"] = f"{type(exc).__name__}: {exc}"

    result = {
        "status": "PASS_LIBRARY" if all(checks.values()) else "FAIL_LIBRARY",
        "checks": checks,
        "failures": failures,
        "comparisons": {
            "matrix_vs_mapped_curves": (
                "element-wise equality between each stored matrix and a (96, 33) zero array "
                "holding each mapped curve at its bus_zero_based column; placement is a copy, "
                "so a correct library differs by exactly zero"
            ),
            "matrix_tolerance_mw": 0.0,
            "day_peak_vs_matrix_row_max": (
                "csv peak_mw of every day row against the matrix row-sum maximum rounded to "
                "six decimals, the resolution the CSV records"
            ),
            "peak_tolerance_mw": PEAK_TOLERANCE_MW,
            "in_band_flag": "the row's in_band flag against the band membership of its reported peak",
            "manifest_retained_dates_and_status": (
                "manifest retained_dates against the rows flagged in band; status is "
                "LOAD_ONLY_PASS only when every listed row is in band, otherwise PARTIAL"
            ),
            "accepted_band_mw": [BAND_LOW_MW, BAND_HIGH_MW],
            "day_metadata_vs_pool_and_matrix": (
                "nodes_loaded, sources_used, users_available, users_excluded, "
                "energy_mwh, gap_percent, month, season, status and reason re-derived "
                "from the pool and the unrounded matrix peak; gap_percent is rounded "
                "to four decimals before the six-decimal storage and compared within "
                "1e-9"
            ),
            "mapping_bus_vs_source_order": (
                "each row's bus_zero_based against its 1-based position when the day's "
                "mapped sources are sorted by source_id"
            ),
            "flat_csv_vs_npz": (
                "flat CSV load_mw against the NPZ matrix element by element; the CSV "
                "is a six-decimal rounding, so the comparison tolerance is 1e-6"
            ),
            "flat_tolerance_mw": FLAT_TOLERANCE_MW,
        },
        "observed": observed,
    }
    (library_dir / "verification.json").write_text(
        json.dumps(result, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-derive the day library from the frozen source pool and report the verdict."
    )
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    args = parser.parse_args(argv)

    try:
        result = verify(args.library, args.pool, args.split)
    except OSError as exc:
        print(f"FAIL_LIBRARY: {type(exc).__name__}: {exc}")
        return 1
    if result["failures"]:
        print(f"{result['status']}: " + ", ".join(sorted(result["failures"])))
        return 1
    print(result["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
