"""Per-day selection of real meter curves to hit a target coincident peak.

The rule is frozen in the design document; it contains no randomness, no clock
and no solver tolerance, so the same pool yields the same selection twice.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ANCHOR_MW = 3.715
TOLERANCE = 0.10
BUS_COUNT = 33
DATASET_VERSION = "candidate_days_2026-11-16/per_day_source_v1"
_PERIODS = 96
_DT_HOURS = 0.25

_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_POOL = _ROOT / "reports/load_selection_2026-11-13/evidence/source_pool"
DEFAULT_SPLIT = _ROOT / "data/processed/v2_cy_jn_2025/common_split.json"

SELECTION_RULE = (
    "Candidates on a date are the pool's meter-days with peak > 0; at most one meter "
    "per user (that user's smallest-peak meter, ties by the smaller source_id); "
    "add candidates in ascending peak "
    "order (ties by source_id) while the fleet coincident peak stays at or below "
    "anchor*(1+tolerance); while the peak is below anchor*(1-tolerance), take the "
    "single upward swap yielding the largest peak at or below anchor*(1+tolerance) "
    "and stop as soon as the lower edge is reached; status is IN_BAND when the final "
    "peak is inside the band and OUT_OF_BAND otherwise, with the final peak and the "
    "reason recorded; no randomness, clock or solver tolerance enters the rule. "
    "Selected sources are mapped in source_id order onto zero-based buses 1..N; "
    "bus 0 (slack) and buses N+1..32 carry no load."
)

DAY_COLUMNS = [
    "date", "month", "season", "peak_mw", "gap_percent", "in_band",
    "nodes_loaded", "sources_used", "users_available", "users_excluded",
    "energy_mwh", "status", "reason",
]
MAPPING_COLUMNS = [
    "date", "source_id", "user_id", "bus_zero_based", "meter_peak_mw", "curve_sha256",
]
FLAT_COLUMNS = ["date", "period", "bus", "load_mw"]


def _array_sha256(array) -> str:
    return hashlib.sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _npz_content_sha256(arrays: dict) -> str:
    """Hash the arrays, not the zip bytes, so zip encoding cannot change the digest."""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        digest.update(key.encode("utf-8"))
        digest.update(np.asarray(arrays[key], dtype="<f8").tobytes())
    return digest.hexdigest()


def _season(month: int) -> str:
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


class Pool:
    """Frozen meter-day curves read from the load-selection evidence."""

    def __init__(self, curves, user_of, curve_sha):
        self.curves = curves
        self.user_of = user_of
        self.curve_sha = curve_sha


def load_pool(root: Path) -> Pool:
    root = Path(root)
    with np.load(root / "meter_curves_train.npz") as npz:
        curves = {k: np.asarray(npz[k], dtype=np.float64) for k in npz.files}
    user_of = {}
    curve_sha = {}
    rows = []
    with open(root / "meter_sources.csv", newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            key = row["date"] + "|" + row["source_id"]
            rows.append(key)
            user_of[key] = row["user_id"]
            curve_sha[key] = row["curve_sha256"]
    only_npz = set(curves) - set(rows)
    only_csv = set(rows) - set(curves)
    if only_npz or only_csv:
        missing = len(only_npz) + len(only_csv)
        raise ValueError(
            f"pool key sets differ: {missing} meter-day keys are missing "
            f"({len(only_npz)} absent from meter_sources.csv, "
            f"{len(only_csv)} absent from meter_curves_train.npz)"
        )
    # bus_matrix copies each curve's recorded hash while laying out the NPZ curve;
    # that copy is only evidence if the two pool files are proven to agree here.
    for key in sorted(curves):
        actual = _array_sha256(curves[key])
        if actual != curve_sha[key]:
            raise ValueError(
                f"curve hash mismatch for {key}: "
                f"npz curve {actual} != meter_sources.csv {curve_sha[key]}"
            )
    return Pool(curves, user_of, curve_sha)


@dataclass(frozen=True)
class Selection:
    date: str
    sources: tuple[str, ...]
    users: tuple[str, ...]
    peak_mw: float
    total: np.ndarray
    swaps: int
    status: str
    reason: str


def _peak(curves) -> float:
    return float(curves.max()) if len(curves) else 0.0


def _bus_layout(curves) -> np.ndarray:
    """Place curves on zero-based buses 1..N; bus 0 is the slack and carries no load."""
    curves = list(curves)
    load_buses = BUS_COUNT - 1
    if len(curves) > load_buses:
        raise ValueError(
            f"{len(curves)} selected sources cannot be placed: only {load_buses} "
            f"load buses are available above the slack"
        )
    matrix = np.zeros((96, BUS_COUNT), dtype=np.float64)
    for bus, curve in enumerate(curves, start=1):
        matrix[:, bus] = curve
    return matrix


def select_day(
    date: str, pool: Pool, anchor_mw: float = ANCHOR_MW, tolerance: float = TOLERANCE
) -> Selection:
    low = (1.0 - tolerance) * anchor_mw
    high = (1.0 + tolerance) * anchor_mw
    prefix = date + "|"
    candidates = [k for k in pool.curves if k.startswith(prefix) and _peak(pool.curves[k]) > 0]
    peaks = {k: _peak(pool.curves[k]) for k in candidates}

    # One meter per user: the user's smallest peak on that day.
    best_of_user = {}
    for k in candidates:
        user = pool.user_of[k]
        if user not in best_of_user or (peaks[k], k) < (
            peaks[best_of_user[user]],
            best_of_user[user],
        ):
            best_of_user[user] = k
    order = sorted((peaks[k], k) for k in best_of_user.values())

    chosen = []
    total = np.zeros(96, dtype=np.float64)
    peak = 0.0
    for _, k in order:
        trial = total + pool.curves[k]
        trial_peak = _peak(trial)
        if trial_peak <= high:
            chosen.append(k)
            total = trial
            peak = trial_peak

    if not chosen:
        total.setflags(write=False)
        return Selection(
            date=date,
            sources=(),
            users=(),
            peak_mw=peak,
            total=total,
            swaps=0,
            status="OUT_OF_BAND",
            reason="nothing_selectable",
        )

    swaps = 0
    initial_peak = peak
    # Stop as soon as the peak enters the band; never push toward the upper edge.
    # Every legal swap strictly raises one chosen meter's own peak, so no meter-day
    # can be swapped upward more often than there are candidate meters; the bound
    # is unreachable for a correct rule and stops a broken one from cycling.
    while peak < low and swaps < len(candidates):
        best = None
        for index, k in enumerate(chosen):
            user = pool.user_of[k]
            old_peak = peaks[k]
            # Build the candidate set from the peak comparison itself, so an
            # equal or smaller meter of the same user cannot enter the swap at all.
            larger = [
                other
                for other in candidates
                if pool.user_of[other] == user and peaks[other] > old_peak
            ]
            for other in larger:
                trial = total - pool.curves[k] + pool.curves[other]
                trial_peak = _peak(trial)
                if trial_peak > high:
                    continue
                key = (-trial_peak, k, other)
                if best is None or key < best[0]:
                    best = (key, index, other, trial, trial_peak)
        if best is None:
            break
        _, index, other, total, peak = best
        chosen[index] = other
        swaps += 1

    # Peak and total both come from the bus layout, so the reported peak is
    # exactly the mapped matrix's own row maximum rather than a second sum.
    total = _bus_layout([pool.curves[k] for k in sorted(chosen)]).sum(axis=1)
    total.setflags(write=False)
    peak = float(total.max())
    if initial_peak >= low:
        reason = "initial_in_band"
    elif peak >= low:
        reason = "raised_in_band"
    else:
        reason = "no_swap_below_band"
    status = "IN_BAND" if low <= peak <= high else "OUT_OF_BAND"
    pairs = sorted((k.split("|", 1)[1], pool.user_of[k]) for k in chosen)
    return Selection(
        date=date,
        sources=tuple(p[0] for p in pairs),
        users=tuple(p[1] for p in pairs),
        peak_mw=peak,
        total=total,
        swaps=swaps,
        status=status,
        reason=reason,
    )


def train_dates(split_path: Path) -> tuple[str, ...]:
    with open(split_path, encoding="utf-8") as fh:
        split = json.load(fh)
    return tuple(sorted({pair.split("|")[0] for pair in split["near"]["train"]}))


def bus_matrix(selection: Selection, pool: Pool) -> tuple[np.ndarray, list[dict]]:
    """Place the day's sources on zero-based buses 1..N, in source_id order.

    Buses above N carry no load. The wiring is anonymous: it is not a claim
    about where these meters sit on the feeder.
    """
    keys = [f"{selection.date}|{source}" for source in sorted(selection.sources)]
    rows = [
        {
            "date": selection.date,
            "source_id": key.split("|", 1)[1],
            "user_id": pool.user_of[key],
            "bus_zero_based": bus,
            "meter_peak_mw": _peak(pool.curves[key]),
            "curve_sha256": pool.curve_sha[key],
        }
        for bus, key in enumerate(keys, start=1)
    ]
    return _bus_layout([pool.curves[key] for key in keys]), rows


def _day_row(selection: Selection, pool: Pool) -> dict:
    month = int(selection.date[5:7])
    prefix = selection.date + "|"
    available = {
        pool.user_of[k]
        for k in pool.curves
        if k.startswith(prefix) and _peak(pool.curves[k]) > 0
    }
    return {
        "date": selection.date,
        "month": month,
        "season": _season(month),
        "peak_mw": selection.peak_mw,
        "gap_percent": round((selection.peak_mw / ANCHOR_MW - 1.0) * 100.0, 4),
        "in_band": selection.status == "IN_BAND",
        "nodes_loaded": len(selection.sources),
        "sources_used": len(selection.sources),
        "users_available": len(available),
        "users_excluded": len(available) - len(selection.sources),
        "energy_mwh": round(float(selection.total.sum()) * _DT_HOURS, 6),
        "status": selection.status,
        "reason": selection.reason,
    }


def write_library(out_dir: Path, pool_root: Path, split_path: Path, pool: Pool) -> dict:
    """Write the day library and its manifest; never write into a populated directory."""
    out_dir = Path(out_dir)
    pool_root = Path(pool_root)
    split_path = Path(split_path)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise FileExistsError(f"output directory is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dates = train_dates(split_path)
    selections = [select_day(date, pool) for date in dates]
    matrices = {}
    day_rows = []
    mapping_rows = []
    for selection in selections:
        matrix, rows = bus_matrix(selection, pool)
        matrices[selection.date] = matrix
        mapping_rows.extend(rows)
        day_rows.append(_day_row(selection, pool))

    with open(out_dir / "day_selection.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(DAY_COLUMNS)
        for row in day_rows:
            writer.writerow([
                row["date"], row["month"], row["season"],
                f"{row['peak_mw']:.6f}", f"{row['gap_percent']:.6f}",
                "true" if row["in_band"] else "false",
                row["nodes_loaded"], row["sources_used"],
                row["users_available"], row["users_excluded"],
                f"{row['energy_mwh']:.6f}", row["status"], row["reason"],
            ])

    with open(out_dir / "source_bus_mapping.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(MAPPING_COLUMNS)
        for row in mapping_rows:
            writer.writerow([
                row["date"], row["source_id"], row["user_id"],
                row["bus_zero_based"], f"{row['meter_peak_mw']:.6f}",
                row["curve_sha256"],
            ])

    with open(out_dir / "bus_active_load_mw.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(FLAT_COLUMNS)
        for date in sorted(matrices):
            matrix = matrices[date]
            for period in range(_PERIODS):
                for bus in range(BUS_COUNT):
                    writer.writerow([date, period, bus, f"{matrix[period, bus]:.6f}"])

    np.savez(out_dir / "bus_active_load_mw.npz", **matrices)
    with np.load(out_dir / "bus_active_load_mw.npz") as archive:
        written = {k: np.asarray(archive[k]) for k in archive.files}

    manifest = {
        "dataset_version": DATASET_VERSION,
        "selection_rule": SELECTION_RULE,
        "anchor_mw": ANCHOR_MW,
        "tolerance": TOLERANCE,
        "allowed_dates": list(dates),
        "inputs": {
            "meter_curves_train.npz": _file_sha256(pool_root / "meter_curves_train.npz"),
            "meter_inventory.csv": _file_sha256(pool_root / "meter_inventory.csv"),
            "meter_sources.csv": _file_sha256(pool_root / "meter_sources.csv"),
            "manifest.json": _file_sha256(pool_root / "manifest.json"),
            "common_split.json": _file_sha256(split_path),
        },
        "outputs": {
            "day_selection.csv": {
                "sha256": _file_sha256(out_dir / "day_selection.csv"),
            },
            "source_bus_mapping.csv": {
                "sha256": _file_sha256(out_dir / "source_bus_mapping.csv"),
            },
            "bus_active_load_mw.npz": {
                "sha256": _file_sha256(out_dir / "bus_active_load_mw.npz"),
                "content_sha256": _npz_content_sha256(written),
            },
            "bus_active_load_mw.csv": {
                "sha256": _file_sha256(out_dir / "bus_active_load_mw.csv"),
            },
        },
        "retained_dates": sorted(row["date"] for row in day_rows if row["in_band"]),
        "status": (
            "LOAD_ONLY_PASS"
            if dates and len(day_rows) == len(dates) and all(row["in_band"] for row in day_rows)
            else "PARTIAL"
        ),
        "rescaled": False,
        "source_duplicated": False,
        "cross_day_spliced": False,
        "synthetic_background": False,
        "one_meter_per_user": True,
        "unit_status": "unit_basis_ruling",
        "clearing_tested": False,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Select per-day meter subsets and write the day library."
    )
    parser.add_argument("--out", type=Path, help="new output directory; omit to print only")
    parser.add_argument("--pool", type=Path, default=DEFAULT_POOL)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    args = parser.parse_args(argv)

    pool = load_pool(args.pool)
    if args.out is None:
        for date in train_dates(args.split):
            s = select_day(date, pool)
            print(
                f"{date} {s.peak_mw:.4f} MW {len(s.sources):2d} sources "
                f"{s.status} {s.reason}"
            )
        return 0

    manifest = write_library(args.out, args.pool, args.split, pool)
    print(
        f"{manifest['status']}: {len(manifest['retained_dates'])}/"
        f"{len(manifest['allowed_dates'])} allowed dates in band"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
