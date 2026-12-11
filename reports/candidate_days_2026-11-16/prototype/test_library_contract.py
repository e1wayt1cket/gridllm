"""Contract tests for the per-day source selection."""

import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import shutil
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import verify_library
from select_daily_sources import (
    Pool,
    _array_sha256,
    _npz_content_sha256,
    bus_matrix,
    load_pool,
    select_day,
    train_dates,
    write_library,
)
from verify_library import verify

ROOT = Path(__file__).resolve().parents[3]
POOL = ROOT / "reports/load_selection_2026-11-13/evidence/source_pool"
SPLIT = ROOT / "data/processed/v2_cy_jn_2025/common_split.json"


def _curve(peak_mw, period=0):
    """A 96-point curve whose only nonzero value is one peak at one period."""
    curve = np.zeros(96, dtype=np.float64)
    curve[period] = peak_mw
    return curve


def _rewrite_csv(path, rows):
    """Rewrite a CSV with the rows read back by csv.DictReader, keeping the writer's format."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _resign_manifest(library_dir, *names):
    """Recompute the manifest digests for rewritten outputs.

    A tamper whose digest is repaired must still be caught by the semantic
    checks rather than only by the whole-file hash.
    """
    with open(library_dir / "manifest.json", encoding="utf-8") as fh:
        manifest = json.load(fh)
    for name in names:
        manifest["outputs"][name]["sha256"] = hashlib.sha256(
            (library_dir / name).read_bytes()
        ).hexdigest()
    with np.load(library_dir / "bus_active_load_mw.npz") as archive:
        arrays = {k: np.asarray(archive[k]) for k in archive.files}
    manifest["outputs"]["bus_active_load_mw.npz"]["content_sha256"] = _npz_content_sha256(
        arrays
    )
    (library_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def synthetic_pool(days):
    """Build a Pool from {date: {source_id: {"user": str, "curve": ndarray}}}.

    The curve hash is computed through the loader's own array hash so synthetic
    fixtures carry the same digest shape as the frozen pool.
    """
    curves = {}
    user_of = {}
    curve_sha = {}
    for date, meters in days.items():
        for source_id, spec in meters.items():
            key = f"{date}|{source_id}"
            curve = np.asarray(spec["curve"], dtype=np.float64)
            curves[key] = curve
            user_of[key] = spec["user"]
            curve_sha[key] = _array_sha256(curve)
    return Pool(curves, user_of, curve_sha)


class ContractTests(unittest.TestCase):
    def test_entry_check_reproduces_the_declared_rule(self):
        pool = load_pool(POOL)
        dates = train_dates(SPLIT)
        selections = [select_day(d, pool) for d in dates]
        peaks = [s.peak_mw for s in selections]
        nodes = [len(s.sources) for s in selections]
        self.assertEqual([s.date for s in selections], list(dates))
        self.assertEqual(len({s.date for s in selections}), 53)
        for s in selections:
            # The selected source set is exactly what the bus mapping lays out.
            self.assertEqual(len(s.sources), len(set(s.sources)))
            self.assertEqual(len(s.users), len(set(s.users)))
            _, rows = bus_matrix(s, pool)
            self.assertEqual([row["source_id"] for row in rows], sorted(s.sources))
            self.assertEqual({row["user_id"] for row in rows}, set(s.users))
        self.assertTrue(all(s.status == "IN_BAND" for s in selections))
        self.assertEqual(round(min(peaks), 6), 3.347599)
        self.assertEqual(round(max(peaks), 6), 4.084868)
        self.assertEqual(round(statistics.median(peaks), 6), 3.924790)
        self.assertEqual(sum(p > 3.715 for p in peaks), 39)
        self.assertEqual((min(nodes), statistics.median(nodes), max(nodes)), (28, 31, 32))

    def test_anchor_day_matches_its_recorded_selection(self):
        pool = load_pool(POOL)
        s = select_day("2022-07-23", pool)
        assert abs(s.peak_mw - 3.8463) < 5e-4
        assert len(s.sources) == 28 and s.swaps == 1

    def test_day_already_in_band_takes_no_swap(self):
        pool = load_pool(POOL)
        s = select_day("2022-12-09", pool)
        assert s.reason == "initial_in_band" and s.swaps == 0

    def test_mismatched_pool_keys_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(
                root / "meter_curves_train.npz",
                **{"2022-07-23|M01": np.ones(96), "2022-07-23|M02": np.ones(96)},
            )
            (root / "meter_sources.csv").write_text(
                "date,source_id,user_id,curve_sha256\n2022-07-23,M01,U1,ab\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as caught:
                load_pool(root)
            self.assertIn("1", str(caught.exception))

    def test_bus_matrix_places_sources_lexicographically_after_the_slack(self):
        pool = load_pool(POOL)
        s = select_day("2022-12-22", pool)
        matrix, rows = bus_matrix(s, pool)
        assert matrix.shape == (96, 33)
        assert not matrix[:, 0].any()  # slack carries no load
        n = len(s.sources)
        assert all(matrix[:, b].any() for b in range(1, n + 1))
        assert not matrix[:, n + 1:].any()
        ordered = sorted(s.sources)
        for offset, source in enumerate(ordered):
            assert rows[offset]["bus_zero_based"] == offset + 1
            assert np.array_equal(matrix[:, offset + 1], pool.curves[f"{s.date}|{source}"])
        assert np.array_equal(matrix.sum(axis=1), s.total)

    def test_bus_matrix_leaves_the_buses_above_n_empty(self):
        pool = load_pool(POOL)
        # A day below the 32-source maximum, so the tail slice is not empty.
        s = select_day("2022-07-23", pool)
        matrix, _ = bus_matrix(s, pool)
        n = len(s.sources)
        self.assertGreater(32 - n, 0)  # guard: an empty tail would assert nothing
        self.assertFalse(matrix[:, n + 1:].any())

    def test_curve_hash_is_checked_against_the_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = "2022-07-23|M01"
            curve = np.linspace(0.0, 1.0, 96)
            np.savez(root / "meter_curves_train.npz", **{key: curve})
            recorded = hashlib.sha256(curve.tobytes()).hexdigest()
            header = "date,source_id,user_id,curve_sha256\n"
            (root / "meter_sources.csv").write_text(
                header + f"2022-07-23,M01,U1,{recorded}\n", encoding="utf-8"
            )
            self.assertEqual(load_pool(root).curve_sha[key], recorded)

            tampered = "0" * 64
            (root / "meter_sources.csv").write_text(
                header + f"2022-07-23,M01,U1,{tampered}\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError) as caught:
                load_pool(root)
            message = str(caught.exception)
            self.assertIn(key, message)
            self.assertIn(recorded, message)
            self.assertIn(tampered, message)

    def test_writer_refuses_a_populated_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "library"
            out.mkdir()
            (out / "leftover.txt").write_text("evidence", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_library(out, POOL, SPLIT, load_pool(POOL))

    def test_written_library_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "library"
            manifest = write_library(out, POOL, SPLIT, load_pool(POOL))
            self.assertEqual(manifest["status"], "LOAD_ONLY_PASS")
            self.assertEqual(len(manifest["retained_dates"]), 53)
            self.assertIs(manifest["clearing_tested"], False)
            inputs = manifest["inputs"]
            for name in (
                "meter_curves_train.npz",
                "meter_inventory.csv",
                "meter_sources.csv",
                "common_split.json",
            ):
                self.assertRegex(inputs[name], r"^[0-9a-f]{64}$")
            with np.load(out / "bus_active_load_mw.npz") as archive:
                self.assertEqual(archive["2022-12-22"].shape, (96, 33))

    def test_swap_above_the_ceiling_is_never_taken(self):
        # A 2 MW meter below the band and a 3 MW meter of another user: 2+3
        # exceeds the ceiling, so the 3 MW meter is never included and the day
        # stays at 2 MW, out of band.
        pool = synthetic_pool(
            {
                "2022-01-01": {
                    "M01": {"user": "U1", "curve": _curve(2.0)},
                    "M02": {"user": "U2", "curve": _curve(3.0)},
                }
            }
        )
        s = select_day("2022-01-01", pool)
        self.assertLessEqual(s.peak_mw, 4.0865 + 1e-9)
        self.assertEqual(s.status, "OUT_OF_BAND")
        self.assertAlmostEqual(s.peak_mw, 2.0, places=9)
        self.assertEqual(s.sources, ("M01",))
        self.assertEqual(s.swaps, 0)

    def test_two_sources_of_one_user_are_rejected(self):
        # User U1 holds two coincident 2 MW meters and U2 one 2 MW meter; only
        # one meter per user may enter, so the day reaches 4 MW across two users.
        pool = synthetic_pool(
            {
                "2022-01-01": {
                    "M01": {"user": "U1", "curve": _curve(2.0)},
                    "M02": {"user": "U1", "curve": _curve(2.0)},
                    "M03": {"user": "U2", "curve": _curve(2.0)},
                }
            }
        )
        s = select_day("2022-01-01", pool)
        self.assertEqual(len(s.users), len(set(s.users)))
        self.assertEqual(len(s.users), len(s.sources))
        self.assertEqual(s.sources, ("M01", "M03"))
        self.assertEqual(s.users, ("U1", "U2"))
        self.assertAlmostEqual(s.peak_mw, 4.0, places=9)

    def test_a_curve_from_another_date_is_never_used(self):
        # The target date holds one 1 MW meter; a 3 MW curve exists only on a
        # different date. Borrowing it would reach 4 MW inside the band, so the
        # self-check below proves the borrow scenario is genuinely selectable,
        # while the correct day stays at its own 1 MW, out of band.
        target = {"M01": {"user": "U1", "curve": _curve(1.0)}}
        pool = synthetic_pool(
            {
                "2022-01-02": target,
                "2022-01-03": {"M02": {"user": "U2", "curve": _curve(3.0)}},
            }
        )
        s = select_day("2022-01-02", pool)
        self.assertEqual(s.status, "OUT_OF_BAND")
        self.assertEqual(s.sources, ("M01",))
        self.assertAlmostEqual(s.peak_mw, 1.0, places=9)

        # The same two curves placed on one date are in band, so a lost date
        # filter would make the target day pass instead of staying out of band.
        borrowed = synthetic_pool(
            {"2022-01-02": {**target, "M02": {"user": "U2", "curve": _curve(3.0)}}}
        )
        reachable = select_day("2022-01-02", borrowed)
        self.assertEqual(reachable.status, "IN_BAND")
        self.assertEqual(reachable.sources, ("M01", "M02"))
        self.assertAlmostEqual(reachable.peak_mw, 4.0, places=9)

    def test_an_undersized_day_is_not_scaled(self):
        # A 0.5 MW day must stay 0.5 MW; scaling it toward the anchor is forbidden.
        pool = synthetic_pool(
            {"2022-01-03": {"M01": {"user": "U1", "curve": _curve(0.5)}}}
        )
        s = select_day("2022-01-03", pool)
        self.assertEqual(s.status, "OUT_OF_BAND")
        self.assertAlmostEqual(float(np.max(s.total)), 0.5, places=9)

    def test_zero_peak_only_day_yields_no_loaded_bus(self):
        pool = synthetic_pool(
            {"2022-01-04": {"M01": {"user": "U1", "curve": np.zeros(96)}}}
        )
        s = select_day("2022-01-04", pool)
        self.assertEqual(s.sources, ())
        self.assertEqual(s.reason, "nothing_selectable")
        matrix, rows = bus_matrix(s, pool)
        self.assertEqual(rows, [])
        self.assertEqual(matrix.shape, (96, 33))
        self.assertFalse(matrix.any())

    def test_selection_is_deterministic_across_runs(self):
        pool = load_pool(POOL)
        a = select_day("2022-07-23", pool)
        b = select_day("2022-07-23", pool)
        self.assertEqual(a.sources, b.sources)
        self.assertEqual(a.users, b.users)
        self.assertEqual(a.peak_mw, b.peak_mw)
        self.assertEqual(a.swaps, b.swaps)
        self.assertEqual(a.status, b.status)
        self.assertEqual(a.reason, b.reason)
        self.assertTrue(np.array_equal(a.total, b.total))

    def test_an_upward_swap_is_never_undone_by_a_smaller_meter(self):
        # U1's 1 MW meter coincides with U2's 2 MW meter and caps the day at
        # 3 MW, so the one upward swap to U1's 3 MW meter is taken. After it,
        # U1's only remaining meter is the 1 MW one; a downward swap must never
        # be taken, so the selection keeps the 3 MW meter and stops at one swap.
        pool = synthetic_pool(
            {
                "2022-01-05": {
                    "M01": {"user": "U1", "curve": _curve(1.0, period=10)},
                    "M02": {"user": "U1", "curve": _curve(3.0, period=50)},
                    "M03": {"user": "U2", "curve": _curve(2.0, period=10)},
                }
            }
        )
        candidates = [key for key in pool.curves if key.startswith("2022-01-05|")]
        self.assertEqual(len(candidates), 3)
        s = select_day("2022-01-05", pool)
        # A correct rule swaps at most once per available candidate meter; the
        # production loop is bounded by that count, so a cycling regression
        # surfaces as a normal swaps mismatch rather than an unbounded loop.
        self.assertLessEqual(s.swaps, len(candidates))
        self.assertEqual(s.swaps, 1)
        self.assertEqual(s.sources, ("M02", "M03"))
        self.assertAlmostEqual(s.peak_mw, 3.0, places=9)
        self.assertEqual(s.status, "OUT_OF_BAND")

    def test_selection_total_cannot_be_rebound_or_mutated(self):
        pool = synthetic_pool(
            {"2022-01-06": {"M01": {"user": "U1", "curve": _curve(0.5)}}}
        )
        s = select_day("2022-01-06", pool)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            s.total = np.zeros(96)
        with self.assertRaises(ValueError):
            s.total[0] = 1.0

    def test_a_day_lays_unique_meters_and_curves_of_96_points(self):
        pool = load_pool(POOL)
        s = select_day("2022-07-23", pool)
        matrix, rows = bus_matrix(s, pool)
        self.assertGreater(len(rows), 0)  # guard: an empty row list would assert nothing
        self.assertEqual(len(rows), len({row["source_id"] for row in rows}))
        self.assertEqual(len(rows), len({row["user_id"] for row in rows}))
        self.assertEqual(matrix.shape, (96, 33))
        for row in rows:
            key = f"{row['date']}|{row['source_id']}"
            self.assertEqual(pool.curves[key].shape, (96,))
            laid = matrix[:, row["bus_zero_based"]]
            self.assertEqual(laid.shape, (96,))
            self.assertTrue(np.array_equal(laid, pool.curves[key]))

    def test_more_sources_than_load_buses_is_refused(self):
        # 33 tiny meters all fit under the ceiling, so all are selected; the
        # layout must name the count and the limit instead of raising IndexError.
        meters = {
            f"M{index:02d}": {"user": f"U{index:02d}", "curve": _curve(0.01)}
            for index in range(33)
        }
        pool = synthetic_pool({"2022-01-07": meters})
        with self.assertRaises(ValueError) as caught:
            select_day("2022-01-07", pool)
        message = str(caught.exception)
        self.assertIn("33", message)
        self.assertIn("32", message)

    def test_empty_date_set_cannot_report_a_pass(self):
        # A split with no training dates must not read LOAD_ONLY_PASS over zero days.
        curve = _curve(0.5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool_root = root / "pool"
            pool_root.mkdir()
            np.savez(pool_root / "meter_curves_train.npz", **{"2022-01-08|M01": curve})
            (pool_root / "meter_sources.csv").write_text(
                "date,source_id,user_id,curve_sha256\n"
                f"2022-01-08,M01,U1,{_array_sha256(curve)}\n",
                encoding="utf-8",
            )
            (pool_root / "meter_inventory.csv").write_text("inventory\n", encoding="utf-8")
            (pool_root / "manifest.json").write_text("{}\n", encoding="utf-8")
            split = root / "split.json"
            split.write_text(json.dumps({"near": {"train": []}}), encoding="utf-8")
            pool = synthetic_pool(
                {"2022-01-08": {"M01": {"user": "U1", "curve": curve}}}
            )
            manifest = write_library(root / "library", pool_root, split, pool)
        self.assertEqual(manifest["allowed_dates"], [])
        self.assertEqual(manifest["retained_dates"], [])
        self.assertEqual(manifest["status"], "PARTIAL")

    def test_verifier_accepts_a_fresh_library_and_rejects_a_tampered_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "library"
            write_library(out, POOL, SPLIT, load_pool(POOL))

            accepted = verify(out, POOL, SPLIT)
            self.assertEqual(accepted["status"], "PASS_LIBRARY")
            self.assertTrue(all(accepted["checks"].values()))
            # The inventory is pinned so a silently dropped check cannot pass
            # through all({}.values()) or a reduced check set.
            self.assertEqual(
                sorted(accepted["checks"]),
                [
                    "bus_layout_zero_outside_selected",
                    "curve_hashes_match_pool_and_computed",
                    "day_metadata_columns_match_pool_and_matrix",
                    "day_rows_match_matrix_and_manifest",
                    "day_selection_rows_and_dates_match_split",
                    "flat_csv_matches_npz",
                    "input_hashes_and_v1_evidence_still_match",
                    "library_artifacts_readable",
                    "mapping_bus_assignment_matches_source_order",
                    "matrix_equals_mapped_curves_elementwise",
                    "output_hashes_match_disk",
                    "sources_users_unique_and_match_pool",
                ],
            )

            originals = {
                name: (out / name).read_bytes()
                for name in (
                    "day_selection.csv",
                    "source_bus_mapping.csv",
                    "bus_active_load_mw.npz",
                    "manifest.json",
                )
            }

            def reread(name):
                with open(out / name, newline="", encoding="utf-8") as fh:
                    return list(csv.DictReader(fh))

            def restore():
                for name, content in originals.items():
                    (out / name).write_bytes(content)

            def resign(*names):
                _resign_manifest(out, *names)

            # A curve altered in place is caught by the element-wise rebuild and
            # by the row-sum peak, not only by the whole-file digest.
            with np.load(out / "bus_active_load_mw.npz") as archive:
                tampered = {k: archive[k].copy() for k in archive.files}
            tampered["2022-12-22"][:, 1] *= 0.5
            np.savez(out / "bus_active_load_mw.npz", **tampered)
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["matrix_equals_mapped_curves_elementwise"])
            self.assertFalse(rejected["checks"]["day_rows_match_matrix_and_manifest"])
            restore()

            # A deleted day row leaves the remaining rows self-consistent, so
            # the date-coverage and retained-date checks name the defect even
            # when the manifest digest is repaired.
            rows = reread("day_selection.csv")
            _rewrite_csv(out / "day_selection.csv", rows[:-1])
            resign("day_selection.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["day_selection_rows_and_dates_match_split"])
            self.assertFalse(rejected["checks"]["day_rows_match_matrix_and_manifest"])
            self.assertTrue(rejected["checks"]["output_hashes_match_disk"])
            restore()

            # A day dropped from the in-band set with a rewritten peak is caught
            # by the peak, flag, retained-date and status conditions together.
            rows = reread("day_selection.csv")
            rows[0]["in_band"] = "false"
            rows[0]["peak_mw"] = "1.234567"
            _rewrite_csv(out / "day_selection.csv", rows)
            resign("day_selection.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["day_rows_match_matrix_and_manifest"])
            self.assertTrue(rejected["checks"]["day_selection_rows_and_dates_match_split"])
            self.assertTrue(rejected["checks"]["output_hashes_match_disk"])
            restore()

            # A day removed from the matrix and the mapping outright cannot hide
            # behind the checks that iterate the matrix keys.
            dropped_day = "2022-07-23"
            with np.load(out / "bus_active_load_mw.npz") as archive:
                dropped = {
                    k: archive[k].copy() for k in archive.files if k != dropped_day
                }
            np.savez(out / "bus_active_load_mw.npz", **dropped)
            rows = reread("source_bus_mapping.csv")
            _rewrite_csv(
                out / "source_bus_mapping.csv",
                [row for row in rows if row["date"] != dropped_day],
            )
            resign("bus_active_load_mw.npz", "source_bus_mapping.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["day_rows_match_matrix_and_manifest"])
            self.assertTrue(rejected["checks"]["matrix_equals_mapped_curves_elementwise"])
            self.assertTrue(rejected["checks"]["bus_layout_zero_outside_selected"])
            self.assertTrue(rejected["checks"]["output_hashes_match_disk"])
            restore()

            # A fabricated user id that is unique on its day passes the
            # duplicate test and is caught only against the pool's user column.
            rows = reread("source_bus_mapping.csv")
            same_day = [row for row in rows if row["date"] == "2022-07-23"]
            self.assertNotEqual(same_day[0]["user_id"], same_day[1]["user_id"])
            same_day[0]["user_id"] = "user-not-in-the-pool"
            _rewrite_csv(out / "source_bus_mapping.csv", rows)
            resign("source_bus_mapping.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["sources_users_unique_and_match_pool"])
            self.assertTrue(rejected["checks"]["matrix_equals_mapped_curves_elementwise"])
            self.assertTrue(rejected["checks"]["curve_hashes_match_pool_and_computed"])
            self.assertTrue(rejected["checks"]["output_hashes_match_disk"])
            restore()

            # A mapped source moved onto an occupied bus stops the rebuild from
            # reproducing the stored matrix while every hash stays valid.
            rows = reread("source_bus_mapping.csv")
            moved = next(
                row
                for row in rows
                if row["date"] == "2022-07-23" and row["bus_zero_based"] == "1"
            )
            moved["bus_zero_based"] = "2"
            _rewrite_csv(out / "source_bus_mapping.csv", rows)
            resign("source_bus_mapping.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["matrix_equals_mapped_curves_elementwise"])
            self.assertTrue(rejected["checks"]["curve_hashes_match_pool_and_computed"])
            self.assertTrue(rejected["checks"]["sources_users_unique_and_match_pool"])
            restore()

            # A rewritten curve hash is caught on its own while the curves
            # themselves still reproduce the matrix.
            rows = reread("source_bus_mapping.csv")
            rows[0]["curve_sha256"] = "0" * 64
            _rewrite_csv(out / "source_bus_mapping.csv", rows)
            resign("source_bus_mapping.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["curve_hashes_match_pool_and_computed"])
            self.assertTrue(rejected["checks"]["matrix_equals_mapped_curves_elementwise"])
            restore()

            # A bus emptied in the matrix leaves fewer loaded buses than the
            # mapping records.
            with np.load(out / "bus_active_load_mw.npz") as archive:
                emptied = {k: archive[k].copy() for k in archive.files}
            emptied["2022-07-23"][:, 3] = 0.0
            np.savez(out / "bus_active_load_mw.npz", **emptied)
            resign("bus_active_load_mw.npz")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["bus_layout_zero_outside_selected"])
            self.assertTrue(rejected["checks"]["sources_users_unique_and_match_pool"])
            restore()

            # A tampered pool copy is caught by the input hashes while every
            # check that does not read that file still passes.
            pool_copy = Path(tmp) / "pool_copy"
            shutil.copytree(POOL, pool_copy)
            with open(pool_copy / "meter_inventory.csv", "a", encoding="utf-8") as fh:
                fh.write("tampered\n")
            rejected = verify(out, pool_copy, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["input_hashes_and_v1_evidence_still_match"])
            self.assertTrue(rejected["checks"]["matrix_equals_mapped_curves_elementwise"])
            self.assertTrue(rejected["checks"]["curve_hashes_match_pool_and_computed"])
            self.assertTrue(rejected["checks"]["day_rows_match_matrix_and_manifest"])
            self.assertTrue(rejected["checks"]["output_hashes_match_disk"])

            # A missing artifact yields a stored FAIL_LIBRARY verdict, never a
            # traceback and never a stale PASS left beside the library.
            (out / "day_selection.csv").unlink()
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["library_artifacts_readable"])
            with open(out / "verification.json", encoding="utf-8") as fh:
                self.assertEqual(json.load(fh)["status"], "FAIL_LIBRARY")
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                code = verify_library.main(
                    ["--library", str(out), "--pool", str(POOL), "--split", str(SPLIT)]
                )
            self.assertEqual(code, 1)
            self.assertIn("FAIL_LIBRARY", buffer.getvalue())
            restore()

            self.assertEqual(verify(out, POOL, SPLIT)["status"], "PASS_LIBRARY")

    def test_verifier_rejects_a_source_assigned_to_bus_zero(self):
        # A mapping that moves a selected source onto bus 0, with the matrix
        # rebuilt to agree, must still be rejected by the bus-0 rule by name.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "library"
            write_library(out, POOL, SPLIT, load_pool(POOL))
            day = "2022-07-23"
            with open(out / "source_bus_mapping.csv", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            moved = next(
                row for row in rows if row["date"] == day and row["bus_zero_based"] == "1"
            )
            moved["bus_zero_based"] = "0"
            _rewrite_csv(out / "source_bus_mapping.csv", rows)
            with np.load(out / "bus_active_load_mw.npz") as archive:
                arrays = {k: archive[k].copy() for k in archive.files}
            arrays[day][:, 0] = arrays[day][:, 1].copy()
            arrays[day][:, 1] = 0.0
            np.savez(out / "bus_active_load_mw.npz", **arrays)
            _resign_manifest(out, "source_bus_mapping.csv", "bus_active_load_mw.npz")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["bus_layout_zero_outside_selected"])
            self.assertTrue(rejected["checks"]["matrix_equals_mapped_curves_elementwise"])
            self.assertIn(
                "slack bus 0 carries load",
                rejected["failures"]["bus_layout_zero_outside_selected"],
            )

    def test_verifier_rejects_tampered_metadata_columns(self):
        # Rewritten day-table metadata must be re-derived and rejected with the
        # digest repaired, so only the metadata check can see the tamper.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "library"
            write_library(out, POOL, SPLIT, load_pool(POOL))
            with open(out / "day_selection.csv", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            rows[0]["nodes_loaded"] = "99"
            rows[0]["sources_used"] = "99"
            rows[0]["energy_mwh"] = "0.000000"
            rows[0]["gap_percent"] = "0.000000"
            rows[0]["users_available"] = "1"
            rows[0]["reason"] = "tampered"
            rows[0]["status"] = "OUT_OF_BAND"
            rows[0]["month"] = "13"
            rows[0]["season"] = "winter"
            _rewrite_csv(out / "day_selection.csv", rows)
            _resign_manifest(out, "day_selection.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(
                rejected["checks"]["day_metadata_columns_match_pool_and_matrix"]
            )
            self.assertTrue(rejected["checks"]["day_rows_match_matrix_and_manifest"])
            self.assertTrue(rejected["checks"]["output_hashes_match_disk"])

    def test_verifier_rejects_tampered_mapping_order(self):
        # Swapping the recorded buses without touching the matrix must be
        # rejected by the re-derived source-order assignment, by name.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "library"
            write_library(out, POOL, SPLIT, load_pool(POOL))
            day = "2022-07-23"
            with open(out / "source_bus_mapping.csv", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            day_rows = [row for row in rows if row["date"] == day]
            day_rows[0]["bus_zero_based"], day_rows[1]["bus_zero_based"] = (
                day_rows[1]["bus_zero_based"],
                day_rows[0]["bus_zero_based"],
            )
            _rewrite_csv(out / "source_bus_mapping.csv", rows)
            _resign_manifest(out, "source_bus_mapping.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(
                rejected["checks"]["mapping_bus_assignment_matches_source_order"]
            )

    def test_verifier_rejects_a_duplicate_source_on_a_day(self):
        # Two mapping rows sharing a source_id on one day hit the duplicate
        # branch; the user column is repaired so the check fails on the
        # duplicate branch alone, by name.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "library"
            write_library(out, POOL, SPLIT, load_pool(POOL))
            day = "2022-07-23"
            with open(out / "source_bus_mapping.csv", newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            first = next(row for row in rows if row["date"] == day)
            second = next(
                row
                for row in rows
                if row["date"] == day and row["bus_zero_based"] == "2"
            )
            second["source_id"] = first["source_id"]
            second["user_id"] = first["user_id"]
            _rewrite_csv(out / "source_bus_mapping.csv", rows)
            _resign_manifest(out, "source_bus_mapping.csv")
            rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["sources_users_unique_and_match_pool"])
            self.assertIn(
                "duplicate",
                rejected["failures"]["sources_users_unique_and_match_pool"],
            )

    def test_verifier_fails_closed_on_an_empty_v1_outputs_map(self):
        # A v1 manifest without outputs must fail the evidence check instead of
        # vacuous-looping to true.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "library"
            write_library(out, POOL, SPLIT, load_pool(POOL))
            v1 = Path(tmp) / "v1" / "manifest.json"
            v1.parent.mkdir()
            v1.write_text("{}\n", encoding="utf-8")
            with mock.patch.object(verify_library, "V1_LIBRARY_MANIFEST", v1):
                rejected = verify(out, POOL, SPLIT)
            self.assertEqual(rejected["status"], "FAIL_LIBRARY")
            self.assertFalse(rejected["checks"]["input_hashes_and_v1_evidence_still_match"])
            self.assertIn(
                "no outputs",
                rejected["failures"]["input_hashes_and_v1_evidence_still_match"],
            )


    def test_delivery_manifest_lists_every_file_with_its_current_hash(self):
        delivery = Path(__file__).resolve().parents[1]
        manifest = json.loads((delivery / "delivery_manifest.json").read_text(encoding="utf-8"))
        on_disk = {p.relative_to(delivery).as_posix() for p in delivery.rglob("*") if p.is_file()}
        self.assertEqual(on_disk - set(manifest["files"]), {"delivery_manifest.json"})
        self.assertEqual(set(manifest["excluded"]), {"delivery_manifest.json"})
        for name, record in manifest["files"].items():
            data = (delivery / name).read_bytes()
            self.assertEqual(record["bytes"], len(data), name)
            self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest(), name)


if __name__ == "__main__":
    unittest.main()
