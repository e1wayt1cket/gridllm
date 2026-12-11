"""Measure the per-period day certificate over the frozen library, one day per
child process, resumably.

The child is the certificate tool itself, so the certification rule is the
tool's and not this driver's. A day in flight is the most a crash, timeout or
the host's memory reaper can lose: the parent records the outcome before the
next day starts, and a rerun measures only the dates with no artifact yet.
A day that fails to produce an artifact is recorded `INCOMPLETE`, never as an
unqualified certificate.

Usage:
    PYTHONPATH=src python tools/qualify_days_batched.py --batch 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "qualify_days_certified.py"
MANIFESTS = ROOT / "reports/v2_cy_jn_2025/formal_training_v8"
OUT = ROOT / "reports/v8/qualification_certified"
PASSING = ("SMOOTH_PASS", "SUBGRADIENT_PASS")


def library_dates(manifests: Path) -> list[str]:
    data = json.loads(
        (manifests / "formal_training_data_manifest.json").read_text(
            encoding="utf-8"))
    return sorted({pair.split("|")[0]
                   for name in ("train", "validation", "test", "holiday")
                   for pair in data[f"{name}_pairs"]})


def recorded(out: Path) -> dict[str, dict]:
    rows = {}
    for path in sorted(out.glob("library_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload["sample"]:
            rows[row["date"]] = row
    return rows


def sha_files(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_day(date: str, out: Path, seconds: float, timeout: float) -> dict:
    """Run one day in a child process and return its progress record."""
    tmp = out / f"_day_{date}"
    shutil.rmtree(tmp, ignore_errors=True)
    started = time.monotonic()
    peak_mb, reason = 0.0, ""
    child = subprocess.Popen(
        [sys.executable, str(TOOL), "--dates", date, "--out", str(tmp),
         "--batch", "1", "--seconds", str(seconds)],
        cwd=ROOT, env={**os.environ, "PYTHONPATH": "src"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        import psutil
        process = psutil.Process(child.pid)
    except Exception:  # psutil is instrumentation only
        process = None
    try:
        while child.poll() is None:
            if time.monotonic() - started > timeout:
                child.kill()
                reason = "timeout"
            if process is not None:
                try:
                    peak_mb = max(peak_mb,
                                  process.memory_info().rss / 2 ** 20)
                except Exception:
                    pass
            time.sleep(2.0)
        output = child.stdout.read() if child.stdout else ""
        child.wait()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    elapsed = time.monotonic() - started
    record = {"date": date, "runtime_seconds": round(elapsed, 1),
              "peak_memory_mb": round(peak_mb, 1)}
    produced = sorted(tmp.glob("library_*.json"))
    if reason or child.returncode != 0 or len(produced) != 1:
        record["status"] = "INCOMPLETE"
        record["reason"] = reason or (f"exit_{child.returncode}"
                                      if child.returncode else "no_artifact")
        record["output"] = (output or "").strip()[-400:]
        shutil.rmtree(tmp, ignore_errors=True)
        return record
    payload = json.loads(produced[0].read_text(encoding="utf-8"))
    row = payload["sample"][0]
    (out / f"library_{date}.json").write_text(
        produced[0].read_text(encoding="utf-8"), encoding="utf-8")
    shutil.rmtree(tmp, ignore_errors=True)
    record.update({
        "status": "MEASURED",
        "price_qualification": row["price_qualification"],
        "qualified_for_settlement": bool(row["qualified_for_settlement"]),
        "failure": row.get("failure"),
        "probe_count": row["certification"]["probe_count"],
        "version": row["certification"]["version"],
    })
    return record


def verify(out: Path, required: list[str]) -> dict:
    rows = recorded(out)
    versions = sorted({row["certification"]["version"] for row in rows.values()})
    probes = sorted({row["certification"]["probe_count"]
                     for row in rows.values()})
    return {
        "dates_required": len(required),
        "dates_recorded": len(rows),
        "dates_unique": len(rows) == len({row["date"] for row in rows.values()}),
        "missing": sorted(set(required) - set(rows)),
        "unexpected": sorted(set(rows) - set(required)),
        "certification_versions": versions,
        "probe_counts": probes,
        "complete": (len(rows) == len(required)
                     and not (set(required) - set(rows))
                     and versions == ["per_period_v1"]
                     and probes == [480]),
    }


def write_progress(path: Path, progress: dict) -> None:
    path.write_text(json.dumps(progress, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--manifests", type=Path, default=MANIFESTS)
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--day-timeout", type=float, default=1800.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.batch < 1:
        raise ValueError("A positive batch size is required")
    args.out.mkdir(parents=True, exist_ok=True)

    required = library_dates(args.manifests)
    missing = [date for date in required if date not in recorded(args.out)]
    if args.dry_run:
        print(json.dumps({"dates_required": len(required),
                          "dates_recorded": len(required) - len(missing),
                          "missing": len(missing), "first": missing[:5]},
                         indent=2))
        return 0

    progress_path = args.out / "progress.json"
    progress = (json.loads(progress_path.read_text(encoding="utf-8"))
                if progress_path.exists()
                else {"certification": {"version": "per_period_v1",
                                        "periods": 96},
                      "dates_required": len(required), "batches": []})
    progress["dates_required"] = len(required)
    progress.setdefault("days", {})
    for start in range(0, len(missing), args.batch):
        batch = missing[start:start + args.batch]
        started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        began = time.monotonic()
        results = []
        for date in batch:
            record = run_day(date, args.out, args.seconds, args.day_timeout)
            results.append(record)
            progress["days"][date] = record
            write_progress(progress_path, progress)
            print(json.dumps(record), flush=True)
        measured = [r for r in results if r["status"] == "MEASURED"]
        entry = {
            "batch_id": f"{started_at}-{start // args.batch}",
            "started_at": started_at,
            "finished_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
            "start_date": batch[0],
            "end_date": batch[-1],
            "dates": batch,
            "expected_days": len(batch),
            "completed_days": len(measured),
            "qualified_days": sum(r["qualified_for_settlement"]
                                  for r in measured),
            "unqualified_days": sum(not r["qualified_for_settlement"]
                                    for r in measured),
            "incomplete_days": len(results) - len(measured),
            "runtime_seconds": round(time.monotonic() - began, 1),
            "peak_memory_mb": max((r["peak_memory_mb"] for r in results),
                                  default=0.0),
            "output_sha256": sha_files(
                args.out / f"library_{date}.json"
                for date in batch
                if (args.out / f"library_{date}.json").exists()),
        }
        progress["batches"].append(entry)
        write_progress(progress_path, progress)
        print(json.dumps(entry), flush=True)

    progress["verification"] = verify(args.out, required)
    progress["finished_at"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds")
    write_progress(progress_path, progress)
    print(json.dumps(progress["verification"], indent=2))
    return 0 if progress["verification"]["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
