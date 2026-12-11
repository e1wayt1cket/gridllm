"""Atomic audit artifacts, strict completeness and content fingerprints."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import zipfile

from experiment_spec import SCHEMA


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical(value) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    json.loads(temporary.read_text(encoding="utf-8"))
    os.replace(temporary, path)


def validate_day(day, fingerprint, expected_ids):
    required = {"schema", "fingerprint", "pair_key", "network", "rows", "expected_count",
                "success_count", "failure_count", "review_count", "complete", "archive_sha256"}
    if not required <= day.keys() or day["schema"] != SCHEMA or not day["complete"]:
        raise ValueError("Incomplete or incompatible daily artifact")
    if day["fingerprint"] != fingerprint:
        raise ValueError("Daily fingerprint mismatch")
    rows = day["rows"]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
        raise ValueError("Missing or duplicate scenarios")
    if day["expected_count"] != len(expected_ids):
        raise ValueError("Expected count mismatch")
    success = sum(r["status"] == "optimal" for r in rows)
    if (day["success_count"], day["failure_count"]) != (success, len(rows) - success):
        raise ValueError("Solve counts do not reconcile")
    for row in rows:
        if row["status"] == "optimal":
            fields = {"metrics", "units", "checks", "eligible", "archive_member", "runtime_s", "rss_mb"}
            if not fields <= row.keys():
                raise ValueError("Missing successful-solve fields")
            metrics = {"clearing_objective_cny", "ess_charge_mwh", "ess_discharge_mwh",
                       "ess_net_cash_cny", "ess_net_after_cycle_cny", "net_economic_cny",
                       "terminal_value_cny", "ess_terminal_mwh", "welfare_cny", "lmp_mean"}
            if not metrics <= row["metrics"].keys():
                raise ValueError("Missing required economic metrics")
        elif not row.get("reason"):
            raise ValueError("Failure reason is required")
    if day["review_count"] != sum(r["status"] == "optimal" and not r["eligible"] for r in rows):
        raise ValueError("Review count mismatch")
    canonical(day)
    return day


def read_day(path, fingerprint, expected_ids):
    path = Path(path)
    day = validate_day(json.loads(path.read_text(encoding="utf-8")), fingerprint, expected_ids)
    archive = path.with_suffix(".zip")
    if not archive.is_file() or sha256(archive) != day["archive_sha256"]:
        raise ValueError("Missing or corrupt daily archive")
    with zipfile.ZipFile(archive) as handle:
        if handle.testzip() is not None:
            raise ValueError("Archive CRC mismatch")
        members = set(handle.namelist())
        expected = {r["archive_member"] for r in day["rows"] if r["status"] == "optimal"}
        if not expected <= members:
            raise ValueError("Missing per-solve evidence")
    return day


def manifest_files(root, paths):
    root = Path(root)
    return [{"path": str(Path(p).relative_to(root)).replace("\\", "/"),
             "sha256": sha256(p), "bytes": Path(p).stat().st_size} for p in sorted(paths)]


def protected_snapshot(root):
    root = Path(root)
    folders = ("src", "config", "tests", "runs", "snapshots", "policies",
               "reports/market_mechanism_audit/M1D_local_da_market_2026-11-12")
    files = [p for folder in folders for p in (root / folder).rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
    return manifest_files(root, files)


def require_matching_run(existing, requested):
    if existing != requested:
        raise ValueError("Run configuration changed; use a separate output directory")
