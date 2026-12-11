"""Sequential, resumable daily diagnostic workers with atomic evidence archives."""
from __future__ import annotations

import argparse
import io
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

from audit_io import (atomic_json, digest, manifest_files, protected_snapshot,
                      read_day, require_matching_run, sha256, validate_day)
from experiment_spec import NETWORKS, SCHEMA, bid_curves, scenarios, select_pairs

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("M1E_REPO_ROOT", HERE.parents[3]))
M1E = HERE.parent


def archive_result(handle, name, result, bids):
    import numpy as np
    arrays = {}
    for key, value in result.items():
        if isinstance(value, dict):
            for unit, array in value.items():
                arrays[f"{key}__{unit}"] = np.asarray(array)
        elif key not in ("status",):
            arrays[key] = np.asarray(value)
    for unit, bid in bids.items():
        for key, array in bid.items():
            arrays[f"bid__{unit}__{key}"] = np.asarray(array)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    member = name + ".npz"
    handle.writestr(member, buffer.getvalue())
    return member


def worker(run_path, network, pair_key, day_path):
    import numpy as np
    import psutil
    from audit_checks import price_probe, summarize
    from local_market_model import LocalMarket, ledger, load_day

    run = json.loads(Path(run_path).read_text(encoding="utf-8"))
    if pair_key not in run["pairs"] or network not in run["networks"]:
        raise ValueError("Worker request is outside the frozen run")
    config, net, agents, price, load = load_day(pair_key, network)
    market = LocalMarket(net, agents, price, config)
    process = psutil.Process()
    rows = []
    day_path = Path(day_path)
    day_path.parent.mkdir(parents=True, exist_ok=True)
    archive_path = day_path.with_suffix(".zip")
    temporary = archive_path.with_suffix(".zip.tmp")
    start = time.monotonic()
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as handle:
            for index, spec in enumerate(run["scenarios"]):
                tick = time.monotonic()
                row = dict(spec)
                row.pop("bids")
                try:
                    bids = bid_curves(spec)
                    market.configure(spec, bids, price)
                    result = market.solve()
                    row["solver_status"] = result["status"]
                    if result["status"] != 2:
                        row.update(status="failed", reason=f"Nonoptimal solver status {result['status']}",
                                   eligible=False)
                    else:
                        member = archive_result(handle, spec["id"], result, market.quotes)
                        metrics, units, checks = summarize(market, result, spec, ledger)
                        if spec["group"] == "baseline":
                            def save_probe(name, solved):
                                return archive_result(handle, spec["id"] + "__" + name,
                                                      solved, market.quotes)
                            checks.update(price_probe(market, result, save_probe))
                        else:
                            checks["price_pass"] = True
                            checks["price_check_scope"] = "paired core baseline; not independently probed"
                        row.update(status="optimal", metrics=metrics, units=units, checks=checks,
                                   archive_member=member,
                                   eligible=bool(checks["physical_pass"] and checks["ledger_pass"]
                                                 and checks["price_pass"]))
                except Exception as error:
                    row.update(status="failed", reason=f"{type(error).__name__}: {error}",
                               eligible=False, traceback=traceback.format_exc())
                row["runtime_s"] = time.monotonic() - tick
                row["rss_mb"] = process.memory_info().rss / 1024 ** 2
                rows.append(row)
                if index % 25 == 0:
                    print(f"{network} {pair_key} {index + 1}/{len(run['scenarios'])} "
                          f"{row['status']} rss={row['rss_mb']:.1f} MB", flush=True)
        with zipfile.ZipFile(temporary) as handle:
            if handle.testzip() is not None:
                raise ValueError("New archive failed CRC verification")
        os.replace(temporary, archive_path)
        success = sum(r["status"] == "optimal" for r in rows)
        summary = dict(schema=SCHEMA, fingerprint=run["fingerprint"], network=network,
                       pair_key=pair_key, load_peak_mw=float(np.max(np.sum(load, axis=1))),
                       complete=True, rows=rows, expected_count=len(run["scenarios"]),
                       success_count=success, failure_count=len(rows) - success,
                       review_count=sum(r["status"] == "optimal" and not r["eligible"] for r in rows),
                       runtime_s=time.monotonic() - start,
                       peak_rss_mb=max(r["rss_mb"] for r in rows),
                       archive_sha256=sha256(archive_path),
                       network_spec=dict(bus_indices=market.buses, lines=market.line_from_to,
                                         r=market.r, x=market.x, current_limits=market.limit,
                                         q_ratio=market.q_ratio, seed=0, threads=2),
                       known_limitation="Historical load mapping; D-1 forecast accuracy remains BLOCKED")
        validate_day(summary, run["fingerprint"], [s["id"] for s in run["scenarios"]])
        atomic_json(day_path, summary)
        return 0
    finally:
        market.close()


def inputs_and_sources():
    data = [ROOT / "data/processed/v2_cy_jn_2025" / name for name in (
        "common_split.json", "bus_loads_96x33.npz", "price_curves.npz")]
    sources = sorted((ROOT / "src").rglob("*.py")) + sorted((ROOT / "config").glob("*.yaml"))
    inputs = manifest_files(ROOT, data + sources)
    prototype = [{"path": p.name, "sha256": sha256(p)} for p in sorted(HERE.glob("*.py"))]
    return inputs, prototype


def check_memory(gates):
    """Per-worker peaks must remain bounded; archive every measured peak."""
    for network in NETWORKS:
        peaks = [d["peak_rss_mb"] for d in gates if d["network"] == network]
        if len(peaks) >= 3 and max(peaks[1:]) > peaks[0] * 1.25 + 128:
            return False
    return True


def execute(args):
    split = json.loads((ROOT / "data/processed/v2_cy_jn_2025/common_split.json").read_text(encoding="utf-8"))
    pairs = select_pairs(list(split["near"]["train"]), args.sample)
    output = Path(args.out).resolve() if args.out else M1E / "evidence" / args.sample
    if not output.is_relative_to(M1E.resolve()):
        raise ValueError("All experiment artifacts must stay inside M1E")
    inputs, prototype = inputs_and_sources()
    requested = dict(schema=SCHEMA, sample=args.sample, pairs=pairs, networks=list(NETWORKS),
                     scenarios=scenarios(), inputs=inputs, prototype=prototype,
                     seed=0, main_inventory_basis="external_last_price", cycle_rates=[0, 50, 100, 150],
                     price_probes=dict(epsilons=[1e-4, 1e-5], relative_tolerance=0.01,
                                       absolute_tolerance_cny_mwh=0.1),
                     physical_tolerance=1e-6, automatic_restart=False)
    requested["runtime"] = {"python": sys.version, "executable": sys.executable,
                            "packages": {name: importlib.metadata.version(name)
                                         for name in ("numpy", "scipy", "pandapower", "gurobipy", "psutil")}}
    requested["fingerprint"] = digest(requested)
    run_path = output / "run_config.json"
    if run_path.exists():
        if not args.resume:
            raise ValueError("Run exists; use --resume or a new output directory")
        require_matching_run(json.loads(run_path.read_text(encoding="utf-8")), requested)
    elif args.resume:
        raise ValueError("No frozen run exists to resume")
    else:
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "protected_before.json", protected_snapshot(ROOT))
        atomic_json(run_path, requested)
    if args.prepare_only:
        print(f"Prepared {run_path}; {len(pairs)} days x 2 networks x {len(requested['scenarios'])} scenarios")
        return 0
    if args.sample != "smoke":
        if not args.prerequisite:
            raise ValueError("A passing prior-stage gate is required")
        prior = json.loads(Path(args.prerequisite).read_text(encoding="utf-8"))
        expected = "smoke" if args.sample == "stratified12" else "stratified12"
        if prior.get("sample") != expected or not prior.get("passed"):
            raise ValueError("Prior-stage gate did not pass")
        if prior.get("prototype") != prototype or prior.get("inputs") != inputs:
            raise ValueError("Prior-stage evidence belongs to different code or inputs")
    if args.sample == "full53" and not args.authorize_full:
        raise ValueError("Full scan requires explicit --authorize-full after reviewing the 12-day gate")
    gates = []
    expected_ids = [s["id"] for s in requested["scenarios"]]
    try:
        for network in NETWORKS:
            for pair in pairs:
                path = output / network / (pair.replace("|", "__") + ".json")
                if path.exists():
                    day = read_day(path, requested["fingerprint"], expected_ids)
                    if day["pair_key"] != pair or day["network"] != network:
                        raise ValueError("Daily identity mismatch")
                else:
                    if path.with_suffix(".zip").exists() or path.with_suffix(".zip.tmp").exists():
                        raise ValueError(f"Interrupted day retained at {path}; move it aside before explicit recovery")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                               "--run-config", str(run_path), "--network", network,
                               "--pair", pair, "--day-out", str(path)]
                    with path.with_suffix(".log").open("w", encoding="utf-8") as log:
                        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                        while process.poll() is None:
                            if time.monotonic() - (started := getattr(process, "audit_started", time.monotonic())) > 3600:
                                process.terminate()
                                process.wait()
                                raise RuntimeError("Daily worker exceeded one hour; automatic restart disabled")
                            process.audit_started = started
                            time.sleep(0.5)
                    if process.returncode:
                        raise RuntimeError(f"Daily worker exited {process.returncode}; see {path.with_suffix('.log')}")
                    day = read_day(path, requested["fingerprint"], expected_ids)
                entry = {k: day[k] for k in ("network", "pair_key", "expected_count", "success_count",
                                            "failure_count", "review_count", "peak_rss_mb", "runtime_s")}
                gates.append(entry)
                print(json.dumps(entry), flush=True)
                if day["failure_count"] or day["review_count"] or not check_memory(gates):
                    if args.sample != "smoke":
                        raise RuntimeError("Daily acceptance did not pass; scale expansion stopped")
        passed = all(d["failure_count"] == 0 and d["review_count"] == 0 for d in gates) and check_memory(gates)
        reason = ("All frozen dates and scenarios passed acceptance" if passed
                  else "Single-day evidence retained; acceptance failed and scale expansion stopped")
    except Exception as error:
        passed, reason = False, f"{type(error).__name__}: {error}"
    before = json.loads((output / "protected_before.json").read_text(encoding="utf-8"))
    after = protected_snapshot(ROOT)
    atomic_json(output / "protected_after.json", after)
    protected_unchanged = before == after
    if not protected_unchanged:
        passed, reason = False, "Protected paths changed during the run"
    gate = dict(schema=SCHEMA, fingerprint=requested["fingerprint"], sample=args.sample,
                passed=passed and len(gates) == 2 * len(pairs), reason=reason,
                protected_unchanged=protected_unchanged, days=gates,
                expected_day_networks=2 * len(pairs), memory_pass=check_memory(gates),
                prototype=prototype, inputs=inputs)
    atomic_json(output / "gate.json", gate)
    print(json.dumps({"passed": gate["passed"], "reason": reason}), flush=True)
    return 0 if gate["passed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", choices=("smoke", "stratified12", "full53"), default="smoke")
    parser.add_argument("--out")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prerequisite")
    parser.add_argument("--authorize-full", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-config", help=argparse.SUPPRESS)
    parser.add_argument("--network", choices=NETWORKS, help=argparse.SUPPRESS)
    parser.add_argument("--pair", help=argparse.SUPPRESS)
    parser.add_argument("--day-out", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.run_config, args.network, args.pair, args.day_out)
    return execute(args)


if __name__ == "__main__":
    raise SystemExit(main())
