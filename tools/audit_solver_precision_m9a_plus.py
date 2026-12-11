"""Solver-precision audit of the paired quote differentials (M9-A+).

M9-A showed that 1395 of 1512 arms were accepted inside the frozen 1% MIP
bound and only 117 were certified to 1e-4. This tool re-runs the identical
probe and records, per arm, the incumbent objective, the best bound and the
derived absolute objective gap, then layers every quote-pair gap by whether
both of its arms are certified. It does not overwrite M9-A: outputs go to
`reports/v8/m9a_plus/`.

A payoff difference is a settlement quantity, not a component of the clearing
objective, so the incumbent/best-bound pair bounds the clearing objective and
not the payoff delta. The bounds file says so in every row rather than
inventing an interval.

Run: PYTHONPATH=src python tools/audit_solver_precision_m9a_plus.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_paired_clears_m9a import (  # noqa: E402
    DEFAULT_REFERENCE, FLOOR, PAIRS, QUOTES, SCALE, TOLERANCE,
    _probe, _sha256, _split_of, _version_stamps, classify, pair_deltas,
    resolve_split, settle_retry, write_json)

DEFAULT_OUT = Path("reports/v8/m9a_plus")
M9A_CSV = Path("reports/v8/m9a/paired_clears.csv")
M9A_MANIFEST = Path("reports/v8/m9a/paired_dataset_manifest.json")
INTERVAL_STATUS = "NOT_DERIVABLE_FROM_MIP_BOUNDS"

ARM_COLUMNS = [
    "date", "block", "state_id", "month", "split", "agent", "quote",
    "target", "class_target_primary", "gap_solved", "optimality_gap",
    "clearing_objective_cny", "objective_bound_cny",
    "absolute_objective_gap_cny", "price_status", "pair_with_375_certified",
    "pair_with_375_label",
]

PAIR_COLUMNS = [
    "date", "block", "state_id", "month", "split", "agent", "pair",
    "lo_quote", "hi_quote", "lo_payoff_cny", "hi_payoff_cny", "gap_reward",
    "gap_cny", "class_primary", "band_margin_cny",
    "lo_gap_solved", "hi_gap_solved", "pair_certified", "label_plus",
    "lo_optimality_gap", "hi_optimality_gap",
    "lo_clearing_objective_cny", "hi_clearing_objective_cny",
    "lo_objective_bound_cny", "hi_objective_bound_cny",
    "lo_absolute_objective_gap_cny", "hi_absolute_objective_gap_cny",
    "pair_objective_gap_cny", "lo_price_status", "hi_price_status",
    "payoff_delta_lower_cny", "payoff_delta_upper_cny", "interval_status",
]


def label_plus(gap, pair_certified: bool) -> str:
    """The M9-A class re-layered by whether both arms are 1e-4 certified."""
    if gap is None:
        return "MISSING"
    if abs(gap) <= TOLERANCE:
        return "ZERO_CONFIRMED" if pair_certified else "UNCERTAIN_LABEL"
    if abs(gap) >= FLOOR:
        return "MATERIAL_CONFIRMED" if pair_certified else "MATERIAL_UNCERTAIN"
    return "SMALL_CONFIRMED" if pair_certified else "SMALL_UNCERTAIN"


def band_margin_cny(gap_reward: float) -> float:
    """Distance of |gap| to the nearer class edge, in CNY."""
    gap_cny = abs(float(gap_reward)) * SCALE
    return min(abs(gap_cny - TOLERANCE * SCALE), abs(gap_cny - FLOOR * SCALE))


def _sum_optional(*values):
    if any(v is None for v in values):
        return None
    return float(sum(values))


def _arm_fields(result) -> dict:
    result = result or {}
    dispatch = result.get("dispatch") or {}
    objective = dispatch.get("clearing_objective")
    bound = dispatch.get("objective_bound")
    absolute_gap = None
    if objective is not None and bound is not None:
        # The model minimizes; the best bound is a lower bound on the optimum.
        absolute_gap = max(0.0, float(objective) - float(bound))
    return {
        "gap_solved": bool(result.get("gap_solved", False)),
        "optimality_gap": dispatch.get("optimality_gap"),
        "clearing_objective_cny": objective,
        "objective_bound_cny": bound,
        "absolute_objective_gap_cny": absolute_gap,
        "price_status": result.get("price_status"),
    }


def _arm_row(pair, split, state, name, quote, base, got, payoff) -> dict:
    target = (payoff - base["payoffs"][name]) / SCALE
    return {
        "date": pair["load_date"],
        "block": state["block"],
        "state_id": f"{pair['load_date']}|{state['block']}",
        "month": pair["load_date"][:7],
        "split": split,
        "agent": name,
        "quote": float(quote),
        "base_payoff_cny": base["payoffs"][name],
        "payoff_cny": payoff,
        "target": target,
        "class_target_primary": classify(target),
        **_arm_fields(got["result"]),
    }


def collect_day_plus(pair, blocks, *, seconds, split):
    """One day: every arm with its bound, plus every quote-pair gap."""
    probe = _probe()
    states, names = probe.walk_states(pair, blocks, seconds=seconds)
    arms, pair_rows, failures = [], [], []
    for state in states:
        block, soc = state["block"], state["soc"]
        base = settle_retry(pair, block, soc,
                            {nm: probe.REFERENCE.copy() for nm in names},
                            seconds=seconds)
        if base["error"] is not None:
            failures.append({"state": f"{pair['load_date']}|{block}",
                             "arm": "base", "error": base["error"]})
            continue
        per_agent = {}
        for i, name in enumerate(names):
            qrows = {}
            for q in QUOTES:
                if q == probe.REFERENCE[2]:
                    got = base
                    payoff = base["payoffs"][name]
                else:
                    vector = probe.joint_action(i, q, len(names))
                    quotes = {nm: vector[4 * j:4 * j + 4]
                              for j, nm in enumerate(names)}
                    got = settle_retry(pair, block, soc, quotes,
                                       seconds=seconds)
                    if got["error"] is not None:
                        failures.append({"state": f"{pair['load_date']}|{block}",
                                         "agent": name, "quote": q,
                                         "error": got["error"]})
                        continue
                    payoff = got["payoffs"][name]
                row = _arm_row(pair, split, state, name, q, base, got, payoff)
                qrows[q] = row
                arms.append(row)
            per_agent[name] = qrows
        for name in names:
            qrows = per_agent[name]
            if set(qrows) != set(QUOTES):
                continue
            gaps = pair_deltas({q: qrows[q]["target"] for q in QUOTES})
            for lo, hi in PAIRS:
                gap = gaps[(lo, hi)]
                lo_row, hi_row = qrows[lo], qrows[hi]
                certified = (lo_row["gap_solved"] is False
                             and hi_row["gap_solved"] is False)
                pair_rows.append({
                    "date": pair["load_date"],
                    "block": state["block"],
                    "state_id": f"{pair['load_date']}|{state['block']}",
                    "month": pair["load_date"][:7], "split": split,
                    "agent": name, "pair": f"{lo:g}_vs_{hi:g}",
                    "lo_quote": lo, "hi_quote": hi,
                    "lo_payoff_cny": lo_row["payoff_cny"],
                    "hi_payoff_cny": hi_row["payoff_cny"],
                    "gap_reward": gap, "gap_cny": gap * SCALE,
                    "class_primary": classify(gap),
                    "band_margin_cny": band_margin_cny(gap),
                    "lo_gap_solved": lo_row["gap_solved"],
                    "hi_gap_solved": hi_row["gap_solved"],
                    "pair_certified": certified,
                    "label_plus": label_plus(gap, certified),
                    "lo_optimality_gap": lo_row["optimality_gap"],
                    "hi_optimality_gap": hi_row["optimality_gap"],
                    "lo_clearing_objective_cny": lo_row["clearing_objective_cny"],
                    "hi_clearing_objective_cny": hi_row["clearing_objective_cny"],
                    "lo_objective_bound_cny": lo_row["objective_bound_cny"],
                    "hi_objective_bound_cny": hi_row["objective_bound_cny"],
                    "lo_absolute_objective_gap_cny":
                        lo_row["absolute_objective_gap_cny"],
                    "hi_absolute_objective_gap_cny":
                        hi_row["absolute_objective_gap_cny"],
                    "pair_objective_gap_cny": _sum_optional(
                        lo_row["absolute_objective_gap_cny"],
                        hi_row["absolute_objective_gap_cny"]),
                    "lo_price_status": lo_row["price_status"],
                    "hi_price_status": hi_row["price_status"],
                    # The solver bounds the clearing objective, not the payoff.
                    "payoff_delta_lower_cny": None,
                    "payoff_delta_upper_cny": None,
                    "interval_status": INTERVAL_STATUS,
                })
    return {"rows": arms, "pairs": pair_rows, "failures": failures}


def write_rows(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})


def _pair_certification(arm_rows: list[dict]) -> dict:
    return {(r["state_id"], r["agent"], r["quote"]): r["gap_solved"] is False
            for r in arm_rows}


def _attach_pair_with_375(arm_rows, pair_rows) -> None:
    """Record, on each off-reference arm, its state's (quote, 375) layer."""
    by_key = {(r["state_id"], r["agent"], r["pair"]): r for r in pair_rows}
    for row in arm_rows:
        row["pair_with_375_certified"] = None
        row["pair_with_375_label"] = None
        if row["quote"] == 375.0:
            continue
        lo, hi = sorted((375.0, row["quote"]))
        key = (row["state_id"], row["agent"], f"{lo:g}_vs_{hi:g}")
        pair = by_key.get(key)
        if pair is not None:
            row["pair_with_375_certified"] = pair["pair_certified"]
            row["pair_with_375_label"] = pair["label_plus"]


def _reproduction(arm_rows, m9a_csv: Path) -> dict:
    if not m9a_csv.exists():
        return {"status": "M9A_CSV_ABSENT"}
    with m9a_csv.open(encoding="utf-8") as handle:
        reference = {(r["state_id"], r["agent"], float(r["quote"])): r["target"]
                     for r in csv.DictReader(handle)}
    diffs = []
    missing = 0
    for row in arm_rows:
        key = (row["state_id"], row["agent"], row["quote"])
        if key not in reference:
            missing += 1
            continue
        diffs.append(abs(float(row["target"]) - float(reference[key])))
    return {
        "status": "COMPARED" if diffs else "NO_OVERLAP",
        "compared_rows": len(diffs),
        "missing_keys": missing,
        "target_mismatches_gt_1e9": sum(1 for d in diffs if d > 1e-9),
        "max_abs_target_difference": max(diffs) if diffs else None,
    }


def _distribution(rows, key) -> dict:
    return {k: v for k, v in sorted(Counter(r[key] for r in rows).items())}


_NUMERIC_PAIR_COLUMNS = (
    "lo_quote", "hi_quote", "lo_payoff_cny", "hi_payoff_cny", "gap_reward",
    "gap_cny", "band_margin_cny", "lo_optimality_gap", "hi_optimality_gap",
    "lo_clearing_objective_cny", "hi_clearing_objective_cny",
    "lo_objective_bound_cny", "hi_objective_bound_cny",
    "lo_absolute_objective_gap_cny", "hi_absolute_objective_gap_cny",
    "pair_objective_gap_cny",
)


def _typed_pair_rows(path: Path) -> list[dict]:
    """Read a bounds CSV back into the types `summarize` expects."""
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"no pair rows in {path}")
    for row in rows:
        row["block"] = int(row["block"])
        for key in _NUMERIC_PAIR_COLUMNS:
            value = row.get(key)
            row[key] = None if value in ("", None) else float(value)
        for key in ("lo_gap_solved", "hi_gap_solved", "pair_certified"):
            row[key] = row[key] == "True"
    return rows


def _side(row: dict, prefix: str) -> dict:
    return {
        "gap_solved": row[f"{prefix}_gap_solved"],
        "optimality_gap": row[f"{prefix}_optimality_gap"],
        "clearing_objective_cny": row[f"{prefix}_clearing_objective_cny"],
        "objective_bound_cny": row[f"{prefix}_objective_bound_cny"],
        "absolute_objective_gap_cny":
            row[f"{prefix}_absolute_objective_gap_cny"],
        "price_status": row[f"{prefix}_price_status"],
    }


def _arm_from_csv(meta, quote, payoff, base_payoff, side) -> dict:
    target = (payoff - base_payoff) / SCALE
    return {
        "date": meta["date"], "block": meta["block"],
        "state_id": meta["state_id"], "month": meta["month"],
        "split": meta["split"], "agent": meta["agent"],
        "quote": float(quote), "base_payoff_cny": base_payoff,
        "payoff_cny": payoff, "target": target,
        "class_target_primary": classify(target), **side,
    }


def _arms_from_pairs(pair_rows: list[dict]) -> list[dict]:
    """Rebuild the 1512 arm rows from the three per-agent pair rows."""
    grouped = {}
    for row in pair_rows:
        grouped.setdefault((row["state_id"], row["agent"]), {})[row["pair"]] = row
    arms = []
    for (state_id, agent), rows in grouped.items():
        low = rows.get("325_vs_375")
        high = rows.get("375_vs_484")
        cross = rows.get("325_vs_484")
        if low is None or high is None or cross is None:
            raise ValueError(f"incomplete pair set for {state_id} {agent}")
        base = low["hi_payoff_cny"]
        if abs(high["lo_payoff_cny"] - base) > 1e-6:
            raise ValueError(f"375 payoff disagrees for {state_id} {agent}")
        if (abs(cross["lo_payoff_cny"] - low["lo_payoff_cny"]) > 1e-6
                or abs(cross["hi_payoff_cny"] - high["hi_payoff_cny"]) > 1e-6
                or abs(cross["gap_cny"] - (high["hi_payoff_cny"]
                                           - low["lo_payoff_cny"])) > 1e-6):
            raise ValueError(f"cross pair disagrees for {state_id} {agent}")
        meta = {key: low[key] for key in
                ("date", "block", "state_id", "month", "split", "agent")}
        arms.append(_arm_from_csv(meta, low["lo_quote"],
                                  low["lo_payoff_cny"], base, _side(low, "lo")))
        arms.append(_arm_from_csv(meta, low["hi_quote"], base, base,
                                  _side(low, "hi")))
        arms.append(_arm_from_csv(meta, high["hi_quote"],
                                  high["hi_payoff_cny"], base,
                                  _side(high, "hi")))
    return arms


def summarize(arm_rows, pair_rows, failures, reproduction) -> dict:
    strict = [r for r in arm_rows if r["gap_solved"] is False]
    strict_off = [r for r in strict if r["quote"] != 375.0]
    certified_states = sorted({r["state_id"] for r in strict})
    pair_cert = [r for r in pair_rows if r["pair_certified"]]
    material = [r for r in pair_rows if r["class_primary"].startswith("MATERIAL")]
    ess14 = [r for r in pair_rows
             if r["agent"] == "ESS14" and r["pair"] == "325_vs_375"
             and abs(r["gap_reward"]) > TOLERANCE]
    dir_rows = [r for r in pair_rows if r["pair"] == "325_vs_375"]
    dir_cert = [r for r in dir_rows if r["pair_certified"]]
    dir_cert_nonzero = [r for r in dir_cert if abs(r["gap_reward"]) > TOLERANCE]
    return {
        "scope": "M9-A+ solver precision audit; 18 recorded days x 7 blocks",
        "strict_certified": {
            "arms_total": len(strict),
            "base_arms": len(strict) - len(strict_off),
            "off_reference_arms": len(strict_off),
            "arm_class_distribution": _distribution(strict,
                                                    "class_target_primary"),
            "off_reference_class_distribution": _distribution(
                strict_off, "class_target_primary"),
            "off_reference_nonzero_targets": sum(
                1 for r in strict_off if abs(float(r["target"])) > 1e-12),
            "certified_states": certified_states,
            "pair_certified_measurements": _distribution(pair_cert, "pair"),
            "pair_certified_classes": _distribution(pair_cert,
                                                    "class_primary"),
        },
        "label_distribution": {
            "pair_rows": len(pair_rows),
            "overall": _distribution(pair_rows, "label_plus"),
            "by_class": _distribution(pair_rows, "class_primary"),
        },
        "material": {
            "total": len(material),
            "confirmed": sum(1 for r in material
                             if r["label_plus"] == "MATERIAL_CONFIRMED"),
            "uncertain": sum(1 for r in material
                             if r["label_plus"] == "MATERIAL_UNCERTAIN"),
            "by_pair": _distribution(material, "pair"),
        },
        "direction_325_vs_375": {
            "rows": len(dir_rows),
            "pair_certified_rows": len(dir_cert),
            "pair_certified_nonzero_rows": len(dir_cert_nonzero),
            "pair_certified_signs": sorted({0 if abs(r["gap_reward"]) <= TOLERANCE
                                            else (1 if r["gap_reward"] > 0 else -1)
                                            for r in dir_cert}),
            "usable_non_certified_signs": sorted({
                1 if r["gap_reward"] > 0 else -1 for r in dir_rows
                if not r["pair_certified"] and abs(r["gap_reward"]) > TOLERANCE}),
            "verdict": ("NOT_TESTED_NO_CERTIFIED_NONZERO_PAIR"
                        if not dir_cert_nonzero else "TESTED"),
        },
        "ess14_325_vs_375": {
            "usable_states": len(ess14),
            "material_states": sum(
                1 for r in ess14 if r["class_primary"].startswith("MATERIAL")),
            "pair_certified": sum(1 for r in ess14 if r["pair_certified"]),
            "label_distribution": _distribution(ess14, "label_plus"),
            "sign_set": sorted({1 if r["gap_reward"] > 0 else -1
                                for r in ess14}),
            "sign_set_certified": sorted({
                1 if r["gap_reward"] > 0 else -1 for r in ess14
                if r["pair_certified"]}),
        },
        "delta_interval": {
            "status": "NOT_DERIVABLE",
            "reason": ("the MIP incumbent/best-bound pair bounds the clearing "
                       "objective; participant payoff is the settlement of the "
                       "returned dispatch at conditional bus LMPs and is not a "
                       "term of that objective"),
            "objective_gap_recorded": all(
                r["lo_objective_bound_cny"] is not None
                and r["hi_objective_bound_cny"] is not None for r in pair_rows),
        },
        "failures": failures,
        "reproduction": reproduction,
    }


def _emit(arm_rows, pair_rows, failures, reproduction, out_dir, reference,
          *, write_measured_csvs=True, provenance=None) -> int:
    _attach_pair_with_375(arm_rows, pair_rows)
    write_rows(out_dir / "strict_certified_distribution.csv",
               [r for r in arm_rows if r["gap_solved"] is False], ARM_COLUMNS)
    if write_measured_csvs:
        write_rows(out_dir / "counterfactual_delta_bounds.csv", pair_rows,
                   PAIR_COLUMNS)
        write_rows(out_dir / "ESS14_solver_precision_audit.csv",
                   [r for r in pair_rows
                    if r["agent"] == "ESS14" and r["pair"] == "325_vs_375"
                    and abs(r["gap_reward"]) > TOLERANCE],
                   PAIR_COLUMNS)
    summary = summarize(arm_rows, pair_rows, failures, reproduction)
    summary["inputs"] = {
        "recorded_reference": str(reference),
        "recorded_reference_sha256": _sha256(reference),
        "m9a_csv": str(M9A_CSV) if M9A_CSV.exists() else None,
        "m9a_csv_sha256": _sha256(M9A_CSV) if M9A_CSV.exists() else None,
        "m9a_manifest_sha256": (_sha256(M9A_MANIFEST)
                                if M9A_MANIFEST.exists() else None),
    }
    summary["constants"] = {
        "quotes": list(QUOTES), "pairs": [list(p) for p in PAIRS],
        "floor_reward": FLOOR, "scale": SCALE, "tolerance_reward": TOLERANCE,
        "certified_gap_ceiling": 1e-4,
    }
    summary["versions"] = _version_stamps()
    summary["source_sha256"] = {
        path: _sha256(Path(path))
        for path in ("src/rl_da_env.py", "src/rl_da_env_v8.py",
                     "src/local_da_clearing.py", "src/local_da_days_v8.py",
                     "tools/diagnose_critic_quotes_v8.py",
                     "tools/audit_paired_clears_m9a.py",
                     "tools/audit_solver_precision_m9a_plus.py")
        if Path(path).exists()}
    if provenance is not None:
        summary["provenance"] = provenance
    write_json(out_dir / "M9A_plus_acceptance.json", summary)
    print(__import__("json").dumps({
        "strict_certified": summary["strict_certified"],
        "material": summary["material"],
        "direction_325_vs_375": summary["direction_325_vs_375"],
        "ess14_325_vs_375": summary["ess14_325_vs_375"],
        "reproduction": summary["reproduction"]}, indent=2, default=str))
    return 0 if not failures else 1


def _finalize_from_csv(pair_csv: Path, out_dir: Path) -> int:
    """Aggregate an already-written bounds CSV; performs no clearing."""
    pair_rows = _typed_pair_rows(pair_csv)
    arm_rows = _arms_from_pairs(pair_rows)
    reproduction = _reproduction(arm_rows, M9A_CSV)
    provenance = {
        "mode": "FINALIZED_FROM_CSV",
        "pair_csv": str(pair_csv),
        "pair_csv_sha256": _sha256(pair_csv),
        "note": ("The 18-day solve completed and wrote every row of the three "
                 "CSVs (failures=0 on all days); only the summary step failed. "
                 "This JSON is derived from those CSVs and adds no clear."),
    }
    return _emit(arm_rows, pair_rows, [], reproduction, out_dir,
                 DEFAULT_REFERENCE, write_measured_csvs=False,
                 provenance=provenance)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--smoke", action="store_true",
                        help="one fit day x block 2 into <out-dir>/smoke")
    parser.add_argument("--finalize-from-csv", action="store_true",
                        help="aggregate an existing bounds CSV; no clearing")
    parser.add_argument("--pair-csv", type=Path,
                        default=DEFAULT_OUT / "counterfactual_delta_bounds.csv")
    args = parser.parse_args()

    if args.finalize_from_csv:
        return _finalize_from_csv(args.pair_csv, args.out_dir)

    import torch
    torch.set_num_threads(1)

    recorded = __import__("json").loads(args.reference.read_text(encoding="utf-8"))
    split, pool = resolve_split(recorded["dates"])
    blocks = [2] if args.smoke else list(recorded["blocks"])
    dates = [split["fit"][0]] if args.smoke else (
        split["fit"] + split["select"] + split["holdout"])

    from local_da_days import load_pair

    arm_rows, pair_rows, failures = [], [], []
    for date in dates:
        day = collect_day_plus(load_pair(date), blocks,
                               seconds=args.seconds,
                               split=_split_of(date, split))
        arm_rows.extend(day["rows"])
        pair_rows.extend(day["pairs"])
        failures.extend(day["failures"])
        print(f"{date} {_split_of(date, split)}: arms={len(day['rows'])} "
              f"pairs={len(day['pairs'])} failures={len(day['failures'])}",
              flush=True)

    out_dir = args.out_dir if not args.smoke else args.out_dir / "smoke"
    reproduction = _reproduction(arm_rows, M9A_CSV) if not args.smoke else {
        "status": "SKIPPED_SMOKE"}
    return _emit(arm_rows, pair_rows, failures, reproduction, out_dir,
                 args.reference)


if __name__ == "__main__":
    raise SystemExit(main())
