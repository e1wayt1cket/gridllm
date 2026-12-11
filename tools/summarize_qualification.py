"""Summarize the frozen library's per-period day certificate.

Reports coverage, per-split and per-season qualification, failure reasons, and
the round count the effective-step floor needs under the fixed-calendar rule.
It reads artifacts only; it never clears a day, edits a certificate or changes
the budget.

Usage:
    PYTHONPATH=src python tools/summarize_qualification.py
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CERTIFIED = ROOT / "reports/v8/qualification_certified"
MANIFESTS = ROOT / "reports/v2_cy_jn_2025/formal_training_v8"
OUT = ROOT / "reports/v8/qualification_summary.json"
PASSING = ("SMOOTH_PASS", "SUBGRADIENT_PASS")
BLOCKS = 24
FLOOR = 21600
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8),
           "SON": (9, 10, 11)}


def month_of(text: str) -> int:
    return int(text[5:7])


def load_rows(certified: Path) -> dict[str, dict]:
    rows = {}
    for path in sorted(certified.glob("library_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload["sample"]:
            rows[row["date"]] = row
    return rows


def splits(manifests: Path) -> dict[str, set[str]]:
    data = json.loads(
        (manifests / "formal_training_data_manifest.json").read_text(
            encoding="utf-8"))
    return {name: {pair.split("|")[0] for pair in data[f"{name}_pairs"]}
            for name in ("train", "validation", "test", "holiday")}


def rate(dates: set[str], rows: dict[str, dict]) -> dict:
    measured = sorted(dates & set(rows))
    settled = [date for date in measured if rows[date]["qualified_for_settlement"]]
    return {"days": len(measured), "qualified": len(settled),
            "unqualified": len(measured) - len(settled),
            "rate": round(len(settled) / len(measured), 4) if measured else None}


def reasons(row: dict) -> list[str]:
    found = []
    if row["price_qualification"] not in PASSING:
        found.append(row["price_qualification"])
    if not row.get("physical_audit_passed"):
        found.append("PHYSICAL_AUDIT_FAILED")
    if not row.get("exact_physical_audit_passed"):
        found.append("EXACT_PHYSICAL_AUDIT_FAILED")
    if not row.get("ac_replay_passed"):
        found.append("AC_REPLAY_FAILED")
    if row.get("failure"):
        found.append(row["failure"])
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certified", type=Path, default=CERTIFIED)
    parser.add_argument("--manifests", type=Path, default=MANIFESTS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    rows = load_rows(args.certified)
    by_split = splits(args.manifests)
    required = set().union(*by_split.values())
    unqualified = {date for date, row in rows.items()
                   if not row["qualified_for_settlement"]}

    reason_counts, season_counts = Counter(), Counter()
    for date in unqualified:
        for reason in reasons(rows[date]):
            reason_counts[reason] += 1
        for name, months in SEASONS.items():
            if month_of(date) in months:
                season_counts[name] += 1
    monthly = {key: {"measured": sum(1 for date in rows if date[:7] == key),
                     "qualified": sum(1 for date in rows
                                      if date[:7] == key
                                      and rows[date]["qualified_for_settlement"])}
               for key in sorted({date[:7] for date in rows})}
    season_stats = {}
    for name, months in SEASONS.items():
        measured = [date for date in rows if month_of(date) in months]
        season_stats[name] = {
            "measured": len(measured),
            "unqualified": sum(1 for date in measured if date in unqualified)}

    train = by_split["train"]
    train_qualified = [date for date in train
                       if rows.get(date, {}).get("qualified_for_settlement")]
    train_missing = len(train - set(rows))
    effective_per_round = BLOCKS * len(train_qualified)
    # A partial train block understates the per-round budget, so no round
    # count is reported until every train day is measured.
    rounds = (math.ceil(FLOOR / effective_per_round)
              if effective_per_round and not train_missing else None)
    physical_only = sorted(date for date, row in rows.items()
                           if row["price_qualification"] in PASSING
                           and not row["qualified_for_settlement"])

    missing = sorted(required - set(rows))
    summary = {
        "certificate": {
            "artifact": str(args.certified),
            "required_days": len(required),
            "measured_days": len(rows),
            "missing_days": len(missing),
            "incomplete_days": len(missing),
            "unexpected_days": sorted(set(rows) - required),
            "complete": not missing and not (set(rows) - required),
        },
        "overall": rate(required, rows),
        "by_split": {name: rate(days, rows) for name, days in by_split.items()},
        "by_month": monthly,
        "by_season": {**season_stats, "unqualified_counts": dict(season_counts)},
        "failure_reasons": dict(reason_counts),
        "unqualified_days": sorted(unqualified),
        "price_pass_but_not_settled": physical_only,
        "fixed_calendar_budget": {
            "blocks_per_day": BLOCKS,
            "qualified_train_days": len(train_qualified),
            "train_days_unmeasured": train_missing,
            "effective_block_steps_per_round": effective_per_round,
            "effective_floor": FLOOR,
            "rounds_needed": rounds,
            "nominal_block_steps_per_round": BLOCKS * len(train),
        },
    }
    args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"complete": summary["certificate"]["complete"],
                      "measured": summary["certificate"]["measured_days"],
                      "overall": summary["overall"],
                      "rounds_needed": rounds,
                      "out": str(args.out)}, indent=2))
    return 0 if summary["certificate"]["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
