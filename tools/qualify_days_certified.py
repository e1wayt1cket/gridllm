"""Measure day settlement qualification with per-period price certification.

The retired acceptance artifact sampled one period per day
(`clear_day(price_probes=True)` probes only the peak), so a day could be
recorded settled while a non-peak period's price was unusable. This tool runs
the same certificate the training reward path applies, over every period and
at every settled bus, and writes rows in the schema the validation assembler
reads.

Usage:
    PYTHONPATH=src python tools/qualify_days_certified.py \
        --dates 2021-06-04,2021-06-05 --out reports/v8/qualification_certified

The output cost is dominated by the probes: about a day per minute per day
measured at the repository's solver settings.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import grid  # noqa: F401  ortools must load before pandas on this platform

from local_da_price_certification import (CERTIFICATION_VERSION, certify_day,
                                          qualification_row)
from run_local_da import build_day, write_json


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates",
                        help="comma-separated load dates")
    parser.add_argument("--dates-from", type=Path,
                        help="directory of library_*.json whose rows name "
                             "the days, so the old and new records cover the "
                             "same set")
    parser.add_argument("--out", required=True, type=Path,
                        help="directory for one library_<n>.json artifact")
    parser.add_argument("--batch", type=int, default=34,
                        help="records per artifact file")
    parser.add_argument("--seconds", type=float, default=120.0)
    args = parser.parse_args(argv)
    if args.batch < 1:
        raise ValueError("A positive batch size is required")

    if bool(args.dates) == bool(args.dates_from):
        parser.error("pass exactly one of --dates and --dates-from")
    if args.dates_from is not None:
        dates = []
        for path in sorted(args.dates_from.glob("library_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            dates.extend(row["date"] for row in payload["sample"])
    else:
        dates = [date for date in args.dates.split(",") if date]
    args.out.mkdir(parents=True, exist_ok=True)
    header = {"certification": {"version": CERTIFICATION_VERSION,
                                "periods": 96, "scope": "all periods at the "
                                "gateway and storage buses"}}
    batch, rows = [], 0
    for date in dates:
        day, _ = build_day(date)
        result = certify_day(day, seconds=args.seconds)
        row = qualification_row(date, day, result)
        batch.append(row)
        rows += 1
        print(date, row["price_qualification"],
              row["certification"]["probe_count"], row["failure"], flush=True)
        if len(batch) == args.batch:
            write_json(args.out / f"library_{rows // args.batch - 1}.json",
                       {**header, "sample": batch})
            batch = []
    if batch:
        write_json(args.out / f"library_{rows // args.batch}.json",
                   {**header, "sample": batch})
    print(f"wrote {rows} rows under {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
