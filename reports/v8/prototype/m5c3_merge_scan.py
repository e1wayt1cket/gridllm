"""Merge day-chunked scan outputs into one payload.

`m5c2_scan` writes only after the whole pool returns, so a long run is split
into day chunks that each write their own file; this concatenates the records
and re-summarizes with the same function, so no summary logic is duplicated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import m5c2_scan as scan


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", default="tmp/m5c3/scan_train36_c*.json")
    parser.add_argument("--out", default="tmp/m5c3/scan_train36.json")
    args = parser.parse_args(argv)
    paths = sorted(Path(".").glob(args.chunks))
    if not paths:
        raise SystemExit(f"no chunk files match {args.chunks}")
    records = [record for path in paths
               for record in json.loads(path.read_text(encoding="utf-8"))["records"]]
    dates = tuple(sorted({r["day"] for r in records}))
    grid = tuple(sorted({r["theta"] for r in records}))
    payload = {
        "dates": list(dates),
        "chunk_files": [path.name for path in paths],
        "records": records,
        "summary": scan.summarize(records,
                                  scan.load_benchmark("tmp/m5c/benchmark.json"),
                                  dates, grid),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=1), encoding="utf-8")
    for unit, summary in payload["summary"]["units"].items():
        print(unit, "days", len(summary["days"]),
              "best mean level", summary["best_mean_level"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
