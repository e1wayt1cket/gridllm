"""Clear the same dates through the v1 map and through the candidate library.

The two maps cover the same three days with different meter selections, so a
day that clears under one and not the other isolates the selection rule from
the day itself.
"""

import argparse
import json
from pathlib import Path

from local_da_clearing import clear_day
from run_local_da import ROOT, build_day
from screen_library_clearing import native_ratio, library_day, case_summary, DEFAULT_LIBRARY


V1_DATES = ("2022-12-18", "2022-12-22", "2022-12-25")
TEMPLATE_DATE = "2022-12-22"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default=str(DEFAULT_LIBRARY))
    parser.add_argument("--out", required=True)
    parser.add_argument("--seconds", type=float, default=120.)
    args = parser.parse_args()
    library = Path(args.library).resolve()
    output = Path(args.out).resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Output must stay within the repository")
    output.mkdir(parents=True, exist_ok=False)

    template, _ = build_day(TEMPLATE_DATE)
    ratio = native_ratio(template)
    rows = []
    for date in V1_DATES:
        v1_day, _ = build_day(date)
        for label, day in (("v1_map", v1_day),
                           ("library", library_day(date, library, ratio, template)[0])):
            print(f"Starting {date} {label}", flush=True)
            result = clear_day(day, seconds=args.seconds,
                               log_path=output / f"{date}_{label}.log")
            summary = case_summary(label, day, result)
            summary.update(date=date, peak_mw=float(day.active_load_mw.sum(axis=1).max()),
                           loaded_buses=int((day.active_load_mw.max(axis=0) > 0).sum()))
            rows.append(summary)
            print(f"  {date} {label}: optimal={summary['optimal']} "
                  f"status={summary['solver_status']} "
                  f"voltage_min={summary.get('voltage_min_pu')}", flush=True)
    (output / "comparison.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
