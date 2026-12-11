"""Test whether a failing day's infeasibility comes from where its load sits.

Each failing day is cleared twice with its total period-by-period active load
held fixed: once in the library's own bus placement, and once spread over the
32 loaded buses in proportion to the network's own static bus loads. If the
second clears, the placement rule and not the day is what breaks the band.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandapower.networks as networks

from local_da_clearing import clear_day
from run_local_da import ROOT, build_day
from screen_library_clearing import native_ratio, library_day, case_summary, DEFAULT_LIBRARY


TEMPLATE_DATE = "2022-12-22"


def native_weights(buses):
    """Case33bw's own static bus load, normalized over the loaded buses."""
    frame = networks.case33bw().load
    weight = np.zeros(buses)
    for _, row in frame.iterrows():
        weight[int(row.bus)] += float(row.p_mw)
    weight[0] = 0.
    if (weight <= 0).sum() != 1:
        raise ValueError("The network must leave exactly one bus without static load")
    return weight / weight.sum()


def spread(p, weight):
    """Keep each period's total, move it onto the network's own bus shares."""
    return p.sum(axis=1)[:, None] * weight[None, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", nargs="+", required=True)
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
    weight = native_weights(template.network.buses)
    rows = []
    for date in args.dates:
        day, _, p = library_day(date, library, ratio, template)
        for label, active in (("library_placement", p), ("native_spread", spread(p, weight))):
            case = replace(day, active_load_mw=active, reactive_load_mvar=active * ratio[None, :])
            print(f"Starting {date} {label}", flush=True)
            result = clear_day(case, seconds=args.seconds, log_path=output / f"{date}_{label}.log")
            summary = case_summary(label, case, result)
            summary.update(date=date, peak_mw=float(active.sum(axis=1).max()))
            rows.append(summary)
            print(f"  {date} {label}: optimal={summary['optimal']} "
                  f"status={summary['solver_status']} "
                  f"voltage_min={summary.get('voltage_min_pu')}", flush=True)
    (output / "diagnosis.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    rescued = [r["date"] for r in rows if r["case"] == "native_spread" and r["optimal"]]
    attempted = {r["date"] for r in rows}
    print(f"rescued by native spreading: {len(rescued)}/{len(attempted)} -> {sorted(rescued)}")


if __name__ == "__main__":
    main()
