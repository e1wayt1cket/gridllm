"""Clear selected days of the candidate load library and report feasibility.

The library supplies active load only. Reactive load is derived from the base
day's own bus Q0/P0 ratio, so P and Q stay the same kind of quantity as the
source pipeline's and no unrelated load day is read.
"""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from local_da_clearing import clear_day
from local_da_operating import OperatingRules, clear_operating_day
from run_local_da import ROOT, archive_result, build_day, write_json


DEFAULT_LIBRARY = ROOT / "reports/candidate_days_2026-11-16/evidence"
BAND = (0.93, 1.05)
#: Network, storage, renewables and bids are the same on every day; only load
#: and the paired price vary. `build_day` accepts only the three dates the v1
#: library retains, so the shared parts are built once from one of them.
TEMPLATE_DATE = "2022-12-22"
SPLIT = ROOT / "data/processed/v2_cy_jn_2025/common_split.json"
PRICES = ROOT / "data/processed/v2_cy_jn_2025/price_curves.npz"


def native_ratio(base):
    """Per-bus Q0/P0 from the template day, which is the pipeline's own assumption."""
    p = base.active_load_mw.sum(axis=0)
    q = base.reactive_load_mvar.sum(axis=0)
    return np.divide(q, p, out=np.zeros(base.network.buses), where=p > 0)


def price_for(date):
    """The price day this load day is paired with, from the frozen split."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    pairs = [p for p in split["near"]["train"] if p.split("|")[0] == date]
    if len(pairs) != 1:
        raise ValueError(f"{date}: expected exactly one frozen train pair, found {len(pairs)}")
    price_date = pairs[0].split("|")[1]
    with np.load(PRICES, allow_pickle=False) as archive:
        return price_date, archive[f"south/{price_date}"].copy()


def library_day(date, library, ratio, template):
    """Replace the day's load with this date's library row and its own price."""
    with np.load(library / "bus_active_load_mw.npz", allow_pickle=False) as archive:
        p = archive[date].copy()
    if p.shape != (96, 33):
        raise ValueError(f"{date}: library row is {p.shape}, expected (96, 33)")
    if (p < 0).any() or not np.isfinite(p).all():
        raise ValueError(f"{date}: library row is not finite and nonnegative")
    loaded = np.flatnonzero(p.max(axis=0) > 0)
    if 0 in loaded:
        raise ValueError(f"{date}: library loads the slack bus")
    if (ratio[loaded] <= 0).any():
        raise ValueError(f"{date}: no native Q0/P0 ratio on a loaded bus")
    price_date, price = price_for(date)
    day = replace(template, active_load_mw=p, reactive_load_mvar=p * ratio[None, :],
                  external_price_cny_mwh=price)
    return day, {"price_date": price_date,
                 "price_peak_cny_mwh": float(price.max()),
                 "price_mean_cny_mwh": float(price.mean())}, p


def case_summary(case, day, result):
    """Summarize either engine; the two report different dispatch schemas.

    A `failure` beside an optimal dispatch is a price-qualification outcome,
    not an infeasibility, so it is recorded separately from feasibility.
    """
    dispatch = result.get("dispatch") or result.get("minimum_shedding_stage") or {}
    summary = {"case": case,
               "qualified_for_settlement": result["qualified_for_settlement"],
               "price_qualification": result["price_qualification"],
               "physical_operating_qualified": result.get("physical_operating_qualified", False),
               "solver_status": dispatch.get("solver_status"),
               "optimal": dispatch.get("optimal", False),
               "solution_count": dispatch.get("solution_count", 0),
               "runtime_seconds": dispatch.get("runtime_seconds")}
    if dispatch.get("voltage_sq") is not None:
        volts = np.sqrt(np.asarray(dispatch["voltage_sq"]))
        summary.update(
            voltage_min_pu=float(volts.min()), voltage_max_pu=float(volts.max()),
            voltage_band_ok=bool(volts.min() >= BAND[0] - 1e-9 and volts.max() <= BAND[1] + 1e-9),
            voltage_at_lower_bound=bool(volts.min() <= BAND[0] + 1e-6))
    if "shed_mwh" in dispatch:
        shed = dispatch["shed_mw"]
        summary.update(
            shed_mwh=dispatch["shed_mwh"],
            shed_peak_mw=float(np.max(np.sum(shed, axis=1))),
            shed_periods=int((np.sum(shed, axis=1) > 1e-6).sum()),
            served_fraction=1. - dispatch["shed_mwh"] / (day.active_load_mw.sum() * day.dt_hours))
    if "clearing_objective" in dispatch:
        summary["clearing_objective"] = dispatch["clearing_objective"]
    if dispatch.get("pcc_mw") is not None:
        summary["pcc_peak_mw"] = float(np.max(dispatch["pcc_mw"]))
    if "failure" in result:
        summary["failure"] = result["failure"]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dates", nargs="+", required=True)
    parser.add_argument("--library", default=str(DEFAULT_LIBRARY))
    parser.add_argument("--out", required=True)
    parser.add_argument("--seconds", type=float, default=120.)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        raise ValueError("A finite positive solve budget is required")
    library = Path(args.library).resolve()
    output = Path(args.out).resolve()
    if not output.is_relative_to(ROOT) or not library.is_relative_to(ROOT):
        raise ValueError("Library and output must stay within the repository")
    output.mkdir(parents=True, exist_ok=False)

    template, template_context = build_day(TEMPLATE_DATE)
    ratio = native_ratio(template)
    rules = OperatingRules(allow_emergency_shedding=False)
    write_json(output / "rules.json", {"allow_emergency_shedding": False,
                                       "bounded_reactive_support": rules.bounded_reactive_support,
                                       "inverter_smax_multiplier": rules.inverter_smax_multiplier,
                                       "voltage_band_pu": list(BAND),
                                       "template_date": TEMPLATE_DATE,
                                       "template_context": template_context})

    summaries = []
    for date in args.dates:
        day, context, p = library_day(date, library, ratio, template)
        write_json(output / f"{date}_context.json",
                   dict(context, library_row_peak_mw=float(p.sum(axis=1).max()),
                        library_row_energy_mwh=float(p.sum() * day.dt_hours),
                        loaded_buses=int((p.max(axis=0) > 0).sum()),
                        q_basis="Native bus Q0/P0 ratio of the case33bw base day, applied to the library row"))
        for case, runner in [("exact", lambda d, log: clear_day(d, seconds=args.seconds, log_path=log)),
                             ("operating", lambda d, log: clear_operating_day(
                                 d, rules, seconds=args.seconds, log_path=log))]:
            print(f"Starting {date} {case}", flush=True)
            result = runner(day, output / f"{date}_{case}.log")
            archive_result(output / f"{date}_{case}", result)
            summary = case_summary(case, day, result)
            summary["date"] = date
            summaries.append(summary)
            print(f"  {date} {case}: optimal={summary['optimal']} "
                  f"shed_mwh={summary.get('shed_mwh')} "
                  f"voltage_min={summary.get('voltage_min_pu')}", flush=True)
            write_json(output / "summary.json",
                       {"dates": args.dates, "library": str(library.relative_to(ROOT)),
                        "cases": summaries})

    rows = sorted({k for s in summaries for k in s})
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows, lineterminator="\n")
        writer.writeheader()
        writer.writerows(summaries)
    print(f"Wrote {len(summaries)} case rows to {output / 'summary.csv'}")


if __name__ == "__main__":
    main()
