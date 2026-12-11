"""Summarize the per-block quote diagnostics a direct run writes.

The trainer records four things per block and agent: the actor's own output
(`raw_*`), the logits the quote map consumed (`map_*`, noise included in
training), the mapped quote after the trainer's exploration override
(`quotes_mapped`), and the quote the environment executed after its box
projection (`quotes_executed`). Reporting them apart is the point: a quote that
collapses to one value is traceable to the actor, the map, the exploration
draw, or the projection.

The summary gives, per unit, per leg:

- p10/p50/p90, min and max of each layer;
- the share of executed quotes sitting on a box edge (price 0 or 1500,
  quantity 0 or 0.4) and the share of closed gates;
- the share of blocks the trainer's exploration replaced and the share the
  environment's projection changed;
- realized charge/discharge energy per block;
- executed-quote medians by pre-decision SOC bucket and by time of day.

Usage:
    PYTHONPATH=src python tools/summarize_quote_diagnostics.py --run-dir runs/<id>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LEGS = ("charge_price", "charge_quantity", "discharge_price",
        "discharge_quantity")
PRICE = (0, 2)
QUANTITY = (1, 3)
PRICE_CEILING = 1500.0
QUANTITY_HIGH = 0.4
EDGE = 1e-6
SOC_EDGES = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0 + 1e-9]
TIME_EDGES = [0, 6, 12, 18, 24]


def stats(values) -> dict:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"n": 0}
    return {
        "n": int(array.size),
        "p10": float(np.percentile(array, 10)),
        "p50": float(np.percentile(array, 50)),
        "p90": float(np.percentile(array, 90)),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
    }


def load_records(run_dir: Path):
    path = run_dir / "quote_diagnostics.jsonl"
    if not path.exists():
        raise SystemExit(f"no quote_diagnostics.jsonl under {run_dir}")
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            day = json.loads(line)
            for block in day["blocks"]:
                for name, row in block["agents"].items():
                    records.append({"episode": day["episode"],
                                    "round": day["round"],
                                    "pair_id": day["pair_id"],
                                    "block": block["block"],
                                    "unit": name,
                                    "row": row})
    return records


def _edge_share(values, index) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return float("nan")
    low = np.abs(array) <= EDGE
    if index in PRICE:
        high = array >= PRICE_CEILING - EDGE
    else:
        high = array >= QUANTITY_HIGH - EDGE
    return float(np.mean(low | high))


def summarize(records) -> dict:
    units = sorted({record["unit"] for record in records})
    days = sorted({record["episode"] for record in records})
    report = {"episodes": len(days), "records": len(records), "units": {}}

    for name in units:
        mine = [r for r in records if r["unit"] == name]
        entry = {
            "quote": {},
            "saturation_share": {},
            "gate_closed_share": {},
            "exploration_share": {},
            "projection_share": {},
            "throughput_mwh": {},
            "soc_bucket": {},
            "time_bucket": {},
        }
        for index, leg in enumerate(LEGS):
            untaken = [r for r in mine
                       if float(r["row"]["exploration_source"][index // 2])
                       == 0.0]
            entry["quote"][leg] = {
                "raw_logit": stats([r["row"]["raw_price_logits"][index]
                                    for r in mine]),
                "mapped": stats([r["row"]["quotes_mapped"][index]
                                 for r in mine]),
                # The map's own output, on blocks the exploration did not
                # replace: the pure policy map, separated from the draw.
                "mapped_self": stats([r["row"]["quotes_mapped"][index]
                                      for r in untaken]),
                "executed": stats([r["row"]["quotes_executed"][index]
                                   for r in mine]),
            }
            entry["saturation_share"][leg] = _edge_share(
                [r["row"]["quotes_executed"][index] for r in mine], index)
            entry["exploration_share"][leg] = float(np.mean(
                [float(r["row"]["exploration_source"][index // 2]) > 0.0
                 for r in mine])) if mine else float("nan")
            entry["projection_share"][leg] = float(np.mean(
                [abs(r["row"]["quotes_mapped"][index]
                     - r["row"]["quotes_executed"][index]) > EDGE
                 for r in mine])) if mine else float("nan")
        for leg_index, leg in enumerate(("charge", "discharge")):
            entry["gate_closed_share"][leg] = float(np.mean(
                [float(r["row"]["gates"][leg_index]) == 0.0 for r in mine])
            ) if mine else float("nan")
            entry["throughput_mwh"][leg] = stats(
                [r["row"][f"{leg}_mwh"] for r in mine])

        soc = np.asarray([r["row"]["soc_before"] for r in mine])
        bucket = np.clip(np.digitize(soc, SOC_EDGES) - 1, 0,
                         len(SOC_EDGES) - 2)
        for b in range(len(SOC_EDGES) - 1):
            label = f"{SOC_EDGES[b]:.1f}-{SOC_EDGES[b + 1]:.1f}"
            subset = [r for r, k in zip(mine, bucket) if k == b]
            entry["soc_bucket"][label] = (
                {"n": len(subset), "charge_price_p50": float(np.median(
                    [r["row"]["quotes_executed"][0] for r in subset])),
                 "discharge_price_p50": float(np.median(
                     [r["row"]["quotes_executed"][2] for r in subset])),
                 "charge_quantity_p50": float(np.median(
                     [r["row"]["quotes_executed"][1] for r in subset])),
                 "discharge_quantity_p50": float(np.median(
                     [r["row"]["quotes_executed"][3] for r in subset]))}
                if subset else {"n": 0})
        blocks = np.asarray([r["block"] for r in mine])
        bucket = np.clip(np.digitize(blocks, TIME_EDGES) - 1, 0,
                         len(TIME_EDGES) - 2)
        for b in range(len(TIME_EDGES) - 1):
            label = f"block {TIME_EDGES[b]}-{TIME_EDGES[b + 1] - 1}"
            subset = [r for r, k in zip(mine, bucket) if k == b]
            entry["time_bucket"][label] = (
                {"n": len(subset), "charge_price_p50": float(np.median(
                    [r["row"]["quotes_executed"][0] for r in subset])),
                 "discharge_price_p50": float(np.median(
                     [r["row"]["quotes_executed"][2] for r in subset]))}
                if subset else {"n": 0})
        report["units"][name] = entry
    return report


def print_table(report: dict) -> None:
    for name, entry in report["units"].items():
        print(f"\n{name}")
        print(f"  {'leg':<20}{'raw p50':>10}{'map p50':>10}"
              f"{'exec p50':>10}{'exec min':>10}{'exec max':>10}"
              f"{'edge':>8}{'explore':>9}{'proj':>7}")
        for leg in LEGS:
            quote = entry["quote"][leg]
            print(f"  {leg:<20}"
                  f"{quote['raw_logit']['p50']:>10.3f}"
                  f"{quote['mapped']['p50']:>10.2f}"
                  f"{quote['executed']['p50']:>10.2f}"
                  f"{quote['executed']['min']:>10.3f}"
                  f"{quote['executed']['max']:>10.3f}"
                  f"{entry['saturation_share'][leg]:>8.2f}"
                  f"{entry['exploration_share'][leg]:>9.2f}"
                  f"{entry['projection_share'][leg]:>7.2f}")
        print("  gates closed: "
              + ", ".join(f"{leg} {entry['gate_closed_share'][leg]:.2f}"
                          for leg in ("charge", "discharge")))
        for leg in ("charge", "discharge"):
            throughput = entry["throughput_mwh"][leg]
            print(f"  {leg} MWh/block: p50 {throughput['p50']:.3f} "
                  f"p90 {throughput['p90']:.3f} max {throughput['max']:.3f}")
        print(f"  {'SOC bucket':<12}{'n':>8}{'charge p50':>12}"
              f"{'discharge p50':>14}")
        for label, row in entry["soc_bucket"].items():
            if row.get("n"):
                print(f"  {label:<12}{row['n']:>8d}"
                      f"{row['charge_price_p50']:>12.1f}"
                      f"{row['discharge_price_p50']:>14.1f}")
        print(f"  {'time bucket':<14}{'charge p50':>12}{'discharge p50':>14}")
        for label, row in entry["time_bucket"].items():
            if row.get("n"):
                print(f"  {label:<14}{row['charge_price_p50']:>12.1f}"
                      f"{row['discharge_price_p50']:>14.1f}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True,
                        help="run directory holding quote_diagnostics.jsonl")
    parser.add_argument("--output", default=str(
        ROOT / "reports" / "v8" / "quote_diagnostics_summary.json"))
    args = parser.parse_args(argv)

    records = load_records(Path(args.run_dir))
    report = summarize(records)
    report["run_dir"] = str(args.run_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, default=str),
                      encoding="utf-8")
    print_table(report)
    print(f"\nwritten: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
