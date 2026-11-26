"""Every table the M5-C report prints, read back from the run's own JSON.

The report states no number it cannot trace to an artifact; this script is the
trace. It reads `tmp/m5c/summary.json`, the per-slot checkpoints and
`tmp/m5c/benchmark.json`, and prints markdown.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load(out):
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    benchmark = json.loads((out / "benchmark.json").read_text(encoding="utf-8"))
    return summary, benchmark


def controls_table(summary, benchmark):
    taken = {(r["day"], u): v for r in benchmark["records"]
             for u, v in r["units"].items()}
    lines = ["| Unit | Arm | " + " | ".join(
        r["day"] for r in benchmark["records"]) + " | Mean | Gap to UB |",
        "| --- | --- | " + " | ".join("---:" for _ in benchmark["records"])
        + " | ---: | ---: |"]
    for row in summary["controls"]:
        per_day = {d["day"]: d["payoff_cny"] for d in row["days"]
                   if d["status"] == "cleared"}
        cells = " | ".join(f"{per_day.get(r['day'], float('nan')):.1f}"
                           for r in benchmark["records"])
        gap = np.mean([taken[(r["day"], row["unit"])]["offline_upper_bound_cny"]
                       - per_day.get(r["day"], np.nan)
                       for r in benchmark["records"]])
        lines.append(f"| {row['unit']} | {row['arm']} | {cells} | "
                     f"{row['value']:.1f} | {gap:.1f} |")
    return "\n".join(lines)


def fold_table(summary, benchmark):
    taken = {(r["day"], u): v for r in benchmark["records"]
             for u, v in r["units"].items()}
    lines = ["| Unit | Fold | Optimizer | Best quote (q+, q$, p-, q-) | Train value | "
             "Held-out | Truthful held-out | Held-out gain | UB | Evals |",
             "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in summary["primary"] + summary["check"]:
        day = row["held_out_date"]
        unit = row["unit"]
        truthful = taken[(day, unit)]["truthful_payoff_cny"]
        upper = taken[(day, unit)]["offline_upper_bound_cny"]
        quote = ", ".join(f"{v:g}" for v in row["best_quote"])
        held = row["held_out"].get("value")
        lines.append(f"| {unit} | {row['fold']} | {row['kind']} | {quote} | "
                     f"{row['best_training_value']:.1f} | {held:.1f} | "
                     f"{truthful:.1f} | {held - truthful:+.1f} | {upper:.1f} | "
                     f"{row['evaluations']} |")
    return "\n".join(lines)


def convergence_table(summary):
    lines = ["| Unit | Fold | Opt | Best at gen 5 | Best at end | Gain after gen 5 | "
             "Final std |", "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for row in summary["primary"] + summary["check"]:
        history = row["history"]
        fifth = next((h["best_value"] for h in history
                      if h["generation"] == min(5, len(history) - 1)),
                     history[-1]["best_value"])
        lines.append(f"| {row['unit']} | {row['fold']} | {row['kind']} | "
                     f"{fifth:.1f} | {history[-1]['best_value']:.1f} | "
                     f"{history[-1]['best_value'] - fifth:+.1f} | "
                     f"{np.mean(history[-1]['std']):.4f} |")
    return "\n".join(lines)


def candidate_table(summary, limit=8):
    lines = ["| Unit | Fold | Opt | Quote (charge, qty, discharge, qty) | "
             "Training value | Days |", "| --- | --- | --- | --- | ---: | ---: |"]
    for row in summary["primary"]:
        for candidate in row["candidates"][:limit]:
            quote = ", ".join(f"{v:g}" for v in candidate["quote"])
            lines.append(f"| {row['unit']} | {row['fold']} | {row['kind']} | "
                         f"{quote} | {candidate['value']:.1f} | "
                         f"{len(candidate['days'])} |")
    return "\n".join(lines)


def dispersion_table(summary):
    lines = ["| Fold | Opt | Seed 0 best | Seed 7 best | Seed 0 quote | Seed 7 quote | "
             "Value gap |", "| --- | --- | ---: | ---: | --- | --- | ---: |"]
    primary = {(r["fold"], r["kind"]): r for r in summary["primary"]}
    for row in summary["recheck"]:
        base = primary[(row["fold"], row["kind"])]
        lines.append(
            f"| {row['fold']} | {row['kind']} | "
            f"{base['best_training_value']:.1f} | {row['best_training_value']:.1f} | "
            f"{', '.join(f'{v:g}' for v in base['best_quote'])} | "
            f"{', '.join(f'{v:g}' for v in row['best_quote'])} | "
            f"{row['best_training_value'] - base['best_training_value']:+.1f} |")
    return "\n".join(lines)


def solver_table(summary):
    records = [day for row in summary["primary"] + summary["check"]
               for candidate in row["candidates"] for day in candidate["days"]
               if day["status"] == "cleared"]
    gap_blocks = np.array([d["gap_blocks"] for d in records])
    failures = sum(1 for row in summary["primary"] + summary["check"]
                   for candidate in row["candidates"] for day in candidate["days"]
                   if day["status"] != "cleared")
    repeats = [(row["held_out"].get("value"), row["held_out_repeat_value"])
               for row in summary["primary"] + summary["check"]]
    same = sum(1 for a, b in repeats if a == b)
    return "\n".join([
        f"cleared day records: {len(records)}; refused or infeasible: {failures}",
        f"blocks that met the 0.01% gap without a proof: "
        f"mean {gap_blocks.mean():.2f} of 24, max {gap_blocks.max()}",
        f"held-out repeat identical: {same}/{len(repeats)}"])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="tmp/m5c")
    parser.add_argument("--section", default="all")
    args = parser.parse_args(argv)
    summary, benchmark = load(Path(args.out))
    sections = {"controls": lambda: controls_table(summary, benchmark),
                "folds": lambda: fold_table(summary, benchmark),
                "convergence": lambda: convergence_table(summary),
                "candidates": lambda: candidate_table(summary),
                "dispersion": lambda: dispersion_table(summary),
                "solver": lambda: solver_table(summary)}
    for name, build in sections.items():
        if args.section in ("all", name):
            print(f"### {name}\n")
            print(build())
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
