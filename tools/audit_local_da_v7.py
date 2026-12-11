"""Audit the v7 training price stack against whole-day clearing.

The training path prices a 20-period window inside a 96-period day; the audit
clears the same day construction at once. Both arms share the day's own
devices, degradation and terminal-SOC treatment, so the measured disagreement
is what the rolling horizon does to the price, not what a second construction
does. This records the block-to-day gap per committed period, re-derives the
deviation weight, and reads the finished smoke record. It trains nothing and
clears no settlement.
"""

import argparse
import json
from pathlib import Path

import grid  # noqa: F401  ortools must load before pandas on this platform
import numpy as np

from calibrate_dev_penalty_v7 import calibrate
from local_da_audit import SCREEN, compare_stacks, feasibility_selected
from local_da_clearing import clear_day
from local_da_days import STORAGE_BUSES, load_pair, window_day
from rl_da_env import (BLOCK_SIZE, E_MAX_MWH, GAP_TOLERANCE, N_BLOCKS,
                       ROLL_HORIZON, clear_window)
from rl_da_gate_v7 import DAV7ExperimentConfig
from run_local_da import write_json

PERIODS = BLOCK_SIZE * N_BLOCKS
INITIAL_SOC = {f"ESS{bus}": .5 for bus in STORAGE_BUSES}


def audit_prices(pair):
    """Whole-day clear on the training day's own construction, or the refusal.

    The whole-day arm must share the window arm's day -- terminal SOC free,
    the library's degradation and its own reactive devices -- because the
    question is what splitting the day into 20-period windows does to the
    price, not what a second construction does.
    """
    day = window_day(pair, 0, PERIODS, soc=INITIAL_SOC, quotes={})
    output = clear_day(day, price_probes=False)
    pricing = output.get("pricing") or {}
    return {"construction": {
                "periods": day.periods,
                "terminal_soc_equal": day.terminal_soc_equal,
                "degradation_cny_mwh": [unit.degradation_cny_mwh
                                        for unit in day.storage],
                "generators": [g.name for g in day.generators]},
            "qualified_for_settlement": bool(
                output.get("qualified_for_settlement")),
            "failure": output.get("failure"),
            "lmp": (np.asarray(pricing["lmp_cny_mwh"], dtype=float)
                    if "lmp_cny_mwh" in pricing else None)}


def window_stack(pair):
    """The per-period price the training path sees, block by block.

    Each block clears through the env's own path (`clear_window`, inside the
    same gap bound) and hands its clamped dispatched state to the next.
    """
    stack = np.full((PERIODS, pair["active"].shape[1]), np.nan)
    blocks, failures = {}, []
    soc = dict(INITIAL_SOC)
    for block in range(N_BLOCKS):
        t_start = block * BLOCK_SIZE
        n_commit = min(BLOCK_SIZE, PERIODS - t_start)
        t_end = min(t_start + ROLL_HORIZON, PERIODS)
        day = window_day(pair, t_start, t_end, soc=soc, quotes={})
        output = clear_window(day, gap_tolerance=GAP_TOLERANCE)
        pricing = output.get("pricing") or {}
        if output["failure"] is not None or "lmp_cny_mwh" not in pricing:
            failures.append({"block": block, "failure": output["failure"]})
            continue
        committed = np.asarray(pricing["lmp_cny_mwh"], dtype=float)[:n_commit]
        blocks[block] = committed
        stack[t_start:t_start + len(committed)] = committed
        # The next block inherits the clamped state this one dispatched,
        # exactly as `rl_da_env.carried_soc` hands it over.
        soc = {unit.name: min(max(
                   float(output["dispatch"]["energy"][unit.name][n_commit])
                   / E_MAX_MWH, unit.soc_min), unit.soc_max)
               for unit in day.storage}
    return stack, blocks, failures


def acceptance_five(day_lmp, blocks):
    """Block prices against the day's own price at the same absolute periods."""
    day_lmp = np.asarray(day_lmp, dtype=float)
    per_bus = {}
    for bus in STORAGE_BUSES:
        gaps = []
        for block, rows in sorted(blocks.items()):
            start = block * BLOCK_SIZE
            committed = np.asarray(rows, dtype=float)[:, bus]
            against = day_lmp[start:start + len(committed), bus]
            gaps.append(np.abs(committed - against) / np.abs(against))
        gap = np.concatenate(gaps) if gaps else np.zeros(0)
        per_bus[str(bus)] = {
            "median": float(np.median(gap)) if gap.size else None,
            "p95": float(np.percentile(gap, 95)) if gap.size else None,
            "periods": int(gap.size),
            "blocks": sorted(blocks)}
    return per_bus


def acceptance_seven(episodes):
    """The smoke record's own flags, read rather than re-run."""
    checks = []
    for episode in episodes:
        checks.append({
            "date": episode["date"],
            "rewards_finite": episode["rewards_finite"],
            "blocks_cleared": episode["clears"] == N_BLOCKS,
            "no_none_clear": episode["none_clears"] == 0,
            "soc_in_band": (.1 - 1e-9 <= episode["soc_min"] and
                            episode["soc_max"] <= .9 + 1e-9),
            "declared_point_deviation_zero": episode["declared_point_deviation"] == 0,
            "inventory_terms_one": episode["inventory_terms"] == 1,
        })
    keys = [k for k in checks[0] if k != "date"] if checks else []
    passed = bool(checks) and all(all(row[k] for k in keys) for row in checks)
    return {"verdict": "PASS" if passed else "FAIL", "episodes": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--floor", type=float, default=1.0)
    args = parser.parse_args()

    smoke = json.loads(args.smoke.read_text(encoding="utf-8"))
    summary = {"days": smoke["days"], "floor_cny_mwh": args.floor}

    four, five = {}, {}
    for date in smoke["days"]:
        pair = load_pair(date)
        audit = audit_prices(pair)
        stack, blocks, failures = window_stack(pair)
        if audit["lmp"] is None:
            four[date] = {"verdict": "BLOCKED", "failure": audit["failure"],
                          "days_blocked": 1}
            five[date] = {"verdict": "BLOCKED", "failure": audit["failure"]}
            continue
        four[date] = dict(
            compare_stacks(stack[:, STORAGE_BUSES], audit["lmp"][:, STORAGE_BUSES],
                           floor=args.floor),
            block_failures=failures)
        five[date] = {"by_bus": acceptance_five(audit["lmp"], blocks),
                      "block_failures": failures}
        summary.setdefault("construction", audit["construction"])
        summary.setdefault("day_failure", {})[date] = audit["failure"]

    def rate_four(rows):
        usable = [r for r in rows if r.get("sign_agreement") is not None]
        if len(usable) < len(rows):
            return "BLOCKED"
        ok = all(r["sign_agreement"] >= .95 and r["median_rel_gap"] <= .10
                 for r in usable)
        return "PASS" if ok else "FAIL"

    summary["acceptance_4"] = {"verdict": rate_four(list(four.values())),
                               "criterion": "sign_agreement >= 0.95 and "
                                            "median_rel_gap <= 0.10",
                               "per_day": four}
    summary["acceptance_5"] = {"per_day": five}

    calibration = calibrate(seed=123)
    configured = float(DAV7ExperimentConfig().anchor_weight)
    selection = calibration["selection"]
    summary["acceptance_6"] = {
        "verdict": ("PASS" if calibration["selected_weight"] == configured
                    and calibration["gradient_share"] <= .50
                    and selection.get("mean_quantity_mw", 0.0) >= .20
                    else "FAIL"),
        "criterion": "selected_weight == DAV7ExperimentConfig().anchor_weight, "
                     "the selected row quotes >= 0.20 MW on average, and "
                     "gradient_share <= 0.50",
        "configured_weight": configured,
        "gradient_share": calibration["gradient_share"],
        "selected_weight": calibration["selected_weight"],
        "selected_mean_quantity_mw": selection.get("mean_quantity_mw"),
        "selected_price_deviation": selection.get("price_deviation"),
        "selection_reason": selection["reason"],
        "rows": [{k: row[k] for k in
                  ("lambda", "econ_grad_norm", "pen_grad_norm", "grad_ratio",
                   "mean_deviation_after_probe", "price_deviation_after_probe",
                   "quantity_deviation_after_probe", "mean_quantity_mw",
                   "action_spread", "corner_fraction")}
                 for row in calibration["rows"]],
    }
    summary["acceptance_7"] = acceptance_seven(smoke["episodes"])
    summary["acceptance_8"] = feasibility_selected(SCREEN)

    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "summary.json", summary)
    for key in ("acceptance_4", "acceptance_6", "acceptance_7"):
        print(key, summary[key]["verdict"])


if __name__ == "__main__":
    main()
