"""M9-C Stage B: full-state quote-differential identifiability audit.

One run over the 126 fixed states of the M9-A paired dataset and the 1,008
off-reference quote pairs (325 vs 375, 375 vs 484).  The tool reuses the Stage A
cap v2 envelope, endpoint admission and classifier; it adds the state inventory,
the shared reference arm, the fixed 1,008 denominator and the split-isolated
coverage report.

Frozen inputs are read, never written.  The reference arm's bounds are shared by
that state-agent's two pairs; the quote arms get their own accepted clear and
their own `a0`.  Price experiments A and B run on the all-375 baseline context
only, so no quote-arm repricing endpoint is tested here.

Run:
    PYTHONPATH=src python tools/audit_m9c_stage_b.py --out-dir reports/v8/m9c_stage_b
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import audit_m9c_stage_a as stage_a  # noqa: E402
import audit_profit_bounds_m9a_pp as m9a_pp  # noqa: E402
from audit_paired_clears_m9a import settle_retry  # noqa: E402

CSV_PATH = Path("reports/v8/m9a/paired_clears.csv")
SPLIT_PATH = Path("reports/v8/m9a/date_split.json")
CSV_SHA256 = "6e799efa35778c150aed9d7ce633ec64f2f2f56061431f1446f51761d12aecb9"
SPLIT_SHA256 = "f8b5266e896dbf808ade4a4a4e1e5718789b335c9422461820eedb7f74ecf435"

DEFAULT_OUT = Path("reports/v8/m9c_stage_b")
QUOTES = (325.0, 484.0)
REFERENCE = float(m9a_pp.REFERENCE_QUOTE)
BLOCKS = (2, 5, 8, 11, 14, 17, 20)
SPLITS = ("fit", "select", "holdout")
CLASS_ORDER = ("MATERIAL", "DIRECTION", "ZERO", "UNIDENTIFIABLE")
NO_VALID = "UNCLASSIFIED_NO_VALID_BOUND"
ENDPOINT_REPRICING = "NOT_TESTED_OR_FAILED"
ENDPOINT_REPRICING_NOTE = (
    "experiments A and B ran on the all-375 baseline context only; "
    "quote-arm repricing endpoints were not tested")
REPRO_TOL = 0.001            # CNY, the absolute MIP certificate
MIN_VALID_PAIRS = 908        # ceil(1008 * 0.9)
MAX_BASELINE_FAILURES = 5
WALL_LIMIT = 6 * 3600.0
SCOPE = stage_a.SCOPE

FROZEN_TREES = list(stage_a.FROZEN_TREES) + [Path("reports/v8/m9c_stage_a")]

PAIR_COLUMNS = [
    "state_id", "date", "block", "split", "agent", "pair", "quote",
    "ref_quote", "gap_observed_cny", "gap_lo_cny", "gap_hi_cny",
    "width_cny", "label_five", "class_four",
    "ref_a0_cny", "ref_cap_cny", "ref_min_cny", "ref_max_cny",
    "quote_a0_cny", "quote_cap_cny", "quote_min_cny", "quote_max_cny",
    "ref_a0_source", "quote_a0_source",
    "endpoints_valid", "endpoints_certified", "valid_uncertified",
    "invalid_endpoints", "bound_statuses", "no_valid_reason",
    "observed_repro_diff_cny", "gap_repro_diff_cny", "repro_ok",
    "endpoint_repricing_status", "endpoint_repricing_note",
    "price_conditional",
]
STATE_COLUMNS = [
    "state_id", "date", "price_date", "block", "split",
    "soc_ESS9", "soc_ESS14", "soc_ESS17", "soc_ESS27",
    "baseline_status", "baseline_error", "baseline_a0_cny",
    "baseline_payoff_ESS9_cny", "baseline_payoff_ESS14_cny",
    "baseline_payoff_ESS17_cny", "baseline_payoff_ESS27_cny",
    "pairs_written",
]
SOLVER_COLUMNS = [
    "state_id", "agent", "quote", "kind", "status", "status_name",
    "bound_valid", "certified", "runtime_seconds", "objective_value",
    "objective_bound", "mip_gap", "note",
]


# -- input gates ------------------------------------------------------------


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_states():
    """Read the frozen M9-A CSV and return its 126 states unchanged."""
    for path, pin in ((CSV_PATH, CSV_SHA256), (SPLIT_PATH, SPLIT_SHA256)):
        if not path.exists():
            raise SystemExit(f"missing frozen input: {path}")
        if _sha256(path) != pin:
            raise SystemExit(f"frozen input hash mismatch: {path}")
    split_payload = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    if not all(split_payload.get(key) is True for key in (
            "disjoint", "all_in_train_block", "outside_validation",
            "outside_test", "outside_holiday")):
        raise SystemExit("the split file does not certify isolation")
    split_lookup = {}
    for name in SPLITS:
        for date in split_payload[name]:
            if date in split_lookup:
                raise SystemExit(f"date in two split lists: {date}")
            split_lookup[date] = name
    if len(split_lookup) != 18:
        raise SystemExit(f"expected 18 split dates, found {len(split_lookup)}")

    grouped = {}
    with CSV_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["date"], int(row["block"]))
            if row["state_id"] != f"{row['date']}|{row['block']}":
                raise SystemExit(f"state_id does not match date and block: {row}")
            grouped.setdefault(key, []).append(row)
    if len(grouped) != 126:
        raise SystemExit(f"expected 126 states, found {len(grouped)}")
    dates = {key[0] for key in grouped}
    blocks = sorted({key[1] for key in grouped})
    if len(dates) != 18 or blocks != list(BLOCKS):
        raise SystemExit(f"unexpected state grid: {len(dates)} dates, {blocks}")

    states = []
    for (date, block), rows in sorted(grouped.items()):
        if len(rows) != 12:
            raise SystemExit(f"{date}|{block}: expected 12 rows, found {len(rows)}")
        agent_set = {row["agent"] for row in rows}
        quote_set = {float(row["quote"]) for row in rows}
        if agent_set != set(m9a_pp.NAMES):
            raise SystemExit(f"{date}|{block}: unexpected agents {agent_set}")
        if quote_set != {325.0, 375.0, 484.0}:
            raise SystemExit(f"{date}|{block}: unexpected quotes {quote_set}")
        row_index = {}
        for row in rows:
            key = (row["agent"], float(row["quote"]))
            if key in row_index:
                raise SystemExit(f"{date}|{block}: duplicate row {key}")
            row_index[key] = row
        if len(row_index) != 12:
            raise SystemExit(f"{date}|{block}: incomplete agent x quote grid")
        if len({row["price_date"] for row in rows}) != 1:
            raise SystemExit(f"{date}|{block}: price_date differs across rows")
        if len({row["split"] for row in rows}) != 1:
            raise SystemExit(f"{date}|{block}: split differs across rows")
        split = rows[0]["split"]
        if split_lookup.get(date) != split:
            raise SystemExit(f"{date}|{block}: split not in date_split.json")
        for name in ("paired_ok", "state_identical", "others_identical",
                     "accounting_ok"):
            if any(row[name] != "True" for row in rows):
                raise SystemExit(f"{date}|{block}: pairing flag {name} is false")
        if any(row["failure"] for row in rows):
            raise SystemExit(f"{date}|{block}: source row records a failure")
        soc = {}
        for name in m9a_pp.NAMES:
            values = [float(row[f"soc_{name}"]) for row in rows]
            if not all(np.isfinite(values)):
                raise SystemExit(f"{date}|{block}: non-finite SOC for {name}")
            if max(values) - min(values) > 1e-12:
                raise SystemExit(f"{date}|{block}: SOC differs across rows {name}")
            soc[name] = values[0]
        states.append({"date": date, "block": block, "split": split,
                       "price_date": rows[0]["price_date"], "soc": soc,
                       "rows": row_index,
                       "state_id": f"{date}|{block}"})
    return states, split_payload


def validate_price_dates(states):
    """The library's paired price date must be the CSV's recorded price date."""
    from local_da_days import load_pair

    pairs = {}
    for date in sorted({state["date"] for state in states}):
        pairs[date] = load_pair(date)
    for state in states:
        if pairs[state["date"]]["price_date"] != state["price_date"]:
            raise SystemExit(
                f"{state['state_id']}: price_date {state['price_date']} != "
                f"library {pairs[state['date']]['price_date']}")
    return pairs


# -- classification and coverage -------------------------------------------


def four_class(label):
    return {
        "MATERIAL_CONFIRMED": "MATERIAL",
        "DIRECTION_CONFIRMED": "DIRECTION",
        "SMALL_CONFIRMED": "DIRECTION",
        "ZERO_CONFIRMED": "ZERO",
        "UNCERTAIN_LABEL": "UNIDENTIFIABLE",
    }.get(label)


def pair_interval(ref_lo, ref_hi, quote_lo, quote_hi, quote):
    """Interval of target(quote) - target(375), in the quote direction."""
    if quote < REFERENCE:
        return ref_lo - quote_hi, ref_hi - quote_lo
    return quote_lo - ref_hi, quote_hi - ref_lo


def _fraction(count, denominator):
    return (count / denominator) if denominator else None


def _block_stats(rows):
    attempted = len(rows)
    valid = [row for row in rows if row["endpoints_valid"]]
    certified = [row for row in valid if row["endpoints_certified"]]
    valid_classes = Counter(row["class_four"] for row in valid)
    cert_classes = Counter(row["class_four"] for row in certified)
    attempted_classes = {key: valid_classes.get(key, 0) for key in CLASS_ORDER}
    attempted_classes[NO_VALID] = attempted - len(valid)
    return {
        "attempted": attempted,
        "valid": len(valid),
        "certified": len(certified),
        "pairs_no_valid_bound": attempted - len(valid),
        "valid_uncertified": len(valid) - len(certified),
        "by_class_valid": {key: valid_classes.get(key, 0)
                           for key in CLASS_ORDER},
        "by_class_certified": {key: cert_classes.get(key, 0)
                               for key in CLASS_ORDER},
        "by_class_attempted": attempted_classes,
        "fraction_of_attempted": {
            key: _fraction(value, attempted)
            for key, value in attempted_classes.items()},
        "fraction_of_valid": {
            key: _fraction(valid_classes.get(key, 0), len(valid))
            for key in CLASS_ORDER},
        "fraction_of_certified": {
            key: _fraction(cert_classes.get(key, 0), len(certified))
            for key in CLASS_ORDER},
        "by_label_valid": dict(Counter(row["label_five"] for row in valid)),
        "no_valid_reason": dict(Counter(
            row["no_valid_reason"] for row in rows
            if not row["endpoints_valid"])),
    }


def _direction_stats(rows):
    valid = [row for row in rows if row["endpoints_valid"]]
    directed = [row for row in valid
                if row["class_four"] in ("MATERIAL", "DIRECTION")]
    by_class = {}
    for cls in ("MATERIAL", "DIRECTION"):
        subset = [row for row in directed if row["class_four"] == cls]
        positive = sum(1 for row in subset if row["gap_lo_cny"] > 0.0)
        negative = sum(1 for row in subset if row["gap_hi_cny"] < 0.0)
        by_class[cls] = {"total": len(subset), "positive": positive,
                         "negative": negative,
                         "undetermined": len(subset) - positive - negative}
    positive = sum(1 for row in directed if row["gap_lo_cny"] > 0.0)
    negative = sum(1 for row in directed if row["gap_hi_cny"] < 0.0)
    return {"total": len(directed), "positive": positive,
            "negative": negative,
            "undetermined": len(directed) - positive - negative,
            "by_class": by_class}


def _independent_stats(rows):
    valid = [row for row in rows if row["endpoints_valid"]]
    out = {"states": len({row["state_id"] for row in valid}),
           "dates": len({row["date"] for row in valid})}
    for split in SPLITS:
        subset = [row for row in valid if row["split"] == split]
        out[split] = {"states": len({row["state_id"] for row in subset}),
                      "dates": len({row["date"] for row in subset}),
                      "pairs": len(subset)}
    return out


def _unidentified_stats(rows):
    valid = [row for row in rows if row["endpoints_valid"]]
    subset = [row for row in valid if row["class_four"] == "UNIDENTIFIABLE"]
    widths = sorted(row["width_cny"] for row in subset
                    if row["width_cny"] is not None)

    def quantile(p):
        if not widths:
            return None
        return widths[min(len(widths) - 1, int(p * (len(widths) - 1)))]

    return {
        "count": len(subset),
        "spans_zero": sum(1 for row in subset
                          if row["gap_lo_cny"] <= 0.0 <= row["gap_hi_cny"]),
        "width_cny": {"min": widths[0] if widths else None,
                      "median": quantile(0.5), "p90": quantile(0.9),
                      "max": widths[-1] if widths else None},
    }


def coverage(rows, stop):
    by_split = {split: _block_stats([row for row in rows
                                     if row["split"] == split])
                for split in SPLITS}
    by_agent = {name: _block_stats([row for row in rows
                                    if row["agent"] == name])
                for name in m9a_pp.NAMES}
    by_pair = {key: _block_stats([row for row in rows
                                  if row["pair"] == key])
               for key in ("325_vs_375", "375_vs_484")}
    by_block = {str(block): _block_stats([row for row in rows
                                          if row["block"] == block])
                for block in BLOCKS}
    small = [row for row in rows
             if row["endpoints_valid"] and row["label_five"] == "SMALL_CONFIRMED"]
    small_check = {
        "count": len(small),
        "all_one_sided": all(row["gap_hi_cny"] < 0.0 or row["gap_lo_cny"] > 0.0
                             for row in small),
        "all_within_10_cny": all(
            max(abs(row["gap_lo_cny"]), abs(row["gap_hi_cny"])) < 10.0
            for row in small),
    }
    all_stats = _block_stats(rows)
    main_counts = dict(all_stats["by_class_attempted"])
    main_counts["UNCLASSIFIED_NOT_ATTEMPTED"] = max(0, 1008 - len(rows))
    return {
        "scope": SCOPE,
        "stop": stop,
        "attempted_pairs": 1008,
        "written_pairs": len(rows),
        "main_denominator_1008": {
            "denominator": 1008, "counts": main_counts,
            "fractions": {key: _fraction(value, 1008)
                          for key, value in main_counts.items()}},
        "all": all_stats,
        "by_split": by_split,
        "by_agent": by_agent,
        "by_pair_type": by_pair,
        "by_block": by_block,
        "direction": _direction_stats(rows),
        "independent": _independent_stats(rows),
        "unidentified": _unidentified_stats(rows),
        "small_rollup_check": small_check,
        "price_stress_scope": (
            "experiments A and B ran on the all-375 baseline context only"),
        "endpoint_repricing_status": ENDPOINT_REPRICING,
        "endpoint_repricing_note": ENDPOINT_REPRICING_NOTE,
    }


# -- one state --------------------------------------------------------------


def _bound_info(arm, kind):
    info = arm.get(kind)
    return info if info and info.get("bound_valid") else None


def _bound_value(arm, kind):
    info = _bound_info(arm, kind)
    return float(info["bound_value"]) if info else None


def _status_of(arm, kind):
    info = arm.get(kind) or {}
    return str(info.get("status_name", "MISSING"))


def _invalid_endpoints(ref_arm, quote_arm):
    bad = []
    for role, arm in (("ref", ref_arm), ("quote", quote_arm)):
        for kind in ("min", "max"):
            if _bound_info(arm, kind) is None:
                bad.append(f"{role}_{kind}:{_status_of(arm, kind)}")
    return ";".join(bad)


def pair_row(state, agent, quote, ref_arm, quote_arm):
    """One off-reference pair, with its own-arm a0 provenance recorded."""
    csv_row = state["rows"][(agent, quote)]
    ref_lo, ref_hi = _bound_value(ref_arm, "min"), _bound_value(ref_arm, "max")
    q_lo, q_hi = _bound_value(quote_arm, "min"), _bound_value(quote_arm, "max")
    valid = None not in (ref_lo, ref_hi, q_lo, q_hi)
    certified = valid and all(
        bool((arm.get(kind) or {}).get("certified"))
        for arm in (ref_arm, quote_arm) for kind in ("min", "max"))
    ref_pay = float(ref_arm["payoff_observed_cny"])
    q_pay = float(quote_arm["payoff_observed_cny"])
    if quote < REFERENCE:
        gap = ref_pay - q_pay
        gap_column = "gap_325_375"
    else:
        gap = q_pay - ref_pay
        gap_column = "gap_375_484"
    if valid:
        lo, hi = pair_interval(ref_lo, ref_hi, q_lo, q_hi, quote)
        label = m9a_pp._classify_interval(lo, hi)
    else:
        lo = hi = None
        label = ""
    cls = four_class(label) if valid else NO_VALID
    repro = max(abs(ref_pay - float(csv_row["base_payoff_cny"])),
                abs(q_pay - float(csv_row["payoff_cny"])))
    gap_repro = abs(gap - float(csv_row[gap_column]))
    return {
        "state_id": state["state_id"], "date": state["date"],
        "block": state["block"], "split": state["split"], "agent": agent,
        "pair": ("325_vs_375" if quote < REFERENCE else "375_vs_484"),
        "quote": quote, "ref_quote": REFERENCE,
        "gap_observed_cny": gap,
        "gap_lo_cny": lo, "gap_hi_cny": hi,
        "width_cny": (hi - lo) if valid else None,
        "label_five": label, "class_four": cls,
        "ref_a0_cny": float(ref_arm["clearing_objective_cny"]),
        "ref_cap_cny": float(ref_arm["cap_cny"]),
        "ref_min_cny": ref_lo, "ref_max_cny": ref_hi,
        "quote_a0_cny": float(quote_arm["clearing_objective_cny"]),
        "quote_cap_cny": float(quote_arm["cap_cny"]),
        "quote_min_cny": q_lo, "quote_max_cny": q_hi,
        "ref_a0_source": "own_clear", "quote_a0_source": "own_clear",
        "endpoints_valid": valid, "endpoints_certified": certified,
        "valid_uncertified": valid and not certified,
        "invalid_endpoints": "" if valid else _invalid_endpoints(
            ref_arm, quote_arm),
        "bound_statuses": ";".join(
            f"{role}_{kind}:{_status_of(arm, kind)}"
            for role, arm in (("ref", ref_arm), ("quote", quote_arm))
            for kind in ("min", "max")),
        "no_valid_reason": "" if valid else "BOUND_INVALID",
        "observed_repro_diff_cny": repro,
        "gap_repro_diff_cny": gap_repro,
        "repro_ok": bool(repro <= REPRO_TOL and gap_repro <= REPRO_TOL),
        "endpoint_repricing_status": ENDPOINT_REPRICING,
        "endpoint_repricing_note": ENDPOINT_REPRICING_NOTE,
        "price_conditional": True,
    }


def _unclassified_pair(state, agent, quote):
    csv_row = state["rows"][(agent, quote)]
    return {
        "state_id": state["state_id"], "date": state["date"],
        "block": state["block"], "split": state["split"], "agent": agent,
        "pair": ("325_vs_375" if quote < REFERENCE else "375_vs_484"),
        "quote": quote, "ref_quote": REFERENCE,
        "gap_observed_cny": None, "gap_lo_cny": None, "gap_hi_cny": None,
        "width_cny": None, "label_five": "", "class_four": NO_VALID,
        "ref_a0_cny": None, "ref_cap_cny": None,
        "ref_min_cny": None, "ref_max_cny": None,
        "quote_a0_cny": None, "quote_cap_cny": None,
        "quote_min_cny": None, "quote_max_cny": None,
        "ref_a0_source": "NO_BASELINE", "quote_a0_source": "NO_BASELINE",
        "endpoints_valid": False, "endpoints_certified": False,
        "valid_uncertified": False, "invalid_endpoints": "BASELINE",
        "bound_statuses": "BASELINE",
        "no_valid_reason": "NO_BASELINE",
        "observed_repro_diff_cny": None, "gap_repro_diff_cny": None,
        "repro_ok": None,
        "endpoint_repricing_status": ENDPOINT_REPRICING,
        "endpoint_repricing_note": ENDPOINT_REPRICING_NOTE,
        "price_conditional": True,
        "_csv_payoff": csv_row.get("payoff_cny"),
    }


def run_state(state, pair, *, seconds):
    """Baseline clear, four shared reference arms, eight quote arms."""
    baseline = settle_retry(
        pair, state["block"], state["soc"],
        m9a_pp._quotes_for(m9a_pp.NAMES, m9a_pp.NAMES[0], REFERENCE),
        seconds=seconds)
    state_row = {
        "state_id": state["state_id"], "date": state["date"],
        "price_date": state["price_date"], "block": state["block"],
        "split": state["split"],
        **{f"soc_{name}": state["soc"][name] for name in m9a_pp.NAMES},
        "baseline_status": None, "baseline_error": baseline["error"],
        "baseline_a0_cny": None, "pairs_written": 0,
    }
    if baseline["error"] is not None:
        for name in m9a_pp.NAMES:
            state_row[f"baseline_payoff_{name}_cny"] = None
        pairs = [_unclassified_pair(state, agent, quote)
                 for agent in m9a_pp.NAMES for quote in QUOTES]
        state_row["pairs_written"] = len(pairs)
        failed = [{
            "state_id": state["state_id"], "agent": "ALL",
            "quote": REFERENCE, "kind": "clear_baseline", "status": None,
            "status_name": "FAILED", "bound_valid": False,
            "certified": False, "runtime_seconds": None,
            "objective_value": None, "objective_bound": None,
            "mip_gap": None, "note": baseline["error"]}]
        return state_row, [], pairs, failed, {}, None

    dispatch = baseline["result"]["dispatch"]
    state_row.update(
        baseline_status=int(dispatch["solver_status"]),
        baseline_a0_cny=float(dispatch["clearing_objective"]),
        **{f"baseline_payoff_{name}_cny": float(baseline["payoffs"][name])
           for name in m9a_pp.NAMES})
    solver_rows = [{
        "state_id": state["state_id"], "agent": "ALL", "quote": REFERENCE,
        "kind": "clear_baseline",
        "status": int(dispatch["solver_status"]),
        "status_name": stage_a._status_name(int(dispatch["solver_status"])),
        "bound_valid": True, "certified": bool(dispatch["optimal"]),
        "runtime_seconds": float(dispatch["runtime_seconds"]),
        "objective_value": float(dispatch["clearing_objective"]),
        "objective_bound": float(dispatch["objective_bound"]),
        "mip_gap": float(dispatch["optimality_gap"]),
        "note": "shared all-375 reference clear"}]

    arms, pairs, repro = [], [], []
    for agent in m9a_pp.NAMES:
        ref_arm, _ = stage_a._arm(
            pair, state, agent, REFERENCE, seconds=seconds,
            cap_version=stage_a.CAP_V2, baseline=baseline)
        ref_arm["role"] = "reference"
        arms.append(ref_arm)
        for solve in ref_arm["solves"]:
            solver_rows.append({
                "state_id": state["state_id"], "agent": agent,
                "quote": REFERENCE,
                "kind": "bound_ref_" + solve["kind"].rsplit("_", 1)[-1],
                **{key: value for key, value in solve.items()
                   if key != "kind"}})
        base_csv = state["rows"][(agent, REFERENCE)]
        repro.append({
            "state_id": state["state_id"], "agent": agent, "quote": REFERENCE,
            "stage_b_cny": ref_arm["payoff_observed_cny"],
            "m9a_cny": float(base_csv["base_payoff_cny"]),
            "abs_diff_cny": abs(float(ref_arm["payoff_observed_cny"])
                                - float(base_csv["base_payoff_cny"]))})
        for quote in QUOTES:
            quote_arm, _ = stage_a._arm(
                pair, state, agent, quote, seconds=seconds,
                cap_version=stage_a.CAP_V2)
            quote_arm["role"] = "quote"
            arms.append(quote_arm)
            for solve in quote_arm["solves"]:
                kind = ("clear_quote" if solve["kind"] == "clear"
                        else "bound_quote_" + solve["kind"].rsplit("_", 1)[-1])
                solver_rows.append({
                    "state_id": state["state_id"], "agent": agent,
                    "quote": quote, "kind": kind,
                    **{key: value for key, value in solve.items()
                       if key != "kind"}})
            if quote_arm.get("error") is not None:
                solver_rows.append({
                    "state_id": state["state_id"], "agent": agent,
                    "quote": quote, "kind": "clear_quote", "status": None,
                    "status_name": "FAILED", "bound_valid": False,
                    "certified": False, "runtime_seconds": None,
                    "objective_value": None, "objective_bound": None,
                    "mip_gap": None, "note": quote_arm["error"]})
                pairs.append(_unclassified_pair(state, agent, quote))
                pairs[-1]["invalid_endpoints"] = "QUOTE_CLEAR"
                pairs[-1]["no_valid_reason"] = "QUOTE_CLEAR_FAILED"
                continue
            row = pair_row(state, agent, quote, ref_arm, quote_arm)
            pairs.append(row)
            repro.append({
                "state_id": state["state_id"], "agent": agent, "quote": quote,
                "stage_b_cny": quote_arm["payoff_observed_cny"],
                "m9a_cny": float(state["rows"][(agent, quote)]["payoff_cny"]),
                "abs_diff_cny": abs(
                    float(quote_arm["payoff_observed_cny"])
                    - float(state["rows"][(agent, quote)]["payoff_cny"]))})
    state_row["pairs_written"] = len(pairs)
    ctx = {"state_id": state["state_id"], "day": baseline["day"],
           "result": baseline["result"]}
    return state_row, arms, pairs, solver_rows, {"repro": repro}, ctx


# -- aggregation ------------------------------------------------------------


def _stress_summary(rows):
    isolated = [row for row in rows if row.get("price_isolated") is True]
    unstable = [row for row in isolated
                if (row.get("p2_price_transmission_max_cny") or 0.0)
                > stage_a.P2_TOL]
    primal = [row["max_primal_diff"] for row in rows
              if row.get("max_primal_diff") is not None]
    lmp = [row["max_lmp_diff_cny_mwh"] for row in rows
           if row.get("max_lmp_diff_cny_mwh") is not None]
    return {
        "rows": len(rows),
        "isolated_settings": len(isolated),
        "not_isolated_settings": sum(
            1 for row in rows
            if row.get("status") == "NOT_ISOLATED_DISPATCH_CHANGED"),
        "not_tested_or_failed": sum(
            1 for row in rows if row.get("status") == "NOT_TESTED_OR_FAILED"),
        "price_unstable_states": len({row["state_id"] for row in unstable}),
        "max_primal_diff": max(primal) if primal else None,
        "max_lmp_diff_cny_mwh": max(lmp) if lmp else None,
    }


def _reclear_summary(rows):
    payoff = [row["max_payoff_diff_cny"] for row in rows
              if row.get("max_payoff_diff_cny") is not None]
    return {
        "rows": len(rows),
        "sensitive_states": len({row["state_id"] for row in rows
                                 if row.get("reclear_outcome_sensitive") is True}),
        "not_tested_or_failed": sum(
            1 for row in rows if row.get("reclear_outcome_sensitive") is None),
        "max_payoff_diff_cny": max(payoff) if payoff else None,
    }


def expected_ledger():
    return {
        "bounds": {"total": 3024, "reference_arm": 1008,
                   "quote_arm": 2016},
        "awarded_clears": {"total": 1134, "baseline": 126,
                           "quote": 1008},
        "pricing": {"total": 378, "per_context": 3},
        "reclear": {"total": 252, "per_context": 2},
        "non_bound_total": 1764,
        "grand_total": 4788,
    }


def actual_ledger(rows):
    counts = Counter(row["kind"] for row in rows)
    baseline = counts.get("clear_baseline", 0)
    quote = counts.get("clear_quote", 0)
    ref_bounds = counts.get("bound_ref_min", 0) + counts.get("bound_ref_max", 0)
    quote_bounds = (counts.get("bound_quote_min", 0)
                    + counts.get("bound_quote_max", 0))
    pricing = sum(value for key, value in counts.items()
                  if key.startswith("pricing_"))
    reclear = sum(value for key, value in counts.items()
                  if key.startswith("reclear_"))
    return {
        "bounds": {"total": ref_bounds + quote_bounds,
                   "reference_arm": ref_bounds, "quote_arm": quote_bounds},
        "awarded_clears": {"total": baseline + quote, "baseline": baseline,
                           "quote": quote},
        "pricing": {"total": pricing},
        "reclear": {"total": reclear},
        "non_bound_total": baseline + quote + pricing + reclear,
        "grand_total": ref_bounds + quote_bounds + baseline + quote
                       + pricing + reclear,
        "by_kind": dict(counts),
    }


def _write(path, rows, columns):
    stage_a._write(path, rows, columns)


def run(out_dir: Path, *, seconds: float, smoke: bool = False):
    import torch

    torch.set_num_threads(1)
    out_dir = Path(out_dir)
    if (out_dir / "run_manifest.json").exists():
        raise SystemExit(f"output directory already holds a run: {out_dir}")
    started = time.monotonic()
    states, split_payload = load_states()
    pair_cache = validate_price_dates(states)
    expected = expected_ledger()
    print("PREFLIGHT", json.dumps({
        "states": len(states), "dates": len({s["date"] for s in states}),
        "pairs": len(states) * 4 * 2, "expected_ledger": expected},
        sort_keys=True), flush=True)
    if smoke:
        states = states[:1]
        print("SMOKE one state", states[0]["state_id"], flush=True)

    before = stage_a.hash_trees(FROZEN_TREES)
    side = stage_a.import_side_effects()

    def pair_for(date):
        # Each state gets its own copies so a window built for one block cannot
        # reach the arrays used by the next block of the same day.
        base = pair_cache[date]
        return {**base, "active": base["active"].copy(),
                "reactive": base["reactive"].copy(),
                "external_price": base["external_price"].copy()}

    state_rows, pair_rows, solver_rows, repro_rows = [], [], [], []
    stress_rows, stress_solves = [], []
    reclear_rows, reclear_solves = [], []
    baseline_failures, completed_per_day = 0, {}
    stop_reason = None
    for index, state in enumerate(states, 1):
        if time.monotonic() - started > WALL_LIMIT:
            stop_reason = "WALL_CLOCK_HARD_STOP"
            break
        state_row, _, pairs, solves, aux, ctx = run_state(
            state, pair_for(state["date"]), seconds=seconds)
        state_rows.append(state_row)
        pair_rows.extend(pairs)
        solver_rows.extend(solves)
        if aux:
            repro_rows.extend(aux["repro"])
        if ctx is not None:
            rows_a, solves_a = stage_a.price_stress([ctx], seconds=seconds)
            rows_b, solves_b = stage_a.reclear([ctx], seconds=seconds)
            stress_rows.extend(rows_a)
            reclear_rows.extend(rows_b)
            stress_solves.extend(solves_a)
            reclear_solves.extend(solves_b)
        else:
            baseline_failures += 1
        day = state["date"]
        completed_per_day[day] = completed_per_day.get(day, 0) + (
            1 if ctx is not None else 0)
        print("STATE", index, state["state_id"], state["split"],
              "pairs", len(pairs),
              "valid", sum(1 for row in pairs if row["endpoints_valid"]),
              "baseline", "ok" if ctx is not None else "FAILED", flush=True)
        if baseline_failures > MAX_BASELINE_FAILURES:
            stop_reason = "BASELINE_FAILURES_GT_5"
            break
        last_of_day = (index == len(states)
                       or states[index]["date"] != day)
        if last_of_day and completed_per_day.get(day, 0) == 0:
            stop_reason = "WHOLE_DAY_MISSING"
            break

    valid_pairs = sum(1 for row in pair_rows if row["endpoints_valid"])
    if stop_reason is None and not smoke:
        if len(pair_rows) != 1008:
            stop_reason = "INCOMPLETE_PAIR_SET"
        elif valid_pairs < MIN_VALID_PAIRS:
            stop_reason = "VALID_PAIRS_BELOW_908"
    if stop_reason is None and smoke:
        stop_reason = "SMOKE"
    after = stage_a.hash_trees(FROZEN_TREES)
    frozen_unchanged = before == after
    if not frozen_unchanged:
        stop_reason = "FROZEN_HASH_CHANGED"

    actual = actual_ledger(solver_rows + stress_solves + reclear_solves)
    stop = {
        "claim": bool(stop_reason is None and frozen_unchanged
                      and not smoke),
        "reason": stop_reason or ("SMOKE" if smoke else "COMPLETED"),
        "smoke": smoke,
        "completed_states": len(state_rows),
        "attempted_states": 126,
        "written_pairs": len(pair_rows),
        "attempted_pairs": 1008,
        "valid_pairs": valid_pairs,
        "minimum_valid_pairs": MIN_VALID_PAIRS,
        "baseline_failures": baseline_failures,
        "max_baseline_failures": MAX_BASELINE_FAILURES,
        "frozen_unchanged": frozen_unchanged,
        "wall_seconds": time.monotonic() - started,
    }
    cov = coverage(pair_rows, stop)
    cov["price_stress"] = _stress_summary(stress_rows)
    cov["reclear"] = _reclear_summary(reclear_rows)
    cov["reproduction"] = {
        "rows": len(repro_rows),
        "max_abs_diff_cny": max([row["abs_diff_cny"] for row in repro_rows]
                                 or [0.0]),
        "drift_rows": sum(1 for row in repro_rows
                          if row["abs_diff_cny"] > REPRO_TOL),
    }
    cov["reproduction"].update({
        "baseline_rows": sum(1 for row in repro_rows
                             if row["quote"] == REFERENCE),
        "quote_rows": sum(1 for row in repro_rows
                          if row["quote"] != REFERENCE)})
    cov["solve_ledger"] = {
        "expected": expected, "actual": actual,
        "complete": all(
            actual[group]["total"] == expected[group]["total"]
            for group in ("bounds", "awarded_clears", "pricing", "reclear")),
    }
    cov["frozen_unchanged"] = frozen_unchanged
    cov["import_side_effects_clean"] = side["clean"]

    out_dir.mkdir(parents=True, exist_ok=True)
    _write(out_dir / "state_inventory.csv", state_rows, STATE_COLUMNS)
    _write(out_dir / "pair_bounds.csv", pair_rows, PAIR_COLUMNS)
    _write(out_dir / "price_stress.csv", stress_rows,
           ["state_id", "setting", "dispatch_consistent", "max_primal_diff",
            "max_lmp_diff_cny_mwh", "price_reading", "price_isolated",
            "status", "p2_price_transmission_max_cny",
            "p2_price_transmission_by_unit", "note"])
    _write(out_dir / "reclear.csv", reclear_rows,
           ["state_id", "setting", "reclear_status",
            "reclear_outcome_sensitive", "max_primal_diff",
            "max_lmp_diff_cny_mwh", "max_payoff_diff_cny", "note"])
    _write(out_dir / "solver_cost.csv",
           solver_rows + stress_solves + reclear_solves, SOLVER_COLUMNS)
    (out_dir / "coverage.json").write_text(
        json.dumps(cov, indent=2, sort_keys=True, default=str),
        encoding="utf-8")
    (out_dir / "frozen_hashes_before.json").write_text(
        json.dumps(before, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "frozen_hashes_after.json").write_text(
        json.dumps(after, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / "import_side_effects.json").write_text(
        json.dumps(side, indent=2, sort_keys=True), encoding="utf-8")
    git = subprocess.run(["git", "status", "--porcelain"],
                         capture_output=True, text=True)
    manifest = {
        "scope": SCOPE,
        "command": " ".join(sys.argv),
        "python": platform.python_version(),
        "tool_sha256": stage_a.sha256_file(Path(__file__).resolve()),
        "inputs": {str(CSV_PATH): CSV_SHA256, str(SPLIT_PATH): SPLIT_SHA256},
        "splits": {name: split_payload[name] for name in SPLITS},
        "thresholds": {
            "TIE_CNY": stage_a.TIE_CNY,
            "SMALL_CNY": stage_a.SMALL_CNY,
            "CERTIFIED_GAP": m9a_pp.CERTIFIED_GAP,
            "DELTA": stage_a.DELTA, "EPS": stage_a.EPS,
            "fixed_scale": 100.0,
        },
        "cap": "v2",
        "solve_ledger": {"expected": expected, "actual": actual},
        "wall_seconds": stop["wall_seconds"],
        "git_status_porcelain": git.stdout.splitlines(),
        "stop": stop,
        "gurobi": {
            "gurobipy": __import__("gurobipy").__version__,
            "gurobi": list(__import__("gurobipy").gurobi.version()),
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str),
        encoding="utf-8")
    print("COVERAGE", json.dumps(cov["all"], sort_keys=True), flush=True)
    print("STOP", json.dumps(stop, sort_keys=True), flush=True)
    if not frozen_unchanged:
        raise SystemExit("a frozen artifact changed during Stage B")
    return cov


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    if args.preflight:
        states, split_payload = load_states()
        validate_price_dates(states)
        print(json.dumps({
            "states": len(states),
            "dates": len({state["date"] for state in states}),
            "blocks": sorted({state["block"] for state in states}),
            "split_counts": dict(Counter(state["split"] for state in states)),
            "split_dates": {name: len(split_payload[name]) for name in SPLITS},
            "pairs": len(states) * len(m9a_pp.NAMES) * len(QUOTES),
            "expected_ledger": expected_ledger(),
        }, indent=2, sort_keys=True))
        return
    run(args.out_dir, seconds=args.seconds, smoke=args.smoke)


if __name__ == "__main__":
    main()
