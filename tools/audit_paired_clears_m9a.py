"""Audit the strict pairing behind the v8 quote differentials (M9-A).

The Phase 4b critic diagnostic summed 1134 clears but persisted only aggregates.
This tool regenerates the identical probe -- 18 recorded days (12 fit / 2 select
/ 4 holdout) x the seven recorded blocks, one base arm at all-375 plus four
agents x two off-reference quotes 325/484 -- and records, per clear, the proof
that the counterfactual shares the base's market state and every other agent's
action up to the one probed leg. It then classifies each cleared differential
against the 375 reference and writes the distribution the differential critic
(M9-B) will be built on.

The probe design, quotes and constants are imported from
`tools/diagnose_critic_quotes_v8.py` so this audit cannot diverge from the run
it audits. The heavy clearing imports are lazy so the pure helpers are testable
without Gurobi.

Run: PYTHONPATH=src python tools/audit_paired_clears_m9a.py --out-dir reports/v8/m9a
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Mirror the diagnostic; `main` asserts these against the imported values.
QUOTES = (325.0, 375.0, 484.0)
PAIRS = ((325.0, 375.0), (375.0, 484.0), (325.0, 484.0))
FLOOR = 0.10          # frozen hinge floor, reward-scaled units (= 10 CNY)
SCALE = 100.0         # frozen reward scale
TOLERANCE = 1e-3      # reward-scaled tie band (= 0.1 CNY)
# The task text's literal "0.10 yuan" cut, expressed in reward-scaled units.
SECONDARY_FLOOR = 0.10 / SCALE
DEFAULT_REFERENCE = Path(
    "reports/v8/critic_diagnostic/critic_quote_order_v8.json")
DEFAULT_OUT = Path("reports/v8/m9a")


# -- pure helpers (no Gurobi, no torch) -------------------------------------


def classify(delta, floor: float = FLOOR, tolerance: float = TOLERANCE) -> str:
    """One signed cleared differential into the five audit classes."""
    if delta is None:
        return "MISSING"
    delta = float(delta)
    if abs(delta) <= tolerance:
        return "EXACT_ZERO"
    if delta >= floor:
        return "MATERIAL_POSITIVE"
    if delta <= -floor:
        return "MATERIAL_NEGATIVE"
    return "SMALL_POSITIVE" if delta > 0 else "SMALL_NEGATIVE"


def pair_deltas(targets: dict) -> dict:
    """The three signed quote-pair gaps, `target[hi] - target[lo]`.

    Mirrors `pair_metrics` in the diagnostic. `target(375)` must be zero.
    """
    if targets.get(375.0) is not None and abs(float(targets[375.0])) > 1e-12:
        raise ValueError("target(375) is not zero")
    out = {}
    for lo, hi in PAIRS:
        a, b = targets.get(lo), targets.get(hi)
        out[(lo, hi)] = None if a is None or b is None else float(b) - float(a)
    return out


def diff_paths(a, b, path: str = "") -> list[str]:
    """Every nested path where two config values differ.

    Handles dataclasses, dicts, tuples/lists, numpy arrays and scalars. The
    base and a paired counterfactual must differ on exactly one path.
    """
    out: list[str] = []
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        same = (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.shape == b.shape and np.array_equal(a, b))
        if not same:
            out.append(path or "<root>")
        return out
    if hasattr(a, "__dataclass_fields__") and hasattr(b, "__dataclass_fields__"):
        for name in a.__dataclass_fields__:
            out += diff_paths(getattr(a, name), getattr(b, name),
                              f"{path}.{name}" if path else name)
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            out.append(path or "<root>")
            return out
        for key in a:
            out += diff_paths(a[key], b[key],
                              f"{path}.{key}" if path else str(key))
        return out
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            out.append(path or "<root>")
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            out += diff_paths(x, y,
                              f"{path}[{i}]" if path else f"[{i}]")
        return out
    if not bool(a == b):
        out.append(path or "<root>")
    return out


def aggregate(rows: list[dict], predicate, label) -> dict:
    """Count rows passing `predicate` by `label(row)`."""
    return dict(Counter(label(r) for r in rows if predicate(r)))


# -- lazy heavy imports ------------------------------------------------------


def _probe():
    import diagnose_critic_quotes_v8 as probe
    return probe


def settled_verbose(pair, block, soc, quotes, *, seconds):
    """Clear one arm and keep the built day and result for the pairing proof."""
    from local_da_days_v8 import window_day_v8
    from rl_da_env import (BLOCK_SIZE, GAP_TOLERANCE, ROLL_HORIZON,
                           block_payoffs)
    from rl_da_env_v8 import clear_window_v8

    t_start = block * BLOCK_SIZE
    n_commit = min(BLOCK_SIZE, 96 - t_start)
    t_end = min(t_start + ROLL_HORIZON, 96)
    try:
        day = window_day_v8(pair, t_start, t_end, soc=soc, quotes=quotes)
        result = clear_window_v8(day, seconds=seconds,
                                 gap_tolerance=GAP_TOLERANCE)
    except Exception as exc:  # a build/solve error is evidence, not a crash
        return {"day": None, "result": None, "payoffs": None,
                "error": f"{type(exc).__name__}: {exc}"}
    if result["failure"] is not None:
        return {"day": day, "result": result, "payoffs": None,
                "error": result["failure"]}
    payoffs = block_payoffs(day, result["dispatch"],
                            result["pricing"]["lmp_cny_mwh"], n_commit)
    return {"day": day, "result": result,
            "payoffs": {nm: float(row["economic_payoff_cny"])
                        for nm, row in payoffs.items()},
            "error": None}


def settle_retry(pair, block, soc, quotes, *, seconds, attempts: int = 2):
    """Retry once at the identical state; never substitute another state."""
    got = None
    for n in range(1, attempts + 1):
        got = settled_verbose(pair, block, soc, quotes, seconds=seconds)
        got["attempts"] = n
        if got["error"] is None:
            return got
    return got


def _solver_fields(result) -> dict:
    result = result or {}
    dispatch = result.get("dispatch") or {}
    return {
        "gap_solved": bool(result.get("gap_solved", False)),
        "optimality_gap": dispatch.get("optimality_gap"),
        "price_status": result.get("price_status"),
        "direction_unstable": bool(result.get("direction_unstable", False)),
        "price_accepted_suboptimal": bool(
            result.get("price_accepted_suboptimal", False)),
    }


def _row(pair, split, state, name, quote, base, got, payoff, target, *,
         reused, paths, paired, obs_flat):
    soc = state["soc"]
    solver = _solver_fields(got.get("result"))
    row = {
        "date": pair["load_date"],
        "price_date": pair["price_date"],
        "split": split,
        "block": state["block"],
        "state_id": f"{pair['load_date']}|{state['block']}",
        "month": pair["load_date"][:7],
        "agent": name,
        "quote": float(quote),
        "reused_base": bool(reused),
        "base_payoff_cny": (base["payoffs"][name]
                            if base["payoffs"] is not None else None),
        "payoff_cny": payoff,
        "target": target,
        "paired_ok": bool(paired),
        "state_identical": bool(paired),
        "others_identical": bool(paired),
        "accounting_ok": (payoff is not None
                          and base["payoffs"] is not None),
        "diff_paths": ";".join(paths),
        "attempts": got.get("attempts", 1),
        "failure": got.get("error") or "",
        "soc_ESS9": float(soc.get("ESS9", float("nan"))),
        "soc_ESS14": float(soc.get("ESS14", float("nan"))),
        "soc_ESS17": float(soc.get("ESS17", float("nan"))),
        "soc_ESS27": float(soc.get("ESS27", float("nan"))),
        "obs": obs_flat,  # kept in-memory for the npz, not the CSV
    }
    row.update(solver)
    return row


def collect_day_verbose(pair, blocks, *, seconds, split):
    """One day's paired clears with the pairing proof on every counterfactual."""
    probe = _probe()
    states, names = probe.walk_states(pair, blocks, seconds=seconds)
    rows, failures, clears = [], [], 0
    for state in states:
        block = state["block"]
        soc = state["soc"]
        base = settle_retry(pair, block, soc,
                            {nm: probe.REFERENCE.copy() for nm in names},
                            seconds=seconds)
        clears += 1
        if base["error"] is not None:
            failures.append({"state": f"{pair['load_date']}|{block}",
                             "arm": "base", "error": base["error"]})
            continue
        base_day = base["day"]
        obs_flat = np.concatenate([state["obs"][nm] for nm in names])
        for i, name in enumerate(names):
            targets, qrows = {}, {}
            for q in QUOTES:
                vector = probe.joint_action(i, q, len(names))
                reused = q == probe.REFERENCE[2]
                if reused:
                    got = base
                    payoff = base["payoffs"][name]
                    paths = []
                else:
                    quotes = {nm: vector[4 * j:4 * j + 4]
                              for j, nm in enumerate(names)}
                    got = settle_retry(pair, block, soc, quotes,
                                       seconds=seconds)
                    clears += 1
                    if got["error"] is not None:
                        failures.append({
                            "state": f"{pair['load_date']}|{block}",
                            "agent": name, "quote": q,
                            "error": got["error"]})
                        targets[q] = None
                        qrows[q] = _row(pair, split, state, name, q, base,
                                        got, None, None, reused=False,
                                        paths=["<clear failed>"], paired=False,
                                        obs_flat=obs_flat)
                        continue
                    payoff = got["payoffs"][name]
                    paths = diff_paths(base_day, got["day"])
                targets[q] = ((payoff - base["payoffs"][name]) / SCALE
                              if payoff is not None else None)
                expected = f"bids.{name}.discharge_price_cny_mwh"
                paired = reused or paths == [expected]
                qrows[q] = _row(pair, split, state, name, q, base, got,
                                payoff, targets[q], reused=reused,
                                paths=paths, paired=paired, obs_flat=obs_flat)
            gaps = pair_deltas(targets)
            for q, row in qrows.items():
                row.update(_gap_columns(row["target"], gaps))
                rows.append(row)
    return {"date": pair["load_date"], "price_date": pair["price_date"],
            "split": split, "names": names, "rows": rows, "clears": clears,
            "failures": failures}


def _gap_columns(target, gaps) -> dict:
    def cols(prefix, value):
        return {f"{prefix}_primary": classify(value, FLOOR, TOLERANCE),
                f"{prefix}_secondary": classify(value, SECONDARY_FLOOR,
                                                TOLERANCE)}
    out = {"gap_325_375": gaps[(325.0, 375.0)],
           "gap_375_484": gaps[(375.0, 484.0)],
           "gap_325_484": gaps[(325.0, 484.0)]}
    out.update(cols("class_target", target))
    for lo, hi in PAIRS:
        out.update(cols(f"class_{lo:g}_{hi:g}", gaps[(lo, hi)]))
    return out


# -- orchestration -----------------------------------------------------------


def resolve_split(recorded: dict):
    """Recompute the recorded split from the 90-date pool; never hardcode it."""
    probe = _probe()
    from local_da_audit import SCREEN
    from local_da_days import train_pairs

    dates = [row["load_date"] for row in train_pairs(SCREEN)[0]]
    fit, select, holdout = probe.split_days(dates, 12, 2, 4, seed=123)
    got = {"fit": fit, "select": select, "holdout": holdout}
    if got != recorded:
        raise SystemExit(
            "recomputed split does not match the recorded diagnostic split\n"
            f"recomputed={got}\nrecorded={recorded}")
    return got, dates


def _split_of(date: str, split: dict) -> str:
    for name, days in split.items():
        if date in days:
            return name
    raise ValueError(f"{date} is not in the resolved split")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _version_stamps() -> dict:
    info = {"python": platform.python_version(), "numpy": np.__version__}
    for name, probe in [("gurobipy", "gurobipy"), ("pandapower", "pandapower"),
                        ("torch", "torch")]:
        try:
            module = __import__(probe)
            if name == "gurobipy":
                info[name] = {".".join(map(str, module.gurobi.version())),
                              module.__version__}
            else:
                info[name] = module.__version__
        except Exception as exc:  # a missing stamp is recorded, not fatal
            info[name] = f"unavailable: {type(exc).__name__}: {exc}"
    try:
        info["git_head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=True).stdout.strip()
        info["git_status"] = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True,
            check=True).stdout.splitlines()
    except Exception as exc:
        info["git_head"] = f"unavailable: {exc}"
    return info


DRIVING_SOURCES = [
    "src/rl_da_env.py", "src/rl_da_env_v8.py", "src/local_da_clearing.py",
    "src/local_da_days.py", "src/local_da_days_v8.py",
    "src/local_da_settlement_v8.py", "src/local_da_contracts.py",
    "src/rl_spec_v8.py", "src/rl_spec_v7.py", "src/grid.py",
    "tools/diagnose_critic_quotes_v8.py", "tools/audit_paired_clears_m9a.py",
]


def _source_hashes(root: Path) -> dict:
    return {path: _sha256(root / path) for path in DRIVING_SOURCES
            if (root / path).exists()}


CSV_COLUMNS = [
    "date", "price_date", "split", "block", "state_id", "month", "agent",
    "quote", "reused_base", "base_payoff_cny", "payoff_cny", "target",
    "gap_325_375", "gap_375_484", "gap_325_484",
    "class_target_primary", "class_target_secondary",
    "class_325_375_primary", "class_375_484_primary", "class_325_484_primary",
    "class_325_375_secondary", "class_375_484_secondary",
    "class_325_484_secondary",
    "paired_ok", "state_identical", "others_identical", "accounting_ok",
    "diff_paths", "gap_solved", "optimality_gap", "price_status",
    "direction_unstable", "price_accepted_suboptimal", "attempts", "failure",
    "soc_ESS9", "soc_ESS14", "soc_ESS17", "soc_ESS27",
]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS,
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in CSV_COLUMNS})


def write_dataset(path: Path, rows: list[dict]) -> dict:
    kept = [r for r in rows if r["target"] is not None]
    names = sorted({r["agent"] for r in kept})
    dates = sorted({r["date"] for r in kept})
    splits = sorted({r["split"] for r in kept})
    states = sorted({r["state_id"] for r in kept})
    probe = _probe()
    obs = np.stack([np.asarray(r["obs"], dtype=float) for r in kept])
    act = np.stack([np.asarray(
        probe.joint_action(names.index(r["agent"]), r["quote"], len(names)),
        dtype=float) for r in kept])
    payload = {
        "obs": obs,
        "act": act,
        "target": np.asarray([r["target"] for r in kept], dtype=float),
        "names": np.asarray(names, dtype="<U16"),
        "dates": np.asarray(dates, dtype="<U16"),
        "splits": np.asarray(splits, dtype="<U16"),
        "states": np.asarray(states, dtype="<U32"),
        "agent_index": np.asarray([names.index(r["agent"]) for r in kept],
                                  dtype=np.int64),
        "date_index": np.asarray([dates.index(r["date"]) for r in kept],
                                 dtype=np.int64),
        "split_index": np.asarray([splits.index(r["split"]) for r in kept],
                                  dtype=np.int64),
        "state_index": np.asarray([states.index(r["state_id"])
                                   for r in kept], dtype=np.int64),
        "block": np.asarray([r["block"] for r in kept], dtype=np.int64),
        "quote": np.asarray([r["quote"] for r in kept], dtype=float),
        "reused_base": np.asarray([r["reused_base"] for r in kept],
                                  dtype=bool),
    }
    np.savez(path, **payload)
    return {"rows": len(kept), "obs_shape": list(obs.shape),
            "act_shape": list(act.shape), "names": names,
            "obs_dim": int(obs.shape[1]),
            "act_dim": int(act.shape[1] // max(len(names), 1))}


def ess14_reversal(rows: list[dict]) -> dict:
    from rl_da_env import GAP_TOLERANCE  # noqa: F401  (documented in output)
    ess = [r for r in rows if r["agent"] == "ESS14"]
    by_state = {}
    for row in ess:
        key = (row["date"], row["block"], row["split"])
        by_state.setdefault(key, {})[row["quote"]] = row
    states = []
    for (date, block, split), quotes in sorted(by_state.items()):
        pivot = quotes.get(375.0) or next(iter(quotes.values()))
        gap = pivot.get("gap_325_375")
        if gap is None:
            continue
        states.append({
            "date": date, "block": block, "split": split,
            "target_325": quotes.get(325.0, {}).get("target"),
            "target_375": quotes.get(375.0, {}).get("target"),
            "target_484": quotes.get(484.0, {}).get("target"),
            "gap_325_375": gap,
            "class_primary": classify(gap, FLOOR, TOLERANCE),
            "sign": 0 if abs(gap) <= TOLERANCE else int(np.sign(gap)),
            "usable": bool(abs(gap) > TOLERANCE),
            "material": bool(abs(gap) >= FLOOR),
            "gap_solved": pivot.get("gap_solved"),
            "price_status": pivot.get("price_status"),
        })
    holdout = [s for s in states if s["split"] == "holdout" and s["usable"]]
    signs = sorted({s["sign"] for s in holdout})
    return {
        "agent": "ESS14", "pair": "325_vs_375",
        "note": "gap = target(375) - target(325); positive means 375 pays more",
        "states": states,
        "holdout_usable": len(holdout),
        "holdout_sign_set": signs,
        "holdout_sign_consistent": len(signs) <= 1,
        "seed124_inversion": "NOT_TESTED: verifying the critic inversion needs "
                             "a refit (M9-B)",
    }


def signal_aggregates(rows: list[dict]) -> dict:
    """The diagnostic's holdout signal table, recomputed from the paired rows.

    One row per (state, agent): the 375 row carries all three pair gaps, so
    filtering to it counts each state once instead of once per quote.
    """
    hold = [r for r in rows
            if r["split"] == "holdout" and r["quote"] == 375.0]
    out = {}
    for lo, hi in PAIRS:
        gaps = []
        for row in hold:
            value = row.get(f"gap_{lo:g}_{hi:g}")
            if value is not None:
                gaps.append(value)
        gaps = np.asarray(gaps, dtype=float)
        out[f"{lo:g}_vs_{hi:g}"] = {
            "n": int(gaps.size),
            "median_abs": float(np.median(np.abs(gaps))) if gaps.size else None,
            "p90_abs": float(np.quantile(np.abs(gaps), 0.9)) if gaps.size else None,
            "max_abs": float(np.max(np.abs(gaps))) if gaps.size else None,
            "above_floor_fraction": (float(np.mean(np.abs(gaps) >= FLOOR))
                                     if gaps.size else None),
        }
    return out


def _reproduction_from_raw(raw_days, recorded, split, resolved_dates) -> dict:
    clears = sum(d["clears"] for d in raw_days)
    failures = [f for d in raw_days for f in d["failures"]]
    regenerated = {
        "states": len({r["state_id"] for d in raw_days for r in d["rows"]}),
        "clears": clears,
        "failed_days": {d["date"]: d["failures"] for d in raw_days
                        if not d["rows"]},
        "failures": failures,
    }
    drift = {}
    for key, value in signal_aggregates(
            [r for d in raw_days for r in d["rows"]]).items():
        want = recorded.get("signal", {}).get(key, {})
        drift[key] = {field: [value.get(field), want.get(field)]
                      for field in ("n", "median_abs", "p90_abs", "max_abs",
                                    "above_floor_fraction")}
    counts_ok = (regenerated["states"] == recorded["states"]
                 and regenerated["clears"] == recorded["clears"]
                 and not regenerated["failed_days"])
    return {"regenerated": regenerated,
            "recorded": {"states": recorded["states"],
                         "clears": recorded["clears"],
                         "failed_days": recorded["failed_days"]},
            "counts_match": bool(counts_ok),
            "signal_drift": drift,
            "paired_rows": sum(len(d["rows"]) for d in raw_days),
            "failures": failures}


def summarize(raw_days, recorded, split, resolved_dates) -> dict:
    rows = [r for d in raw_days for r in d["rows"]]
    pairing = {
        "paired_rows": sum(1 for r in rows if r["paired_ok"]),
        "unpaired_rows": sum(1 for r in rows if not r["paired_ok"]),
        "state_identical": sum(1 for r in rows if r["state_identical"]),
        "others_identical": sum(1 for r in rows if r["others_identical"]),
        "accounting_ok": sum(1 for r in rows if r["accounting_ok"]),
        "missing_targets": sum(1 for r in rows if r["target"] is None),
        "unpaired": [{"date": r["date"], "block": r["block"],
                      "agent": r["agent"], "quote": r["quote"],
                      "paths": r["diff_paths"]}
                     for r in rows if not r["paired_ok"]],
    }
    target_rows = [r for r in rows if r["quote"] in (325.0, 484.0)]
    pair_rows = [r for r in rows if r["quote"] == 375.0]

    def dist(items, label):
        return dict(Counter(label(r) for r in items))

    def nested(items, outer, inner):
        out = {}
        for row in items:
            out.setdefault(row[outer], Counter())[inner(row)] += 1
        return {k: dict(v) for k, v in sorted(out.items())}

    summary = {
        "scope": "M9-A paired dataset audit; 18 recorded days x 7 blocks",
        "split": split,
        "resolved_dates": resolved_dates,
        "constants": {"quotes": list(QUOTES), "pairs": [list(p) for p in PAIRS],
                      "floor_reward": FLOOR, "scale": SCALE,
                      "tolerance_reward": TOLERANCE,
                      "secondary_floor_reward": SECONDARY_FLOOR},
        "pairing": pairing,
        "reproduction": _reproduction_from_raw(raw_days, recorded, split,
                                               resolved_dates),
        "target_distribution": {
            "primary": dist(target_rows, lambda r: r["class_target_primary"]),
            "secondary": dist(target_rows,
                              lambda r: r["class_target_secondary"]),
            "by_agent_primary": nested(
                target_rows, "agent", lambda r: r["class_target_primary"]),
            "by_month_primary": nested(
                target_rows, "month", lambda r: r["class_target_primary"]),
            "by_split_primary": nested(
                target_rows, "split", lambda r: r["class_target_primary"]),
        },
        "pair_distribution": {},
        "ess14_reversal": ess14_reversal(rows),
    }
    for lo, hi in PAIRS:
        key = f"class_{lo:g}_{hi:g}_primary"
        summary["pair_distribution"][f"{lo:g}_vs_{hi:g}"] = {
            "primary": dist(pair_rows, lambda r, k=key: r[k]),
            "by_agent_primary": nested(
                pair_rows, "agent", lambda r, k=key: r[k]),
            "by_block_primary": nested(
                pair_rows, "block", lambda r, k=key: r[k]),
            "by_month_primary": nested(
                pair_rows, "month", lambda r, k=key: r[k]),
        }
    return summary


def date_split_report(split, resolved_dates) -> dict:
    from local_da_days import LIBRARY

    library = json.loads((LIBRARY / "split.json").read_text(encoding="utf-8"))
    members = {block: [entry.split("|")[0] for entry in rows]
               for block, rows in library["pairs"].items()}
    all_days = [d for days in split.values() for d in days]
    report = {
        "fit": split["fit"], "select": split["select"],
        "holdout": split["holdout"],
        "sha256_sorted": {name: hashlib.sha256(
            "\n".join(sorted(days)).encode()).hexdigest()
            for name, days in split.items()},
        "disjoint": all(
            not (set(split[a]) & set(split[b]))
            for i, a in enumerate(split) for b in list(split)[i + 1:]),
        "all_in_train_block": all(d in members.get("train", [])
                                  for d in all_days),
        "outside_validation": not (set(all_days)
                                   & set(members.get("validation", []))),
        "outside_test": not (set(all_days) & set(members.get("test", []))),
        "outside_holiday": not (set(all_days)
                                & set(members.get("holiday", []))),
        "pool_dates": len(resolved_dates),
    }
    return report


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str),
                    encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--smoke", action="store_true",
                        help="one fit day x block 2 into <out-dir>/smoke")
    args = parser.parse_args()

    probe = _probe()
    assert (QUOTES, PAIRS, FLOOR, SCALE, TOLERANCE) == (
        tuple(probe.QUOTES), tuple(probe.PAIRS), probe.FLOOR, probe.SCALE,
        probe.TOLERANCE), "mirrored constants diverge from the diagnostic"
    import torch
    torch.set_num_threads(1)

    recorded = json.loads(args.reference.read_text(encoding="utf-8"))
    split, pool = resolve_split(recorded["dates"])
    blocks = [2] if args.smoke else list(recorded["blocks"])
    dates = [split["fit"][0]] if args.smoke else (
        split["fit"] + split["select"] + split["holdout"])

    from local_da_days import load_pair

    raw_days = []
    for date in dates:
        pair = load_pair(date)
        day = collect_day_verbose(pair, blocks, seconds=args.seconds,
                                  split=_split_of(date, split))
        raw_days.append(day)
        print(f"{date} {day['split']}: rows={len(day['rows'])} "
              f"clears={day['clears']} failures={len(day['failures'])}",
              flush=True)

    out_dir = args.out_dir if not args.smoke else args.out_dir / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [r for d in raw_days for r in d["rows"]]
    write_csv(out_dir / "paired_clears.csv", rows)
    dataset = write_dataset(out_dir / "paired_dataset.npz", rows)
    summary = summarize(raw_days, recorded, split, pool)
    write_json(out_dir / "m9a_summary.json", summary)
    write_json(out_dir / "ess14_reversal.json", summary["ess14_reversal"])
    write_json(out_dir / "date_split.json",
               date_split_report(split, pool))
    manifest = {
        "dataset": dataset,
        "constants": summary["constants"],
        "split": split,
        "versions": _version_stamps(),
        "source_sha256": _source_hashes(Path.cwd()),
        "files_sha256": {
            name: _sha256(out_dir / name)
            for name in ("paired_clears.csv", "paired_dataset.npz",
                         "m9a_summary.json", "ess14_reversal.json",
                         "date_split.json")
            if (out_dir / name).exists()},
    }
    write_json(out_dir / "paired_dataset_manifest.json", manifest)
    print(json.dumps({"pairing": summary["pairing"],
                      "reproduction_counts":
                      summary["reproduction"]["regenerated"],
                      "counts_match":
                      summary["reproduction"]["counts_match"]}, indent=2))
    return 0 if (summary["pairing"]["unpaired_rows"] == 0
                 and summary["pairing"]["missing_targets"] == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())
