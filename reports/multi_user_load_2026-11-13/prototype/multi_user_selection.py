"""Select real sources without a one-source-per-bus restriction."""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


def aggregate_sources(curves, users, assignment, *, buses=33):
    """Sum each complete source once, preserving every intraday value."""
    if set(curves) != set(assignment) or set(curves) != set(users):
        raise ValueError("Curves, users and assignments must describe the same sources")
    if len(set(users.values())) != len(users):
        raise ValueError("A user must not contribute overlapping meter sources")
    result = np.zeros((96, buses))
    for key in sorted(curves):
        curve = np.asarray(curves[key], dtype=float)
        bus = assignment[key]
        if not isinstance(bus, (int, np.integer)) or not 1 <= bus < buses:
            raise ValueError("A load source must map to a non-slack bus")
        if curve.shape != (96,) or not np.isfinite(curve).all() or (curve < 0).any():
            raise ValueError("Each load source must be a complete nonnegative day")
        result[:, bus] += curve
    return result


def assign_sources(ids, *, load_buses=32):
    """Keep each source whole while allowing multiple sources on one bus."""
    if len(set(ids)) != len(ids):
        raise ValueError("A source cannot be assigned more than once")
    if len(ids) < load_buses:
        raise ValueError("Not enough independent sources to cover all load buses")
    return {key: 1 + index % load_buses for index, key in enumerate(sorted(ids))}


def select_peak(curves, users, *, min_sources=32, target=3.715,
                lower=3.52925, upper=3.90075, seconds=20):
    """Optimize the actual coincident peak with no exact source count."""
    curves = np.asarray(curves, dtype=float)
    if curves.ndim != 2 or curves.shape[1] != len(users):
        raise ValueError("Curves must have one column per source")
    if not np.isfinite(curves).all() or (curves < 0).any():
        raise ValueError("Peak witness requires finite nonnegative source power")
    periods, n = curves.shape
    size = n + periods + 2
    peak_index, error_index = size - 2, size - 1
    matrix, lo, hi = [], [], []

    def add(row, a=-np.inf, b=np.inf):
        matrix.append(row)
        lo.append(a)
        hi.append(b)

    row = np.zeros(size)
    row[:n] = 1
    add(row, a=min_sources)
    for user in sorted(set(users)):
        row = np.zeros(size)
        row[:n] = [float(u == user) for u in users]
        add(row, b=1)
    row = np.zeros(size)
    row[n:n + periods] = 1
    add(row, 1, 1)
    for period in range(periods):
        row = np.zeros(size)
        row[:n] = curves[period]
        row[peak_index] = -1
        add(row, b=0)
        row = -row
        row[n + period] = upper
        add(row, b=upper)
    row = np.zeros(size)
    row[peak_index], row[error_index] = 1, -1
    add(row, b=target)
    row = np.zeros(size)
    row[peak_index], row[error_index] = -1, -1
    add(row, b=-target)
    low = np.zeros(size)
    low[peak_index] = lower
    high = np.r_[np.ones(n + periods), upper, np.inf]
    objective = np.zeros(size)
    objective[error_index] = 1
    result = milp(objective, integrality=np.r_[np.ones(n + periods), 0, 0],
                  bounds=Bounds(low, high),
                  constraints=LinearConstraint(csr_matrix(np.array(matrix)), lo, hi),
                  options={"time_limit": seconds, "mip_rel_gap": 0.0})
    chosen = None
    peak = None
    if result.x is not None:
        chosen = np.flatnonzero(result.x[:n] > .5)
        peak = float(curves[:, chosen].sum(axis=1).max())
        if (len(chosen) < min_sources or len({users[i] for i in chosen}) != len(chosen)
                or not lower - 1e-8 <= peak <= upper + 1e-8):
            raise ValueError("Incumbent failed independent feasibility checks")
    return chosen, {
        "status": int(result.status), "message": str(result.message),
        "proved_optimal": result.status == 0, "peak_mw": peak,
        "selected_count": None if chosen is None else len(chosen),
        "mip_gap": None if getattr(result, "mip_gap", None) is None else float(result.mip_gap),
        "time_limit_seconds": seconds, "minimum_sources": min_sources,
        "maximum_sources": None,
    }
