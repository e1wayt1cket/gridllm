"""A price a payoff may use: finite, bounded, and stable under a load step.

The block-22 quotes and carried SOC are the recorded ones from
`runs/FORMAL_1e8b9f3b_seed11` episode 170, whose pricing solve returned a
1.09e6 CNY/MWh dual at a bus whose measured derivative was ~775.
"""

from types import SimpleNamespace

import numpy as np

from local_da_days import load_pair
from local_da_days_v8 import window_day_v8
from local_da_price_certification import (CERTIFICATION_VERSION,
                                          price_magnitude_bound,
                                          qualification_row)
from rl_da_env import BLOCK_SIZE, GAP_TOLERANCE, ROLL_HORIZON
from rl_da_env_v8 import clear_window_v8

STORAGE = (9, 14, 17, 27)
EP170_SOC = {"ESS9": 0.10000133801334384, "ESS14": 0.12294395633432725,
             "ESS17": 0.10634637600241749, "ESS27": 0.1437499702949186}
EP170_QUOTES = {
    "ESS9": np.array([0.0006035719998180866, 1.3351440202313825e-06,
                      0.0, 0.4]),
    "ESS14": np.array([0.0, 0.4, 0.0, 0.4]),
    "ESS17": np.array([0.0, 0.4, 0.05290307477116585,
                       0.39999839663505554]),
    "ESS27": np.array([0.0, 0.4, 0.0, 0.4]),
}


def window(block, soc, quotes):
    pair = load_pair("2021-12-24")
    t_start = block * BLOCK_SIZE
    return window_day_v8(pair, t_start, min(t_start + ROLL_HORIZON, 96),
                         soc=soc, quotes=quotes)


def test_ep170_block_22_is_refused():
    out = clear_window_v8(window(22, EP170_SOC, EP170_QUOTES),
                          gap_tolerance=GAP_TOLERANCE)
    assert out["failure"] in ("PRICE_UNQUALIFIED_MAGNITUDE",
                              "PRICE_UNQUALIFIED_STABILITY")


def test_truthful_block_certifies():
    soc = {f"ESS{b}": 0.5 for b in STORAGE}
    quotes = {f"ESS{b}": np.array([0.0, 0.4, 0.0, 0.4]) for b in STORAGE}
    out = clear_window_v8(window(0, soc, quotes),
                          gap_tolerance=GAP_TOLERANCE)
    assert out["failure"] is None
    assert out["price_qualification"] in ("SMOOTH_PASS", "SUBGRADIENT_PASS")


def test_magnitude_bound_is_derived_from_the_day():
    pair = load_pair("2021-12-24")
    day = window_day_v8(pair, 0, ROLL_HORIZON,
                        soc={f"ESS{b}": 0.5 for b in STORAGE},
                        quotes={f"ESS{b}": np.array([0.0, 0.4, 0.0, 0.4])
                                for b in STORAGE})
    bound = price_magnitude_bound(day)
    assert np.isfinite(bound) and bound > float(np.max(day.external_price_cny_mwh))


def test_qualification_row_keeps_a_failed_certificate():
    day = SimpleNamespace(periods=96, network=SimpleNamespace(slack=0),
                          storage=(SimpleNamespace(bus=9),))
    result = {"price_qualification": "MAGNITUDE_FAILED",
              "qualified_for_settlement": False, "failure": None,
              "dispatch": {"optimal": True, "solver_status": 2},
              "pricing": {"optimal": True, "solver_status": 2},
              "price_probes": [],
              "price_magnitude": {"bound_cny_mwh": 1200.2,
                                  "max_abs_cny_mwh": 1095403.22,
                                  "passed": False, "violations": []}}
    row = qualification_row("2021-12-24", day, result)
    assert row["qualified_for_settlement"] is False
    assert row["price_qualification"] == "MAGNITUDE_FAILED"
    assert row["certification"]["version"] == CERTIFICATION_VERSION
    assert row["certification"]["buses"] == [0, 9]


def _cleared():
    return {"failure": None, "dispatch": {"clearing_objective": 1.0},
            "pricing": {"optimal": True, "clearing_objective": 1.0,
                        "lmp_cny_mwh": np.zeros((4, 33))},
            "directions": {}, "idle": {}, "direction_unstable": False,
            "gap_solved": False, "price_retried": False}


def _directions_failed():
    return {"failure": "DIRECTIONS_FAILED", "dispatch": None, "pricing": None,
            "directions": None, "idle": None, "direction_unstable": False,
            "gap_solved": False, "price_retried": False}


def test_directions_failure_is_retried_at_the_certified_gap(monkeypatch):
    import rl_da_env_v8
    calls = []

    def fake_clear_window(day, *, seconds=120.0, gap_tolerance=0.0):
        calls.append(gap_tolerance)
        return _directions_failed() if gap_tolerance > 0 else _cleared()

    monkeypatch.setattr(rl_da_env_v8, "clear_window", fake_clear_window)
    monkeypatch.setattr(rl_da_env_v8, "_certify_window",
                        lambda out, day, seconds, gap: None)
    monkeypatch.setattr(rl_da_env_v8, "physical_audit",
                        lambda day, pricing: {"passed": True})
    monkeypatch.setattr(rl_da_env_v8, "ac_replay",
                        lambda day, pricing: {"passed": True})
    out = rl_da_env_v8.clear_window_v8(object(), gap_tolerance=GAP_TOLERANCE)
    assert out["failure"] is None
    assert calls == [GAP_TOLERANCE, 0.0]


def test_directions_failure_stands_when_the_certificate_repeats_it(monkeypatch):
    import rl_da_env_v8
    monkeypatch.setattr(rl_da_env_v8, "clear_window",
                        lambda day, *, seconds=120.0, gap_tolerance=0.0:
                        _directions_failed())
    monkeypatch.setattr(rl_da_env_v8, "_certify_window",
                        lambda out, day, seconds, gap: None)
    out = rl_da_env_v8.clear_window_v8(object(), gap_tolerance=GAP_TOLERANCE)
    assert out["failure"] == "DIRECTIONS_FAILED"
