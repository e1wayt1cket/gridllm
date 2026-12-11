# Price credibility and audit remediation, 2026-12-03

Scope: the three open items from the Seed 11 diagnosis (price certification,
`DIRECTIONS_FAILED`, the v8 audit). Evidence is a command or an artifact path
per verdict; anything not measured is named under `NOT_TESTED`.

No source file listed in `V8_candidate_003` may be edited to make a check pass.
The edits below change the pinned sources by design, so the gate now refuses
the old candidate: `PYTHONPATH=src python src/run_formal_training_v8.py --check`
reports `code_sources_match: false`, `code_tests_match: false`, `status: NO_GO`.
A new candidate and re-freeze are required before any launch.

## P0-2 — price certification

`src/local_da_price_certification.py` adds two gates over a cleared window:

- a magnitude bound from the model's own declared prices
  (`2 * max(external max + emergency premium, generator offers, discharge +
  degradation)`), and
- a one-scale (`1e-4` MW) two-sided demand probe at the gateway and the four
  storage buses, over every committed period.

`clear_window_v8` re-prices the award, certifies the committed periods, and
returns `PRICE_UNQUALIFIED_MAGNITUDE` or `PRICE_UNQUALIFIED_STABILITY`. The
environment raises `EpisodeClearingError` on that code before any payoff or
replay write, so a failed price cannot settle or train. Nothing is clipped;
a leg is never forced to zero.

Evidence:

- `python -m pytest tests/test_price_certification_v8.py -v` — 5 passed.
- Episode 170 block 22 (`2021-12-24`, recorded SOC and quotes):
  `failure=PRICE_UNQUALIFIED_MAGNITUDE`, `bound=1200.2`,
  `max_abs=1095403.22` at period 0 on buses 9/14/17/27.
- A truthful block clears with `qualification=SMOOTH_PASS`.
- Cost: a normal block end to end took 4.76 s with 20 probes, against a
  block solve that dominates that time.

Risk: the magnitude bound is a project bound, not a rule. It is derived from
the day's declared prices, so it moves with the quote band; it is deliberately
generous (`2x`) but a stressed day outside the sampled set was not tested.

## P0-3 — `DIRECTIONS_FAILED`

Seed 11 recorded 11 `DIRECTIONS_FAILED`, 11 `CLEAR_INFEASIBLE` and 16
`CLEAR_UNPROVEN` aborts in `runs/FORMAL_1e8b9f3b_seed11/episodes.csv`
(the new audit reports the histogram).

The exact quote and SOC state of each failing block is not in the run
artifacts (the per-block diagnostics cover cleared episodes only), so the event
was searched for instead. Over the 11 failing day/block pairs, with random
reachable quotes, varying `IntFeasTol`, tiny declared quantities and
actor-distribution draws (1,300+ solves), the worst charge/discharge overlap
was **7.29e-8**, below the 1e-6 `choose_directions` threshold; every reported
binary was exactly 0 or 1 on the certified solve. The largest sample sat at a
0.9% relaxed optimality gap.

Reading: the threshold can be crossed by a relaxed-gap incumbent whose rounded
binary leaves a leg a few e-6 above zero; it is not evidence of a physical
simultaneous charge and discharge produced by an exact solve. Handling:

- `DIRECTIONS_FAILED` remains an independent failure code;
- on the training path (`gap_tolerance > 0`), the window is re-solved once at
  the certified gap; if that solve succeeds the award is used, otherwise the
  original code stands;
- legs are never zeroed by hand.

Evidence: `python -m pytest tests/test_price_certification_v8.py` covers both
the recovering retry and the standing failure.

`NOT_TESTED`: reproduction of the exact >1e-6 event. The specific quote/SOC
state is unrecoverable from the artifacts, so the retry's recovery rate on the
11 recorded aborts is not measured. The 7.29e-8 bound is the largest value
among sampled states, not a certificate over the state space.

## P0-4 — v8 audit

`src/audit_run.py` now selects the protocol directory from the manifest's
`protocol` field, reads the v8 budget from `formal_training_config.yaml`, and
reports three ledgers separately: configured budget, completed episodes, and
effective block steps from the final checkpoint's `counters.json`. Abort loss
is `episodes * 24 - effective`, and aborts are counted by code from
`episodes.csv`. Missing health fields are `NOT_TESTED`; a free terminal SOC is
reported as the protocol's rule rather than an expected pin. The protocol
verdict and the execution verdict are separate, and an effective-floor
shortfall gets `NO_GO_EXECUTION_SHORTFALL`.

Evidence:

- `PYTHONPATH=src python src/audit_run.py --run-dir runs/FORMAL_1e8b9f3b_seed11`
  reports `protocol_verdict: PASS`, `execution_verdict: FAIL`,
  `verdict: NO_GO_EXECUTION_SHORTFALL`, `episodes_completed: 900`,
  `block_steps_nominal: 21600`, `block_steps_effective: 21027`,
  `abort_loss_block_steps: 573`, `aborted_days: 38`,
  `abort_reasons: {CLEAR_UNPROVEN: 16, DIRECTIONS_FAILED: 11,
  CLEAR_INFEASIBLE: 11}`.
- The legacy path is unchanged in substance:
  `python src/audit_run.py --run-dir runs/FORMAL_7834d0aa_seed11` returns
  `PASS` with 10 rounds, 530 episodes, 12720 block steps.
- `scripts/finalize_run.ps1` accepts the local-DA `stopped` stamp as a
  termination record.

## Not done

- The new candidate's manifests (`V8_candidate_004`, `04c00186`) are generated
  and pin the remediation, but the set is **not finalised**: `--finalize` is
  one-shot and the per-period certificate is incomplete, so the acceptance
  record cannot be assembled and the launcher refuses. See
  `reports/v8/candidate004_freeze_report.md`.
- The settlement KPI path is audited in
  `reports/v8/settle_day_callgraph_audit.md`. The three `settle_day` callers
  are reporting entry points; the candidate acceptance record was the one
  Branch A caller and now reads a per-period certificate
  (`tools/qualify_days_certified.py`). The 136-day artifact is **not**
  complete: 24 days were measured before the host stopped the measurement for
  low memory, and 6 of those 24 are unqualified while the v7 record admitted 3
  of them as settlement-qualified. The candidate stays unfinalized; see
  `reports/v8/candidate004_freeze_report.md`.
- The small real-market regression ran on 2026-12-03; no criterion failed
  (`reports/v8/P1_real_market_regression.md`).
- Seed 11 is not resumed, is not replayed from its buffer, and its final
  checkpoint is not used for policy evaluation.
