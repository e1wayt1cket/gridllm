# Local day-ahead v7 acceptance evidence

Evidence bundle for the v7 formal-training manifest set at candidate
`V7_candidate_006` in `reports/v2_cy_jn_2025/formal_training_v7/`. It is read by
`tools/make_pretraining_validation_v7.py`, which hashes every file it names and
turns the booleans below into `all_pass`.

Each item states what was measured, on which construction, and what it does not
establish.

## `smoke.json` — environment walk over three training days

`smoke_local_da_v7.py` walks three training days (2021-06-04, 2021-06-13,
2021-06-17) through the environment without a gradient step.

| Day | Commits cleared | Empty blocks | SOC range | Block seconds |
| --- | --- | --- | --- | --- |
| 2021-06-04 | 24/24 | 0 | 0.100–0.296 | mean 1.105 |
| 2021-06-13 | 24/24 | 0 | 0.100–0.359 | mean 1.105 |
| 2021-06-17 | 24/24 | 0 | 0.100–0.388 | mean 1.105 |

An extra episode re-walks 2021-06-04 with a shaded quote and reports a
`declared_point_deviation` of 8.9e-3, i.e. the quote box moves the award while
staying inside its declared point. `inventory_terms` is 1 on every episode: the
terminal SOC term is the settlement's inventory term, and no day-end pin is
reported.

The latency block projects one formal seed at 3.91–5.86 h (horizon 20) and
3.10–4.66 h (fallback horizon 12) from `episode_seconds` on one measured day.
That is a projection, not a bounded cost.

## `qualification_cone_tol/library_0..4.json` — 136-day measurement

`qualification/measure_qualification.py` measures every day of the frozen
library on the final construction: exact clearing, direction-conditional
pricing re-solve, price probes at four buses and both epsilon values, then
`physical_audit` and `ac_replay`.

| Item | Count |
| --- | --- |
| Days measured | 136 (90 train, 18 validation, 18 test, 10 holiday) |
| Pricing solves returning optimal | 136 |
| Pricing solves retried at the relaxed barrier tolerance | 0 |
| Label `SMOOTH_PASS` | 115 |
| Label `SUBGRADIENT_PASS` | 13 |
| Label `NONSMOOTH_OR_FAILED` | 8 |
| Qualified for settlement | 122 |

Six days carry a price label but fail settlement qualification, and every one
fails only the cone-tightness item: 2022-10-02 (holiday), 2021-12-05,
2022-11-04, 2022-12-02 (train), 2021-12-25 and 2021-12-08 (validation). Each is
declared, with its measurement, in
`tools/make_pretraining_validation_v7.py` and in
`qualification/cone_exceptions.json`. The residual being large is a property of
the barrier solution's auxiliary `current_sq` gap, not of the physical
quantities, and `ac_replay` bounds voltage and import on the same solution to
1e-9 pu. The declaration is a measured limit; it is not a proof that no day
outside it would fail.

The 8 `NONSMOOTH_OR_FAILED` days are not qualified for settlement and carry no
declaration: they are not used for a price-label claim. The 122
settle-qualified days cover the training and validation blocks used by the
protocol.

## `qualification/cone_exceptions.json` — per-day measurement of the six

Re-clears the six declared days on the same construction and records the
pricing model's cone residual, the exact model's audit, the nonlinear replay
and the objective difference between the two models. This is the file the
declaration's numbers come from.

## `audit/summary.json` — acceptance re-run on the final sources

`tools/audit_local_da_v7.py --smoke smoke.json` re-clears three training days
and produces the acceptance verdicts the validation record reads:

- acceptance_4 (block-vs-day price): criterion `sign_agreement >= 0.95` and
  `median_rel_gap <= 0.10`.
- acceptance_6 (deviation weight): `selected_weight` equals the experiment
  config's `anchor_weight` and `gradient_share <= 0.50`; the selected weight is
  0.0.
- acceptance_7 (smoke flags): the flags recorded in `smoke.json`.
- acceptance_8: feasibility counts against the data manifest and the dropped
  set.

The re-run on the final sources returns `acceptance_4 PASS`, `acceptance_6
PASS` (selected weight 0.0, gradient share 0.0), `acceptance_7 PASS`, all three
smoke days cleared with no failure, and an empty `dropped` set.

## `launcher_smoke_aborted_run.json` and `_episodes.csv` — the abort evidence

The first launcher smoke (before the pricing retry existed) aborted 1 of 2
validation days with `PRICE_SOLVE_FAILED` on 2021-11-12 block 16 and 1 of 2
training episodes with `BASELINE_INFEASIBLE` on 2021-06-13 block 21. The saved
artifacts are kept as evidence of the failure, not as a passing result. The
cause was a Gurobi status-13 stall on the continuous pricing solve at
`BarQCPConvTol=1e-8`; `local_da_clearing` now retries that solve once at 1e-7
when a barrier stopped short of its certificate while holding a point.

The re-run smoke lives in `runs/SMOKE_local_da_v7_c005/` (the directory keeps
the candidate name it was created under): `aborted_days: 0`,
`price_retried_blocks` 1 on training episode 1 and 2 on validation day
2021-11-12, best = final = round 1, `eval_history.json` and both checkpoint
bundles written.

## What this bundle does not establish

- No formal run has started; `run_formal_training.py --seed` has not been
  exercised against these manifests, because setting the readiness status is
  what this record does.
- The smoke walks three training days and two validation days, not the full
  split.
- The latency projection is one measured day.
- The cone bound (1e-5) is looser than the 1e-6 it replaced; the six declared
  days sit between the two.
- The load is 2022 metered and the price a 2025 Jiangnan curve: a cross-year
  controlled simulation, not same-period settlement.
