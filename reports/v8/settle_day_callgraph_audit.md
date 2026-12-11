# `settle_day` call graph and model-selection scope

Date: 2026-12-03. Scope: `local_da_accounting.settle_day` and everything that
feeds a selection or acceptance decision. Verdicts use the project vocabulary;
every `PASS` names the command or artifact it was read from.

## Method

- Import and call sites were read from the sources, not inferred from names:
  `from local_da_accounting import ... settle_day`, `local_da_accounting.settle_day(`,
  and the same for `counterfactual_eval.settle_day`.
- The training, validation and selection modules were scanned for any mention
  of a settlement ledger. `tests/test_settlement_callgraph.py` asserts the
  result, including the exact caller set, so a new caller fails a test.

## Callers of `local_da_accounting.settle_day`

| Caller | Input clear and its price probe | Price source | Decision impact | Anomalous price |
| --- | --- | --- | --- | --- |
| `src/run_local_da.py:main` | `clear_day(price_probes=True)` probes only `argmax(pcc_mw)` | `clearing["pricing"]["lmp_cny_mwh"]` | Writes one day's evidence `settlement.json`; manifest is tagged `research_diagnostic_only: True` | `settle_day` raises; the ledger is not written and no price is substituted |
| `src/run_historical_da.py:main` | `clear_operating_day(...)`; probes only when the `full_qbounded` case asks, and then at the peak plus band-touching buses | same | Per-case historical evidence | raises; no substitution |
| `tools/run_candidate_q050.py:main` | `price_candidate` probes the peak plus one voltage-bound period | same | Historical `candidate_q050` report; summary records `training_started: False` | raises; no substitution |
| `tests/test_local_da_market.py` | synthetic days | same | assertions | asserts the raise |

The three non-test callers are reporting entry points. None writes a
checkpoint, a best-round value, a validation row or an acceptance boolean.

## Paths that do decide, and their price source

| Decision | Module | Price source | Certification |
| --- | --- | --- | --- |
| Training reward | `rl_da_env_direct` -> `rl_da_env_v8.clear_window_v8` | `clear_window_v8` pricing | Per period at the gateway and storage buses; failure raises `EpisodeClearingError` before payoff/replay (P0-2) |
| Validation metric and best checkpoint | `train_local_da_direct.py` (`fleet_day_payoff_cny`) | `env.step` `info["payoff"]` | inherits the certified window; a failed day is charged at the round's worst cleared payoff |
| Candidate acceptance | `tools/make_pretraining_validation_v8.py` | gate checks + `reports/v8/*.json` + day qualification | **was** the v7 single-period probe; remediated below |
| Declared research KPI | `counterfactual_eval.settle_day` (legacy GridLLM whole-day SOCP) | legacy clearing | `UNCERTIFIED_KPI`; reporting only, no selection or acceptance caller |

`local_da_settlement_v8.settle_day_v8` is called from its tests only.

## Branch classification

- **Branch B** — `run_local_da.py`, `run_historical_da.py`,
  `tools/run_candidate_q050.py`: reporting evidence. They refuse an unqualified
  clearing and never substitute a price. No refactor required.
- **Branch A** — the candidate acceptance record. The v7
  `qualification_cone_tol/library_*.json` rows were produced by
  `reports/local_da_v7_2026-11-18/qualification/measure_qualification.py` with
  `clear_day(price_probes=True)`, whose probe samples one period
  (`argmax(pcc_mw)`). Its `qualified_for_settlement` entered `all_pass` through
  `no_undeclared_exception`. The v8 record inherited the same artifact in
  `inherited_qualification()`. A day whose non-peak price was unusable could
  therefore pass acceptance. **Remediated.**

## Branch A remediation

- `src/local_da_price_certification.py` gains `CERTIFICATION_VERSION`
  (`per_period_v1`) and `qualification_row(date, day, result)`. The row copies
  the certificate verbatim: a failed day keeps its failure and is never
  recorded as qualified; it records the certified version, period count, bus
  set and probe count.
- `tools/qualify_days_certified.py` measures named days with
  `certify_day` (every period, gateway and storage buses) and writes the same
  `library_<n>.json` schema the validation assembler reads.
- `tools/make_pretraining_validation_v8.py` replaces
  `inherited_qualification()` with `certified_qualification()`, which reads
  `reports/v8/qualification_certified`. Booleans: `per_period_certified`
  (artifact version is `per_period_v1`), `all_days_measured` (136 days),
  `no_undeclared_exception`, `shared_sources_identical`.
- The acceptance record now also carries a `settlement_kpi` block marking the
  reporting KPI `UNCERTIFIED_KPI` and statically asserting it enters neither
  selection nor acceptance.

Fail-closed behaviour: a missing or short artifact measures fewer days than
`EXPECTED_COUNTS` (136), so `all_days_measured` is false and `all_pass` fails.

## Verification

| Claim | Evidence |
| --- | --- |
| No selection/acceptance module references `settle_day` | `PYTHONPATH=src python -m pytest tests/test_settlement_callgraph.py -q` — 5 passed (scan of the five selection modules and the acceptance assembler) |
| The only non-test callers are the three reporting entry points | same test, exact set assertion |
| `settle_day` refuses an unqualified clearing | same test |
| An artifact with one labelled-but-unsettled day, a missing artifact, or a legacy version cannot pass acceptance | same test, `certified_qualification()` booleans |
| A failed certificate stays failed in the acceptance row | `tests/test_price_certification_v8.py::test_qualification_row_keeps_a_failed_certificate` |
| Existing v7/v8 behaviour unchanged | `PYTHONPATH=src python -m pytest tests/test_local_da_market.py tests/test_rl_da_env_v8.py tests/test_local_da_env_v7_probe.py tests/test_smoke_local_da_v7.py tests/test_formal_training_v8.py tests/test_rl_da_env_direct.py tests/test_rl_da_direct.py tests/test_frozen_guard.py -q` — 117 passed |

## NOT_TESTED and residual risks

- The per-period artifact for the 136 library days is not complete. A day
  measured alone takes 4m37s (480 probes, `2021-06-04`); six concurrent
  processes take about 8 min per day each and the host stopped them for low
  memory after 24 days. Those 24 days show the hole is real: 6 are
  unqualified, and the v7 record admitted 3 of them as settlement-qualified
  (`2021-09-18` and `2022-06-03` in the training block, `2021-12-04` in
  validation); `2022-10-02` passes the price certificate and fails the
  physical audit, and `2021-07-21`/`2022-11-04` were rejected by v7 too.
  The candidate acceptance record fails closed until the full set is
  measured; see `reports/v8/candidate004_freeze_report.md`.
- The certificate covers the gateway and the four storage buses, the set the
  training reward path certifies and the buses the fleet payoff settles
  against. The ledger's consumer and renewable lines are accounting closure;
  load-bus prices behind the consumer aggregate are not individually
  certified.
- `counterfactual_eval.settle_day` is the legacy GridLLM market, not the v8
  clearing. It is labelled `UNCERTIFIED_KPI`; no measured claim ties it to the
  certified v8 ledger.
- The historical `candidate_q050` evidence is not regenerated; its price probe
  stays the peak-plus-one-period form and its report is read-only evidence.
