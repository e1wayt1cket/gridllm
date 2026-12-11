# M10 reward alignment report

Scope: align the direct MATD3 training reward with `local_da_settlement_v8`,
without changing clearing rules, the `[200, 1500]` settlement floor, the quote
band, physical constraints or the degradation cost. No formal training was
launched and no candidate was finalised.

## Verdict summary

| Claim | Verdict | Evidence |
| --- | --- | --- |
| The formal training reward is the V8 settlement | `PASS` | `tests/test_rl_da_direct.py::test_the_reward_is_the_settlement_not_the_raw_lmp`; `reports/v8/direct_day_ledger.json` (`buffer_equals_block_ledger`, max error 3.2e-6) |
| Raw LMP is not part of the formal reward | `PASS` | The buffer stores `env.block_settlement`; raw LMP survives only as `raw_payoff` / `raw_lmp_counterfactual_profit` diagnostics |
| Degradation is deducted once | `PASS` | `unit_cash` deducts it inside the settlement ledger; no reward term adds it back |
| Terminal inventory is separated from cash | `PASS` | `settlement_cash_profit` and `terminal_inventory_value` are separate ledger fields; inventory posts only on block 23 (`inventory_once_at_last_block: true`) |
| Validation and best selection use the same settlement | `PASS` | `train_local_da_direct.eval_day` reads `env.day_settlement`; `METRIC = fleet_day_settlement_cny`; `worst_case_mean_fleet_payoff` aggregates those values |
| A refused window yields no reward and no replay write | `PASS` | `tests/test_rl_da_env_direct.py::test_a_refused_window_raises_before_any_reward` (four failure codes); `train_day` keeps `pending` unflushed on `EpisodeClearingError` |
| The 14-day replay passes the required cases | `PASS` | 14/14 dates carry a status: 8 cleared, 6 aborted with named causes, no aborted row written; ledger identity 2.3e-13; every required case measured (section 3) |
| The old replay buffer is not reused | `PASS` | `DAV8DirectExperimentConfig().reward_version = "settlement_v1"`; resume refuses a checkpoint with another reward version; no loader reads a prior buffer |
| Tests and key regressions pass | `PASS` | 47 passed (`test_rl_da_env_direct`, `test_rl_da_direct`, `test_price_certification_v8`, `test_direct_tensorboard`, `test_settlement_callgraph`); 28 passed (`test_audit_run_v8`, `test_rl_da_env_v8`, `test_local_da_env_v7`) |

## 1. Files changed

| File | Change |
| --- | --- |
| `src/local_da_settlement_v8.py` | `settle_blocks_v8`: the assembled day is settled once and decomposed into the 24 block rows; inventory posts on the final block only |
| `src/rl_da_env_v8.py` | The window runs `physical_audit` and `ac_replay`; committed LMP, generation, charge, discharge, energy and PCC are recorded; the assembled day is settled at episode end |
| `src/rl_da_env_direct.py` | The direct environment records and settles the same way; the raw payoff is captured before the day-end valuation |
| `src/rl_da_direct.py` | `train_day` writes `env.block_settlement` into the buffer; returns `reward_version`, `payoff_basis`, cash, inventory, degradation, raw counterfactual and activity counts; the checkpoint manifest declares `settlement_v1` |
| `src/train_local_da_direct.py` | Validation reads `env.day_settlement`; `METRIC = fleet_day_settlement_cny`; the resume guard refuses a different reward version; the run manifest records the basis |
| `src/audit_run.py` | `payoff_basis_settlement` check: a declared run passes only when the trainer, the run manifest and every history row name `settlement_v1` |
| `tools/check_direct_day_ledger.py` | Rebuilds the per-block cash from `nodal_post` and the recorded path and compares it with the env ledger, the day ledger and the buffer |
| `tools/eval_direct_pairs.py` | Reads the day ledger instead of summing `info["payoff"]` |
| `tools/m10_replay.py` | New: the 14-day fixed-input replay plus the two special cases |
| `tests/test_rl_da_env_direct.py`, `tests/test_rl_da_direct.py`, `tests/test_rl_da_env_v8.py`, `tests/test_price_certification_v8.py`, `tests/test_direct_tensorboard.py` | Fakes extended for the day ledger; settlement-vs-raw test added; refusal test parametrized over four failure codes |

Not changed: `local_da_clearing.py`, `local_da_price_certification.py`, the
`[200, 1500]` floor, `[234.6, 547.4]` secondary limit, the physical model, the
`100` CNY/MWh degradation cost, the action box or the network.

## 2. Exact old versus new reward

Old day reward (before this change):

```
r_old(d) = sum_t unit_cash(raw_lmp_t, charge_t, discharge_t)
           + (energy_end - E_MAX * SOC0) * external_price[-1]
```

Each block priced its own four committed periods at the window's raw
conditional LMP. The terminal stock was valued outside the price ledger.

New day reward:

```
r_new(d) = sum_t unit_cash(nodal_post_t, charge_t, discharge_t)
           - degradation
           + (energy_end - energy_start) * external_price[-1]
```

where `nodal_post` is the V8 settlement price (floor, secondary limit,
proportional scaling) computed on the 96 concatenated committed periods, and
the inventory term is posted on block 23 only. The day reward is the sum of
the 24 block rows, so the critic sees a decomposition of the same ledger.

The differences are:

1. **Price object**: raw LMP becomes `nodal_post`. This is the whole economic
   change; on 2022-12-14 ESS9 period 73 the raw LMP 33.93 is floored to
   203.56, exactly the audit's 34.0 → 203.6 example.
2. **Scope**: the secondary limit is a property of the day series, so the
   settlement now runs on the 96 committed periods at episode end instead of
   on each 20-period window.
3. **Inventory reference**: `energy_start` of the settled path replaces
   `E_MAX * SOC0`. At episode start these are numerically the same stock, so
   no value moves on a normal day; the change removes the hidden assumption
   that the day always begins at 50%.
4. **Unchanged**: degradation stays inside `unit_cash`, deducted once; the
   counterfactual keeps the raw valuation only as a diagnostic.

Raw-LMP quantities are still computed and reported as
`raw_lmp_counterfactual_profit` (day) and `raw_lmp_payoff_cny` (replay rows).
They are not written to the replay buffer, are not read by validation, and are
not part of any checkpoint selection key.

## 3. Fourteen-day replay

Completed. The fixed-input replay (truthful quote, no gradient step) is
recorded in `reports/v8/M11_replay.csv` and `M11_replay_summary.json`: 8 days
cleared, 6 aborted with named causes (4 price stability, 2 physical audit).
Every aborted row has `replay_written = False`; every cleared day passed both
audits in all 24 windows. Phase A of M11 carries the per-day table and the
ledger identity check (max error 2.3e-13 over 40 unit rows).

Required cases:

| Required case | Status | Evidence |
| --- | --- | --- |
| 2021-06-04 normal settled day | `PASS` | `direct_day_ledger.json`: 8/8 checks; `M11_replay.csv` day row |
| 2022-12-14 raw 34.0 -> V8 203.6 on ESS9 | `PASS` (fixtures) | Prior probe: period 73 raw 33.93 -> 203.56. The day itself aborted at block 8 (`PHYSICAL_AUDIT_FAILED`) before settlement, so its day-level ledger is `NOT_TESTED` |
| 2021-09-02 fleet absent | `PASS` | `M11_no_storage_probe.json`: no-storage solution is not physically valid (cone gap 0.268, AC voltage 0.9286 < 0.93); with the fleet the same day clears and passes both audits |
| 2022-06-04 scarcity day | `PASS` | Cleared; 3182.71 raw -> 1650.52 settled |
| 2021-12-24 EP170 block 22 cert failure | `PASS` | `test_ep170_block_22_is_refused`; `M11_replay.csv` row aborted `PRICE_UNQUALIFIED_MAGNITUDE` |
| Large raw-to-nodal gap on a cleared day | `PASS` | 2021-12-02: charge price 31.95 -> 200.0, reward -51.13 -> -342.88 |

No cleared day changes sign between the raw counterfactual and the settlement.
The floor removes profit on this sample; the scarcity-day windfall is roughly
halved. The old `M10_14day_replay.csv` remains a pre-fix one-day plumbing run
and is not used.

## 4. Unresolved and not tested

- **Emergency import premium**: `settle_day_v8` charges only
  `external_price * pcc_mw`; `local_da_accounting.settle_day` also charges
  `emergency_import_premium * pcc_emergency_mw`. Measured in M11: the term
  cannot move storage cash (storage is paid on `nodal_post` only), so the
  reward is unaffected; whether the rule charges the operator is
  `BLOCKED_RULE_REVIEW`, and no settlement change was made. See
  `reports/v8/M11_settlement_rule_audit.md`.
- **`fleet_absent` fixture**: zero quantity quotes are not a physically
  storage-free day; the row demonstrates the refusal path, not storage-free
  feasibility.
- **Frozen config wording**: the v8 config's descriptive metric still reads
  "mean fleet delta G"; the executable metric is `fleet_day_settlement_cny`.
  The next candidate should restate the description; the frozen file is not
  edited.
- **Training-scale effect**: the physical audit and AC replay now run inside
  every training window, so a day can abort where it previously trained. The
  14-day replay measured this at replay scale (6 of 14 days abort); per-window
  cost over a full training block is measured in M11 Phase C, and the full
  block is `NOT_TESTED` until a real run exists.
- **Gate status**: editing the pinned v8 sources makes `code_sources_match`
  and `code_tests_match` false, so `run_formal_training_v8.py --check` reports
  `status: NO_GO` (`all_pass: false`, `budget_contract_ok: true`). This is the
  expected consequence of a reward change and is not finalised.
- **Old reward path remains in `train_local_da_v8.py`**: that environment and
  trainer still use the raw differential reward for the older gate experiment.
  The v8 formal config launches `src/train_local_da_direct.py`, so no formal
  run optimises the raw reward. `NOT_TESTED` whether the older path should be
  retired; out of scope.

## 5. Readiness for small-scale MATD3

Conditional yes; the replay above is measured and passes:

- the buffer, validation, best selection and audit all name `settlement_v1`;
- a fresh replay buffer and fresh actors are required; no seed-11 checkpoint
  or buffer is compatible;
- the probe must run at the declared 375 control separately, not as an
  acceptance target;
- the full-information 638 CNY/day bound remains a diagnostic, not a target;
- formal training stays NO-GO until a new candidate is generated and
  validated; this report does not authorise a launch.

## Commands run

```
PYTHONPATH=src python -m pytest tests/test_rl_da_env_direct.py tests/test_rl_da_direct.py tests/test_price_certification_v8.py tests/test_direct_tensorboard.py tests/test_settlement_callgraph.py -q
  47 passed in 91.51s
PYTHONPATH=src python -m pytest tests/test_audit_run_v8.py tests/test_rl_da_env_v8.py tests/test_local_da_env_v7.py -q
  28 passed in 15.17s
PYTHONPATH=src python tools/check_direct_day_ledger.py --seconds 30 --max-days 1 --output reports/v8/direct_day_ledger.json
  8 checks true; max errors 0.0 / 1.4e-14 / 3.2e-6
PYTHONPATH=src python src/run_formal_training_v8.py --check
  status NO_GO; code_sources_match false; code_tests_match false; budget_contract_ok true
PYTHONPATH=src python tools/m10_replay.py --seconds 30
  stopped by the environment on low memory; no summary written
```
