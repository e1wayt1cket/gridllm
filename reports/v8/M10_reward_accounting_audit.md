# M10 reward accounting audit

Date: 2026-12-09. Scope: the reward path feeding `DirectMATD3Trainer`, the v8
settlement module, validation and best-checkpoint selection. Read-only audit;
no reward, market rule or price control was changed.

## Verdict summary

| Question | Verdict |
| --- | --- |
| Training reward is the V8 settlement cash | `FAIL` |
| Raw conditional LMP enters the reward | `FAIL` (it is the reward) |
| Degradation is deducted once | `PASS` in both ledgers |
| Terminal SOC is valued | `PASS`, at `external_price[-1]`, but not through the settlement module |
| Validation and best selection use the same basis as training | `PASS` (same wrong basis) |
| Price-certification failure writes replay | `PASS` (it aborts) |
| Physical-audit failure writes replay | `FAIL` (the training window never runs the audit) |
| `settle_day_v8` is the deployed day settlement | `FAIL` (it is called only by tests and one probe tool) |

## 1. Current training reward

`rl_da_env.block_payoffs` is the reward's whole arithmetic. For each unit and
each block's committed periods:

```
revenue    = sum_t raw_lmp[t, bus] * discharge[t] * dt
purchase   = sum_t raw_lmp[t, bus] * charge[t] * dt
degradation= 100 * sum_t (charge[t] + discharge[t]) * dt
reward     = revenue - purchase - degradation
```

`raw_lmp` is the conditional re-solve's `pricing["lmp_cny_mwh"]` from
`clear_window`. The final block adds `rl_da_env.inventory_value`:
`(energy[-1] - E_MAX_MWH * SOC0) * external_price[-1]`, using the day's first
external price point as the inventory price and the declared day-start energy
as the reference. The buffer stores `reward / fixed_scale`.

The v8 env also clears a fixed-375 reference arm and computes its raw-LMP
payoff for the differential reward. The direct env removes that arm.

Raw LMP therefore enters the reward through exactly one function,
`block_payoffs`, for both the policy arm and the reference arm. It also feeds
`mean_lmp` (forecaster), `_update_price_history` (observation history) and
`info["lmp"]` (diagnostic); those are not reward.

## 2. Current V8 settlement

`local_da_settlement_v8.settlement_prices_v8` produces the settlement price:

1. clamp each bus-period raw LMP to `[200, 1500]` (`nodal`);
2. build the generation-weighted unified settlement price from `nodal`;
3. apply the `[234.6, 547.4]` secondary limit to the unified series, replacing
   extremes until the 96-point mean crosses the bound;
4. scale each period's nodal prices by `adjusted_unified / unified`
   (`nodal_post`).

`settle_day_v8` then calls `local_da_accounting.unit_cash` once per unit at
`price = nodal_post[:, bus]`:

```
net_cash   = sum nodal_post * (discharge - charge) * dt
degradation= 100 * (charge + discharge) * dt
inventory  = (energy[-1] - energy[0]) * inventory_price
payoff     = net_cash - degradation + inventory
```

Consumer payment uses `unified_adjusted`; generators use `nodal_post`; the
gateway uses `external_price * pcc_mw`. The operator residual is defined from
those same terms, so `cash_closure_residual_cny` is an identity, not an
independent check.

The module's own docstring declares the scope: the "96 points" are the
concatenated committed periods of the rolling four-period day, "the closest
object this environment has to a day-ahead series." The training env never
builds that concatenation; it prices a 20-period window at a time.

## 3. Differences

| Item | Training reward | V8 settlement |
| --- | --- | --- |
| Price | conditional raw LMP | `nodal_post`: clamp, unified secondary limit, proportional scaling |
| Price floor | none | `[200, 1500]` |
| Secondary limit | none | `[234.6, 547.4]` on the 96-point unified mean |
| Scope | 20-period window, 4 committed | 96 concatenated committed periods |
| Storage price | bus raw LMP | bus `nodal_post` |
| Inventory price | `external_price[-1]` | passed `inventory_price_cny_mwh` |
| Inventory reference | `E_MAX * SOC0` | `energy[0]` (day start when the day is assembled) |
| Degradation | `unit_cash`, once | `unit_cash`, once |
| Qualification gate | price only | none in the module; `settle_day` requires `qualified_for_settlement` |
| Reference arm | fixed 375, raw LMP | not part of the ledger |

Measured on 2022-12-14 ESS9 (prior probe, `reports/dev_full_info_2026-12-09/`):
charging at raw LMP 34.0 becomes 203.6 under the floor; discharge 287.0 is
unchanged. The truthful quote's ESS9 ledger is +12 raw and -296 under
`nodal_post` on that day. The gap is the reward's economic meaning, not a
tuning difference.

## 4. Answers to the seven questions

1. **`block_payoffs`**: `unit_cash` over the committed periods at the raw
   conditional bus LMP; revenue minus purchase minus degradation; no inventory.
2. **Raw LMP in the reward**: `block_payoffs` (policy and reference arms) and
   the env's final-block `inventory_value` uses the external price, not the
   LMP. Forecast and observation history also use raw LMP but do not enter the
   reward.
3. **`nodal_post` per ESS**: clamp raw LMP to `[200,1500]`, build the
   generation-weighted unified series, apply the secondary limit, scale each
   period by `adjusted/original`, then `unit_cash` at
   `nodal_post[:, unit.bus]` on the dispatched charge/discharge and energy path.
4. **Degradation**: deducted once inside `unit_cash`, in both the reward and the
   settlement. No double deduction exists. A future reward that adds
   `info["degradation_cny"]` back on top of `unit_cash` would double-count; the
   current code does not.
5. **Terminal SOC**: valued at `external_price[-1]` as
   `(energy[-1] - E_MAX*SOC0) * price` in the env; the settlement module values
   `(energy[-1] - energy[0]) * inventory_price`. It is a valuation, not a cash
   receipt; it is part of `economic_payoff_cny` and currently part of the
   reward.
6. **Validation and best selection**: `train_local_da_direct.eval_day` sums
   `info["payoff"]`; `evaluate` aggregates `fleet_day_payoff_cny`; the best
   checkpoint is the highest `worst_case_mean_fleet_payoff`; `audit_run`
   checks `best_value_matches_history` against that same field. All four use
   the raw-LMP reward basis, so they are internally consistent but all wrong
   relative to V8 settlement.
7. **Failure paths**: price certification failure is safe.
   `clear_window_v8` returns `PRICE_UNQUALIFIED_MAGNITUDE` /
   `PRICE_UNQUALIFIED_STABILITY`; `env.step` raises `EpisodeClearingError`
   before `block_payoffs`; `train_day` does not flush `pending`. Physical-audit
   failure is **not** safe: the training window runs only the exact dispatch,
   conditional pricing and price certificate. `physical_audit` and `ac_replay`
   run only in `probe_block`, on one block's full-day re-clear, and its
   `qualified_for_settlement` is recorded, not enforced. A physically invalid
   committed window can therefore produce reward and replay.

## 5. Settlement definition issues: reported, not guessed

1. **Window vs day scope.** `settlement_prices_v8` applies the secondary limit
   to whatever array is passed. A 20-period window's mean is not the day's
   96-point mean, so a window-level reward would not equal `settle_day_v8` on
   the day. The module declares the day scope. The minimal faithful fix is to
   assemble the 96 committed periods at episode end and settle the day once;
   the per-block reward is then a decomposition of that day ledger.
2. **Emergency import premium.** `settle_day_v8` charges only
   `external_price * pcc_mw`; `local_da_accounting.settle_day` also charges
   `emergency_import_premium * pcc_emergency_mw`. The v8 operator residual
   absorbs the premium. This does not change ESS cash, but the ledger is
   incomplete. Not changed here; it needs a rule statement.
3. **Inventory is a valuation, not a cash receipt.** The module includes it in
   `economic_payoff_cny`. The task permits a rule-paid inventory value to be
   counted. The implementation must expose it separately as
   `terminal_inventory_value` and must not present it as cash.
4. **`settle_day_v8` has no qualification gate.** `settle_day` refuses a
   `qualified_for_settlement: false` day; `settle_day_v8` does not. The caller
   must gate before calling it.
5. **The v8 settlement is not the deployed day path.** `run_local_da.py` and
   `run_historical_da.py` call `local_da_accounting.settle_day` with raw LMP.
   `settle_day_v8` is exercised by tests and `tools/dev_full_info_probe.py`
   only. "Use the formal settlement" therefore means calling the v8 module from
   the trainer, not reusing an existing deployed settlement.

## 6. Recommended minimal changes

- **Settlement module.** Add a day-settlement entry point that takes the
  concatenated committed arrays, computes `nodal_post` once, and returns per
  unit `settlement_cash_profit`, `degradation_cny`,
  `terminal_inventory_value` and `economic_payoff_cny`, plus a per-block
  decomposition. It calls `unit_cash`; no formula is copied into the trainer.
- **Environment.** Cache each block's committed LMP, generation, charge,
  discharge and energy path. At the final block, assemble the 96-period day,
  run `physical_audit` and `ac_replay` on the assembled result, raise
  `EpisodeClearingError` on failure, then settle the day. Expose the per-block
  settlement payoffs and the four separated fields. Keep the raw-LMP ledger as
  `raw_lmp_counterfactual_profit` (diagnostic only).
- **Trainer.** Build the buffer reward from the settlement per-block payoffs,
  set `reward_version = settlement_v1` in the manifest, and refuse a resume
  from a checkpoint whose reward version differs. New run directory, new
  in-memory buffer; no seed11 replay, no old critic as default.
- **Validation / best.** `eval_day` uses the day settlement and reports fleet
  total, per-unit, degradation, inventory, trading periods, charge/discharge
  MWh and effective trades. `evaluate`, `selection_key`, `audit_run` keep the
  same field once the env's payoff changes; add `payoff_basis` and
  `reward_version` to the manifest and audit.
- **Scope guard.** Editing the pinned v8 sources makes `code_sources_match`
  false and the gate `NO_GO`. That is expected for this reward change; the
  candidate is not finalised, and no formal launch is authorised.

## NOT_TESTED

- The 14-day replay under the new reward. The fixed-input run was stopped by
  the environment on low memory before completing; only 2021-06-04 is measured
  (`reports/v8/direct_day_ledger.json`, 8/8 checks true). The 2022-12-14
  numbers above remain from the prior probe.
- The assembled-day `physical_audit` / `ac_replay` path is now implemented in
  the training window and covered by unit tests; its cost and abort rate over
  a full training block are not measured.
- Whether the emergency premium omission is intended by the rule; no rule text
  was read for it here.
- Whether the observation should also use `nodal_post`; out of scope for the
  reward change and left as raw-LMP history.
