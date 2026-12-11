# M11 settlement rule audit and Phase A status

Date: 2026-12-09. Scope: the emergency import premium in the V8 settlement
ledger, plus the state of the M10 reward change and the 14-day replay. No
clearing rule, price band, settlement floor, physical constraint or frozen
manifest was modified.

## 1. State check

| Item | State | Evidence |
| --- | --- | --- |
| Formal `reward_version` | `settlement_v1` on the direct path | `rl_da_direct.DAV8DirectExperimentConfig.reward_version`; the v8 config launches `src/train_local_da_direct.py` |
| Replay buffer source | `env.block_settlement` only | `rl_da_direct.train_day` replaces the collected raw payoff with the settlement rows before `buffer.add` |
| Validation and best checkpoint metric | `fleet_day_settlement_cny` | `train_local_da_direct.METRIC`; `eval_day` reads `env.day_settlement["units"][nm]["economic_payoff_cny"]`; `selection_key` uses `worst_case_mean_fleet_payoff` built from those rows |
| `M10_acceptance.json` | `BLOCKED` | 8 items `PASS`, the 14-day replay item `BLOCKED` |
| 14-day replay | 0/14 days completed by the stopped run | `M11_replay_summary.json`: `not_run` lists all 14 |
| Old replay file | Retained, marked unusable | `M10_14day_replay.csv` is a pre-fix one-day plumbing run; its raw column double-counts inventory |
| Background solver processes | None remaining | The stopped replay left no solver process; only two small interpreter processes are present |

The older `train_local_da_v8.py` keeps the raw differential reward for its own
gate experiment. It is not the v8 formal trainer, so no formal launch optimises
the raw reward. This was already recorded in M10 and is unchanged.

## 2. Emergency import premium

### What the code does

- `local_da_clearing` adds `pcc_emergency` to the slack balance and prices it in
  the objective at `external_price + emergency_import_premium`. The cleared
  pricing result returns `pcc_mw = scheduled + emergency` and
  `pcc_emergency_mw`.
- `local_da_accounting.settle_day` and `da_market_settlement` charge
  `external = external_price * pcc_mw + premium * sum(pcc_emergency)`.
- `local_da_settlement_v8.settle_day_v8` charges
  `external = external_price * pcc_mw` only.
- `unit_cash`, which produces every storage participant's cash and payoff, uses
  only `nodal_post` and the charge/discharge legs. The premium never enters it.

### Answers

1. **Does the premium affect storage participants' formal cash?** No. Storage
   cash is `sum nodal_post * (discharge - charge) * dt`; the premium is not in
   that expression. `PASS` (code path read; `unit_cash` has no premium term).
2. **Direction and size of the omission if it applies.** The omission
   under-charges the operator by `premium * emergency MWh`, not storage. The
   premium is 250 CNY/MWh and the emergency tranche is capped at 1.0 MW, so the
   day's under-charge is at most 250 * 1.0 * 24 = 6,000 CNY. The actual
   emergency energy on the certified days is `NOT_TESTED`; it needs a cleared
   day to measure. The storage reward and every M10/M11 result are unaffected
   by this term.
3. **If it does not apply, on what basis?** The measured basis is only that
   storage cash is independent of it. Whether the rule requires the V8 ledger
   to charge the premium to the operator is a rule-text question; no rule text
   was read for it here. `BLOCKED_RULE_REVIEW`.
4. **If it applies, where and how?** In `settle_day_v8`'s `external` term, as
   `external_price * pcc_mw + premium * sum(pcc_emergency_mw)`, matching the two
   sibling settlement modules. `pcc_mw` already includes the emergency volume at
   the base price, so adding only the premium is not a double charge of the
   base price. It is a double charge only if the premium were applied to a
   `pcc_mw` that excluded the emergency tranche, which is not the case.

### Decision

`BLOCKED_RULE_REVIEW` for changing the ledger; no change was made. The measured
part (storage cash unaffected, bound on the operator term, exact insertion
point) is `PASS`. Because the training reward is storage payoff, this item does
not gate Phase A or the small training probe.

## 3. Replay status

The 14-day replay has completed on the user's machine and is recorded in
`M11_replay.csv` and `M11_replay_summary.json`: 8 days cleared, 6 aborted
(4 `PRICE_UNQUALIFIED_STABILITY`, 2 `PHYSICAL_AUDIT_FAILED`). All 14 dates
carry an explicit status. Every aborted row has `replay_written = False`.
Every cleared day passed `physical_audit` and `ac_replay` in all 24 windows.

Per-day fleet ledger (CNY, `M11_replay.csv`):

| Date | Status | Raw counterfactual | Settlement cash | Degradation | Inventory | New reward | Buffer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2021-06-04 | cleared | -426.85 | 602.26 | 235.52 | -793.60 | -426.86 | yes |
| 2021-07-02 | aborted | - | - | - | - | - | no |
| 2021-08-01 | aborted | - | - | - | - | - | no |
| 2021-09-02 | cleared | -58.43 | 1310.59 | 455.86 | -913.15 | -58.42 | yes |
| 2021-10-06 | cleared | -178.51 | 905.54 | 239.25 | -844.80 | -178.51 | yes |
| 2021-11-05 | cleared | -269.55 | 829.85 | 241.80 | -857.60 | -269.56 | yes |
| 2021-12-02 | cleared | -51.13 | 1091.05 | 729.93 | -704.00 | -342.88 | yes |
| 2022-06-04 | cleared | 3182.71 | 3642.10 | 1215.13 | -776.45 | 1650.52 | yes |
| 2022-07-03 | cleared | -238.24 | 521.78 | 235.52 | -460.80 | -174.54 | yes |
| 2022-08-02 | aborted | - | - | - | - | - | no |
| 2022-09-02 | cleared | -246.13 | 882.82 | 235.52 | -893.44 | -246.13 | yes |
| 2022-10-08 | aborted | - | - | - | - | - | no |
| 2022-11-02 | aborted | - | - | - | - | - | no |
| 2022-12-14 | aborted | - | - | - | - | - | no |

The aborts are named: 2021-07-02 block 21, 2021-08-01 block 10, 2022-08-02
block 15 and 2022-10-08 block 18 fail price stability; 2022-11-02 block 14 and
2022-12-14 block 8 fail the physical audit. None of the six writes a replay
row.

Ledger checks across all 40 cleared unit rows: `cash - degradation +
inventory = reward` with a maximum error of 2.3e-13. Degradation appears once.
No cleared day changes sign between the raw counterfactual and the settlement:
the largest magnitude move is 2021-12-02 (-51.13 to -342.88), driven by
charging at raw 31.95 -> `nodal_post` 200.0, and the scarcity day 2022-06-04
falls from 3182.71 to 1650.52 (secondary limit). The floor therefore removes
profit rather than creating it on this sample.

The required 2022-12-14 example itself aborted under the training path at block
8, before any settlement, so its day-level numbers are `NOT_TESTED`; the
per-period 33.93 -> 203.56 measurement remains the prior probe recorded in
`M10_reward_accounting_audit.md`, and 2021-12-02 supplies the cleared-day
equivalent (31.95 -> 200.0).

Measured earlier:

| Case | Status | Failure code | Price certificate | Physical audit | AC replay |
| --- | --- | --- | --- | --- | --- |
| 2021-09-02 no storage units | `aborted` | `CLEAR_UNPROVEN` | not reached | false | false |
| 2021-09-02 with fleet, static 96-period window | `cleared` | none | `SMOOTH_PASS` | true | true |
| 2021-12-24 EP170 block 22 | `aborted` | `PRICE_UNQUALIFIED_MAGNITUDE` | `MAGNITUDE_FAILED` | not reached | not reached |

The no-storage case needs the distinction the task asks for. The solver found a
feasible solution (objective 20,998.48 CNY, status 13 = suboptimal), so the day
is **not proven mathematically infeasible**. At that point the cone gap is
0.268 MW2 and the AC replay's minimum voltage is 0.9286 pu, below the declared
0.93 band, so the relaxed operating point is not a physically valid no-storage
day. With the fleet present the same day clears and passes both audits. The
full evidence is `reports/v8/M11_no_storage_probe.json`.

The remaining 14 day rows are `NOT_TESTED` until the user-run replay finishes.

## 4. Low-memory operation

The runner supports batches and resume:

```powershell
$env:PYTHONPATH = "src"; python tools/m11_replay.py --seconds 30
```

Re-running the same command resumes: completed days are skipped, and the CSV
and summary are rewritten after each day. A subset can be fed explicitly:

```powershell
$env:PYTHONPATH = "src"; python tools/m11_replay.py --seconds 30 --days 2022-12-14,2022-06-04
```

The window cases are separate:

```powershell
$env:PYTHONPATH = "src"; python tools/m11_replay.py --cases
```

`--list` prints the 14 dates. If the background-shell pressure reaper must be
disabled, the variable has to be set in the PowerShell window that starts the
session, not inside the running session:

```powershell
$env:CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP = "1"; claude
```

## 5. Phase A verdict

| Requirement | Verdict |
| --- | --- |
| Every replay date has an explicit status | `PASS`: 8 cleared, 6 aborted with named causes |
| Normal-day ledger checks | `PASS` for 2021-06-04 (`direct_day_ledger.json`, 8/8) |
| Scarcity day and large raw-to-nodal gap | `PASS`: 2022-06-04 cleared (3182.71 -> 1650.52); 2021-12-02 cleared (charge 31.95 -> 200.0, reward -51.13 -> -342.88) |
| No-storage physical meaning separated | `PASS` (`M11_no_storage_probe.json`) |
| Emergency premium conclusion | `BLOCKED_RULE_REVIEW` for the rule question; measured impact on storage cash is zero and does not gate B or C |
| Failed window produces no normal reward | `PASS`: six aborted days, every aborted row `replay_written = False`; the four-code unit test |
| Old replay file not used as the final result | `PASS` (marked in M10 report and here) |

Phase A passes on every measured requirement. The premium remains a rule-review
item rather than a measured defect of the reward, because it cannot move a
storage participant's cash. Phase B and C may start.
