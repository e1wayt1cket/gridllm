# M9-C Threshold Time-Basis Clarification Record

Date: 2026-12-01. Status: active clarification record.

This record fixes the code basis, the calculation object and the time unit of
the two thresholds used by the M9 audits: 10 CNY per block (MATERIAL) and
0.1 CNY per block (tie). It clarifies the existing implementation only. It
changes no threshold value, no frozen config, no manifest and no artifact.

## 1. Values and code basis

| Value | Where it is defined | Meaning |
| --- | --- | --- |
| `fixed_scale = 100.0` | `rl_da_gate.DAExperimentConfig.fixed_scale`; also recorded by `make_formal_training_manifests` | The only reward normalization: the per-block term is divided by it, with no running normalization |
| `FLOOR = 0.10` | `diagnose_critic_quotes_v8`; mirrored in `audit_paired_clears_m9a` | The diagnostic MATERIAL threshold in reward-scaled units |
| `TOLERANCE = 1e-3` | `diagnose_critic_quotes_v8`; mirrored in `audit_paired_clears_m9a` | The diagnostic tie band in reward-scaled units |
| `advantage_hinge_delta = 0.1` | frozen `formal_training_v8/formal_training_config.yaml` (`hinge`) | The training hinge delta in reward units on the shaped per-block reward, floored by `max(delta, TD residual)` |
| `TIE_CNY = 0.1` | `audit_profit_bounds_m9a_pp`; `audit_m9c_stage_a` | `1e-3 * 100`, the tie band in CNY |
| `SMALL_CNY = 10.0` | `audit_profit_bounds_m9a_pp`; `audit_m9c_stage_a` | `0.10 * 100`, the MATERIAL threshold in CNY |

`PASS`: every value above is read from the named symbol; none is inferred.

## 2. Calculation object

The audited object is the unshaped, block-level settlement net cashflow of one
storage unit:

```
P2 = sum over the 4 committed 15-minute periods of
     0.25 * (p_bus(t) * (discharge(t) - charge(t))
             - 100 * (charge(t) + discharge(t)))
```

- `p_bus(t)` is the accepted clear's bus LMP at the unit's bus.
- 100 CNY/MWh is the declared degradation cost (`StorageSpec` default), charged
  on both legs.
- No inventory or terminal-SOC term.
- `block_payoffs(day, dispatch, price, n_commit=4)` builds the ledger through
  `local_da_accounting.unit_cash`, which applies `day.dt_hours` to both the
  energy legs and the degradation term.

The diagnostic target is `(payoff - reference_payoff) / 100`, i.e. P2 in
reward-scaled units, and the two thresholds are `0.10` and `1e-3` on that
target. Multiplying by the fixed scale gives 10 CNY and 0.1 CNY.

Training builds a different object: the B differential from the same block
ledger (`payoff - baseline_payoff` in the v7 trainer,
`day_reward_b_from_cache` in the v8 path), then `c2_reward(...)`, then divides
the shaped reward by `fixed_scale`. The training hinge reads the shaped per-block reward. The
numeric equality of `FLOOR = 0.10` and `advantage_hinge_delta = 0.1` therefore
does not make the two thresholds the same object. The diagnostic threshold is
on unshaped P2; the training hinge is on the C2-shaped reward and is not
evaluated in M9-A, M9-A+ or M9-C.

`PASS`: the P2 formula, the ledger and the shaping path are read from
`rl_da_env.block_payoffs`, `local_da_accounting.unit_cash`,
`rl_b_c2_gate._day_rewards` and `rl_da_gate_v7.train_day`.

## 3. Time unit

- `DayAheadInput.dt_hours = 0.25`.
- One block has 4 committed periods (`BLOCK_SIZE = 4`), so one block is
  1.0 hour of market time.
- One day has 24 blocks and 96 periods (`N_BLOCKS = 24`).

Therefore:

- 10 CNY/block = 10 CNY per unit per 1.0 committed hour.
- 0.1 CNY/block = 0.1 CNY per unit per 1.0 committed hour.

The earlier "10 CNY/day" reading applied the same numeric value to a day. It is
not the time basis of this label and is retired for it. No threshold value is
changed by this clarification and no prior result is recomputed; the M9 results
were produced on the block basis already.

`PASS`: `dt_hours`, `BLOCK_SIZE` and `N_BLOCKS` are read from
`local_da_contracts.DayAheadInput`, `rl_da_env.BLOCK_SIZE` and
`rl_da_env.N_BLOCKS`.

## 4. Provenance

- `reports/v8/M8_phase4b_acceptance.md` reports the signal scan against
  "hinge floor 0.10" and describes states as clearing "more than 10 CNY apart".
- `tools/audit_paired_clears_m9a.py` mirrors the three constants with their CNY
  readings in comments (`FLOOR = 0.10 ... (= 10 CNY)`,
  `TOLERANCE = 1e-3 ... (= 0.1 CNY)`).
- `tools/audit_profit_bounds_m9a_pp.py` fixes `TIE_CNY = 0.1`,
  `SMALL_CNY = 10.0` and `CERTIFIED_GAP = 1e-4`.
- `tools/audit_m9c_stage_a.py` reuses the cap v2 envelope, the mutually
  exclusive classes and the same two thresholds.
- `reports/v8/M9C_stage_a_audit.md` records the Stage A cuts. Its MATERIAL item
  was `BLOCKED` because this record did not exist.

## 5. What this record licenses

- M9-B may count MATERIAL coverage against 10 CNY per block on unshaped P2, and
  ties at 0.1 CNY per block, on the 1.0-hour block basis.
- The Stage A MATERIAL cuts become eligible for formal coverage counting from
  this date. Both cuts were 0; eligibility is procedural and is not a claim
  that MATERIAL differences exist in the full state set.
- M9-B must keep the P2 label distinct from the shaped training reward and must
  continue to report the hinge equivalence as `NOT_TESTED`.

## 6. What this record does not license

- It is not a Jiangsu market rule, a regulatory threshold, or a bid floor.
- It is not evidence that the shaped reward moves by 10 CNY when P2 does.
- It is not an exactness claim below 0.1 CNY. `MIPGapAbs = 0.001` CNY bounds the
  absolute MIP certificate; a 0.1 CNY measurement is 100 times that bound, and
  the whole result remains `PRICE_CONDITIONAL_ON_OBSERVED_LMP`.
- It does not change the 375 reference quote, the `fixed_scale`, the hinge
  delta, the V7/V8 candidate trees or any M9-A/M9-A+/M9-A++ artifact.

## 7. Verification

- Each value in Section 1 and each constant in Sections 2-3 is read from the
  named symbol; no run is required.
- Producing this record writes one new file and edits no existing file.
- The frozen-tree hashes recorded by Stage A remain the cited values in
  `reports/v8/m9c_stage_a/frozen_hashes_before.json`.
