# M9-C Stage B Execution Application

Date: 2026-12-01. Status: application for approval; Stage B is not authorized
and has not been run.

This application requests one full-state audit on the fixed 126 states, using
the Stage A methods that passed review. It does not request Stage C, M9-B,
actor or critic training, or any V8 finalization. If approved, Stage B runs
once, produces the coverage report, and stops for human review.

## 1. Question

On the fixed 126 states, under the accepted clearing and the fixed 375
reference quote, what fraction of the 1,008 quote-vs-reference pairs has a
certified interval that identifies the sign or the zero of the unshaped
block-level P2 difference? The answer remains
`PRICE_CONDITIONAL_ON_OBSERVED_LMP`. It is not a payoff-confidence or
market-wide claim.

## 2. Inputs and the fixed state set

The state set is the M9-A paired dataset, read as a frozen input:

| Input | Pin |
| --- | --- |
| `reports/v8/m9a/paired_clears.csv` | sha256 `6e799efa35778c150aed9d7ce633ec64f2f2f56061431f1446f51761d12aecb9` |
| `reports/v8/m9a/date_split.json` | sha256 `f8b5266e896dbf808ade4a4a4e1e5718789b335c9422461820eedb7f74ecf435` |
| rows | 1,512 = 126 states x 4 agents x 3 quotes |
| states | 126 = 18 days x 7 blocks `[2, 5, 8, 11, 14, 17, 20]` |
| agents | `ESS9`, `ESS14`, `ESS17`, `ESS27` |
| quotes | `325`, `375`, `484`; reference `375` |
| split | 12 fit / 2 select / 4 holdout days; 84 / 14 / 28 states |
| pairs in scope | 1,008 off-reference pairs (325 vs 375, 375 vs 484) |

The SOC of every state is taken verbatim from the four `soc_ESS*` columns of
the CSV. Stage B does not re-walk the day and does not regenerate SOC; the
recorded SOC is the state. A missing or non-finite SOC stops the run.

Pre-run gates:

- The CSV and split hashes equal the pins above.
- The CSV has exactly 126 unique `(date, block)` states, 18 dates and 7 blocks.
- Each state has exactly 12 rows: 4 agents x 3 quotes, one row per
  `(agent, quote)`. The four `soc_ESS*` values are identical across those 12
  rows; any inconsistency stops the run.
- `load_pair(date)["price_date"]` equals the CSV `price_date` for every state.
- The split column equals `date_split.json` for every state; the sets are
  disjoint; `all_in_train_block`, `outside_validation`, `outside_test` and
  `outside_holiday` are true.
- Every source row has `paired_ok`, `state_identical`, `others_identical` and
  `accounting_ok` true.
- No date or state from the validation, test or holiday block is present.

The derived 325-vs-484 pair is not a Stage B coverage unit. It can be computed
later from the same bounds without a new solve, but it is excluded here to keep
the denominator equal to the 1,008 cleared off-reference arms.

## 3. Method

### 3.1 Bounds and cap

Stage B uses cap v2 only, the version accepted in Stage A:

```
a0 > 0:  cap = max(a0 / (1 - 0.01), a0 + 0.001)
a0 = 0:  cap = 0.001
a0 < 0:  cap = max(a0 / (1 + 0.01), a0 + 0.001)
```

Cap v1 is not rerun. Stage A measured zero class changes between the two caps
on its 12 pairs; rerunning v1 at full scale would double the bound solves and
change no decision.

For each state and each of the four agents:

- one reference clear at all-375 (the shared baseline);
- one reference-arm profit minimum and maximum under the cap (shared by that
  agent's 325 and 484 pairs);
- for each off-reference quote (325, 484): one accepted clear, then a profit
  minimum and maximum under the cap.

The observed payoff of every clear is compared with the CSV's recorded
`base_payoff_cny` or `payoff_cny`. The tolerance is `REPRO_TOL = 0.001` CNY,
the absolute MIP certificate. A row outside it is flagged
`REPRODUCTION_DRIFT`; the interval still comes from the bounds, and the drift is
reported, never averaged away.

### 3.2 Interval and classification

The pair interval is formed exactly as in Stage A: the reference and quote
endpoints are combined in the direction of the quote relative to 375. The
classifier is the approved `_classify_interval` with `TIE_CNY = 0.1` and
`SMALL_CNY = 10.0`. Its five labels are kept in the artifact. The coverage
report rolls them into four classes:

| Four-class view | Source labels |
| --- | --- |
| MATERIAL | `MATERIAL_CONFIRMED` |
| DIRECTION | `DIRECTION_CONFIRMED`, `SMALL_CONFIRMED` |
| ZERO | `ZERO_CONFIRMED` |
| UNIDENTIFIABLE | `UNCERTAIN_LABEL` |

`ZERO` means a certified interval wholly inside the tie band. An observed zero
whose interval is wider is `UNIDENTIFIABLE`, not `ZERO`.

### 3.3 Admission levels

Two admissions are reported separately, as in Stage A:

- **Valid bound:** every one of the four endpoints returns a valid status and a
  finite bound. This is the admission for a class label.
- **Certified:** every one of the four bound solves has a MIP gap at most
  `CERTIFIED_GAP = 1e-4`. This is the admission for a magnitude-level reading.

A pair with any invalid endpoint gets no class. It is counted as
`pairs_no_valid_bound`, listed with the failing status, and excluded from the
four-class denominator; the four-class percentages are also shown against the
full 1,008 attempted pairs. A pair with valid but uncertified endpoints keeps
its class and is reported separately as `valid_uncertified`. There is no
silent promotion of an uncertified pair to the certified count.

### 3.4 Price sensitivity and reclear

Experiment A and Experiment B from Stage A are repeated on each state's
all-375 baseline context, with the same settings:

- A: original pricing LP, no primal-pinning constraints, settings `default`,
  `Seed = 1`, `Method = 2` + `BarHomogeneous = 1`; full primal consistency gate
  at `1e-6`; `Pi` read; `NOT_ISOLATED_DISPATCH_CHANGED` when dispatch moves.
- B: fixed quotes, full reclear under `default` and `Seed = 1`; flag
  `reclear_outcome_sensitive`.

These fields are reported separately. They do not change a pair's class; the
conditional class is not downgraded by a repricing or reclear flag.

## 4. Coverage outputs

The report must give, at minimum:

- State coverage: 126 of 126 states attempted, 18 of 18 days, with any failure
  named by `(date, block)`.
- Pair coverage: 1,008 attempted; `pairs_with_valid_endpoints`;
  `pairs_with_certified_endpoints`; `pairs_no_valid_bound`; `valid_uncertified`.
- Four-class counts and fractions on the valid denominator and on the certified
  denominator, overall and split by:
  - split (fit / select / holdout, reported separately and pooled);
  - agent (ESS9, ESS14, ESS17, ESS27);
  - block (2, 5, 8, 11, 14, 17, 20);
  - pair type (325 vs 375, 375 vs 484).
- The observed signed gap distribution as a descriptive column, explicitly
  separate from the certified class.
- Price stress: isolated and not-isolated settings, `price_unstable_states`,
  maximum primal and LMP movement, per-state P2 price transmission.
- Reclear: `reclear_sensitive_states` and the maximum payoff movement.

No target ratio is set in advance. Stage B measures coverage; it does not tune
the state set, the cap, the classifier or the thresholds to reach a proportion.

## 5. Split isolation

- The 126 states come only from the M9-A fit, select and holdout lists; none is
  from validation, test or holiday.
- The split is fixed before the run. The holdout is not used to choose any
  parameter, threshold or reporting cut.
- The report is produced once from the frozen inputs. Re-running to improve a
  split's coverage is not allowed; a rerun is a new application.
- Fit, select and holdout coverage are reported side by side. A pooled number
  may be shown only with the three split numbers and their denominators.
- Any later decision about M9-B is outside this application and outside this
  report's authority.

## 6. Failure policy and stop rules

- Frozen-tree hashes are taken before and after. A change aborts the run and
  the artifacts are labelled invalid.
- A baseline clear failure is retried once at the identical state. A second
  failure records `NO_BASELINE`; the state's eight pairs are not classified.
- The run stops, without a coverage claim, if any whole day is missing, if more
  than 5 of 126 states have no baseline, or if valid-bound pairs fall below 90%
  of the 1,008 attempted. The partial artifacts are kept as evidence.
- Per-solve time limit is 120 s. The wall-clock hard stop is 6 h; if reached,
  the run stops and reports only the completed states, with no coverage claim.
- No substitute state, no different SOC, no alternate solver settings used to
  convert a failed pair into a class.

## 7. Cost estimate

Expected solve count with shared reference bounds:

| Kind | Count |
| --- | --- |
| baseline clear | 126 |
| reference-arm bounds (4 agents x 2 ends) | 1,008 |
| quote clear (1,008 pairs) | 1,008 |
| quote-arm bounds (1,008 pairs x 2 ends) | 2,016 |
| pricing LP (3 settings x 126) | 378 |
| full reclear (2 settings x 126) | 252 |
| **Total** | **4,788** |

Upper bound if reference bounds are not shared: 5,796. Stage A's measured
per-solve means (bound min 1.08 s, bound max 0.16 s, quote clear 0.33 s,
baseline 0.10 s, pricing 0.09 s, reclear 0.45 s) give about 40-55 minutes of
solver time; with process overhead and slower states the expected wall time is
1-2 h. Budget: 3 h. Hard stop: 6 h.

## 8. Artifacts

New directory `reports/v8/m9c_stage_b/`:

- `state_inventory.csv` - the 126 states, split, SOC of four units, baseline
  objective and status.
- `pair_bounds.csv` - 1,008 rows: observed gap, interval, five-way label,
  four-class view, cap, endpoint valid/certified flags, solve status and gap.
- `coverage.json` - all counts and fractions in Section 4, with denominators.
- `price_stress.csv`, `reclear.csv`, `solver_cost.csv`.
- `frozen_hashes_before.json`, `frozen_hashes_after.json`,
  `import_side_effects.json`.
- `run_manifest.json` - input and split hashes, tool hash, thresholds, Gurobi
  version, command, git status, solve counts and wall time.

The audit report `reports/v8/M9C_stage_b_audit.md` is authored from these
artifacts after the run, using the house verdict vocabulary. Stage A artifacts
are read-only inputs and are not edited.

## 9. Frozen state and non-goals

Not modified: V7 `V7_candidate_009`, V8 `V8_candidate_001`, the 375 reference,
the 10 CNY/block and 0.1 CNY/block thresholds, the clearing rules, the M9-A /
M9-A+ / M9-A++ artifacts and the Stage A artifacts. No actor or critic is
trained, no V8 `Candidate_002` is created, and M9-B remains paused.

## 10. Approval requested

Approve one run of the audit described above, with the stop rules in Section 6.
The approval covers Stage B only. It does not cover Stage C, M9-B, training or
any candidate finalization. After the report is written, the work stops for
human review.

No Stage B tool is written and no Stage B solve is issued under this
application. Implementation begins only after approval, and its review is
separate from this document.
