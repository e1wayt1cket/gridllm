# M9-C Stage A Execution Note

Date: 2026-12-01. Status: executed; Stage A stops here for human review.

This note is the execution basis for M9-C Stage A. It records the one
correction required by the v2.2 review: Experiment A re-solves the original
pricing LP and adds no constraint that pins the primal dispatch. Stage A is a
bounded calibration and identifiability audit. It does not authorize Stage B,
does not train an actor or critic, and does not finalize any candidate.

## 1. Scope

Stage A answers two questions on the existing pilot states:

1. Does the cap v2 replacement envelope admit every solution the rule admits,
   under the clearing model's minimization sense, and does it change any
   certified MATERIAL label relative to cap v1?
2. Is the observed block-level payoff difference identifiable from the LMP that
   the accepted clear reports, or does a solver-setting change move the price
   or the outcome enough that the difference cannot be attributed to the quote?

The identifiability result is price-conditional on the observed LMP
(`PRICE_CONDITIONAL_ON_OBSERVED_LMP`). It is not a payoff-confidence claim.

## 2. Frozen state

Not modified by Stage A:

- V7 `V7_candidate_009` and V8 `V8_candidate_001` manifest trees;
- the 375 reference quote and the 10 CNY/block diagnostic floor;
- M9-A, M9-A+ and M9-A++ artifacts;
- the clearing rules, the pilot state list and the observed-payoff records.

M9-B is not started. Actor and critic are not trained. V8 `Candidate_002` is
not created.

## 3. Objects and thresholds

The diagnostic target is the unshaped, block-level settlement net cashflow of a
participant:

```
P2 = sum over the 4 committed 15-minute periods of
     0.25 * (p_bus(t) * (discharge(t) - charge(t))
             - 100 * (charge(t) + discharge(t)))
```

No inventory term. The audited difference is `(payoff - base) / 100`.

- `TOLERANCE = 1e-3` reward units = 0.1 CNY per block: the tie band.
- `FLOOR = 0.10` reward units = 10 CNY per block: the diagnostic MATERIAL
  threshold. It is not the hinge of the training reward.
- Time basis is one committed block (4 x 15 minutes). The earlier 10 CNY/day
  reading is not the interpretation of this audit label.

The training `per_block` term is built from the same `block_payoffs` ledger but
is wrapped by C2 potential shaping and divided by `fixed_scale = 100`. Its exact
hinge equivalence to the unshaped P2 label is `NOT_TESTED`. Stage A therefore
characterizes the unshaped P2 conditional gain, not the gain of the shaped
training reward.

A time-basis clarification record for formal use of the threshold does not yet
exist. Until it does, every MATERIAL cut produced here is reference-only and
cannot be cited as formal MATERIAL coverage.

## 4. Cap v2 replacement envelope

The clearing objective is minimized (`GRB.MINIMIZE`), so a solver bound is a
lower bound and the accepted objective `a0` satisfies `b_v <= a0`. For a rule
that accepts an objective within relative gap `delta = 0.01` of the incumbent,
the envelope of admissible objectives is:

```
a0 > 0:  cap_v2 = max(a0 / (1 - delta), a0 + epsilon)
a0 = 0:  cap_v2 = epsilon
a0 < 0:  cap_v2 = max(a0 / (1 + delta), a0 + epsilon)
```

with `epsilon = MIPGapAbs = 0.001` CNY. Cap v1 is `a0 + |a0| * delta`. For
`a0 < 0` cap v2 is tighter than cap v1, so "cap v2 >= cap v1" is not a valid
criterion; the signed difference `cap_v2 - cap_v1` is recorded instead.

Tests:

- A: the accepted objective `b_v`, the incumbent `a0` and the cap come from the
  same clearing model and objective, with `b_v <= a0 <= cap`.
- B: positive, negative and zero branches retain the rule's candidate and keep
  it feasible under the cap, solved with Gurobi.
- C: each path is checked against its own boundary (`cap_rel` for the relative
  path, `cap_abs` for the absolute path), never `max(cap_rel, cap_abs)`.

The zero branch records the Gurobi 13.0.1 runtime behaviour: a zero incumbent
with a nonzero bound can report `OPTIMAL` status while the relative gap is
infinite. The accepted-clear check in `clear_window` reads
`dispatch["optimal"]` or `MIPGap <= GAP_TOLERANCE`; the zero branch is not
classified from the bound alone.

## 5. Experiment A: fixed-dispatch price stress (corrected)

This is the corrected implementation. The original pricing LP is re-solved as
built; no equality constraint pins any primal variable. Adding such a
constraint changes the dual structure, and the `Pi` read from the modified model
would not be the original pricing LP's dual.

Procedure:

1. Rebuild the pricing LP exactly as the accepted clear built it
   (`ClearingModel(day, directions=<accepted directions>, exact=False)`), with
   no added primal constraints.
2. Solve it under three settings: default; `Seed = 1`; `Method = 2`,
   `BarHomogeneous = 1`.
3. Record the full primal dispatch vector: PCC and emergency PCC power, reactive
   power, squared voltage, branch P/Q, squared current, plus per-unit charge,
   discharge, energy, generation and generator reactive power.
4. Record the price attribute actually read: `Pi` on the balance constraint,
   divided by `dt` (`price_reading = "Pi"`).
5. Compare every tested setting against the default setting. Dispatch is
   consistent only if the maximum absolute primal difference is at most
   `PRIMAL_TOL = 1e-6`. Prices are compared only for consistent dispatch, at
   `LMP_TOL = 1e-6` CNY/MWh.
6. Statuses:
   - `BASELINE`: the default setting.
   - `NO_DRIFT_AT_TESTED_SETTING`: dispatch consistent and LMP within tolerance.
   - `PRICE_DRIFT_OBSERVED`: dispatch consistent and LMP outside tolerance.
   - `NOT_ISOLATED_DISPATCH_CHANGED`: dispatch changed; the price difference
     cannot be attributed to a pure price change.
   - `NOT_TESTED_OR_FAILED`: the solve or price extraction failed; the error is
     recorded.
7. Per-unit P2 transmission of the LMP difference is recorded as
   `|sum 0.25 * (LMP - base_LMP) * (discharge_award - charge_award)|` over the
   committed periods.

Limits, stated in advance:

- A no-drift result means only "no drift at the tested setting". It does not
  prove that the dual is unique.
- A dispatch change is not a price result and is never attributed to dual
  non-uniqueness.

## 6. Experiment B: fixed-quote full reclear

Quotes are fixed at the accepted state. The full chain is repeated: clear,
`choose_directions(..., idle_direction=0)`, pricing solve, and `block_payoffs`
over the committed periods. Settings are default and `Seed = 1`. The outcome is
sensitive if any of the primal vector, LMP or per-unit payoff moves beyond
`PRIMAL_TOL = 1e-6`, `LMP_TOL = 1e-6` or `P2_TOL = 0.1` CNY. The flag is
`reclear_outcome_sensitive`. It is an outcome-sensitivity statement only and is
never reported as a dual-uniqueness result.

## 7. Tool, environment, artifacts

- Tool: `tools/audit_m9c_stage_a.py`
- Output: `reports/v8/m9c_stage_a/`
- Interpreter: `C:/Users/26036/.conda/envs/energy_env/python.exe`
- Gurobi: 13.0.1 (gurobipy 13.0.1)
- Command:

```
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src /c/Users/26036/.conda/envs/energy_env/python.exe tools/audit_m9c_stage_a.py --out-dir reports/v8/m9c_stage_a
```

The tool hashes the five frozen trees before and after the run, runs an import
side-effect probe in a subprocess, and fails the run if the hashes differ.

## 8. Acceptance and stop

Stage A is complete when the run produces the cap v1/v2 comparison on the pilot
pairs, the observed-difference reproduction, the branch and zero-objective
tests, endpoint validity and certification counts, both MATERIAL cuts, the
fixed-dispatch price stress with full dispatch-consistency records, the full
reclear sensitivity, solve counts and runtime, and the frozen-hash and
import-side-effect results. After that the audit stops for human review. A
Stage A pass does not approve Stage B.
