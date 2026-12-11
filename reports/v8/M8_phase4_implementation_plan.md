# M8: Phase 4 implementation plan — v8 environment and reward

Date: 2026-11-30. Status: **PROPOSED**, awaiting review. This is a plan only:
no source, test or frozen file is changed by this record. Implementation waits
for approval of this plan and of the one open decision in §10.

Scope: build the v8 training environment and reward that D4 requires, compile
the failure handling and the consistency tests, and define the new candidate,
manifest and rollback. Formal RL training is **not** launched in Phase 4.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 0. What must be true before code changes

D4 (`reports/v8/M7_D4_decision.md`) is adopted with these references:

| Object | Value | Where it acts |
| --- | --- | --- |
| Reward reference quote | fixed `[0.0, 0.4, 375.0, 0.4]` | the actor's advantage hinge, and the stored window baseline |
| Anchor target | truthful `[0.0, 0.4, 0.0, 0.4]` | the deviation regulariser only |
| Action box normaliser | dense box `(900, 0.4, 150, 0.4)` | the regulariser and exploration |
| Deviation weight `lambda` | not frozen | re-derived in 4c |
| Declaration timing | per block, 24 blocks/day | the environment |

The reference, the anchor and the normaliser are three different objects:
the reference is 375, the anchor pulls toward truthful, the normaliser is the
900/150 box. No code may collapse them into one vector.

## 1. Files to add or change

Every file below is new. **No v7 file is edited.** `src/rl_da_env.py`,
`src/rl_da_gate_v7.py`, `src/rl_spec_v7.py`, `src/local_da_clearing.py`,
`src/local_da_days.py`, `src/training_contract_v7.py`,
`src/make_formal_training_manifests.py`, `src/run_formal_training.py` and the
live `V7_candidate_009` manifest stay byte-identical. The last two are in the
v7 `source_sha256`; editing either makes the live v7 `--check` report
`code_sources_match: false`, so v8 gets wrappers, not edits.

| File | New/changed | Purpose |
| --- | --- | --- |
| `src/rl_da_env_v8.py` | new | v8 env: `window_day_v8`, `storage_quote_v8`, `OBS_V7`, the 375 reference arm, v8 failure acceptance |
| `src/rl_da_gate_v8.py` | new | v8 trainer: `forward_policy_v8`, `anchor_deviation` toward truthful, hinge reference 375, TD-residual floor retained |
| `src/train_local_da_v8.py` | new | entry point and `run_manifest.json` writer, mirroring `train_local_da_v7.py` |
| `src/formal_training_v8.py` | new | the v8 constants and the overrides applied to the pinned generator and launcher; every changed config field is listed in `OVERRIDDEN` |
| `src/make_formal_training_manifests_v8.py` | new | imports the pinned generator and overrides `CANDIDATE`, `SOURCE_FILES`, `TESTS`, and the `config_payload` fields (protocol 8, experiment id, trainer, trainer split); writes `reports/v2_cy_jn_2025/formal_training_v8/` |
| `src/run_formal_training_v8.py` | new | imports the pinned gate, adds the `protocol 8` contract branch and points `OUT` at the v8 directory |
| `src/calibrate_dev_penalty_v8.py` | changed | re-derive `lambda` against the 375 hinge reference (§4) |
| `tests/test_rl_da_env_v8.py` | new | env construction, reference arm, failure acceptance |
| `tests/test_rl_da_gate_v8.py` | new | hinge reference 375, anchor truthful, box 900/150 |
| `tests/test_reward_reference_consistency.py` | new | training reward vs `counterfactual_eval` on the same day/quote |
| `tests/test_calibrate_dev_penalty_v8.py` | new | selection rule and no-collapse criterion |
| `tools/audit_reward_separation_v8.py` | new | asserts the two code paths stay separate (§7) |

**How the two wrappers differ from the pinned originals.** Both pinned modules
resolve their constants at call time, so the wrapper sets them before calling
`main`: `CANDIDATE`, `SOURCE_FILES`, `TESTS`, `OUT`, plus `config_payload`'s
`protocol_version`, `experiment_id`, `accepted_candidate`, `trainer` and
`trainer_split`; the runner additionally maps `protocol 8` to
`training_contract_v7`, which is reused unchanged. Nothing else is overridden.
A test compares the v7 and v8 config payloads with every field in `OVERRIDDEN`
removed and requires them to be equal — the guard against a silent extra edit.

Not changed in Phase 4: `CLAUDE.md`, `.claude/rules/training_contract.md` and
the frozen manifest. Those are updated only at freeze time, after Phase 4 and
Phase 5 pass.

## 2. The 375 reference arm: where and how

**Where.** The reference is computed in `rl_da_env_v8.step`, alongside the
policy clear, and consumed by `rl_da_gate_v8.update` through
`info["baseline_payoff"]`. The actor hinge in `rl_da_gate_v8.update` evaluates
the same reference through the critic, not through a clear.

**How.** D4-c's literal construction is
`r_i = payoff_i(a_i, a_{-i}) - payoff_i(375, a_{-i})`, with `a_{-i}` the current
joint action. Implementing it literally costs **four extra clears per block**
(one per anchored agent, the other three at their current quotes): 5 clears per
block against the current 2, a **2.5x** clearing cost, which would take the
formal budget from 12-18 h/seed to roughly 30-45 h/seed.

The v7 code has two reference constructions (D4 §3.1): the environment's stored
baseline clears all units at truthful, and the actor hinge replaces only the
anchored agent. The first is state-only and cancels in the advantage over
`a_i`; the second is the literal formula.

**Proposed implementation (decision Q1, §10).**

- The **actor hinge** uses the literal reference: `Q(s, a_i) - Q(s, a_i = 375)`
  with `a_{-i}` unchanged. This is a critic evaluation and costs no clear.
- The **stored window baseline** is one clear with all units at 375, kept as a
  state-only offset and a log field. It does not enter the gradient over `a_i`
  and is not claimed to be the per-agent counterfactual.
- The **reported KPI** is the true paired counterfactual, computed by
  `counterfactual_eval` on the evaluation day, never from the training buffer.

Option A (literal per-agent clears everywhere) is exact but 2.5x the cost and
buys nothing the hinge does not already provide; it would be chosen only if the
review requires the stored reward itself to equal the literal formula.

**Identical conditions.** Both arms use the same day, window, entering SOC,
other agents' quotes, market inputs, clearing call and settlement; the only
difference is the anchored agent's quote (D4 §3.1). A test asserts the state
and `a_{-i}` equality by construction, not by inspection.

## 3. Why the reference sits in the hinge

The TD target is `payoff - baseline`. If `baseline` is a function of the state
and `a_{-i}` but not of `a_i`, it shifts every action of agent `i` by the same
amount and cancels in the advantage. The reference therefore only changes the
learning signal through the hinge, which compares
`Q(s, a_i) - Q(s, 375)` for the same state. This is the v7 lesson applied to
v8: re-referencing the reward without re-referencing the hinge is cosmetic.

The hinge keeps the v7 residual floor from `DAGateTrainerV7._advantage_threshold`
(`max(declared delta, that agent's TD residual on the batch)`), because the v7
record is that the twin gap alone understates the critic's own error.

## 4. Recalibrating the gradient share (4c)

`calibrate_dev_penalty_v8.calibrate` is changed to probe the **375 hinge
reference** and the **truthful anchor** separately, then report, per candidate
weight: anchor gradient share, mean offered quantity, quote spread, price
deviation and corner fraction. The selection rule stays
`select_v7` (largest admissible weight under the 0.50 share cap and the
no-collapse floor).

Two acceptance conditions beyond the existing rule:

- the anchor share must stay under `0.50` with the 375 reference in place — the
  M6 reading `0.472` is not assumed to survive the reference change;
- the selected weight must not leave the actor at a constant quote for a whole
  validation round (the v7 collapse criterion, applied to the quote spread).

A calibration that cannot satisfy both is `BLOCKED`, not silently accepted.

## 5. Actor quote distribution and collapse acceptance (4d)

Reported every validation round, not just the payoff:

- per-agent mean and spread of `charge_price` and `discharge_price` over the
  block;
- fraction of blocks at a box corner;
- fraction of blocks with both legs closed;
- a flag when an agent's declaration is constant across the whole validation
  block.

The acceptance is "no agent is constant for a full validation round" and "the
quote spread is not zero". These are diagnostics, not a payoff target; a policy
that is deliberately constant on some days is allowed, a policy that is
constant everywhere is a collapse.

## 6. The new candidate, manifest and rollback (4e)

- **Candidate id**: `V8_candidate_001`, `protocol_version: 8`, output
  directory `reports/v2_cy_jn_2025/formal_training_v8/`. The v7 directory is
  never written.
- **Sources**: the code manifest pins the new v8 modules and the tests that pin
  `storage_quote_v8`, `OBS_V7`, the 375 reference and the truthful anchor. The
  v7 pinned sources remain in the tree and hashed by the v7 manifest only.
- **Config hash**: computed by the existing generator; the launcher uses
  `FORMAL_<v8hash>_seed<N>`.
- **Rollback**: every Phase 4 file is new; deleting them restores the v7 tree
  exactly. The v7 manifest, rules and runs are untouched, so a v7 launch remains
  possible at any time. Run directories are never deleted or renamed.
- **Gate before any launch**: `run_formal_training.py --check` on the v8
  directory must report `all_pass: true`, `budget_contract_ok: true`,
  `status: GO_FORMAL_TRAINING`, and the v8 candidate id. A false value is
  `NO_GO`.

## 7. Training reward versus reported KPI (acceptance item)

This is a hard separation, not a convenience:

| | Training reward | Reported KPI |
| --- | --- | --- |
| Code | `rl_da_env_v8` window counterfactual | `counterfactual_eval` paired day clear |
| Arm | policy vs fixed 375, other agents at current quotes | policy vs fixed 375, both cleared over the whole day |
| Terminal SOC | carried per window | `terminal_soc_equal`, endpoints pinned |
| Used for | gradient | reporting only |

Acceptance: `tools/audit_reward_separation_v8.py` asserts that
`counterfactual_eval` does not import the training reward module, that the KPI
is computed from the paired day clear, and that no training artifact is read
when producing `pi_ai`, `pi_baseline`, `delta_pi`, `delta_pi_percent`,
`p_delta_pi_positive`. A change that makes one read the other is rejected.

## 8. Failure handling: `PRICE_SOLVE_FAILED` and `CLEAR_UNPROVEN` (4a)

Root cause is already classified (M5-C2 §3): the pricing solve returns
`SUBOPTIMAL` on a knife-edge window, while its objective differs from the exact
dispatch by `5.31e-4` CNY, inside the existing `max(0.01, |obj|*1e-6)`
tolerance. The v7 gate fails on `pricing["optimal"]` before the objective check
(`rl_da_env.clear_window`). `CLEAR_UNPROVEN` is a dispatch whose gap was not
certified within `gap_tolerance`.

**Proposed handling, in a v8 wrapper only:**

1. `rl_da_env_v8.clear_window_v8` calls the frozen `rl_da_env.clear_window` and,
   only for `PRICE_SOLVE_FAILED`, accepts the window when a price vector exists,
   both legs are exclusive and the objective difference is inside the same
   tolerance the frozen code already uses. The `SUBOPTIMAL` status is recorded
   in the record, never hidden.
2. A genuine pricing mismatch (objective outside tolerance) still fails.
3. `CLEAR_UNPROVEN` is recorded and reported; a failed day is never scored as
   zero payoff. The training loop can either abort the episode under the
   existing rule or, if the protocol allows, exclude the day — that choice is
   part of the v8 config and must be declared, not implied.
4. The frozen files are not edited; the deviation is documented here and tested
   with a case that must still fail.

If the review prefers not to reinterpret the pricing gate at all, the
alternative is to keep the failure and report it; that is a declared `FAIL`
rate, not a fix. Decision Q2 (§10).

## 9. Charge-leg objective versus settlement (investigation)

Known issue: the clearing objective carries `(degradation - charge_price) * ch`
while `local_da_settlement_v8` bills the node's LMP on the same energy. The
project has recorded that this charge-side term can subsidise simultaneous
charge and discharge (`storage-churn-and-bid-anchor`). Phase 4 does not assume
the sign is wrong; it adds a measurement before any change:

- on a fixed day and a set of quotes, count simultaneous charge/discharge
  windows and measure the marginal objective of the charge leg;
- compare the clearing's charge term with the settlement's purchase term on the
  same window;
- if they disagree, propose the v8-only correction (`+ charge_price` or the
  settlement's own cost) with a before/after table.

This is a measurement item (4b), not a pre-approved formula change. A change to
the clearing objective is a protocol change and needs its own decision record.

## 10. Decisions required before coding

| # | Decision | Recommendation | Blocks |
| --- | --- | --- | --- |
| Q1 | Literal per-agent reference clears (4/block, 2.5x cost) or hinge reference plus a state-only stored baseline? | hinge reference plus one state-only clear | §2, §3 |
| Q2 | Accept `SUBOPTIMAL` pricing when the objective matches, or report the failure? | accept inside the same tolerance, record the status | §8 |
| Q3 | v8 budget contract reuses the v7 invariants, or defines its own? | reuse; the episode, block and terminal rules are unchanged | §6 |

Q1 is the material one: it decides the clearing cost of the whole v8 run.

## 11. Sequence and gates

| Step | Work | Gate |
| --- | --- | --- |
| 4a | v8 env + failure wrapper | `tests/test_rl_da_env_v8.py` green; a genuine mismatch still fails |
| 4b | charge-leg measurement | table recorded; no change without a decision |
| 4c | `lambda` recalibration | share under 0.50 and a non-constant policy |
| 4d | actor distribution diagnostics | no whole-round constant |
| 4e | candidate, manifest, rollback | `--check` all pass on v8; v7 `--check` still `code_sources_match: true`; v8/v7 generator byte-equality test green |
| 4f | consistency tests | reward/KPI separation audit green |
| 4g | short pilot (Phase 5) | one seed, not the formal budget |

No formal run starts before 4g passes and the user approves the launch
decision.

## 12. Out of scope

- D-1 single declaration (M5-B).
- The joint four-coordinate search and the paired-arm-inside-env architecture
  (M7 D1/D2/D3).
- Any edit to the frozen v7 sources or the live manifest.
- Formal multi-seed training and AutoDL spend.

## 13. Untested and blocked

- `NOT_TESTED` — whether the 375 hinge improves learning. No v8 policy exists.
- `NOT_TESTED` — the new `lambda` and the no-collapse criterion under the 375
  reference.
- `NOT_TESTED` — the literal per-agent reference's actual wall-clock cost; 2.5x
  is an estimate from the block-clear count, not a measurement.
- `NOT_TESTED` — that the v8 manifests reach `all_pass: true` in their real
  directory. A temporary-directory round trip passes; the real directory is
  written only after 4c's calibration supplies the anchor weight.
- `BLOCKED` — the charge-leg correction, pending the §9 measurement and a
  separate decision record.
- `BLOCKED` — M7 D1, which decides whether the paired arm ever enters the
  environment instead of the critic.

## 14. Wrapper verification (executed 2026-11-30)

The user required the wrappers to be proven before 4a's environment work,
including that the runtime reads the v8 config and not only that arguments are
forwarded.

| Item | Verdict | Evidence |
| --- | --- | --- |
| The v7 gate still passes | `PASS` | `python src/run_formal_training.py --check` → `all_pass: true`, `code_sources_match: true`, `status: GO_FORMAL_TRAINING`, hash `07ab27f7` |
| The two pinned entry points are byte-identical to their pins | `PASS` | recomputed sha256 equals the manifest entry for both |
| The wrapper applies the v8 constants | `PASS` | subprocess prints `V8_candidate_001`, the v8 directory, and `rl_spec_v8.py` in the source list |
| The launcher maps protocol 8 to the v7 contract | `PASS` | `contract_for(8)` and `contract_for(7)` both return `training_contract_v7`; `contract_for(6)` returns `training_contract` |
| The v8 config differs from v7 only at `OVERRIDDEN` | `PASS` | payloads equal after stripping the declared fields |
| The action block equals `rl_spec_v8.ACTION_STORAGE_QUOTE_V8` | `PASS` | bounds and truthful points compared field by field |
| A missing calibration refuses to build a config | `PASS` | `FileNotFoundError` |
| A temporary v8 manifest round trips through the gate | `PASS` | `--check` → `protocol_version: 8`, `accepted_candidate: V8_candidate_001`, `all_pass: true`, `budget_contract_ok: true`, `status: null` (not finalised) |
| The v8 gate actually invokes the contract | `PASS` | setting `terminal_soc.final` in the generated YAML yields `budget_contract_ok: false` with `terminal_soc_final_declared` |

Test suite: `python -m pytest tests/test_formal_training_v8.py -q` → 8 passed;
the wider v8/contract subset → 97 passed, 2 deselected.

`NOT_TESTED` — the real v8 directory. `SOURCE_FILES` now pins the three 4a
modules; the real directory is still unwritten because the config needs the 4c
calibration record, and a placeholder weight is not a frozen fact.
