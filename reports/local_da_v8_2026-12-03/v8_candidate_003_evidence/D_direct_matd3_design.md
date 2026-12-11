# Direct MATD3 on the settled day payoff

Experiment `V8_direct_matd3_001`. Implementation and pre-training evidence for
the training path only; evaluation against B0-B3 is not wired here.

## What this changes

The v8 gate trainer learns a differential reward: per-block payoff minus the
same window re-cleared with every unit at the fixed `375` reference, held near
truthful by an anchor, with an advantage hinge. This experiment removes all
three terms. The actor and the twin critics see one signal, the day's own
settled payoff.

| Removed | Where it was |
| --- | --- |
| the fixed-375 reference clear | `rl_da_env_v8.step`, `reward.b1_source` |
| the differential reward | `rl_da_gate_v8` / `rl_b_c2_gate` reward assembly |
| the `375` advantage hinge | `rl_b_c2_gate.update`, gated by `advantage_hinge_delta` |
| the truthful anchor | `rl_b_c2_gate.update`, gated by `anchor_weight` |
| C2 potential shaping | `rl_b_c2_gate.update`, gated by `reward_mode` |

The M9-C differential labels are a separate audit dataset
(`reports/v8/m9c_stage_b/`, `tools/audit_m9c_stage_b.py`); neither the direct
trainer nor the direct launcher reads them.

## Reward

For each unit `i`:

```
Pi_i = revenue_i - purchase_i - degradation_i + (E_i,end - E_i,0) * p_terminal
r_i,t = P2_i,t / 100
r_i,24 = (P2_i,24 + (E_i,end - E_i,0) * p_terminal) / 100
```

`p_terminal` is the day's last external price. `info["payoff"]` already carries
the last-block inventory term (`rl_da_env.inventory_value` with
`e0 = E_MAX * SOC0`), so the trainer adds no second term. `gamma = 1.0`, one day
is one episode, the last transition is `done`, and `fixed_scale = 100` is a
numerical scale only.

`revenue`, `purchase` and `degradation` are `local_da_accounting.unit_cash` on
the block's committed legs at the conditional solve's bus LMP. The same
function prices the settlement, so the training ledger and the settlement
ledger share their arithmetic rather than keeping two copies.

**What the identity holds against.** `100 * sum_t r_t` equals the environment's
own day ledger: block payoffs from `unit_cash` plus the terminal stock once. It
is **not** asserted to equal `counterfactual_eval`'s joint-day `pi_ai`. That KPI
clears one fixed quote vector over the whole day; the training environment
re-optimizes a 20-period window every block and commits four periods. The two
are different market protocols, and this report does not claim they agree
(see NOT_TESTED below).

## Action

The four-entry interface is unchanged: `charge_price, charge_quantity,
discharge_price, discharge_quantity`. Two boxes are distinct:

- **Execution band** (`rl_spec_direct.ACTION_STORAGE_QUOTE_DIRECT`): prices
  `[0, 1500]` CNY/MWh — the rule's declared band from `第四十五条`; quantities
  `[0, 0.4]` MW.
- **Dense box** (`da_quote_map_v8.DENSE_BOX_HIGH = (150, 0.4, 900, 0.4)`):
  the actor's map and the exploration/normalization scale. Unchanged.

The v8 execution spec clips prices at 900, so the map's saturating tail could
never reach the band's edge. `storage_quote_direct_v8` executes the band; the
map, gate estimator and truthful point are the v8 ones.

The actor's raw output is projected into the spec box by the environment, and
**replay stores the projected action**, not the actor's raw output, so the
critic values what the market cleared. The actor loss re-derives its action
through the same quote map.

## Environment

`rl_da_env_direct.LocalDABiddingEnvDirect` runs the v8 window, observation and
ledger, and drops the reference clear. `step` is a copy of
`LocalDABiddingEnvV8.step` with that segment removed, because
`rl_da_env_v8.py` is pinned by the V8_candidate_001 manifest and must not
change. One clear per block instead of two, and a reference clear can no longer
abort a day the policy cleared.

`info` no longer carries `baseline_payoff`, `reference_payoff` or
`reference_quote`.

## Validation metric

A round is ranked by the **absolute fleet day payoff** from a fresh 0.5 state
(`worst_case_mean_fleet_payoff`), not by a delta against an arm that inherits
the policy's own SOC path. `train_local_da_direct` therefore owns its
`evaluate`/`eval_day` rather than reusing the v8 pair. An aborted day is charged
at the round's own worst cleared payoff over the full day count, as before.

Test and holiday days are recorded but never cleared. The H2 seal and the split
boundaries are the library's and are not touched.

## Configuration

`DAV8DirectExperimentConfig` (in `rl_da_direct.py`):

| knob | value | note |
| --- | --- | --- |
| `experiment_id` | `V8_direct_matd3_001` | |
| `reward_mode` | `B` | `uses_c2` false |
| `gamma` | `1.0` | finite horizon, day payoff |
| `anchor_weight` | `0.0` | anchor branch off |
| `advantage_hinge_delta` | `0.0` | hinge branch off |
| `action_schema` | `storage_quote_direct_v8` | only accepted schema |
| `batch_size` | `256` | |
| `buffer_capacity` | `100000` | |
| `actor_lr` / `critic_lr` | `1e-4` / `3e-4` | proposed values |
| `target_policy_noise` | `0.10` | |
| `target_noise_clip` | `0.30` | |
| `start_steps` | `96` | four days of pure collection |

Retained from v8 because they are frozen interfaces or the environment's own
scales, not reward machinery: actor `256-128-4`, centralized twin critics
`256-256`, `policy_delay = 2`, target smoothing on the price branch only,
`fixed_scale = 100`, gate temperature schedule, `calibration_interval = 8`.
The exploration noise stays in logit space (`0.5 -> 0.05`) because the actor
emits gate/price logits and the v8 map owns the box mapping; the proposal's
`0.15 -> 0.05` is stated in normalized-action units, which this actor does not
expose.

The actor is `GateActorV5`, inherited from the frozen v8 interface: six raw
logits, no `tanh` head. The bounded mapping is the map's own fraction
(`map_fraction`, logit -> `(0, 1)`) into the dense box, plus the saturating
price tail. It is the same role the proposal's `[-1, 1]` normalization plays —
the network never emits an unbounded action — but it is not a literal
`tanh` output. A tanh head would change a frozen interface (`GateActorV5` and
`forward_policy_v8` are pinned), so it is left for a new candidate id rather
than done here.

## Files

| file | role |
| --- | --- |
| `src/rl_spec_direct.py` | the executable band spec `storage_quote_direct_v8` |
| `src/rl_da_env_direct.py` | the v8 window without the reference clear |
| `src/rl_da_direct.py` | `DAV8DirectExperimentConfig`, `DirectMATD3Trainer` |
| `src/train_local_da_direct.py` | the seed launcher, its own metric and evaluator |
| `tests/test_rl_da_direct.py`, `tests/test_rl_da_env_direct.py` | pre-training checks |
| `tools/check_direct_update_path.py` | the real-market update gate |
| `tools/check_direct_day_ledger.py` | one-day reward ledger reconciliation |
| `tools/summarize_quote_diagnostics.py` | the per-block quote/exploration summary |
| `tools/eval_direct_pairs.py` | the B0-B3 paired evaluator |

The names follow the existing `rl_da_*` / `train_local_da_*` pattern rather
than the proposal's `matd3_direct.py` / `train_local_da_matd3.py`. No separate
adapter module was needed: the environment's projection is the adapter, and
the trainer reads the executed quotes from it. The configuration is the
dataclass the codebase's trainers already use, not a new file format.

## Evidence

Commands, from the repository root, with
`C:/Users/26036/.conda/envs/energy_env/python.exe` and `PYTHONPATH=src`:

```
python -m pytest tests/test_rl_da_direct.py tests/test_rl_da_env_direct.py -q
python -m pytest tests/test_rl_da_env_v8.py tests/test_rl_da_gate_v8.py tests/test_rl_spec_v8.py tests/test_da_quote_map_v8.py -q
```

- `PASS` — 21 tests in the two direct files, 55 with the four v8 files.
- `PASS` — the requested pre-training checks, each by a named test:

| Check | Test |
| --- | --- |
| day payoff is the settlement ledger; inventory once | `test_the_day_payoff_is_the_settlement_ledger_and_inventory_is_added_once`, `test_the_reward_sum_is_the_day_payoff_and_ignores_the_reference` |
| C2, hinge, anchor inactive | `test_the_config_removes_every_old_reward_path`, `test_no_anchor_is_called_when_the_weight_is_zero` |
| quotes in `[0, 1500]`, projected at the edge | `test_the_dense_box_stays_the_map_and_the_band_is_the_spec`, `test_the_declared_band_is_executed`, `test_a_quote_past_the_band_edge_is_projected_to_it` |
| action legality | `test_a_wrong_action_shape_is_refused` |
| D4-e component order | `test_the_d4e_order_is_charge_then_discharge` |
| replay stores the executed action | `test_replay_stores_the_executed_quote_not_the_raw_output` |
| `done` at the last block | `test_the_last_transition_is_terminal` |
| local actor, joint critic | `test_the_actor_is_local_and_the_critic_is_joint` |
| finite losses | `test_updates_produce_finite_losses` |
| the day row carries losses, quotes and throughput | `test_the_day_reports_its_losses_quotes_and_throughput` |
| resume survives the direct reward block | `test_a_saved_checkpoint_resumes` |
| an aborted day cannot reuse a checkpoint name | `test_an_aborted_day_still_advances_the_step_counter` |
| budget refusal | `test_the_budget_rule_refuses_a_zero_round_floor` |
| the trainer refuses the v8 box | `test_the_trainer_refuses_the_v8_box` |

`PASS` — a six-episode run on the real market (`SMOKE_direct4_seed71`, seed 71,
one training day, two validation days) cleared every episode with no aborted
day and one clear per block. Validation read `-284.2` on all six rounds, the
final checkpoint is `final/checkpoints/step_00000144`, and the stop reason is
`max_rounds`. Its checkpoint manifest reads `storage_quote_direct_v8`, reward
`B`, `b1_source = "none; settled day payoff"`, `gamma = 1.0`, and no
`reference_quote`.

`PASS` — all 44 `source_sha256` pins of
`reports/v2_cy_jn_2025/formal_training_v8/formal_training_code_manifest.json`
still match, so the copied `step` left the frozen v8 environment untouched.

`PASS` — the real-market update gate
(`PYTHONPATH=src python tools/check_direct_update_path.py --seconds 60`,
report `reports/v8/direct_update_gate.json`). It trained 14 real days, three of
which aborted under `CLEAR_UNPROVEN` and were skipped, and reached 264
replay transitions. All twelve checks pass:

| check | evidence |
| --- | --- |
| buffer floor | 264 transitions |
| critic updates | 9 |
| actor updates | 4 (`policy_delay = 2`) |
| losses finite | critic `52.8 -> 4.1`, actor `1.82 / 1.22 / 2.18 / 1.04` |
| gradients finite | every tensor after every update |
| TD target finite | a fresh target recomputed on the final networks |
| online networks moved | all four actors and all four critics |
| targets moved | every update, actor and critic targets |
| soft-update formula | `max abs error 0.0` against `tau*online + (1-tau)*old`, checked on a step where the source moved |
| replay shapes | `(4 units, 4 fields)` on all 264 transitions |
| replay bounds | every stored quote inside `[0,1500]` / `[0,0.4]` |
| replay equals cleared | every stored action equals the executed quote, every block of every cleared day |

`NOT_TESTED` — profit space. The gate proves the learner runs on the real
market; it does not measure whether it earns more than the baselines.

## Memory

The host stopped the earlier check while it was idle at 87% memory use, not
because the trainer leaked. Evidence from the gate run:

- the trainer's resident memory moved from 490 MB to 558 MB over 14 days with
  drops in between (fresh days, allocator reuse), no monotonic climb;
- every `ClearingModel` is disposed in a `finally` (`clear_day` and
  `clear_window`), so a clear leaves no Gurobi model behind;
- the replay buffer is the only unbounded-in-time object, and it is capped at
  `buffer_capacity = 100000`.

Formal seeds should still run one at a time on a host with free memory; the
five seeds together would each hold their own buffer, networks and solver
process.

## Action order

The four-entry vector is `(charge_price, charge_quantity, discharge_price,
discharge_quantity)`. D4-e records the same box as `(900 discharge, 0.4, 150
charge, 0.4)`, so the discharge price is **index 2**, not index 0. The actor
emits six logits `(charge gate, discharge gate, charge price, charge quantity,
discharge price, discharge quantity)`; `test_the_d4e_order_is_charge_then_discharge`
lifts each of the six and asserts which of the four quote components moves.

## Risks

1. **The economic headroom is small.** On 90 training days the fixed-375
   declaration earns `+9.3 / +8.6` CNY/day over truthful for the fleet
   (`docs/2026-11-25-truthful-headroom.md`); the best single-day spread on any
   measured arm is `+0.019` reward units per unit-block against a critic TD
   residual of `0.099-0.175`. A reward that is *only* the settled payoff has no
   mechanism that separates a small quote effect from the critic's own error.
   This is the measured reason v7 converged to truthful, and removing the
   reference arm does not remove it.
2. **Absolute-payoff critics spend capacity on the day level** (M7 §0,
   `reports/v8/M7_algorithm_design.md`). Day-to-day variation is hundreds of
   CNY; the policy effect is tens.
3. **The action effect is not smooth** (M7 §0): the payoff is a
   piecewise-linear image of a MILP with a refusal switch. A critic fit to a
   non-smooth surface can rank actions by their day rather than their quote.
4. **No learning claim.** A six-episode run cannot show learning; the pre-training
   evidence is structural (identity, shapes, finiteness), not economic.
5. **A day that fails `CLEAR_UNPROVEN` is slow.** In the second check one
   training day aborted at block 14 after about 15 minutes of retries
   (`--seconds 300` per clear), against about 25 seconds for a normal day. The
   day stays in the training order, so a formal seed containing it pays that
   cost in every round. A wall-clock risk, not a correctness one.

If formal runs confirm no separation above seed noise, the next move is a
mechanism decision (pay-as-bid, pivotal unit, a second market), not more
training; the headroom note lists those.

## B0-B3 paired evaluator

`tools/eval_direct_pairs.py` clears the same validation days with four quote
policies from a fresh 0.5 state and the same solver settings, and reports the
fleet day payoff per day plus the paired deltas against B3.

| arm | quotes |
| --- | --- |
| B0 truthful | `(0, 0.4, 0, 0.4)` |
| B1 fixed 375 | `(375, 0.4, 375, 0.4)` |
| B2 opportunity | charge bid `eta_c * lambda - wear`, discharge ask `lambda / eta_d + wear * (1 + 1/(eta_c eta_d))`, with `lambda` the marginal water value on the day's **declared external** curve at the current SOC, recomputed each block |
| B3 direct | the checkpoint's actor at evaluation temperature |

The B2 formula is the M5 opportunity ask and its symmetric charge edge; the
same `lambda` object, same fiscal wear of 100 CNY/MWh. One backward pass per
unit per day, read at the current stock each block.

**Which environment.** All four arms are scored in the rolling-window
environment, because that is the mechanism the policy actually faces and B3
cannot be rolled out in a whole-day clear that needs its own observations. The
whole-day `counterfactual_eval` clear is a different protocol; its KPI is not
reported here and no delta in this evaluator is compared to it.

**Pairing.** A day on which any arm aborts is reported and left out of the
paired deltas, so every delta is the difference of two cleared days. Deltas
carry the mean, median, a 4000-draw bootstrap 95% CI over days, the number of
positive days, and the worst/best day.

`PASS` — plumbing on one validation day with the six-episode smoke checkpoint
(`direct_pairs_plumbing.json`): all four arms cleared, deltas and CIs written.
The B3 checkpoint there trained for zero updates, so its numbers say nothing
about the method.

## Quote diagnostics (P1-1)

Every cleared training day appends one line to
`runs/<id>/quote_diagnostics.jsonl`. Each block and unit carries the
pre-decision SOC, the actor's own output (`raw_gate_logits`,
`raw_price_logits`), the logits the quote map consumed (`map_*`, which include
the exploration noise in training), the mapped quote after the trainer's
exploration override (`quotes_mapped`, with `explored` and
`exploration_source`), the environment-executed quote (`quotes_executed` after
the box projection), per-block charge/discharge energy, and the block payoff.

`tools/summarize_quote_diagnostics.py` reports, per unit and leg, the
p10/p50/p90/min/max of all three layers, the edge-saturation share, the
closed-gate share, the exploration and projection shares, realized MWh per
block, and executed-quote medians by pre-decision SOC bucket and by time of
day. The layers are printed side by side, so a collapsed quote is attributed
to the actor, the map, the exploration draw, or the projection instead of to
"the policy". Because `quotes_mapped` carries the exploration override, the
summary also writes `mapped_self`, the map's output restricted to blocks the
exploration did not replace; that is the pure policy map, separated from the
draw.

`PASS` — a one-day smoke run (`runs/SMOKE_diag_seed71`, seed 71, one training
day and one validation day, stop `max_rounds`) wrote 24 blocks × 4 units, and
the summary read it (`reports/v8/quote_diagnostics_smoke.json`). On that run
the projection share is 0.00 on every leg (the map's output already lies
inside the band) and the closed-gate share runs 0.33-0.71. The actor there
trained through zero updates, so the numbers show the diagnostic is wired, not
what a learned policy does.

## Day ledger reconciliation (P1-2)

`tools/check_direct_day_ledger.py` spends one real training day and recomputes
each block's cash from the exact dispatch legs and the conditional bus LMP:

    revenue_t    = p_t . discharge_t * dt
    purchase_t   = p_t . charge_t * dt
    degradation_t= (charge_t + discharge_t) . 1 * dt * wear
    inventory    = (E_end - E_0) * p_terminal, only in the last block

with `E_0 = E_MAX * 0.5` and `p_terminal` the day's last declared external
price. It checks that the reward stored in replay equals `payoff / 100`, that
there are 24 blocks in order, that `done` is set only on the last block, that
inventory appears in exactly one block, and that the day's training return
equals the sum of those ledger terms. It makes no comparison against the
whole-day `counterfactual_eval` clear.

`PASS` — `reports/v8/direct_day_ledger.json`, day `2021-06-04|2025-06-02`,
all eleven checks true. Worst errors: reward `3.2e-6` CNY (float32 replay),
payoff identity `0.0`, degradation `0.0`, throughput `0.0`, inventory `0.0`,
day total `6.8e-6` CNY.

## NOT_TESTED

- **Equality with the formal joint-day KPI.** The training ledger is the
  rolling-window settlement; `counterfactual_eval.settle_day` clears the whole
  day once. They are different protocols and this report does not claim they
  agree. The paired evaluator above scores the rolling protocol for all arms.
- **B0-B3 economics with a trained policy and five seeds.** The evaluator is
  implemented and plumbed; it has not yet run against a policy that learned
  anything.
- **Quote diagnostics on a learned policy.** P1-1 is wired and read on an
  untrained actor; whether quotes collapse after training, and at which layer,
  is what the seed-11 pilot's diagnostics will answer.
- **Profit space.** No run here measures whether Direct-MATD3 earns more than
  the baselines. The prior measurement above bounds the order of magnitude.

## Commands

Small check (one training day, two validation days; not a formal launch):

```
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/train_local_da_direct.py --seed 71 --exposures 6 --min-rounds 1 --max-rounds 6 --early-stop-patience 0 --max-episodes 6 --train-days 1 --validation-days 2 --seconds 120 --run-id MIN_direct_seed71
```

One formal-shaped seed (90-day library, 10-15 rounds, patience 3). `--exposures`
is the round budget used for `episodes = days * exposures`, so it carries the
contract's 15-round maximum; `--max-episodes 1350` is the same ceiling stated
explicitly:

```
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/train_local_da_direct.py --seed 11 --exposures 15 --min-rounds 10 --max-rounds 15 --early-stop-patience 3 --max-episodes 1350 --seconds 300 --run-id FORMAL_direct_matd3_001_seed11
```

After the pilot, read the diagnostics and reconcile the ledger on the server:

```
PYTHONPATH=src python tools/summarize_quote_diagnostics.py --run-dir runs/FORMAL_direct_matd3_001_seed11
PYTHONPATH=src python tools/check_direct_day_ledger.py --seconds 300
```

`--seed`, `--exposures`, `--min-rounds`, `--max-rounds`,
`--early-stop-patience` and `--run-id` are required for a launch; a bare
invocation exits with the missing list. The real-market update gate, which is the pre-launch requirement:

```
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/check_direct_update_path.py --seconds 60
```

The paired evaluator, after a checkpoint exists:

```
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tools/eval_direct_pairs.py --checkpoint runs/<run-id>/best --days 18 --seconds 60
```

`--check` prints the experiment, the
action schema and the day counts without training:

```
PYTHONPATH=src python src/train_local_da_direct.py --check
```

`budget_problems` rejects an inconsistent round rule before any directory is
created. Each seed needs its own run id; a populated directory is a refusal.
