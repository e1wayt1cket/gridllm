# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## CC engineering framework

- v8 protocol directory: `reports/v2_cy_jn_2025/formal_training_v8/`, now
  `V8_candidate_009` (config hash `053d2a5f`), generated and finalised
  2026-12-10: `GO_FORMAL_TRAINING`, every gate check `true`. It pins the
  settlement_v1 reward (the day's settlement ledger, selection metric
  `fleet_day_settlement_cny`) and the full default suite passed under
  `energy_env`. Direct MATD3 on the settled day payoff, action
  `storage_quote_direct_v8` over the rule's `[0, 1500]` CNY/MWh band, gamma
  1.0, no differential reward, anchor or hinge. Candidate 008 (`fb77ed15`,
  never finalised, never run) is archived in
  `reports/local_da_v8_2026-12-10/v8_candidate_008_manifests/`; candidate 004
  (`04c00186`, never finalised, never run) is archived in
  `reports/local_da_v8_2026-12-04/v8_candidate_004_manifests/`; candidate 003
  (`1e8b9f3b`, previously `GO_FORMAL_TRAINING`, authorisation in
  `reports/audit_remediation_2026-11-15/V8_GO_DIRECT.md`) is archived in
  `reports/local_da_v8_2026-12-03/v8_candidate_003_manifests/` and
  `..._evidence/`; candidates 001 and 002 are archived in
  `reports/local_da_v8_2026-12-02/v8_candidate_00{1,2}_manifests/`. Sealed
  historical protocol: `formal_training_v7/` (`07ab27f7`,
  `V7_candidate_009`) is read-only as of 2026-12-02; the sealing record is
  `reports/audit_remediation_2026-11-15/SUPERSEDE_V7.md`.
  `formal_training_v6/` (`ac0f78d2`), `formal_training_v5/` (`6e32398b`),
  `formal_training_v4/` (`7834d0aa`), `formal_training_v3/` (`1b47e0ed`),
  `formal_training_v2/` (`2148a577`) and `formal_training_ready/`
  (`b21a97c1`, `SUPERSEDED_READ_ONLY`) are historical and never the default.
- Frozen set: the sealed v7 code manifest's `source_sha256` entries and its
  pinned tests/audits, all sealed manifest directories, and every
  `runs/FORMAL_<config>_seed<N>` / `snapshots/FORMAL_<config>_seed<N>` tree.
  `.claude/hooks/protect_frozen.py` denies Edit/Write on them. The v8 pins are
  enforced by the gate rather than the hook: editing a pinned v8 source makes
  `code_sources_match` false and the gate `NO_GO`.
- Formal launch gate: `src/run_formal_training_v8.py --check` is the gate for
  the active set; it must report `all_pass: true`, `budget_contract_ok: true`
  and `status: GO_FORMAL_TRAINING` before any launch. `src/run_formal_training.py
  --check` remains the v7 gate for historical audit only. A protocol change
  invalidates the previous protocol's validation, so a re-freeze needs a fresh
  `pretraining_validation_results.json` before any launch.
  The budget invariants live in `src/training_contract.py` for v6 and in
  `src/training_contract_v7.py` for v7 and v8, selected by
  `protocol_version`.
- Rules: [training contract](.claude/rules/training_contract.md),
  [data governance](.claude/rules/data_governance.md),
  [model constraints](.claude/rules/model_constraints.md),
  [reporting](.claude/rules/reporting.md).
- Skills: `/training-preflight`, `/experiment-audit`.
- Agents: `independent-reviewer`, `experiment-auditor` (both read-only:
  `Read, Grep, Glob`).
- PowerShell entrypoints: `scripts/preflight.ps1`, `launch_seed.ps1`,
  `run_tests.ps1`, `audit_run.ps1`, `finalize_run.ps1`.
- Never edit a frozen file to make a check pass. Create a new version
  directory or request an explicit re-freeze.
- Known open issues: `TECHNICAL_DEBT.md`. Phase record:
  `reports/cc01/README.md`. Protocol-v7 handoff: `docs/2026-11-25-v7-handoff.md`
  (current state, what changed in candidate 009, open items); the measured
  reason the deltas are bounded at zero: `docs/2026-11-25-truthful-headroom.md`.

@.claude/rules/training_contract.md
@.claude/rules/data_governance.md
@.claude/rules/model_constraints.md
@.claude/rules/reporting.md

## Project context: read this first

`docs/project_context/` holds the research definition that the frozen protocol
does not encode. Read them before proposing any change to the market model.

| File | Read it when |
| --- | --- |
| `00_PROJECT_CHARTER.md` | Always. Research goal, claim boundaries, frozen storage parameters, the vocabulary that separates official rules from project assumptions. |
| `01_RESEARCH_SCOPE.md` | Anything touching market scope, timing, or which price/load series is used. |
| `09_CURRENT_STATE.md` | Before claiming what is done. Includes the G1-G7 gap table between the charter and the current design. |
| `10_DECISION_LOG.md` | Before re-deciding anything. D-001 to D-009 are user-confirmed. |
| `11_OPEN_ISSUES.md` | Before starting implementation. I-03 to I-05 are BLOCKER-level design conflicts. |

Hard constraints that override convenience:

- **Day-ahead only.** No real-time, no deviation settlement, no ancillary
  services, no intraday re-bidding. A single day is one episode with 96 periods.
- **Terminal SOC is not pinned to 0.5.** It is free and valued separately; the
  current `terminal_soc.final` pin is a frozen v4 fact, not the research design.
- **Never present a project assumption as a Jiangsu rule**, and never present an
  internal cost parameter as a market quantity-price declaration.
- **A local IEEE33 nodal LMP is not a Jiangsu provincial nodal price.**
- **The actual day-ahead price must not leak into the D-1 bidding strategy.**

Current state: protocol v7 is sealed (2026-12-02). v8 is the development
protocol; `V8_candidate_009` (`053d2a5f`) carries the settlement_v1 reward,
passed the full default suite and is finalised `GO_FORMAL_TRAINING` as of
2026-12-10. A launch is authorised through
`src/run_formal_training_v8.py`.
`reports/v8/qualification_report.md` carries the certificate and the round
count, `reports/v8/settle_day_callgraph_audit.md`,
`P1_real_market_regression.md` and `execution_accounting_policy.md` carry the
Stage 1-2 evidence and the fixed-calendar budget rule. The v7 sealing record is
`reports/audit_remediation_2026-11-15/SUPERSEDE_V7.md`. The Jiangsu day-ahead
rule audit (M1) is at
`reports/market_mechanism_audit/M1_jiangsu_da_rule_audit_2026-11-12/`; its
`M1_decision_report.md` lists nine decisions (Q-D1 to Q-D8, Q-E1) that remain
the design basis. The active v8 work is recorded under `reports/v8/`.

## Development commands

On Windows, prefer the wrappers below over raw environment-variable syntax.
They set `PYTHONPATH=src` and propagate the Python exit code.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/preflight.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/launch_seed.ps1 -Seed 71
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run_tests.ps1 -Level Full
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/audit_run.ps1 -RunDir runs/<run-id>
```


All modules live flat in `src/` and import each other by bare name, so scripts
run with `src/` on `PYTHONPATH` (or from inside `src/`). `pytest.ini` sets
`pythonpath = src`, so pytest works from the repository root.

```bash
# Run a single scenario (CLI)
PYTHONPATH=src python src/run.py --scenario baseline --strategy adaptive --opf-mode lindistflow
PYTHONPATH=src python src/run.py --scenario high_re --nash --nash-iters 10

# Compare weighted-sum vs constraint-based multi-objective methods
PYTHONPATH=src python src/compare_methods.py

# Launch interactive dashboard (port 8056)
PYTHONPATH=src python src/dashboard.py

# Train / evaluate a policy (see docs/2026-08-27-rl-handoff.md)
PYTHONPATH=src python src/train_rl.py --algo matd3 --episodes 200 --save-dir policies/my_run
PYTHONPATH=src python src/eval_agents.py --policies policies/my_run --scenarios all --consumer-metrics

# Consolidate every run and evaluation on disk into summary tables
PYTHONPATH=src python src/make_training_summary.py

# Run all tests
python -m pytest tests/ -v

# Run a single test
python -m pytest tests/test_baseline.py::test_baseline_da_clearing_objective -v
```

No linter or formatter is configured for this project. The repository `venv/`
is not usable (it was created under WSL); use a Python with the dependencies in
`requirements.txt` installed and `PYTHONPATH=src`.

## Architecture

GridLLM is an agent-based electricity market simulator on the IEEE 33-bus radial distribution network. It models 96 periods (24h at 15-min resolution) with two-settlement clearing (day-ahead financial + real-time imbalance).

### Data flow

```
scenarios.py ──→ grid.py ──→ models.py     (config → network → Agent objects)
market.py    ──→ dispatch.py ──→ models.py  (bidding → OPF → Gurobi MILP)
nash.py      ──→ market.py                  (fictitious play ↔ market clearing)
llm.py       ──→ Ollama API                 (NL config + <200-word insights)
```

### Core modules

- **`models.py`**: `MarketConfig` (all market/OPF/multi-objective params), `StorageSpec` (battery parameters, SOC feasibility checks), `Agent` (load/PV/wind forecasts, storage reference)
- **`grid.py`**: Builds the IEEE 33-bus pandapower network; creates agent population (residential/commercial/industrial prosumers) with synthetic load/PV/wind profiles; generates China day-ahead price curves. Network is cached by line capacity multiplier. All tunable parameters (load multipliers, storage specs, wind/PV params, bid values, price curve) are read from `config/defaults.yaml` via `config_loader.py`.
- **`config_loader.py`**: Loads `config/defaults.yaml` and `config/scenarios.yaml`; provides `get_default(key_path)`, `get_scenario_cfg(name)`, `get_prosumer_cfg(load_type)`, `get_load_type_cfg(load_type)` for dotted-key access to configuration.
- **`config/defaults.yaml`**: Externalized defaults for network topology, load types, prosumer specs, storage parameters, profile generation, and price curve.
- **`config/scenarios.yaml`**: Scenario-specific multipliers and descriptors for all six built-in scenarios.
- **`dispatch.py`**: Two OPF engines using Gurobi — DC-OPF (lossless linear) and `solve_lind_opf_batch` (LinDistFlow for radial networks). Both solve multi-period joint optimization with storage constraints (SOC transition, charge/discharge efficiency, ramp limits). `StorageConstraints` provides feasibility checks and post-dispatch SOC updates. Multi-objective supports weighted-sum (λ terms in objective) and constraint-based (hard caps on carbon and RE rate with shadow prices).
- **`market.py`**: Market clearing orchestration — `clear_market` builds the OPF problem and calls dispatch; bidding strategies (`random_actions`, `best_response_bidding`); `adaptive_bidding` dispatches by strategy name; `two_settlement` computes DA+RT settlement payments; `clear_rt_rolling` implements MPC-style rolling horizon real-time market.
- **`scenarios.py`**: Six registered scenarios (`baseline`, `high_re`, `peak_load`, `congestion`, `re_ramp_drop`, `re_ramp_surge`) accessed via `get_scenario(name, T)`.
- **`nash.py`**: Nash equilibrium testing via fictitious play with parallel multiprocessing (`Pool`). Tests unilateral deviation incentives; iterates to approximate equilibrium.
- **`llm.py`**: `LLMAdvisor` calls local Ollama (`qwen2.5:7b`) for natural language → scenario config parsing and post-simulation insight generation (rule-based fallback if unavailable).
- **`pseudo_realtime.py`**: `PseudoRealTimeSimulator` — step-by-step RT execution with incremental storage state updates and configurable wall-clock speed.
- **`dashboard.py`**: Thin entry point (port 8056) that builds the multi-page app and serves it. Pages live under `src/ui/`: `shell.py` (one Dash app, navbar, `dcc.Location` router), `theme.py` (shared colours and the injected stylesheet), `sim_page.py` (the original simulation dashboard: scenario/OPF/strategy selectors, Nash trigger, LMP heatmap, KPI cards, settlement tables, AI insights), `train_page.py` (training monitor), `user_page.py` (consumer payment/surplus), `exp_page.py` (experiment index).
- **`data_aggregator.py`**: Read layer over everything on disk — `outputs/rl/<run>/` artifacts, TensorBoard logs, `results/*_eval.csv` and `policies/`. Every UI page reads through it rather than parsing files itself. Imports pandas lazily (Windows ortools/pandas load order).
- **`surplus_metrics.py`**: Three-layer accounting (consumer payment/surplus, LMP markup, market-power split) plus `DAY_ECON_COLUMNS`/`day_econ_metrics`, shared verbatim by evaluation and the per-episode training log.
- **`make_training_summary.py`**: Consolidates all runs and evaluations into `results/training_summary.md` plus two CSVs.
- **`compare_methods.py`**: Sweeps weighted-sum vs constraint-based multi-objective across varying carbon caps and RE rate targets, printing a clearing-objective/emission/shadow-price comparison table.

- **`baseline_ladder.py`**: The B0-B3 physical ladder, run at two voltage bands.
  B0 is the original IEEE 33-bus at its own nominal load (3.715 MW, a static
  power flow — no market, no shedding mechanism); B1-B3 are the project
  scenario with DER and the ESS fleet added one at a time. B0 is a benchmark
  reference and B1 the project scenario, so they are **not** required to share a
  load level. See `docs/2026-09-18-baseline-ladder.md`.

### Key design points

- **Gurobi is required** — the `_HAS_GUROBI` flag guards the import but all OPF paths depend on it. There is no open-source solver fallback.
- **`MarketConfig` controls everything**: OPF mode (`dc` / `lindistflow`), multi-objective method (`use_constraint_multi_obj` with `carbon_cap_tco2` and `re_min_rate`, or weighted-sum with `lambda_re`/`lambda_curtail`/`lambda_carbon`), line capacity multiplier, storage thresholds, RT horizon/step.
- **T=96 is the standard horizon** (24h at 15-min intervals, dt=0.25h). All modules assume this unless explicitly overridden.
- **Result dict schema**: `clear_market` returns `{price, lmp (96×33), schedules (per-agent dicts with p_buy/p_sell/served/unserved/pv_used/wind_used/p_ch/p_dis/soc), clearing_objective, re_consumption_rate, total_re_available, carbon_emissions, carbon_intensity, total_curtailment, shadow_prices}`, plus `bus_voltage` / `line_utilization` / `grid_import_mw` under `socp`. `clearing_objective` is the clearing model's own objective, **not** a participant payoff and not social welfare, and it is emitted under that one name only; `legacy_schema` translates the retired `welfare` spelling when reading older artifacts.
- **Action space is per participant** (`rl_spec.action_spec_for`, never by whether an agent carries a battery). A battery alone declares `charge_price` / `discharge_price` in CNY/MWh, truthful at **(0, 0)**; a load or prosumer declares `bid_mult` / `offer_adder` shading its own `bid_value` / `offer_cost`, truthful at (1, 0). Every trainer builds each policy in its own agent's box and anchors that agent's deviation penalty to its own truthful point — see `rl_bidding.agent_action_spaces`.
- **The `raw/` directory** contains an earlier standalone trading agent implementation (`agent_trading.py`) that is independent of the main simulation modules.
- **RL bidding (CTDE MATD3 / TD3)**: trains on a single fixed scenario by default (pass `--scenarios` a list to rotate); 12-dim compact observation (`OBS_V6`: 3 unique + 9 shared); differential reward (per-block profit minus the truthful-bidding baseline, each agent's own) with a box-normalized L2 deviation penalty in the actor loss (`rl_td3.deviation_penalty`), whose single dimensionless weight is frozen at `rl_td3.CALIBRATED_DEV_PENALTY`.
- **The observation is causal, and that is a contract.** `OBS_V4` replaced `OBS_V3` because V3's `avg_lmp_norm` was `mean(self.wholesale)` — the whole day's realized price — and the same day-mean was the denominator of `last_lmp_norm` and `pred_lmp_norm` and the block-0 value of `last_lmp`, so four of twelve features read periods the agent had not reached. V4 uses `avg_lmp_hist_norm` (LMPs observed so far) and normalizes every price feature by the frozen `rl_env.PRICE_REF_CNY_MWH`. **`OBS_V6` keeps that layout and changes two features' meaning**: `avg_other_dev` / `all_dev_std` are the mean and spread of a **signed, direction-normalized** deviation over the fleet — `(a - truthful) / (high - truthful)` above truthful, `(a - truthful) / (truthful - low)` below it, zero at it — so truthful reads 0 for every participant, shading down is negative, shading up is positive, and a participant that has used up its whole room in one direction reads exactly -1 or +1 there. V4's `avg_other_bid` / `bid_std` averaged each participant's *box position* instead, which is distance-from-truthful for a battery (truthful at its box's low edge) and distance-from-the-low-bound for a prosumer (truthful 46% along). The denominator is the reach of the direction the action went, not the box width: the storage charge box has no room below truthful at all and 150 above it, so a full-width denominator would report every downward move as out of range. This is **not** `rl_td3.normalized_deviation`, which is unsigned and divides by the full width because a regularizer wants distance and not direction. `OBS_V3`, `OBS_V4` and `OBS_V5` stay registered so old checkpoints are *identifiable* and `load_policy` raises on the name mismatch — `OBS_V5` held an unsigned magnitude form of the same two features that was replaced before anything was trained on it. Nothing selects them by default, and no V3/V4/V5 actor is a valid V6 initialisation. See `reports/phase11_training_readiness.md`.
- **Voltage bands**: the old GridLLM engine clears against `0.93 <= V <= 1.05`,
  i.e. -7%/+5%, not GB/T 12325's +/-7%; its strict sensitivity band is
  `0.95 <= V <= 1.05`, differing in the lower bound alone, which is the only
  bound this network binds on. The day-ahead market under construction declares
  its own band in `local_da_contracts.RadialNetwork`: `0.93 <= V <= 1.07`.
  A band is a constraint the
  market clears against, never a property to tune the scenarios toward. The
  voltage variables carry no slack, so a cleared day cannot sit outside its
  band at any bus or period; the invariant worth gating is that, not whether a
  given rung *pins*. `baseline_ladder`'s `voltage_binding` is the clearing's
  own active-constraint report — the cleared extremum sits on a band edge — and
  it holds only for a rung stressed enough to need the bound. It is not the
  forced-service diagnostic's answer, and it is not a property of a rung.
- **Scenario scale is declared, never inherited** (`config/scenarios.yaml`).
  `defaults.yaml` holds the IEEE33 benchmark and no study scale. `typical_day`
  is `load_scale_mode: native_peak` with `load_shape: native`, so one shared
  peak-normalized `lambda_t` gives `P_i(t) = P_i_base * lambda_t` and a real
  coincident peak of exactly 3.715 MW. The legacy scenarios are
  `explicit_peak` at 10 MW, tagged `scenario_scale_source: legacy_explicit`.
  Renewable capacity is declared per bus in MW, never derived from
  `base_load`. See `docs/2026-09-18-scenario-revision.md`.
- **Dispatch engines**: `socp` is the primary engine and every reported result
  is cleared with it. `lindistflow` and `dc` are auxiliary and implement
  different markets — DC has no voltage variables, ignores losses, and does not
  model the independent storage fleet at all. See
  `docs/2026-09-18-dispatch-engine-semantics.md`.
- **Economic KPIs**: the research question is answered by `pi_ai`,
  `pi_baseline`, `delta_pi`, `delta_pi_percent` and `p_delta_pi_positive`
  (`counterfactual_eval`), defined on participant payoff from
  `participant_payoff`, never on the clearing objective and never on a training
  reward. A reward is not a payoff.
- **Shed diagnostics** (diagnostic only, not market outcomes): two questions
  that answer different things and must not be conflated.
  `diagnose_typical_day.py --min-shed` clears the same day with total shed
  ranked above every price, so `shed_economic - shed_min` is the load the
  *market declined* to buy and `shed_min` is what the constraints make
  unservable. That is a statement about **market-clear** shed.
  `--no-shed-voltage` has no clearing at all: it forces every unit served, runs
  a power flow per period, and fixes shed at zero by construction to report
  which limit breaks first. It reports the **voltage** band breaking first with
  no line ever reaching its limit. How many periods violate, and how deep the
  sag goes, are properties of the scenario's load rather than of the mechanism,
  so they are reported and never gated.
- **`calibrate_dev_penalty.py`**: Chooses the deviation-penalty weight on a
  fixed B3 + SOCP day with no learning, by how much of the actor gradient the
  regularizer claims and how far it narrows the fleet's quotes. It never
  computes a profit, so the weight cannot be selected on one. See
  `docs/2026-09-18-dev-penalty-calibration.md`.
- **`smoke_matd3.py`**: Environment and policy instrumentation, not training. It
  walks the B3 facilities through the environment and reports what a reward
  curve cannot show — NaN, out-of-box actions, SOC bounds, clearing fallbacks,
  terminal SOC equality, degenerate or corner-collapsed quotes. It never calls
  `trainer.remember()`, so no gradient step runs and its checks describe the
  environment and the action box rather than a learned policy; policy-level
  checks come from `audit_protocol_smoke.check_policy_behaviour` replaying a
  finished run's saved policies.
- **Deviation penalty**: one dimensionless weight `--dev-penalty` on the sum of
  squared **box-normalized** deviations, `d = |a - truthful| / (high - low)`,
  differentiated through the tanh so its pull is bounded and vanishes at the box
  edges. It replaced a per-leg logit-quadratic penalty whose gradient grew
  without bound and pinned the storage fleet at its truthful corner. The frozen
  value is `rl_td3.CALIBRATED_DEV_PENALTY` (`0.10`), the default for both
  `train_rl.py` and `smoke_matd3.py`; a test fails if it drifts from what the
  calibration's selection rule picks. See the calibration doc for the table, the
  rule, and the earlier measurement it superseded.
- **Terminal SOC** is neutralized by the *settlement*, not by a money
  adjustment: both arms are cleared over the whole day with `terminal_soc_equal`
  and the endpoints pinned (`counterfactual_eval.settle_day`). `PayoffBreakdown`
  carries no terminal term.
- **UI language**: Dashboard labels are in Chinese; physical quantities and abbreviations use English.
