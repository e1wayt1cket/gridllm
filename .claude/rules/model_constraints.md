# Model constraints

Applies to any change to the environment, action, reward, gate or trainer.

## Episode

- 24 blocks per day; 4 committed periods and 16 lookahead periods per block.
- v6: the storage reference SOC starts and ends at 0.5, enforced only in the
  day-end window. v7 and v8: `terminal_soc.mode: free` with initial 0.5; the
  endpoint is valued by the settlement inventory term and never pinned.
- The network is `line50_q2.0`. The v7 and v8 day-ahead clearing engine is the
  exact MIP dispatch with a binary charge/discharge disjunction and
  fixed-direction conditional pricing in `local_da_clearing.py`; `socp`
  remains the legacy GridLLM engine for the older scenarios.
- Cycle cost is 100 CNY/MWh.

## Accounting

- Node LMP and the PCC exogenous price are different objects. Settlement uses
  the two-settlement ledger; a clearing objective is not a participant payoff.
- B1 is terminal-neutral and pays at block 23 only. Payoff differences must
  match the settlement ledger.
- The research KPIs are `pi_ai`, `pi_baseline`, `delta_pi`,
  `delta_pi_percent` and `p_delta_pi_positive`. A training reward is not a
  payoff.

## Interfaces

- Observation `v7_12d`, 12 dimensions, for v7 and v8. `v6_12d` remains the
  historical v6 spec.
- Action `storage_quote_v5` for v7 and `storage_quote_direct_v8` for v8: four
  entries per unit (price and quantity per leg), four ESS in order ESS9, ESS14,
  ESS17, ESS27. The direct spec executes the rule's `[0, 1500]` CNY/MWh price
  band; the dense actor box stays `(150, 0.4, 900, 0.4)`.
  `storage_quote_v4` and `storage_quote_v8` are historical.
- Gate: 8 total, straight-through Bernoulli estimator.
- Quote map `storage_quote_v5` for v7 and `storage_quote_v8` for v8;
  `linear_core_v1` is historical.
- Actor 256-128-4; centralized twin critic 256-256.
- v8 reward: the settled day payoff (`B`, no C2, no differential reward, no
  anchor, no hinge), gamma 1.0, fixed scale 100. v7 remains `B_C2`, gamma 0.99.

A change to an interface requires a new candidate id and a new frozen manifest.
Changing one in place is not a model improvement; it is a protocol change.

## Enforcement

- The sealed v7 code manifest pins 33 sources; the finalised v8 code manifest
  (`V8_candidate_009`, `GO_FORMAL_TRAINING`) pins 51 sources and 18 tests.
- `formal_training_code_manifest.json` includes the audit and test files that
  pin the interfaces.
- Frozen-file edits are denied by `.claude/hooks/protect_frozen.py` for the
  sealed v7 set. The v8 pins are enforced by `src/run_formal_training_v8.py
  --check` (`code_sources_match`, `code_tests_match`); the hook extension is
  pending explicit user direction.
