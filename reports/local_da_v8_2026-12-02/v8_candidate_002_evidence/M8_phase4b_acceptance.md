# M8 Phase 4b: acceptance evidence

Date: 2026-11-30. Scope: the full `tests/` run and the offline critic
diagnostic over quotes 325 / 375 / 484, before any formal v8 launch. The
implementation record is `M8_phase4_execution.md`.

Verdict vocabulary as in `.claude/rules/reporting.md`.

## 1. Full test suite

`PASS` — run in seven batches of `tests/test_*.py` under
`C:/Users/26036/.conda/envs/energy_env/python.exe`, each batch a fresh process
with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src`, `-q
-p no:cacheprovider`, log `/tmp/pytest_full_q2.log`.

| Batch | Files | Result |
| --- | --- | --- |
| 1 | [0,19] | 193 passed, 14 deselected |
| 2 | [20,39] | 282 passed, 5 deselected |
| 3 | [40,59] | 280 passed, 5 deselected |
| 4 | [60,79] | 275 passed, 9 deselected, 4 warnings |
| 5 | [80,99] | 133 passed |
| 6 | [100,119] | 299 passed, 9 deselected |
| 7 | [120,139] | 243 passed, 17 deselected |

Total `1705 passed, 0 failed, 59 deselected` across all 140 files; every batch
exited 0 (`DONE` in the log).

The same suite run before the environment repair reported one failure,
`tests/test_formal_ensemble.py::test_every_consumer_reads_the_declared_comparison_set`,
with `AttributeError: matplotlib has no attribute use`. The cause was the
`energy_env` installation: `matplotlib/__init__.py` was absent and the package
directory held only fragments, so `import matplotlib` produced a namespace
package. `pip install --force-reinstall --no-deps matplotlib==3.7.2` restored
it, and the test then passed under the same interpreter (1 passed in 6.45 s).
The first suite run also collected 139 files rather than 140, because the
diagnostic test file `tests/test_diagnose_critic_quotes_v8.py` post-dates it;
the 4-test difference accounts for the batch-count drift between the two runs.

Not the code under test: the failure reproduced and cleared with the
interpreter, not with a source change.

## 2. The quote diagnostic

`tools/diagnose_critic_quotes_v8.py` samples reference-arm states by walking
`LocalDABiddingEnvV8` with every unit at `[0.0, 0.4, 375.0, 0.4]`, then at each
sampled block clears the one-block counterfactual for each unit and
`q in {325, 375, 484}` with every other unit at the reference. The target is
`(payoff_i - reference_payoff_i) / 100`, the same scale the trainer uses. A
critic of the trainer's own architecture is fitted to those cleared
differentials on fit days, early-stopped on select days and scored on holdout
days over three seeds. This measures whether the immediate differential is
learnable; it is not a TD-trained critic.

### 2.1 Signal

`PASS` — the signal scan ran (`reports/v8/critic_diagnostic/signal_scan.json`):
1 fit day, 1 select day, 6 holdout days, blocks 8 / 14 / 20, 24 states,
216 clears, no failed day.

| Pair | n | median abs | p90 abs | max abs | above hinge floor 0.10 |
| --- | --- | --- | --- | --- | --- |
| 325 vs 375 | 72 | 7.6e-10 | 0.5946 | 1.3121 | 0.250 |
| 375 vs 484 | 72 | 0.0 | 0.2497 | 0.8234 | 0.181 |
| 325 vs 484 | 72 | 4.1e-10 | 0.6338 | 1.3121 | 0.375 |

Most states price identically under all three quotes (median 0), but about a
quarter of the 325-against-375 states clear more than 10 CNY apart, so the
hinge floor is reachable on part of the state space. A diagnostic that
reported only the mean would call this signal empty; the distribution does
not.

### 2.2 Valuation fit

`FAIL` — the scored run completed: `reports/v8/critic_diagnostic/
critic_quote_order_v8.json`, 12 fit / 2 select / 4 holdout days, 126 states,
1134 clears, no failed day, three fit seeds per agent, the four holdout days
2021-07-30, 2021-07-27, 2022-10-30 and 2021-07-21. The recorded blocks are the
tool's default `2 5 8 11 14 17 20` (the `--blocks 8 14 20` argument was not
passed), so the scored states include early-day blocks where the signal scan
measured exact ties.

Per agent, over the three seeds (holdout states with a usable spread after the
0.1 CNY tie tolerance):

| Agent | Pair | usable n | accuracy | separation | rank accuracy |
| --- | --- | --- | --- | --- | --- |
| ESS9 | 325 vs 375 | 8/8/8 | 1.0/1.0/1.0 | 0.073–0.271 | 0.889 ×3 |
| ESS9 | 375 vs 484 | 2/2/2 | 1.0/1.0/1.0 | 0.019–0.106 | |
| ESS14 | 325 vs 375 | 9 | **1.0 / 0.0 / 1.0** | 0.017–0.209 | 1.0 / **0.0** / 1.0 |
| ESS17 | 325 vs 375 | 8 | 1.0 ×3 | 0.066–0.216 | 0.889 ×3 |
| ESS27 | 325 vs 375 | 7 | **0.857 ×3** | 0.024–0.151 | 0.875 ×3 |

Across all 36 agent–pair–seed cells: mean accuracy `0.96`; 32 cells are `1.0`,
one cell is `0.0` and three are `0.857`; predicted separation is below half the
real gap in `33 of 36` cells, median `0.188`; and the false-positive rate at
actual ties is `1.0` in **every** cell — wherever the clearing shows no
difference (|gap| ≤ 0.001) the fitted critic predicts one larger than 0.001.
Holdout RMSE is `0.105–0.117` against an actual spread of `0.112–0.120`, and
only `6–10 %` of holdout rows clear the 0.10 hinge floor.

What that measures: a critic of the trainer's architecture can recover the
sign of a real adjacent-quote spread on most usable states, but it does not do
so stably — one of three identical-data seeds inverts 325 against 375 on all
nine usable ESS14 states — and it compresses real differences to about a fifth
of their size while inventing differences at ties. At the hinge's own 0.10
floor the invented and the real advantages have the same magnitude, and on
these days at most one row in ten has any advantage to ground the hinge at
all.

`NOT_TESTED` — whether a TD-trained v8 critic behaves the same way. This is a
supervised fit to the immediate one-block differential, not a trained critic;
no v8 policy or critic exists. The small holdout (four days; 2–9 usable states
per agent-pair) also bounds every number in the table.

## 3. Consequence

The user's gate is that both items pass before a formal-training authorization
request. Item 1 passes. Item 2 does not: the critic cannot stably separate the
adjacent quotes (one seed inverts, separations are compressed, and ties are
reported as differences at the floor scale). `BLOCKED` — no formal launch is
requested, no v8 finalize is run, and no economic formula is changed.

The stated stop rule applies: the probe's own evidence says a large-scale run
is not authorised on this critic. Two separable causes are on record and are
not decided here:

- the quote usually does not price at a block: `375 vs 484` has a usable spread
  in only 2–5 of 12 holdout states per agent, and only 6–10 % of rows reach the
  hinge floor;
- the fitted critic under-separates and fabricates ties, which is the
  stability question the gate asks.

A larger holdout or a run of the same probe over the full 53 training days
would tighten the estimate but is not a code change to the environment. It is
not started.
