# Execution accounting policy

Date: 2026-12-03. Applies to every v8 run, its audit and its acceptance record.
The point is to stop three different quantities being read as one: a block the
solver cleared, a transition the buffer holds, and a step the actor trained on.

## Definitions

| Quantity | Written by | Meaning |
| --- | --- | --- |
| `block_steps_nominal` | audit, `episodes_completed * 24` | blocks a completed episode should have produced |
| `block_steps_effective` | audit, the final checkpoint's `counters.total_steps` | blocks whose state advanced the trainer's step counter |
| replay length | the trainer's buffer | transitions a gradient step may sample |
| optimizer updates | checkpoint `counters.updates` | gradient steps actually run |

`block_steps_nominal` is a derived expectation. The other three are measured
from artifacts; none is computed from another.

## Clean day

`rl_da_direct.DirectMATD3Trainer.train_day` collects 24 transitions in
`pending` and, only after block 23 completes, adds all 24 to the buffer and
increments `total_steps` once per insertion. A clean day therefore moves the
counter by 24, the buffer by 24 and the update count by however many batches
`start_steps` and `batch_size` allow.

## Aborted day

`env.step` raises `EpisodeClearingError` for the failing block. No payoff is
computed for it and `pending` is not flushed. `train_day`'s handler adds
`len(pending)` to `total_steps` and re-raises:

```python
except EpisodeClearingError:
    self.total_steps += len(pending)
    raise
```

So on a day that aborts at block 22 with a block-0 start, the counter advances
by 22 and the buffer advances by 0. Measured in
`reports/v8/P1_regression_cases.csv` (`mixed_ep170_block_22`): counter 22,
replay 0. The aborted blocks are solver work, not training data.

The counter is advanced rather than left alone because checkpoint directories
are named from it; leaving it static would make a re-run inside the same round
write into the previous attempt's directory.

## What the audit reports

`audit_run.py` reports the four quantities separately and derives
`abort_loss_block_steps = max(0, block_steps_nominal - block_steps_effective)`.
Abort reasons are counted by code from `episodes.csv`; the loss is not assumed
equal to `aborted_days * 24` because an aborted day may have cleared some
blocks first.

For `FORMAL_1e8b9f3b_seed11` the audit reports `episodes_completed: 900`,
`block_steps_nominal: 21600`, `block_steps_effective: 21027`,
`abort_loss_block_steps: 573`, `aborted_days: 38` and
`abort_reasons: {CLEAR_UNPROVEN: 16, DIRECTIONS_FAILED: 11,
CLEAR_INFEASIBLE: 11}`.

## Budget checks

- The episode budget is checked on `episodes_completed`.
- The block-step floor and ceiling are checked on `block_steps_effective`, the
  counter. A budget can be met in nominal terms and missed effectively.
- The floor is the declared `block_steps_effective_floor`, not
  `block_steps_per_seed_min`. They are equal when every training day is
  qualified and diverge as soon as the certificate removes days from the fixed
  calendar; grading the counter against the nominal minimum would mark a
  correct 12-round pass as a shortfall.
- A shortfall is `NO_GO_EXECUTION_SHORTFALL`, not a protocol violation; a
  protocol violation is reported separately. Neither is cleared by the other.
- Every shortfall names its cause (`shortfall_cause`): `too_few_episodes` when
  the completed episodes could not reach the floor at all, `aborted_days` when
  they could and the days' aborts consumed the margin. The second is a property
  of the policy's quotes, not of the round budget; the report must say so
  instead of presenting it as undertraining.

## Not counted

- Lookahead periods: 16 per block beyond the 4 committed ones, solved but not
  counted as steps.
- Price-certification probes: about 20 solves per block, not steps.
- Validation clears and round-level summaries: wall-clock work, no steps.
- A block that raises inside `env.step` after a partial solve: no step, because
  no transition exists.

## Fixed training calendar

The 90-day training block is fixed. A day the certificate does not admit is
not swapped, and the certification threshold is not relaxed to fill the block:
substitution would change the season and price structure, and would confound
"certificate rejected the day" with "the calendar changed".

| Rule | Decision |
| --- | --- |
| Training calendar | fixed, never re-drawn |
| A day without a passing certificate | produces no effective training step; the episode aborts |
| Certification threshold | unchanged |
| Effective-step floor | `>= 21600` |
| Rounds | `ceil(21600 / (24 * qualified_train_days))`, computed from the full 136-day certificate |
| Nominal steps | recorded separately |
| Abort loss | counted separately, never as an effective step |
| Maximum rounds | frozen before launch; above it, stop for protocol review |

Measured 2026-12-04: 80 of the 90 training days are eligible, so a pass yields
1920 effective steps and the floor needs **12 rounds**; the frozen maximum is
**15**. Budget block in `V8_candidate_008` (`fb77ed15`): `minimum_rounds: 12`,
`exposures_per_day_max: 15`, 1080-1350 episodes, 25920-32400 nominal block
steps. 12 rounds give 23040 effective steps against the 21600 floor; 15 give
28800. A run that ends below 21600 effective inside 15 rounds is
`NO_GO_EXECUTION_SHORTFALL`, not a reason for more rounds.

A changed budget is a protocol change: regenerate the manifest and re-run the
gate; never edit a frozen config to absorb the loss.

## Rules

- Never backfill `total_steps` for a lost day, and never re-run an aborted day
  to replace its record. The abort is evidence.
- Never delete or rewrite `episodes.csv` rows of aborted days.
- Report nominal and effective together; a bare "900 episodes" does not state
  how many blocks reached the buffer.
- A run may not be presented as meeting a block-step budget on its nominal
  figure.
- Resume restarts at the checkpoint's episode and step counter; the accounting
  above is cumulative across resumes and is read from the final checkpoint.
