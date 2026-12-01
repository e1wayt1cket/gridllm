"""TensorBoard view of a direct-MATD3 run.

`episodes.csv`, `eval_history.json` and `quote_diagnostics.jsonl` stay the
record; this module only turns one finished episode or one validation round
into scalars. Training and validation write disjoint namespaces (`train/`,
`validation/`). The per-block quote detail stays in the JSONL file and only its
per-episode summary reaches TensorBoard.

Nothing here feeds back into the trainer: the writer reads a finished episode's
`out` dict and the trainer's counters, and never advances an RNG, an optimizer
or a step counter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

LEGS = ("charge", "discharge")
TIME_BUCKETS = 4
SOC_BUCKETS = 10


def _summary(values) -> dict:
    values = np.asarray(values, dtype=float)
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return {"p10": float(p10), "p50": float(p50), "p90": float(p90),
            "min": float(values.min()), "max": float(values.max())}


def quote_summaries(rows) -> dict:
    """Aggregate a day's block diagnostics into one record per agent and leg.

    The executed price is the quote the market cleared. A leg's ratios count
    blocks where its gate was open, its executed quote sat on a box edge, an
    exploration draw replaced the map's quote, or the environment's projection
    moved it.
    """
    buckets = {}
    # A full day is 24 blocks; deriving the count keeps the buckets right if a
    # caller hands over a shorter record.
    block_count = max((int(row["block"]) for row in rows), default=-1) + 1
    for row in rows:
        block = int(row["block"])
        time_bucket = min(block * TIME_BUCKETS // max(block_count, 1),
                          TIME_BUCKETS - 1)
        for nm, rec in row["agents"].items():
            for leg, leg_name in enumerate(LEGS):
                key = (nm, leg_name)
                bucket = buckets.setdefault(key, {
                    "price": [], "quantity": [], "gate_open": [],
                    "boundary": [], "explored": [], "shifted": [],
                    "soc": {}, "time": {}})
                indices = (2 * leg, 2 * leg + 1)
                price = float(rec["quotes_executed"][indices[0]])
                bucket["price"].append(price)
                bucket["quantity"].append(
                    float(rec["quotes_executed"][indices[1]]))
                bucket["gate_open"].append(bool(rec["gates"][leg] > 0.0))
                bucket["boundary"].append(float(np.mean(
                    [bool(rec["boundary_hit"][i]) for i in indices])))
                bucket["explored"].append(bool(rec["explored"][leg] > 0.0))
                bucket["shifted"].append(float(any(
                    abs(float(rec["quotes_mapped"][i])
                        - float(rec["quotes_executed"][i])) > 1e-9
                    for i in indices)))
                soc_bucket = min(max(int(float(rec["soc_before"])
                                         * SOC_BUCKETS), 0), SOC_BUCKETS - 1)
                bucket["soc"].setdefault(soc_bucket, []).append(price)
                bucket["time"].setdefault(time_bucket, []).append(price)
    return {key: {
        "price": _summary(bucket["price"]),
        "quantity": _summary(bucket["quantity"]),
        "gate_open": float(np.mean(bucket["gate_open"])),
        "boundary": float(np.mean(bucket["boundary"])),
        "explored": float(np.mean(bucket["explored"])),
        "shifted": float(np.mean(bucket["shifted"])),
        "soc": {bucket: float(np.median(values))
                for bucket, values in bucket["soc"].items()},
        "time": {bucket: float(np.median(values))
                 for bucket, values in bucket["time"].items()},
    } for key, bucket in buckets.items()}


class DirectTensorBoard:
    """Scalar view of one run directory; the files beside it stay the record."""

    def __init__(self, run_dir):
        from torch.utils.tensorboard import SummaryWriter
        self.log_dir = Path(run_dir) / "tensorboard"
        self.writer = SummaryWriter(str(self.log_dir))

    def _scalar(self, tag: str, value, step: int) -> None:
        if value is None or not np.isfinite(float(value)):
            return
        self.writer.add_scalar(tag, float(value), int(step))

    def log_episode(self, step: int, out: dict, *, trainer, seconds: float,
                    unproven_total: int, aborted_total: int,
                    rss_mb) -> None:
        step = int(step)
        names = list(trainer.agent_names)
        count = len(names)
        delay = max(int(trainer.experiment.policy_delay), 1)
        # The parent steps the critics on every update and the actors only when
        # a full buffer exists and `total_steps % delay == 0`.
        warm = max(int(trainer.experiment.batch_size) - 1,
                   int(trainer.experiment.start_steps))
        actor_calls = max(0, step // delay - warm // delay)
        self._scalar("train/progress/global_step", step, step)
        self._scalar("train/progress/episode", trainer.episodes, step)
        self._scalar("train/progress/replay_size", len(trainer.buffer), step)
        self._scalar("train/progress/critic_updates", trainer.updates * count,
                     step)
        self._scalar("train/progress/actor_updates", actor_calls * count, step)

        scale = float(trainer.experiment.fixed_scale)
        fleet = 0.0
        for nm in names:
            payoff = sum(out["per_block"][nm]) * scale
            fleet += payoff
            self._scalar(f"train/econ/unit/{nm}/day_payoff", payoff, step)
        self._scalar("train/econ/fleet/day_payoff", fleet, step)

        diagnostics = out.get("update_diagnostics") or {}
        for key, tag in (
                ("actor_loss_by_agent", "train/loss/actor"),
                ("critic1_loss_by_agent", "train/loss/critic1"),
                ("critic2_loss_by_agent", "train/loss/critic2"),
                ("q1_by_agent", "train/value/q1"),
                ("q2_by_agent", "train/value/q2"),
                ("td_error_by_agent", "train/td_error"),
                ("critic_grad_norm_by_agent", "train/grad_norm/critic"),
                ("actor_grad_norm_by_agent", "train/grad_norm/actor")):
            for nm, value in (diagnostics.get(key) or {}).items():
                self._scalar(f"{tag}/{nm}", value, step)

        for (nm, leg), summary in quote_summaries(
                out.get("quote_diagnostics") or []).items():
            base = f"train/quotes/{nm}/{leg}"
            for name, value in summary["price"].items():
                self._scalar(f"{base}/{name}", value, step)
            for name, value in summary["quantity"].items():
                self._scalar(f"{base}/quantity/{name}", value, step)
            self._scalar(f"{base}/gate_open_ratio", summary["gate_open"], step)
            self._scalar(f"{base}/boundary_hit_ratio", summary["boundary"],
                         step)
            self._scalar(f"{base}/exploration_ratio", summary["explored"],
                         step)
            self._scalar(f"{base}/projection_changed_ratio", summary["shifted"],
                         step)
            for bucket, value in summary["soc"].items():
                self._scalar(f"{base}/soc_bucket_{bucket}/p50", value, step)
            for bucket, value in summary["time"].items():
                self._scalar(f"{base}/time_bucket_{bucket}/p50", value, step)

        self._scalar("train/run/clearing_seconds", seconds, step)
        self._scalar("train/run/clear_unproven_total", unproven_total, step)
        self._scalar("train/run/clearing_aborted_total", aborted_total, step)
        self._scalar("train/run/rss_mb", rss_mb, step)

    def log_abort(self, step: int, *, unproven_total: int,
                  aborted_total: int, rss_mb) -> None:
        step = int(step)
        self._scalar("train/run/clear_unproven_total", unproven_total, step)
        self._scalar("train/run/clearing_aborted_total", aborted_total, step)
        self._scalar("train/run/rss_mb", rss_mb, step)

    def log_validation(self, step: int, rows: dict, *, seconds: float) -> None:
        step = int(step)
        for name, tag in (
                ("mean_fleet_payoff", "validation/fleet/mean_payoff"),
                ("worst_case_mean_fleet_payoff",
                 "validation/fleet/worst_case_mean_payoff"),
                ("median_fleet_payoff", "validation/fleet/median_payoff"),
                ("aborted_days", "validation/fleet/aborted_days"),
                ("positive_days", "validation/fleet/positive_days")):
            self._scalar(tag, rows.get(name), step)
        for nm, value in (rows.get("mean_payoff_by_unit") or {}).items():
            self._scalar(f"validation/unit/{nm}/mean_payoff", value, step)
        for day in rows.get("days", []):
            tag = str(day["pair_id"]).replace("|", "_")
            if day["status"] == "cleared":
                self._scalar(f"validation/day/{tag}/fleet_payoff",
                             sum(day["G_policy"].values()), step)
            else:
                self._scalar(f"validation/day/{tag}/aborted", 1.0, step)
        self._scalar("validation/run/seconds", seconds, step)

    def flush(self) -> None:
        self.writer.flush()

    def close(self) -> None:
        self.writer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
