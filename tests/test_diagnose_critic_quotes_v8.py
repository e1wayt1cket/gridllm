"""The quote diagnostic changes one agent's discharge price and nothing else."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import diagnose_critic_quotes_v8 as tool  # noqa: E402


def test_the_quote_only_moves_the_discharge_price():
    assert np.array_equal(tool.quote_for(375.0), tool.REFERENCE)
    quote = tool.quote_for(484.0)
    assert quote.tolist() == [0.0, 0.4, 484.0, 0.4]


def test_the_joint_action_replaces_only_the_named_agent():
    action = tool.joint_action(1, 325.0, 4).reshape(4, 4)
    for j in range(4):
        expected = tool.quote_for(325.0) if j == 1 else tool.REFERENCE
        assert np.array_equal(action[j], expected)


def test_pairwise_agreement_and_separation():
    actual = {375.0: np.array([0.0, 0.0, 0.0]), 484.0: np.array([0.02, -0.02, 0.0])}
    perfect = tool.pair_metrics(actual, actual, 375.0, 484.0)
    assert perfect["n"] == 2
    assert perfect["accuracy"] == 1.0
    assert perfect["separation"] == 1.0
    assert perfect["tie_false_positive"] == 0.0
    flipped = {375.0: np.zeros(3), 484.0: -np.array([0.02, -0.02, 0.0])}
    assert tool.pair_metrics(actual, flipped, 375.0, 484.0)["accuracy"] == 0.0


def test_the_rank_counts_only_states_with_a_usable_spread():
    actual = {325.0: np.array([0.0, 0.01]),
              375.0: np.array([0.0, 0.02]),
              484.0: np.array([0.0, 0.03])}
    predicted = {325.0: np.array([0.0, 0.0]),
                 375.0: np.array([0.0, 0.5]),
                 484.0: np.array([0.0, 0.9])}
    report = tool.sign_agreement(actual, predicted)
    assert report["rank"]["n"] == 1
    assert report["rank"]["accuracy"] == 1.0
