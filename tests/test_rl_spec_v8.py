"""The V8 action spec names the dense box and keeps the legal band separate."""

from __future__ import annotations

from da_quote_map_v8 import DENSE_BOX_HIGH, LEGAL_CEILING, TRUTHFUL
from rl_spec import get_action_spec
from rl_spec_v8 import ACTION_STORAGE_QUOTE_V8, LEGAL_BAND


def test_the_action_spec_is_registered_under_its_own_name():
    assert get_action_spec("storage_quote_v8") is ACTION_STORAGE_QUOTE_V8
    assert ACTION_STORAGE_QUOTE_V8.version == 8


def test_the_bounds_are_the_dense_box_and_not_the_legal_ceiling():
    bounds = ACTION_STORAGE_QUOTE_V8.bounds
    assert bounds["charge_price"] == (0.0, DENSE_BOX_HIGH[0])
    assert bounds["discharge_price"] == (0.0, DENSE_BOX_HIGH[2])
    assert bounds["discharge_price"][1] < LEGAL_CEILING


def test_the_truthful_point_is_the_v5_vector():
    assert tuple(ACTION_STORAGE_QUOTE_V8.truthful[name]
                 for name in ACTION_STORAGE_QUOTE_V8.action_names) == TRUTHFUL


def test_the_legal_band_is_the_rule_ceiling_and_not_a_clip():
    assert LEGAL_BAND == (0.0, LEGAL_CEILING)
