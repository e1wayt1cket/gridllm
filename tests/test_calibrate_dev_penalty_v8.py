"""The v8 calibration keeps the 375 reference and the truthful anchor apart."""

import calibrate_dev_penalty_v8 as cal


def row(lam, spread, qty, share, corner=0.0):
    return {"lambda": lam, "action_spread": spread, "mean_quantity_mw": qty,
            "grad_ratio": share, "price_deviation_after_probe": 0.0,
            "quantity_deviation_after_probe": 0.0, "corner_fraction": corner}


def test_the_two_arms_are_the_declared_ones():
    assert cal.TRUTHFUL == (0.0, 0.4, 0.0, 0.4)
    assert cal.REWARD_REFERENCE_QUOTE == (0.0, 0.4, 375.0, 0.4)


def test_the_rule_picks_the_largest_admissible_weight():
    rows = [row(0.0, 10.0, 0.30, 0.0),
            row(0.05, 9.0, 0.30, 0.30),
            row(0.10, 9.0, 0.30, 0.60),   # over the half-gradient cap
            row(0.25, 9.0, 0.10, 0.20)]   # withholds the quantity
    selection = cal.select_v7({"rows": rows})
    assert selection["selected_lambda"] == 0.05
    assert selection["max_gradient_share"] == 0.50


def test_a_constant_quote_at_the_truthful_corner_is_a_collapse():
    assert cal.collapsed(row(0.1, 0.0, 0.3, 0.1, 1.0)) is True
    assert cal.collapsed(row(0.1, 5.0, 0.3, 0.1, 1.0)) is True
    assert cal.collapsed(row(0.1, 5.0, 0.3, 0.1, 0.5)) is False


def test_no_admissible_weight_falls_back_to_zero():
    rows = [row(0.0, 10.0, 0.30, 0.0), row(0.10, 9.0, 0.30, 0.60)]
    selection = cal.select_v7({"rows": rows})
    assert selection["selected_lambda"] == 0.0
