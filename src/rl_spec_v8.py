"""The V8 storage quote spec: the dense box, and the legal band beside it.

The action keeps `storage_quote_v5`'s four-entry shape -- price and quantity per
leg -- so a v8 policy is the same actor with a wider price range. Two ranges
exist and only the first is a bound:

* the **dense box** `(0, 150) x (0, 0.4) x (0, 900) x (0, 0.4)` is what the
  environment clips to and what the anchor normalises by;
* the **legal band** `0-1500` is `第四十五条`'s declaration range, which the
  quote map reaches only through its saturating tail and which
  `da_quote_map_v8.explore_legal_tail` samples independently.

150 is the charge leg's dense exploration range. It is **not** a regulatory
limit, and no rule names it; `第四十五条` and `附件六 第六节 说明 5` name 1500 for
every declared energy price.
"""

from __future__ import annotations

from rl_spec import ActionSpec, register_action_spec

from da_quote_map_v8 import DENSE_BOX_HIGH, LEGAL_CEILING, TRUTHFUL


ACTION_STORAGE_QUOTE_V8 = ActionSpec(
    name="storage_quote_v8",
    version=8,
    action_names=("charge_price", "charge_quantity",
                  "discharge_price", "discharge_quantity"),
    bounds={"charge_price": (0.0, DENSE_BOX_HIGH[0]),
            "charge_quantity": (0.0, DENSE_BOX_HIGH[1]),
            "discharge_price": (0.0, DENSE_BOX_HIGH[2]),
            "discharge_quantity": (0.0, DENSE_BOX_HIGH[3])},
    truthful={"charge_price": TRUTHFUL[0], "charge_quantity": TRUTHFUL[1],
              "discharge_price": TRUTHFUL[2], "discharge_quantity": TRUTHFUL[3]},
)
register_action_spec(ACTION_STORAGE_QUOTE_V8)

#: The legal declaration band, for the tail search only -- never a clip.
LEGAL_BAND = (0.0, LEGAL_CEILING)

#: The differential reward's reference arm: the anchored agent posts this
#: fixed quote, every other agent keeps its current bid. It is not the anchor
#: target -- the regulariser pulls toward `TRUTHFUL` -- and not a policy target.
REWARD_REFERENCE_QUOTE = (0.0, 0.4, 375.0, 0.4)
