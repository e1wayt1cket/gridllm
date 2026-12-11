"""The direct-training action spec: the declared band is the executable box.

`storage_quote_v8` clips execution to the dense exploration box
`(150, 0.4, 900, 0.4)`, so a quote the map's saturating tail carries past 900 is
truncated before the market sees it. Direct training keeps that dense box for
the actor's resolution and the regularizer's normalisation, but executes the
whole band the rule allows: `第四十五条` declares every energy price in
0-1500 CNY/MWh. The four-entry interface and the truthful point are unchanged.
"""

from __future__ import annotations

from da_quote_map_v8 import DENSE_BOX_HIGH, LEGAL_CEILING, TRUTHFUL
from rl_spec import ActionSpec, register_action_spec

ACTION_STORAGE_QUOTE_DIRECT = ActionSpec(
    name="storage_quote_direct_v8",
    version=8,
    action_names=("charge_price", "charge_quantity",
                  "discharge_price", "discharge_quantity"),
    bounds={"charge_price": (0.0, LEGAL_CEILING),
            "charge_quantity": (0.0, DENSE_BOX_HIGH[1]),
            "discharge_price": (0.0, LEGAL_CEILING),
            "discharge_quantity": (0.0, DENSE_BOX_HIGH[3])},
    truthful={"charge_price": TRUTHFUL[0], "charge_quantity": TRUTHFUL[1],
              "discharge_price": TRUTHFUL[2], "discharge_quantity": TRUTHFUL[3]},
)
register_action_spec(ACTION_STORAGE_QUOTE_DIRECT)
