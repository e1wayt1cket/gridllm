"""The clearing window declared against the rule's bid band.

`local_da_days.window_day` declares the clearing's own bid interval as 0-600,
a research interval, and `validate_day` refuses any quote outside it. A v8
policy's dense box reaches 900 and its tail reaches 1499.3, so those quotes had
no clearing path. `第四十五条` and `附件六 第六节 说明 5` put every declared
energy price inside `[0, 1500]`, and the clearing imposes no band of its own;
the declaration band is the only interval the market's participants answer to.

The v7 builder is frozen and keeps its 0-600 interval, so its runs stay
reproducible. This module declares the band on the same window rather than
re-deriving it.
"""

from __future__ import annotations

from dataclasses import replace

from local_da_days import window_day

#: `第四十五条`'s declaration range. It equals
#: `da_quote_map_v8.LEGAL_CEILING` by rule, not by construction: the ceiling
#: bounds what a policy may post, this band bounds what the clearing accepts,
#: and a test holds them equal so a divergence surfaces instead of propagating.
CLEARING_BID_BAND_CNY_MWH = (0.0, 1500.0)


def window_day_v8(pair, t_start, t_end, *, soc, quotes):
    """A v7 clearing window with its bid interval set to the rule's band."""
    day = window_day(pair, t_start, t_end, soc=soc, quotes=quotes)
    lower, upper = CLEARING_BID_BAND_CNY_MWH
    return replace(day, bid_price_lower=lower, bid_price_upper=upper)
