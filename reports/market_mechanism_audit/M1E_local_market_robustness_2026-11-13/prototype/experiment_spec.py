"""Solver-independent declarations for the isolated local day-ahead audit."""
from __future__ import annotations

import itertools
import math

T = 96
DT = 0.25
ESS_NAMES = ("ESS9", "ESS14", "ESS17", "ESS27")
CAPS = (4.0, 5.0, 6.0, 7.0, None)
NETWORKS = ("line50_q2.0", "ieee33_standard")
SCHEMA = 2
BASES = ("external_last_price", "external_day_mean", "zero",
         "own_bus_last_lmp", "fleet_day_mean_lmp")
RATES = (0.0, 50.0, 100.0, 150.0)
OFFERS = (0.0, 25.0, 50.0, 100.0, 150.0, 300.0, 600.0)


def curve(value, name, upper):
    values = [float(value)] * T if isinstance(value, (int, float)) else list(value)
    if len(values) != T:
        raise ValueError(f"{name} must contain {T} periods")
    values = [float(v) for v in values]
    if any(not math.isfinite(v) or v < 0 or v > upper for v in values):
        raise ValueError(f"{name} outside [0, {upper}]")
    return values


def normalize_bids(bids, storage, price_upper=600.0):
    if set(bids) != set(storage):
        raise ValueError("A bid is required for every storage resource")
    normalized = {}
    fields = {"charge_quantity", "charge_price", "discharge_quantity", "discharge_price"}
    for name, bid in bids.items():
        if not isinstance(bid, dict) or set(bid) != fields:
            raise ValueError("Legacy quote tuples are unsupported; use four explicit curves")
        spec = storage[name]
        normalized[name] = {
            key: curve(bid[key], key, float(spec.p_ch_max if key == "charge_quantity"
                       else spec.p_dis_max if key == "discharge_quantity" else price_upper))
            for key in sorted(fields)
        }
    return normalized


def bid_curves(spec):
    bids = {nm: dict(charge_quantity=0.4, discharge_quantity=0.4,
                    charge_price=0.0, discharge_price=0.0) for nm in ESS_NAMES}
    for nm in ESS_NAMES:
        bids[nm].update(spec.get("bids", {}).get(nm, {}))
    return bids


def select_pairs(pairs, sample):
    if len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate training pairs")
    if sample == "full53":
        if len(pairs) != 53:
            raise ValueError("Expected 53 authorized training pairs")
        return list(pairs)
    if sample == "smoke":
        return pairs[:1]
    if sample != "stratified12":
        raise ValueError("Unknown sample")
    selected = []
    for month, count in ((7, 1), (8, 3), (10, 3), (11, 2), (12, 3)):
        candidates = sorted(p for p in pairs if int(p.split("|")[0][5:7]) == month)
        if len(candidates) < count:
            raise ValueError(f"Insufficient training pairs in month {month}")
        indices = [0] if count == 1 else [i * (len(candidates) - 1) // (count - 1)
                                          for i in range(count)]
        selected.extend(candidates[i] for i in indices)
    return selected


def scenarios():
    """One-factor experiments, with an explicit paired reference per arm."""
    specs = []
    for cap in CAPS:
        tag = "unlimited" if cap is None else str(int(cap))
        base = f"cap{tag}_baseline"
        common = dict(cap_mw=cap, export_limit_mw=2.5, price_scale=1.0, price_upper=600.0)

        def add(suffix, group, bids=None, reference=base, **changes):
            spec = dict(common, id=f"cap{tag}_{suffix}", group=group,
                        reference_id=reference, bids=bids or {})
            spec.update(changes)
            specs.append(spec)

        add("baseline", "baseline", reference=None)
        for offer in OFFERS:
            add(f"fleet_{offer:g}", "fleet", {n: {"discharge_price": offer} for n in ESS_NAMES},
                common_offer=offer)
        for name in ESS_NAMES:
            for offer in (50.0, 150.0, 400.0):
                add(f"{name}_{offer:g}", "individual", {name: {"discharge_price": offer}},
                    unit=name, common_offer=offer)
        for high in itertools.combinations(ESS_NAMES, 2):
            add("opposed_" + "_".join(high), "opposed",
                {n: {"discharge_price": 600.0} for n in high})
        for price in (0.0, 50.0, 150.0, 300.0):
            add(f"charge_price_{price:g}", "charge_price",
                {n: {"charge_price": price} for n in ESS_NAMES}, common_offer=price)
        for direction in ("charge", "discharge"):
            for fraction in (0.0, 0.5, 1.0):
                add(f"{direction}_quantity_{fraction:g}", "quantity",
                    {n: {f"{direction}_quantity": fraction * 0.4} for n in ESS_NAMES},
                    quantity_direction=direction, quantity_fraction=fraction)
        for scale in (0.8, 1.2):
            ref = f"cap{tag}_price_{scale:g}_baseline"
            add(f"price_{scale:g}_baseline", "external_price_baseline", reference=None,
                price_scale=scale)
            for offer in OFFERS:
                add(f"price_{scale:g}_fleet_{offer:g}", "external_price",
                    {n: {"discharge_price": offer} for n in ESS_NAMES},
                    reference=ref, price_scale=scale, common_offer=offer)
        for upper in (300.0, 1500.0):
            ref = f"cap{tag}_upper_{upper:g}_baseline"
            add(f"upper_{upper:g}_baseline", "quote_limit_baseline", reference=None,
                price_upper=upper)
            for offer in sorted(set(min(v, upper) for v in OFFERS) | {upper}):
                add(f"upper_{upper:g}_fleet_{offer:g}", "quote_limit",
                    {n: {"discharge_price": offer} for n in ESS_NAMES}, reference=ref,
                    price_upper=upper, common_offer=offer)
        ref = f"cap{tag}_export_unlimited_baseline"
        add("export_unlimited_baseline", "export_baseline", reference=None, export_limit_mw=None)
        for offer in OFFERS:
            add(f"export_unlimited_fleet_{offer:g}", "export",
                {n: {"discharge_price": offer} for n in ESS_NAMES}, reference=ref,
                export_limit_mw=None, common_offer=offer)
    if len({s["id"] for s in specs}) != len(specs):
        raise ValueError("Scenario identifiers must be unique")
    return specs
