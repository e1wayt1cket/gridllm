"""grid.py
Network topology builder, agent factory, and day-ahead price curve generator.
Reads default parameters from config/defaults.yaml; accepts optional overrides.
"""
# Pre-load ortools to work around DLL load order issue in pandapower
from ortools.linear_solver import pywraplp  # noqa: F401

import numpy as np
import pandapower as pp
import pandapower.networks as pn
from typing import Any, Dict, List, Optional

from models import MarketConfig, StorageSpec, Agent
from config_loader import (
    get_default, get_prosumer_cfg, get_load_type_cfg, load_defaults,
)


_net_cache: Optional[pp.pandapowerNet] = None
_net_cache_cfg: Optional[tuple] = None


def build_base_network(config: MarketConfig) -> pp.pandapowerNet:
    global _net_cache, _net_cache_cfg
    mult = config.network.line_capacity_multiplier
    base_ka = get_default("network.base_ampacity_ka", 0.50)
    min_ka = get_default("network.min_line_ka", 0.15)
    max_ka = get_default("network.max_line_ka", 0.80)
    line_overrides = config.network.line_capacity_overrides or get_default("network.line_capacity_overrides", {})
    z_scale = float(config.network.line_impedance_scale)
    # The case name belongs in the key: two cases can agree on every ampacity
    # parameter and still be different networks, and a cache that compared only
    # the parameters would return the first one built.
    net_name = get_default("network.name", "case33bw")
    cache_key = (net_name, mult, base_ka, min_ka, max_ka,
                 tuple(sorted(line_overrides.items())), z_scale)
    if _net_cache is not None and _net_cache_cfg == cache_key:
        return _net_cache
    net = getattr(pn, net_name)()
    # Line ampacity from thermal limit: I_max ∝ sqrt(1/R), i.e. thinner
    # conductor → higher R → lower ampacity. The 1/sqrt(R) form follows
    # from conductor cross-section ∝ 1/R and thermal limit ∝ sqrt(A).
    # Clipped to [min_ka, max_ka] to avoid extremes from near-zero R or
    # very thin lines that might otherwise get unrealistically low ratings.
    for idx in net.line.index:
        r_ohm = net.line.at[idx, 'r_ohm_per_km'] * net.line.at[idx, 'length_km']
        net.line.at[idx, 'max_i_ka'] = float(np.clip(
            base_ka / np.sqrt(max(r_ohm, 0.005)), min_ka, max_ka))
    net.line["max_i_ka"] = net.line["max_i_ka"] * mult
    # Per-line capacity overrides — applied after global multiplier
    for line_idx, ov_mult in line_overrides.items():
        if line_idx in net.line.index:
            net.line.at[line_idx, 'max_i_ka'] *= ov_mult
    # Impedance scaling comes last so ampacity stays the installed conductor's.
    if z_scale != 1.0:
        net.line["r_ohm_per_km"] *= z_scale
        net.line["x_ohm_per_km"] *= z_scale
    _net_cache = net
    _net_cache_cfg = cache_key
    return net  # type: ignore


def _common_noise(T: int, sigma: float, seed: int) -> np.ndarray:
    """One multiplicative error factor per period, shared by every bus.

    Unlike `_noisy_load`, this does not vary bus by bus: a single factor per
    period keeps the fleet's nodal *shape* intact, which is what lets one
    `lambda_t` describe every bus at once.
    """
    rng = np.random.RandomState(seed)
    return np.clip(1.0 + rng.normal(0.0, sigma, size=T), 0.0, None)


def _noisy_load(x: np.ndarray, sigma: float = 0.1, seed: int = None,
                cap: float = None) -> np.ndarray:
    """Apply multiplicative Gaussian noise, clipped to [0, cap].

    `cap` is the installed capacity in MW when the array is a generator
    output. Noise multiplies the profile, so without the upper clip a bus can
    be dispatched above its nameplate -- a physical impossibility that the
    clearing would then price as real energy.
    """
    rng = np.random.RandomState(seed) if seed is not None else np.random
    return np.clip(x * (1 + rng.normal(0, sigma, size=x.shape)), 0, cap)


def _make_load_profile(
    hours: np.ndarray,
    load_type: str,
    load_cfg: dict,
    shape: str = "diversified",
) -> np.ndarray:
    """The diurnal multiplier for one bus.

    Three shapes, and the difference is what each one normalizes:

    `diversified` is the legacy per-load-type shape, a per-unit profile with
    mean 1.0 and a per-type phase shift and amplitude blend. Because the types
    peak at different hours, no single multiplier describes the whole fleet.

    `native` is one shared shape for every bus, normalized so its **peak** is
    1.0. That is what makes `P_i(t) = P_i_base * lambda_t` hold bus by bus with
    the same `lambda_t`, and therefore what makes the fleet's peak exactly the
    sum of the native bus demands. No type overrides apply: a phase shift or an
    amplitude blend would give each type its own multiplier again.

    A per-bus industry *shape* used to be a third option here, reading the
    standard industry artifact. It was retired when `typical_day_industry`
    moved onto the node-load ledger: the ledger carries the composed absolute
    load, so a second, relative route to industry load would have been a second
    thing to keep in step with it, and the one that could not express a
    magnitude. Measured industry load reaches the network through
    `scenarios.single_day_case` or not at all.
    """
    if shape == "native":
        prof = load_profile(
            hours,
            morning_peak_hour=load_cfg.get("morning_peak_hour", 8.0),
            morning_peak_amplitude=load_cfg.get("morning_peak_amplitude", 0.30),
            morning_peak_width=load_cfg.get("morning_peak_width", 3.0),
            evening_peak_hour=load_cfg.get("evening_peak_hour", 19.0),
            evening_peak_amplitude=load_cfg.get("evening_peak_amplitude", 0.50),
            evening_peak_width=load_cfg.get("evening_peak_width", 4.0),
            night_base=load_cfg.get("night_base", 0.60),
        )
        peak = float(np.max(prof))
        if peak <= 0:
            raise ValueError("the native load shape peaks at zero")
        return prof / peak

    if shape != "diversified":
        raise ValueError(
            f"unknown load shape {shape!r}; expected 'native' or "
            f"'diversified'")

    ov = load_cfg.get("type_overrides", {}).get(load_type, {})
    return load_profile(
        hours,
        morning_peak_hour=load_cfg.get("morning_peak_hour", 8.0),
        morning_peak_amplitude=load_cfg.get("morning_peak_amplitude", 0.30),
        morning_peak_width=load_cfg.get("morning_peak_width", 3.0),
        evening_peak_hour=load_cfg.get("evening_peak_hour", 19.0),
        evening_peak_amplitude=load_cfg.get("evening_peak_amplitude", 0.50),
        evening_peak_width=load_cfg.get("evening_peak_width", 4.0),
        night_base=load_cfg.get("night_base", 0.60),
        phase_shift=ov.get("phase_shift_hours", 0.0),
        amplitude_scale=ov.get("amplitude_scale", 1.0),
    )


#: Defaults for a scenario that declares no scale of its own. Kept as the
#: legacy behaviour so an old scenario built by an old config is unchanged.
_DEFAULT_SCALE_SPEC = {
    "mode": "explicit_peak",
    "peak_load_mw": None,
    "shape": "diversified",
    "pv_bus_mw": {},
    "wind_bus_mw": {},
}


def native_nominal_demand_mw(net) -> float:
    """The network's own nominal active demand (MW).

    Read live from the network rather than configured, so it cannot drift from
    the benchmark it is meant to be.
    """
    return float(net.load.p_mw.sum())


def create_agents_from_network(
    net: pp.pandapowerNet,
    T: int,
    with_wind: bool = False,
    scale: Optional[dict] = None,
    node_load_mw: Optional[Dict[int, np.ndarray]] = None,
) -> List[Agent]:
    """Create Agent list from network, reading defaults from config/defaults.yaml.

    `scale` is the scenario's declaration of its own operating scale (see
    `config/scenarios.yaml`). It carries four things that used to be one number
    in `defaults.yaml`:

      mode          "native_peak" pins the day's coincident peak to the
                    network's own nominal demand; "explicit_peak" pins it to
                    `peak_load_mw`.
      peak_load_mw  the target for "explicit_peak".
      shape         "native" (one shared peak-normalized lambda_t for every
                    bus) or "diversified" (per-load-type shapes).
      pv_bus_mw /   installed renewable capacity per bus, in MW. Explicit
      wind_bus_mw   because a capacity derived from the local load cannot be
                    defended as a property of the study rather than of the load.

    `node_load_mw` supplies an **absolute per-bus load** from a node-load
    ledger, and it replaces the shape-and-rescale path rather than feeding it:

      * `load_forecast` and `load_real` come from the ledger, both exactly, so
        the fleet carries the ledger's load and not a realization of it;
      * `base_load` is left as the bus's own `p_mw`, because it sizes the
        storage and inverter on the bus. It is a **device rating** here, not the
        load, and a ledger whose level differs must not resize the equipment;
      * the coincident-peak rescale is **skipped**. That step exists to put a
        shape onto a declared scale, and an absolute load is already at its own
        scale -- rescaling it would be the one thing the ledger's provenance
        forbids.
    """
    spec = dict(_DEFAULT_SCALE_SPEC)
    spec.update(scale or {})
    cfg = load_defaults()
    hours = np.arange(T)

    # ---- Profile generators (local wrappers reading config defaults) ----
    pv_cfg = cfg["profiles"]["pv"]
    _pv_base = pv_profile(hours,
                          amplitude=pv_cfg.get("amplitude", 1.0),
                          cloud_prob=pv_cfg.get("cloud_prob", 0.25),
                          cloud_attenuation_min=pv_cfg.get("cloud_attenuation_min", 0.2),
                          cloud_attenuation_max=pv_cfg.get("cloud_attenuation_max", 0.6),
                          cloud_persistence=pv_cfg.get("cloud_persistence", 0.70),
                          cloud_seed=pv_cfg.get("cloud_seed", 99),
                          dt_h=1.0)

    wind_cfg = cfg["profiles"]["wind"]
    wind_base_seed = wind_cfg.get("seed", 42)
    ar_coef = wind_cfg.get("ar_coef", 0.90)
    noise_std = wind_cfg.get("noise_std", 0.15)
    wind_peak_hour = wind_cfg.get("peak_hour", 3.0)

    load_cfg = cfg["profiles"]["load"]
    load_fcast_sigma = load_cfg.get("forecast_noise_sigma", 0.06)
    load_real_sigma = load_cfg.get("real_noise_sigma", 0.12)
    # The day's own error realization, as distinct from its shape. Under the
    # `native` shape this is one system-wide factor per period shared by every
    # bus, so the whole fleet's demand error moves together; the two seeds are
    # what make one day differ from another in *level* at a fixed shape. The
    # literals are the values these were hardcoded to, so leaving the keys at
    # their defaults reproduces every recorded result bit for bit.
    load_fcast_seed = int(load_cfg.get("forecast_noise_seed", 100_000))
    load_real_seed = int(load_cfg.get("real_noise_seed", 100_001))
    # The fleet-wide load level, from the scenario's own declaration.
    #
    # `native_peak` targets the network's own nominal demand, read off the
    # network rather than configured, so the day is the benchmark's load spread
    # over 96 periods and not a study scale wearing its name.
    #
    # The target is applied to the coincident peak of the finished profiles, so
    # the derivation needs every bus and happens after the loop below; the
    # profiles are built unscaled in the meantime.
    mode = spec["mode"]
    if node_load_mw is not None:
        # A ledger supplies absolute MW per bus, so there is no target to
        # resolve and no scale to apply. The mode is still required of the
        # scenario -- it says what the load is -- but it cannot decide anything
        # here, and resolving one would imply the load could be rescaled.
        target_peak_mw = None
    elif mode == "native_peak":
        target_peak_mw = native_nominal_demand_mw(net)
    elif mode == "explicit_peak":
        target_peak_mw = spec.get("peak_load_mw")
        if target_peak_mw is None:
            raise ValueError(
                "load_scale_mode 'explicit_peak' needs a 'peak_load_mw'; set "
                "it in the scenario, or use 'native_peak' for the network's "
                "own nominal demand")
    else:
        raise ValueError(
            f"unknown load_scale_mode {mode!r}; expected 'native_peak' or "
            f"'explicit_peak'")

    # An explicit `load_scale` still wins where a sweep sets one.
    explicit_scale = load_cfg.get("load_scale")
    load_scale = float(explicit_scale) if explicit_scale is not None else 1.0
    shape = spec["shape"]
    pv_bus_mw = {int(b): float(v) for b, v in (spec["pv_bus_mw"] or {}).items()}
    wind_bus_mw = {int(b): float(v)
                   for b, v in (spec["wind_bus_mw"] or {}).items()}

    # ---- Build bus → load_type map from config ----
    bus_to_type: Dict[int, str] = {}
    for lt_name, lt_cfg in cfg.get("load_types", {}).items():
        for bus in lt_cfg.get("buses", []):
            bus_to_type[bus] = lt_name

    # ---- Build prosumer bus sets ----
    prosumer_buses: Dict[str, set] = {}
    for lt_name, ps_cfg in cfg.get("prosumers", {}).items():
        prosumer_buses[lt_name] = set(ps_cfg.get("prosumer_buses", []))
    # An industrial prosumer is a load bus that also carries wind. Skipping the
    # bus when `with_wind=False` removes its load from the fleet as well, so a
    # configuration that asks for both is refused rather than thinned.
    if not with_wind and prosumer_buses.get("industrial"):
        raise ValueError(
            "industrial prosumer buses are declared but with_wind=False; "
            "dropping them would remove their load, not just their turbine")

    # Non-prosumer standalone storage config
    nps_cfg = cfg.get("non_prosumer_storage", {})
    nps_buses = set(nps_cfg.get("buses", []))

    agents: List[Agent] = []

    for idx, load_row in net.load.iterrows():
        bus = int(load_row.bus)
        p_mw = float(load_row.p_mw)

        load_type = bus_to_type.get(bus, "industrial")
        lt_cfg = get_load_type_cfg(load_type)
        # The bus's own load. Under the `native` shape it is exactly the
        # network's rated demand for that bus, so the fleet reproduces the
        # benchmark's nodal distribution; under `diversified` the load type's
        # multiplier still applies, which is what the legacy scenarios use.
        # Deliberately NOT scaled by `load_scale`: that sets the fleet's level,
        # and letting it reach the per-bus term would make the load level
        # inflate every device on the bus as well.
        # With a ledger the two roles separate: `base_load` sizes the bus's
        # devices and the ledger supplies the load. Without one they are the
        # same number, as they have always been.
        base_load = (p_mw if shape == "native"
                     else p_mw * lt_cfg.get("load_multiplier", 1.0))
        # A ledger supplies the load itself, so no diurnal shape is built and
        # none is required: an `industry` scenario backed by a ledger must not
        # still demand a per-bus shape for a profile it will not use.
        diurnal = (None if node_load_mw is not None else
                   _make_load_profile(hours, load_type, load_cfg, shape=shape,
                                      ))

        if node_load_mw is not None:
            if bus not in node_load_mw:
                raise KeyError(
                    f"the node-load ledger carries no load for bus {bus}; "
                    f"every bus must be present rather than defaulted")
            ledger_load = np.asarray(node_load_mw[bus], dtype=float)
            if ledger_load.shape != (T,):
                raise ValueError(
                    f"bus {bus} has {ledger_load.shape} periods in the ledger "
                    f"but the scenario runs {T}")
            # Both sides of the day are the ledger's value: the realized day is
            # what was metered, and the forecast is not given a noise the
            # ledger never carried.
            load_forecast = ledger_load.copy()
            load_real = ledger_load.copy()
        elif shape == "native":
            # One system-wide error factor per period, shared by every bus.
            #
            # Per-bus noise would give each bus its own realization, so no
            # single lambda_t would describe the fleet and `P_i(t) =
            # P_i_base * lambda_t` would hold only in expectation. A shared
            # factor keeps the formula exact while still letting the forecast
            # and the realized day differ from each other and from the shape.
            load_forecast = diurnal * base_load * _common_noise(
                T, load_fcast_sigma, seed=load_fcast_seed) * load_scale
            load_real = diurnal * base_load * _common_noise(
                T, load_real_sigma, seed=load_real_seed) * load_scale
        else:
            load_forecast = _noisy_load(diurnal * base_load, load_fcast_sigma, seed=bus * 10 + 0) * load_scale
            load_real = _noisy_load(diurnal * base_load, load_real_sigma, seed=bus * 10 + 1) * load_scale

        is_prosumer = bus in prosumer_buses.get(load_type, set())
        pv_cap_installed = 0.0
        wind_cap_installed = 0.0

        pv_forecast = np.zeros(T)
        pv_real = np.zeros(T)
        wind_forecast: Optional[np.ndarray] = None
        wind_real: Optional[np.ndarray] = None
        storage: Optional[StorageSpec] = None

        if is_prosumer:
            ps_cfg = get_prosumer_cfg(load_type)

            if load_type == "residential":
                # Capacity is declared by the scenario, in MW. Deriving it from
                # the local load would make a study capacity move whenever the
                # load does, which is not a property anyone could defend.
                pv_cap = pv_bus_mw.get(bus, 0.0)
                pv_fcast_noise = ps_cfg.get("pv_forecast_noise", 0.15)
                pv_real_noise = ps_cfg.get("pv_real_noise", 0.20)
                pv_cap_installed = pv_cap
                pv_forecast = _noisy_load(_pv_base * pv_cap, pv_fcast_noise, seed=bus * 10 + 2, cap=pv_cap)
                pv_real = _noisy_load(_pv_base * pv_cap, pv_real_noise, seed=bus * 10 + 3, cap=pv_cap)

            elif load_type == "industrial" and with_wind:
                wind_cap = wind_bus_mw.get(bus, 0.0)
                wind_fcast_noise = ps_cfg.get("wind_forecast_noise", 0.12)
                wind_real_noise = ps_cfg.get("wind_real_noise", 0.18)
                wind_cap_installed = wind_cap
                # Per-bus wind profile for spatial diversity
                bus_wind = wind_profile(hours, seed=wind_base_seed + bus,
                                        ar_coef=ar_coef, noise_std=noise_std,
                                        peak_hour=wind_peak_hour, dt_h=1.0)
                wind_forecast = _noisy_load(bus_wind * wind_cap, wind_fcast_noise, seed=bus * 10 + 4, cap=wind_cap)
                wind_real = _noisy_load(bus_wind * wind_cap, wind_real_noise, seed=bus * 10 + 5, cap=wind_cap)

            bus_ov = ps_cfg.get("bus_overrides", {}).get(bus, {})
            st_cfg = ps_cfg.get("storage", {})
            # A prosumer battery the configuration does not carry. It is skipped
            # rather than sized down to zero: the SOC transition divides by
            # e_max, so a zero-energy battery is not a model of "no battery".
            # The skip belongs here, inside agent creation, because the bidding
            # anchor is applied to whatever carries storage after this point —
            # a battery-less prosumer must keep its own load type's willingness
            # to pay and its own offer cost instead of inheriting the battery
            # anchor, which is what decides whether its renewable output is
            # worth dispatching.
            if st_cfg.get("enabled", True):
                storage_capacity = base_load * st_cfg.get("capacity_factor", 2.0)
                storage_power = storage_capacity * st_cfg.get("power_ratio", 0.2)
                storage = StorageSpec(
                    e_max=storage_capacity,
                    p_ch_max=storage_power,
                    p_dis_max=storage_power,
                    eta_ch=st_cfg.get("eta_ch", 0.93),
                    eta_dis=st_cfg.get("eta_dis", 0.93),
                    soc0=st_cfg.get("soc0", 0.5),
                    soc_min=st_cfg.get("soc_min", 0.10),
                    soc_max=st_cfg.get("soc_max", 1.0),
                )

                # Apply per-bus overrides from YAML config
                st_ov = bus_ov.get("storage", {})
                for attr in ("soc0", "soc_min", "soc_max", "eta_ch", "eta_dis"):
                    if attr in st_ov:
                        setattr(storage, attr, st_ov[attr])
                pr_mult = st_ov.get("power_ratio_mult", 1.0)
                if pr_mult != 1.0:
                    storage.p_ch_max = storage_power * pr_mult
                    storage.p_dis_max = storage_power * pr_mult

            # Industrial PV. The scenario's capacity declaration is the only
            # gate: a bus carrying no declared PV gets none.
            if load_type == "industrial" and pv_bus_mw.get(bus, 0.0) > 0.0:
                pv_cap = pv_bus_mw[bus]
                pv_fcast_noise = ps_cfg.get("pv_forecast_noise", 0.15)
                pv_real_noise = ps_cfg.get("pv_real_noise", 0.20)
                pv_cap_installed = pv_cap
                pv_forecast = _noisy_load(_pv_base * pv_cap, pv_fcast_noise, seed=bus * 10 + 2, cap=pv_cap)
                pv_real = _noisy_load(_pv_base * pv_cap, pv_real_noise, seed=bus * 10 + 3, cap=pv_cap)

            bid_val = ps_cfg.get("bid_value", 350.0)
            offer_cost = ps_cfg.get("offer_cost", 180.0)
        else:
            bid_val = lt_cfg.get("bid_value", 580.0)
            offer_cost = 999.0
            # Attach standalone storage to selected non-prosumer nodes
            if bus in nps_buses and nps_cfg and nps_cfg.get("enabled", True):
                nps_storage = StorageSpec(
                    e_max=base_load * nps_cfg.get("capacity_factor", 2.5),
                    p_ch_max=base_load * nps_cfg.get("capacity_factor", 2.5)
                              * nps_cfg.get("power_ratio", 0.30),
                    p_dis_max=base_load * nps_cfg.get("capacity_factor", 2.5)
                               * nps_cfg.get("power_ratio", 0.30),
                    eta_ch=nps_cfg.get("eta_ch", 0.92),
                    eta_dis=nps_cfg.get("eta_dis", 0.92),
                    soc0=nps_cfg.get("soc0", 0.5),
                    soc_min=nps_cfg.get("soc_min", 0.10),
                    soc_max=nps_cfg.get("soc_max", 0.95),
                )
                storage = nps_storage

        agent = Agent(
            name=f"Bus{bus}{load_type[0].upper()}",
            bus=bus,
            is_prosumer=is_prosumer,
            load_forecast=load_forecast,
            pv_forecast=pv_forecast,
            load_real=load_real,
            pv_real=pv_real,
            bid_value=bid_val,
            offer_cost=offer_cost,
            wind_forecast=wind_forecast,
            wind_real=wind_real,
            storage=storage,
            load_type=load_type,
            pv_capacity=pv_cap_installed,
            wind_capacity=wind_cap_installed,
        )
        agents.append(agent)

    # --- derive the load scale from the target coincident peak ---
    # The coincident peak is what the network actually draws at its busiest
    # period, and it is the quantity worth stating: the sum of each bus's own
    # maximum is larger and is reached at no single instant, so a target set on
    # it would not bound the flow the feeder has to carry. Derived rather than
    # hand-tuned so it survives a change to the profile shapes or the seeds.
    if node_load_mw is not None:
        # An absolute load is already at its own scale. Rescaling it to a
        # declared peak is exactly the operation the ledger's provenance
        # forbids, so the step is skipped outright rather than made a no-op by
        # a scale of 1.0 that a later edit could change.
        return agents
    if explicit_scale is None:
        # Which profile the target is pinned to depends on what the target
        # means. `native_peak` says `max_t P_total(t) = nominal demand`, and
        # P is the load that was actually drawn, so it normalizes `load_real`.
        # `explicit_peak` is the legacy study scale and keeps normalizing the
        # forecast, which is what its recorded numbers were produced against.
        raw_peak = _coincident_peak(agents,
                                    realized=(mode == "native_peak"))
        if raw_peak <= 0:
            raise ValueError(
                "the unscaled load profiles peak at zero, so no scale can "
                f"reach a target of {target_peak_mw} MW")
        load_scale = float(target_peak_mw) / raw_peak
        for a in agents:
            a.load_forecast = a.load_forecast * load_scale
            a.load_real = a.load_real * load_scale

    return agents


def _coincident_peak(agents, realized: bool = False) -> float:
    """The largest total load the fleet draws in any one period.

    Distinct from the sum of each agent's own maximum, which is larger whenever
    the buses peak at different times and is never actually drawn.

    `realized` chooses which of the two profiles it measures. The forecast is
    the right one for a target stated as a forecast; the realized load is the
    right one for a target stated as what the network actually carries.
    """
    if not agents:
        return 0.0
    key = "load_real" if realized else "load_forecast"
    total = np.sum([np.asarray(getattr(a, key), dtype=float) for a in agents],
                   axis=0)
    return float(np.max(total))


def _price_rng(cfg: dict):
    """The generator the day-ahead price noise is drawn from.

    Seeded when `price_curve.seed` is set, so that one configuration clears to
    one curve. Returns the global generator when the seed is null, which is the
    behaviour every result recorded before the seed existed was produced under.
    """
    seed = cfg.get("seed")
    return np.random.RandomState(int(seed)) if seed is not None else np.random


def day_ahead_price_china(T: int = 96, agents=None, config=None,
                          t_start: int = 0, day_id=None) -> np.ndarray:
    """The price at the point of common coupling, from whichever market is configured.

    This is a routing shim. Which market prices the day is
    `wholesale_market.source` in config/defaults.yaml, resolved in one place by
    `wholesale_price.get_provider`; nothing downstream asks which one it holds.

      - "synthetic_v1" / "library": an external market's own demand, renewables
        and supply stack. The price is a function of the external system only,
        so this network's dispatch cannot move the price it bids against, and
        `agents` is accepted and deliberately ignored.
      - "legacy": the retired merit-order map, which derives the price from
        `agents` themselves. Kept so recorded results still reproduce; it is
        not a market, it is an accounting identity, and it is not for new work.
      - "guangdong": the phase-two slot, which raises until given a series.

    `t_start` and `T` select a window of the day. A rolling-horizon caller must
    pass `t_start`: an agent-independent market cannot infer which periods a
    window covers from the agent list the way the retired map could, because
    its windows were aligned only by the window's own agents carrying the
    window's own net load. `day_id` selects the library day.
    """
    from wholesale_price import get_provider, current_source

    if current_source() == "legacy":
        cfg = get_default("price_curve", {})
        method = cfg.get("forecast_method", "synthetic")
        if method == "merit_order" and agents is not None and len(agents) > 0:
            return _forecast_price_merit_order(agents, T, config, cfg)
        return _forecast_price_synthetic(T, cfg)

    provider = get_provider()
    if day_id is None:
        day_id = int(get_default("wholesale_market.day_id", 0) or 0)
    return provider.get_day_ahead_price(day_id, T=T, t_start=t_start)


def _forecast_price_synthetic(T: int, cfg: dict) -> np.ndarray:
    """Legacy sinusoidal day-ahead price model (no agents needed)."""
    hours = np.arange(T) * 0.25
    base = cfg.get("base", 420.0)
    amp1 = cfg.get("amplitude_1", 300.0)
    phase1 = cfg.get("phase_1_hours", -9)
    amp2 = cfg.get("amplitude_2", 150.0)
    phase2 = cfg.get("phase_2_hours", -20)
    price = base + amp1 * np.sin((hours + phase1) / 24 * 2 * np.pi) \
            + amp2 * np.sin((hours + phase2) / 24 * 2 * np.pi)

    dip = cfg.get("noon_dip_amplitude", -80.0)
    dip_center = cfg.get("noon_dip_center", 13)
    dip_width = cfg.get("noon_dip_width", 8)
    if dip != 0:
        price += dip * np.exp(-((hours - dip_center) ** 2) / dip_width)

    min_p = cfg.get("min_price", 150.0)
    max_p = cfg.get("max_price", 800.0)
    noise_sigma = cfg.get("noise_sigma", 30.0)
    hard_min = cfg.get("hard_min", -50.0)
    hard_max = cfg.get("hard_max", 1200.0)

    price = np.clip(price, min_p, max_p)
    rng = _price_rng(cfg)
    price = price + rng.normal(0, noise_sigma, size=T)

    spike_prob = cfg.get("spike_probability", 0.05)
    spike_mag = cfg.get("spike_magnitude", 300.0)
    if spike_prob > 0:
        spike_mask = rng.random(T) < spike_prob
        spike_signs = rng.choice([-1, 1], size=T)
        price += spike_mask * spike_signs * spike_mag

    price = np.clip(price, hard_min, hard_max)
    return price


def _forecast_price_merit_order(agents, T: int, config, cfg: dict) -> np.ndarray:
    """LEGACY / DIAGNOSTIC ONLY. The retired net-load price map.

    Superseded by `wholesale_price`, which prices the day from an *external*
    market's own demand, renewables and supply stack. Reachable only through
    `wholesale_market.source: legacy`, which exists so results recorded before
    the external market existed can still be reproduced.

    Do not build new results on it, and do not add parameters to it. It maps
    this network's own net load affinely to price, which makes the price a
    function of the dispatch it is pricing -- a battery bidding into it moves
    the number it is settled at -- and it has no supply-side structure: the
    declared floor and cap are both unreachable at any load this network can
    present, so the whole reachable range is one straight line. The
    market-opportunity audit identified that flatness as the reason the
    strategic-bidding signal was under-excited, and it is why this function
    was retired rather than retuned.

    Build supply/demand stacks from agent fundamentals for each period.

    Approach (inspired by ASSUME's calculate_naive_price):
      1. Compute total demand per period (sum of load forecasts).
      2. Compute total renewable generation per period (PV + wind forecasts).
      3. Net load = demand - RE generation.
      4. Price = base_price * (1 + elasticity * net_load / max_demand).

    When net load is high (tight supply, heavy grid imports), prices rise above
    base.  When net load is negative (RE surplus, exports), prices fall and can
    go negative.  This directly ties the price forecast to physical fundamentals
    instead of a static sinusoidal template.
    """
    base = cfg.get("base", 420.0)
    elasticity = cfg.get("merit_order_price_elasticity", 0.35)
    floor = cfg.get("merit_order_min_price", 50.0)
    cap = cfg.get("merit_order_max_price", 900.0)
    noise_sigma = cfg.get("noise_sigma", 30.0)
    hard_min = cfg.get("hard_min", -200.0)
    hard_max = cfg.get("hard_max", 1200.0)

    demand = np.zeros(T)
    re_gen = np.zeros(T)

    for a in agents:
        # Use forecasts (DA perspective) or real values (RT perspective)
        load = a.load_forecast if config is None or not hasattr(config, 'use_real') else a.load_real
        demand += load
        re_gen += a.pv_forecast
        if a.has_wind and a.wind_forecast is not None:
            re_gen += a.wind_forecast

    # Avoid division by zero
    max_demand = float(np.max(demand)) if np.max(demand) > 0 else 1.0
    net_load = demand - re_gen

    # Price = base * (1 + elasticity * net_load / max_demand)
    #  net_load = +1 * max_demand → price = base * (1 + elasticity)  [high]
    #  net_load = 0              → price = base                      [balanced]
    #  net_load = -max_demand    → price = base * (1 - elasticity)  [low]
    price = base * (1.0 + elasticity * net_load / max_demand)
    price = np.clip(price, floor, cap)

    rng = _price_rng(cfg)
    if noise_sigma > 0:
        price = price + rng.normal(0, noise_sigma, size=T)

    spike_prob = cfg.get("spike_probability", 0.0)
    spike_mag = cfg.get("spike_magnitude", 300.0)
    if spike_prob > 0:
        spike_mask = rng.random(T) < spike_prob
        spike_signs = rng.choice([-1, 1], size=T)
        price += spike_mask * spike_signs * spike_mag

    price = np.clip(price, hard_min, hard_max)
    return price


# ---------------------------------------------------------------------------
# Shared profile generators (used by llm.py and create_agents_from_network)
# ---------------------------------------------------------------------------

def load_profile(hours: np.ndarray,
                 morning_peak_hour: float = 8.0, morning_peak_amplitude: float = 0.30,
                 morning_peak_width: float = 2.0,
                 evening_peak_hour: float = 19.0, evening_peak_amplitude: float = 0.50,
                 evening_peak_width: float = 2.5, night_base: float = 0.60,
                 phase_shift: float = 0.0, amplitude_scale: float = 1.0) -> np.ndarray:
    """Dual-Gaussian diurnal load profile, normalized to mean=1.0.

    Accepts either decimal hours (0..24) or integer periods (0..95 at 15-min
    resolution). Auto-detects and converts internally.

    amplitude_scale blends between flat (0.0) and full diurnal shape (1.0).
    """
    max_h = float(np.max(hours))
    if max_h > 30:
        h = hours * 0.25
    else:
        h = hours
    # phase_shift > 0 → peak occurs LATER (matching natural intuition)
    morning = morning_peak_amplitude * np.exp(
        -((h - (morning_peak_hour + phase_shift)) ** 2) / morning_peak_width)
    evening = evening_peak_amplitude * np.exp(
        -((h - (evening_peak_hour + phase_shift)) ** 2) / evening_peak_width)
    raw = night_base + morning + evening
    norm = raw / np.mean(raw)
    return norm * amplitude_scale + (1.0 - amplitude_scale)


def pv_profile(hours: np.ndarray, amplitude: float = 1.0,
               cloud_prob: float = 0.15, cloud_attenuation_min: float = 0.55,
               cloud_attenuation_max: float = 0.85, cloud_persistence: float = 0.85,
               cloud_seed: int = 42, dt_h: float = 0.25) -> np.ndarray:
    """Synthetic PV profile with clear-sky envelope and smooth cloud attenuation.

    Accepts either decimal hours (0..24) or integer periods (0..95 at 15-min
    resolution). Auto-detects: if max(hours) > 30, treats as integer periods
    and converts to decimal hours internally.

    dt_h controls the native modelling time step in hours. When dt_h > 0.25,
    the AR(1) cloud process runs at the coarser resolution, then the result is
    linearly interpolated back to the original length.

    Cloud cover is modelled as a continuous AR(1) latent process mapped through
    a sigmoid to [cloud_attenuation_min, 1.0] so irradiance never drops to zero
    during daytime.
    """
    T = len(hours)
    max_h = float(np.max(hours))
    if max_h > 30:
        hours_dec = hours * 0.25
    else:
        hours_dec = hours

    # If modelling at coarser resolution, generate coarse then interpolate
    if dt_h > 0.25:
        T_coarse = int(24 / dt_h)
        hours_coarse = np.arange(T_coarse) * dt_h
        coarse = pv_profile(hours_coarse, amplitude=amplitude,
                            cloud_prob=cloud_prob,
                            cloud_attenuation_min=cloud_attenuation_min,
                            cloud_attenuation_max=cloud_attenuation_max,
                            cloud_persistence=cloud_persistence,
                            cloud_seed=cloud_seed, dt_h=0.25)
        x_coarse = hours_coarse
        x_fine = hours_dec
        return np.interp(x_fine, x_coarse, coarse)

    # Clear-sky envelope: clipped sine peaking at 12:00 (solar noon)
    clear_sky = np.clip(amplitude * np.sin((hours_dec - 6) / 24 * 2 * np.pi), 0, None)
    daytime = clear_sky > 1e-6

    # AR(1) latent process with temporal correlation
    rng = np.random.RandomState(cloud_seed)
    innovations = rng.normal(0, 1, size=T)
    latent = np.zeros(T)
    latent[0] = innovations[0]
    for t in range(1, T):
        latent[t] = (cloud_persistence * latent[t - 1]
                     + np.sqrt(1 - cloud_persistence ** 2) * innovations[t])

    # Map latent through sigmoid scaled to [cloud_attenuation_min, 1.0]
    # Shift so that ~cloud_prob fraction of daytime periods get attenuation
    if daytime.sum() > 0:
        threshold = np.percentile(latent[daytime], 100 * cloud_prob)
    else:
        threshold = 0.0
    atten = np.ones(T)
    for t in range(T):
        if daytime[t]:
            raw = 1.0 / (1.0 + np.exp(-3.0 * (latent[t] - threshold)))
            atten[t] = cloud_attenuation_min + raw * (1.0 - cloud_attenuation_min)

    return clear_sky * atten


def wind_profile(hours: np.ndarray, seed: int = 42,
                 ar_coef: float = 0.88, noise_std: float = 0.18,
                 peak_hour: float = 3.0, floor: float = 0.0,
                 dt_h: float = 0.25) -> np.ndarray:
    """Synthetic wind generation with AR(1) temporal correlation.

    Accepts either decimal hours (0..24) or integer periods (0..95 at 15-min
    resolution). Diurnal baseline peaks at peak_hour (default 3:00 AM for
    complementarity with solar PV).

    dt_h controls the native modelling time step in hours. When dt_h > 0.25,
    the AR(1) process runs at the coarser resolution, then the result is
    linearly interpolated back to the original length.

    Each bus can receive a different seed for spatial diversity.
    """
    T = len(hours)
    max_h = float(np.max(hours))
    if max_h > 30:
        hours_dec = hours * 0.25
    else:
        hours_dec = hours

    # If modelling at coarser resolution, generate coarse then interpolate
    if dt_h > 0.25:
        T_coarse = int(24 / dt_h)
        hours_coarse = np.arange(T_coarse) * dt_h
        coarse = wind_profile(hours_coarse, seed=seed,
                              ar_coef=ar_coef, noise_std=noise_std,
                              peak_hour=peak_hour, floor=floor, dt_h=0.25)
        x_coarse = hours_coarse
        x_fine = hours_dec
        return np.interp(x_fine, x_coarse, coarse)

    # Diurnal: peak at peak_hour, trough 12h later (complementary to PV)
    diurnal = 0.55 + 0.35 * np.sin((hours_dec - peak_hour + 6) / 24 * 2 * np.pi)

    # AR(1) process — preserves temporal structure across periods
    rng = np.random.RandomState(seed)
    innovations = rng.normal(0, noise_std, size=T)
    ar_component = np.zeros(T)
    ar_component[0] = innovations[0]
    for t in range(1, T):
        ar_component[t] = (ar_coef * ar_component[t - 1]
                           + np.sqrt(1 - ar_coef ** 2) * innovations[t])

    w = diurnal + ar_component
    w = np.clip(w, floor, 1.2)
    return w
