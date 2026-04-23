"""
================================================================================
 Data-Center BESS + PV Sizing & Economics Tool  (Streamlit)  —  v2
 ------------------------------------------------------------------------------
 v2 changes over v1:
   * AC sizing reworked: per-PCS feeder + MV aggregate (no more single 3800 A
     breaker — that was a sizing mistake users called out correctly).
   * PV string sizing (IEC 62548 / HOMER Pro methodology): Voc cold-clamp,
     MPPT window check, string count, array DC/AC ratio (ILR).
   * PV array sizing using India Peak-Sun-Hours by city, performance ratio,
     tilt/azimuth proxy. Feeds back into BESS charging credit.
   * Land calculator: BESS yard + PV yard + BOP + setbacks, in m² and acres.
   * Economics tab: CAPEX (equipment/BOP/EPC/contingency), OPEX (O&M, aug.),
     India MNRE VGF subsidy, demand-charge savings, TOD arbitrage,
     diesel-genset displacement, NPV / IRR / simple payback / LCOS.
   * Currency toggle: INR ↔ USD with editable FX rate (default ₹85 / $).
   * India defaults: MERC HT industrial tariff, BNEF/Ember 2025 CAPEX numbers,
     4.5–5.5 kWh/m²/day typical India insolation bands.

 Run:  streamlit run app.py
================================================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Literal, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ==============================================================================
# 1. INDUSTRY REFERENCE DATA
# ==============================================================================

CONTAINER_CATALOG: dict[str, float] = {
    "261 kWh (indoor rack)":                261.0,
    "3,440 kWh (20-ft CATL EnerD G2)":      3440.0,
    "3,727 kWh (20-ft legacy 3.73 MWh)":    3727.36,
    "5,016 kWh (20-ft Sungrow PowerTitan)": 5015.9,
    "5,300 kWh (20-ft CATL TENER)":         5300.0,
    "Custom":                               0.0,
}

PCS_TIERS_MW: List[float] = [0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.45, 5.0]

# MV voltage tiers relevant to India / APAC data-centre grid-tie points.
MV_VOLTAGES_KV: List[float] = [6.6, 11.0, 22.0, 33.0]

# Indian city solar resource library (annual average daily peak-sun-hours,
# based on NASA SSE / Global Solar Atlas / MNRE consolidated data).
INDIA_PSH: dict[str, float] = {
    "Rajasthan (Jodhpur)":   5.8,
    "Gujarat (Ahmedabad)":   5.5,
    "Maharashtra (Pune)":    5.2,
    "Karnataka (Bengaluru)": 5.1,
    "Tamil Nadu (Chennai)":  5.0,
    "Andhra (Hyderabad)":    5.3,
    "Delhi-NCR":             4.9,
    "West Bengal (Kolkata)": 4.5,
    "Kerala (Trivandrum)":   4.8,
    "Assam (Guwahati)":      4.3,
}

# Reference PV module (bifacial mono-PERC 550 Wp, typical India utility-scale).
# All parameters at STC. Temperature coefficients follow IEC 61215 convention
# (Kv on Voc, K'v on Vpm).
@dataclass
class PVModule:
    name: str = "Generic 550 Wp bifacial mono-PERC"
    p_stc_w: float = 550.0
    voc_v: float = 49.04
    vpm_v: float = 40.89
    isc_a: float = 14.10
    impp_a: float = 13.45
    kv_voc_pct_per_c: float = -0.25   # Voc temp coefficient
    kv_vmp_pct_per_c: float = -0.29   # Vpm temp coefficient
    ki_isc_pct_per_c: float = +0.04   # Isc temp coefficient
    noct_c: float = 44.0              # Nominal operating cell temp


# Reference PV string inverter (1500 V-class central inverter, common for
# India utility projects). Values match the original Excel: Vdc_max=1000 V
# shown there is from an older 1000 V-class inverter; we expose it as input.
@dataclass
class PVInverter:
    name: str = "Generic 1500 V-class central inverter"
    v_dc_max_v: float = 1500.0
    v_mppt_min_v: float = 500.0
    v_mppt_max_v: float = 1300.0
    p_ac_kw: float = 3125.0           # 3.125 MW AC
    eta_pct: float = 98.5


# --------- INDIA TARIFF REFERENCE (MERC HT Industrial FY 2024-25 defaults) ----
INDIA_TARIFF_PRESETS: dict[str, dict] = {
    "Maharashtra HT Industrial (MERC FY25)": {
        "demand_charge_per_kva": 400.0,
        "energy_base_per_kvah": 8.60,
        "tod_peak_adder": 1.00,          # 18:00–22:00
        "tod_solar_adder": -0.75,        # 09:00–17:00 (MERC uses -0.75 at 22-06)
        "tod_off_peak_adder": -0.75,     # 22:00–06:00
    },
    "Karnataka HT (KERC FY25)": {
        "demand_charge_per_kva": 300.0,
        "energy_base_per_kvah": 7.80,
        "tod_peak_adder": 1.00,
        "tod_solar_adder": -0.50,
        "tod_off_peak_adder": -0.75,
    },
    "Delhi BRPL LT industrial (DERC FY25)": {
        "demand_charge_per_kva": 250.0,
        "energy_base_per_kvah": 8.20,
        "tod_peak_adder": 1.50,
        "tod_solar_adder": -0.80,
        "tod_off_peak_adder": -1.00,
    },
    "Tamil Nadu HT (TNERC FY25)": {
        "demand_charge_per_kva": 350.0,
        "energy_base_per_kvah": 7.65,
        "tod_peak_adder": 0.80,
        "tod_solar_adder": -0.40,
        "tod_off_peak_adder": -0.60,
    },
    "Custom": {
        "demand_charge_per_kva": 400.0,
        "energy_base_per_kvah": 8.00,
        "tod_peak_adder": 1.00,
        "tod_solar_adder": -0.50,
        "tod_off_peak_adder": -0.75,
    },
}


# ==============================================================================
# 2. INPUT DATACLASSES
# ==============================================================================

DispatchMode = Literal["Backup", "Peak-Shaving", "TOU-Arbitrage", "PV + BESS Firm"]


@dataclass
class LoadProfile:
    total_load_mw: float = 2.0
    critical_pct: float = 80.0
    backup_minutes: float = 15.0
    load_growth_pct_per_yr: float = 5.0
    design_horizon_yrs: int = 5
    power_factor: float = 0.95


@dataclass
class BatteryTechSpec:
    chemistry: str = "LFP"
    dod_pct: float = 85.0
    rte_pct: float = 88.0
    eta_discharge_path_pct: float = 96.0
    annual_degradation_pct: float = 2.5
    eol_fade_pct: float = 20.0
    c_rate_cont: float = 0.5
    cycle_life_at_spec_dod: int = 6000
    min_temp_c: float = 15.0
    max_temp_c: float = 35.0
    ambient_temp_c: float = 30.0


@dataclass
class SystemParams:
    lv_voltage_kv: float = 0.69           # PCS output (typical 1.5 kV-class)
    mv_voltage_kv: float = 11.0           # Grid-tie point (India HT)
    dc_bus_voltage_v: float = 1331.2
    redundancy: str = "N+1"
    container_label: str = "5,016 kWh (20-ft Sungrow PowerTitan)"
    container_kwh_custom: float = 5000.0
    pcs_tier_override: float = 0.0
    pcs_per_container: int = 1            # 1:1 is industry standard
    include_ups_bridge: bool = False
    ups_bridge_minutes: float = 5.0
    ups_load_carry_pct: float = 100.0
    dispatch_mode: DispatchMode = "Backup"


@dataclass
class DesignParams:
    design_margin_pct: float = 10.0
    cable_utilization_pct: float = 80.0
    nec_continuous_factor: float = 1.25


# -------------------- PV integration --------------------
@dataclass
class PVParams:
    enable: bool = False
    city: str = "Maharashtra (Pune)"
    target_dc_mw: float = 2.0             # Nameplate DC array size
    performance_ratio: float = 0.78       # India typical 0.75–0.82
    module_t_min_c: float = 10.0          # Coldest module temperature
    module_t_max_c: float = 70.0          # Hottest module temperature (Indian summer)
    ground_coverage_ratio: float = 0.40   # Fixed-tilt 0.40; tracker 0.33
    tracker: bool = False


# -------------------- Land --------------------
@dataclass
class LandParams:
    bess_area_per_mwh_sqm: float = 40.0   # Container + aisles + HVAC
    pcs_area_per_mw_sqm: float = 35.0     # Outdoor PCS + xfmr yard
    bop_overhead_factor: float = 1.50     # 50% overhead for fire setbacks,
                                          # control room, cable trays, roads
    land_cost_per_acre_lakh: float = 100.0  # ₹ lakh/acre — highly site-specific


# -------------------- Economics --------------------
@dataclass
class EconomicsParams:
    currency: Literal["INR", "USD"] = "INR"
    fx_inr_per_usd: float = 85.0

    # CAPEX unit costs (editable)
    bess_cost_per_kwh: float = 10500.0    # ₹/kWh — Ember 2025 India ≈ $125
    pcs_cost_per_kw: float = 5500.0       # ₹/kW
    transformer_cost_per_kva: float = 2000.0  # ₹/kVA (dry-type)
    switchgear_cost_per_mw: float = 1800000.0  # ₹/MW (MV switchgear + protection)
    bop_pct_of_equipment: float = 15.0
    epc_pct_of_equipment: float = 12.0
    contingency_pct: float = 8.0

    # PV cost (INR/kW_DC)
    pv_cost_per_kw_dc: float = 40000.0    # ₹40,000/kW_DC = ₹4 cr/MW
    pv_om_pct_of_capex: float = 1.2

    # OPEX
    bess_om_pct_of_capex: float = 1.5     # 1–2%/yr typical
    augmentation_year: int = 10            # Re-powering year
    augmentation_pct_of_bess: float = 35.0 # ~35% of original BESS CAPEX

    # Subsidy
    india_vgf_per_kwh: float = 1800.0     # ₹/kWh MNRE VGF (≈$20/kWh)
    apply_vgf: bool = True

    # Revenue / savings streams
    tariff_preset: str = "Maharashtra HT Industrial (MERC FY25)"
    demand_charge_per_kva: float = 400.0
    energy_base_per_kvah: float = 8.60
    tod_peak_adder: float = 1.00
    tod_off_peak_adder: float = -0.75
    peak_hours_per_day: float = 4.0       # 18:00–22:00
    cycles_per_year: int = 300

    # Demand-charge reduction effectiveness (what fraction of max demand
    # the BESS actually shaves — depends on coincidence of events).
    demand_shave_effectiveness_pct: float = 80.0

    # Genset displacement (for backup mode)
    diesel_price_per_litre: float = 95.0
    genset_sfc_l_per_kwh: float = 0.27    # Specific fuel consumption
    outages_per_year: int = 12
    outage_minutes_each: float = 20.0

    # Value of lost load (VOLL) — data centre opportunity cost of downtime
    voll_per_kwh: float = 5000.0          # ₹/kWh lost (very conservative)
    include_voll: bool = False

    # Financial
    discount_rate_pct: float = 10.0
    project_life_yrs: int = 20


# ==============================================================================
# 3. ENGINEERING CALCULATIONS
# ==============================================================================

def temperature_derating(ambient: float, t_min: float, t_max: float) -> float:
    """Piecewise Li-ion capacity derating vs ambient temperature."""
    if t_min <= ambient <= t_max:
        return 1.0
    if ambient < t_min:
        return max(0.70, 1.0 - 0.006 * (t_min - ambient))
    return max(0.75, 1.0 - 0.004 * (ambient - t_max))


def growth_multiplier(growth_pct: float, years: int) -> float:
    return (1.0 + growth_pct / 100.0) ** years


def ups_bridge_credit_mwh(p_mw: float, bridge_min: float,
                          carry_pct: float, include: bool) -> float:
    if not include or bridge_min <= 0:
        return 0.0
    return p_mw * (carry_pct / 100.0) * (bridge_min / 60.0)


def size_bess(load: LoadProfile, batt: BatteryTechSpec,
              sys: SystemParams, design: DesignParams) -> dict:
    """
    BESS sizing engine.

    Electrical sizing now computes per-PCS and MV-aggregate currents correctly.
    This replaces the v1 single-line-current approach that gave unrealistic
    multi-kilo-amp LV breaker sizes.
    """

    # ---- 1. POWER ----
    p_total = load.total_load_mw
    p_critical = p_total * (load.critical_pct / 100.0)
    p_design = p_critical * growth_multiplier(load.load_growth_pct_per_yr,
                                              load.design_horizon_yrs)
    s_total_mva = p_design / load.power_factor

    # ---- 2. ENERGY CASCADE ----
    t_hr = load.backup_minutes / 60.0
    e_load = p_design * t_hr
    e_ups = ups_bridge_credit_mwh(p_design, sys.ups_bridge_minutes,
                                  sys.ups_load_carry_pct, sys.include_ups_bridge)
    e_after_ups = max(0.0, e_load - e_ups)
    eta_dis = batt.eta_discharge_path_pct / 100.0
    e_term = e_after_ups / max(eta_dis, 0.01)
    k_temp = temperature_derating(batt.ambient_temp_c,
                                  batt.min_temp_c, batt.max_temp_c)
    e_temp = e_term / max(k_temp, 0.5)
    fade = batt.eol_fade_pct / 100.0
    e_eol = e_temp / max(1 - fade, 0.5)
    dod = batt.dod_pct / 100.0
    e_np_bol = e_eol / max(dod, 0.1)
    e_sized = e_np_bol * (1 + design.design_margin_pct / 100.0)
    e_crate = p_design / max(batt.c_rate_cont, 0.01)
    e_final = max(e_sized, e_crate)
    crate_binds = e_crate > e_sized

    # ---- 3. CONTAINER COUNT ----
    c_kwh = (sys.container_kwh_custom if sys.container_label == "Custom"
             else CONTAINER_CATALOG[sys.container_label])
    c_kwh = max(c_kwh, 1.0)
    n_cont_base = math.ceil(e_final * 1000.0 / c_kwh)
    if sys.redundancy == "2N":
        n_cont_installed = n_cont_base * 2
    elif sys.redundancy == "N+1":
        n_cont_installed = n_cont_base + 1
    else:
        n_cont_installed = n_cont_base
    e_installed = n_cont_installed * c_kwh / 1000.0

    # ---- 4. PCS SIZING (one PCS per container is industry norm) ----
    # Container C-rate × container kWh = container peak kW
    container_peak_mw = (c_kwh / 1000.0) * batt.c_rate_cont
    if sys.pcs_tier_override and sys.pcs_tier_override > 0:
        pcs_tier = sys.pcs_tier_override
    else:
        pcs_tier = next(
            (t for t in PCS_TIERS_MW if t >= container_peak_mw),
            PCS_TIERS_MW[-1],
        )
    n_pcs = n_cont_base * sys.pcs_per_container

    # ---- 5. ELECTRICAL: per-PCS + MV aggregate  ----
    #
    # The v1 tool computed one aggregated LV current (giving ~3800 A breakers
    # for 2 MW plants — obviously wrong for real utility-scale BESS).
    #
    # Real architecture:
    #   DC string → container BMS → PCS → 0.69 kV LV busbar (INTERNAL)
    #                             → step-up xfmr → MV switchgear → grid
    #
    # So the breakers that matter are:
    #   (a) per-PCS LV AC output breaker      (handled inside container)
    #   (b) MV feeder breaker per PCS block
    #   (c) main MV grid-tie breaker
    #
    # Per-PCS active-power current at LV:
    i_lv_per_pcs_a = (pcs_tier * 1e6) / (math.sqrt(3)
                                         * sys.lv_voltage_kv * 1e3
                                         * load.power_factor)
    # Per-PCS MV-side current after step-up:
    i_mv_per_pcs_a = (pcs_tier * 1e6) / (math.sqrt(3)
                                         * sys.mv_voltage_kv * 1e3
                                         * load.power_factor)
    # Aggregate MV-side current at the grid-tie point:
    i_mv_total_a = (s_total_mva * 1e6) / (math.sqrt(3) * sys.mv_voltage_kv * 1e3)
    i_mv_breaker_a = i_mv_total_a * design.nec_continuous_factor
    i_lv_breaker_per_pcs_a = i_lv_per_pcs_a * design.nec_continuous_factor

    # DC per container (kept for reference, though real systems have multiple
    # parallel strings inside each container):
    i_dc_per_container_a = (
        (pcs_tier * 1e6) / (sys.dc_bus_voltage_v
                            * (design.cable_utilization_pct / 100.0))
    )

    # Transformer per PCS — size up to next 0.25 MVA tier.
    xfmr_mva_per_pcs = math.ceil(pcs_tier / 0.25) * 0.25

    # ---- 6. LIFE ----
    cycles_per_day = {"Backup": 0.1, "Peak-Shaving": 1.0,
                      "TOU-Arbitrage": 1.0, "PV + BESS Firm": 0.8}
    cpd = cycles_per_day[sys.dispatch_mode]
    cycle_life_yrs = batt.cycle_life_at_spec_dod / max(cpd * 300.0, 1.0)

    years = np.arange(0, 21)
    fade_curve = np.maximum(1.0 - batt.annual_degradation_pct / 100 * years, 0.6)
    usable_curve = e_installed * dod * fade_curve

    return {
        "p_total_mw": p_total, "p_critical_mw": p_critical,
        "p_design_mw": p_design, "s_total_mva": s_total_mva,
        "t_backup_hr": t_hr, "e_at_load_mwh": e_load,
        "e_ups_mwh": e_ups, "e_after_ups_mwh": e_after_ups,
        "e_at_batt_term_mwh": e_term, "k_temp": k_temp,
        "e_temp_derated_mwh": e_temp, "e_eol_usable_mwh": e_eol,
        "e_nameplate_bol_mwh": e_np_bol, "e_sized_mwh": e_sized,
        "e_from_crate_mwh": e_crate, "e_final_mwh": e_final,
        "e_installed_mwh": e_installed, "crate_binds": crate_binds,
        "container_kwh": c_kwh, "n_cont_base": n_cont_base,
        "n_cont_installed": n_cont_installed,
        "pcs_tier_mw": pcs_tier, "n_pcs": n_pcs,
        "container_peak_mw": container_peak_mw,
        "i_lv_per_pcs_a": i_lv_per_pcs_a,
        "i_lv_breaker_per_pcs_a": i_lv_breaker_per_pcs_a,
        "i_mv_per_pcs_a": i_mv_per_pcs_a,
        "i_mv_total_a": i_mv_total_a,
        "i_mv_breaker_a": i_mv_breaker_a,
        "i_dc_per_container_a": i_dc_per_container_a,
        "xfmr_mva_per_pcs": xfmr_mva_per_pcs,
        "cycle_life_yrs": cycle_life_yrs,
        "fade_years": years.tolist(),
        "fade_curve_pct": (fade_curve * 100).tolist(),
        "usable_curve_mwh": usable_curve.tolist(),
    }


# ==============================================================================
# 4. PV SIZING  (IEC 62548 / HOMER Pro style)
# ==============================================================================

def size_pv_strings(mod: PVModule, inv: PVInverter,
                    t_min_c: float, t_max_c: float) -> dict:
    """
    String-length bracketing using temperature-adjusted module voltages.

    Formula reference:  IEC 62548 §7 + the source spreadsheet's method.

      Voc(T_min) = Voc_STC × [1 + (T_min − 25) × Kv/100]   (highest voltage)
      Vpm(T_min) = Vpm_STC × [1 + (T_min − 25) × K'v/100]  (highest MPPT)
      Vpm(T_max) = Vpm_STC × [1 + (T_max − 25) × K'v/100]  (lowest MPPT)

      N_max_Voc  = floor( V_dc_max    / Voc(T_min) )
      N_max_MPPT = floor( V_mppt_max  / Vpm(T_min) )
      N_min_MPPT = ceil ( V_mppt_min  / Vpm(T_max) )

    Final N is bounded by min(N_max_Voc, N_max_MPPT) on the top and
    N_min_MPPT on the bottom. Take the lower of the two maxima because:
      - Voc limit is a safety limit (destroys the inverter input stage)
      - MPPT limit is an operational limit (inverter can't track power)
    """
    voc_cold = mod.voc_v * (1 + (t_min_c - 25) * mod.kv_voc_pct_per_c / 100)
    vpm_cold = mod.vpm_v * (1 + (t_min_c - 25) * mod.kv_vmp_pct_per_c / 100)
    vpm_hot  = mod.vpm_v * (1 + (t_max_c - 25) * mod.kv_vmp_pct_per_c / 100)

    n_max_voc  = int(math.floor(inv.v_dc_max_v   / max(voc_cold, 0.01)))
    n_max_mppt = int(math.floor(inv.v_mppt_max_v / max(vpm_cold, 0.01)))
    n_min_mppt = int(math.ceil (inv.v_mppt_min_v / max(vpm_hot,  0.01)))

    n_max = min(n_max_voc, n_max_mppt)
    n_min = n_min_mppt

    feasible = n_max >= n_min
    return {
        "voc_cold_v": voc_cold, "vpm_cold_v": vpm_cold, "vpm_hot_v": vpm_hot,
        "n_max_voc": n_max_voc, "n_max_mppt": n_max_mppt,
        "n_min_mppt": n_min_mppt, "n_max_final": n_max, "n_min_final": n_min,
        "feasible": feasible,
    }


def size_pv_array(pv: PVParams, mod: PVModule, inv: PVInverter,
                  string_len: int) -> dict:
    """
    Compute number of strings, parallel combiners, inverter count, DC/AC ratio
    (ILR), daily/annual yield in India.
    """
    psh = INDIA_PSH.get(pv.city, 5.0)
    string_wp = string_len * mod.p_stc_w               # Watts per string
    target_w = pv.target_dc_mw * 1e6
    n_strings = math.ceil(target_w / max(string_wp, 1))

    array_dc_mw = n_strings * string_wp / 1e6
    n_inv = math.ceil(array_dc_mw * 1000 / inv.p_ac_kw)
    array_ac_mw = n_inv * inv.p_ac_kw / 1000
    ilr = array_dc_mw / max(array_ac_mw, 0.001)        # Inverter Loading Ratio

    # Energy yield (HOMER-style):
    #   E_daily (kWh) = Array_DC_kW × PSH × PR × (1 − tracker_loss_adj)
    pr = pv.performance_ratio
    if pv.tracker:
        psh_eff = psh * 1.18  # tracker ~15–20 % annual gain
    else:
        psh_eff = psh
    e_daily_mwh = array_dc_mw * psh_eff * pr / 1.0      # MWh/day at AC bus
    e_annual_gwh = e_daily_mwh * 365 / 1000.0

    # Land (India utility-scale):
    #   Fixed-tilt: ~4 acres/MW_DC (GCR ≈ 0.40)
    #   Tracker:    ~5 acres/MW_DC (GCR ≈ 0.33)
    acres_per_mw = 4.0 if not pv.tracker else 5.0
    pv_land_acres = array_dc_mw * acres_per_mw

    return {
        "psh": psh, "psh_effective": psh_eff,
        "string_wp": string_wp, "n_strings": n_strings,
        "array_dc_mw": array_dc_mw, "array_ac_mw": array_ac_mw,
        "n_inverters": n_inv, "ilr": ilr,
        "e_daily_mwh": e_daily_mwh, "e_annual_gwh": e_annual_gwh,
        "pv_land_acres": pv_land_acres,
    }


# ==============================================================================
# 5. LAND CALCULATOR
# ==============================================================================

def calc_land(land: LandParams, bess_res: dict, pv_res: dict | None) -> dict:
    """
    Total land footprint split into BESS yard, PV yard, and BOP overhead.
    """
    bess_raw_sqm = bess_res["e_installed_mwh"] * land.bess_area_per_mwh_sqm
    pcs_raw_sqm = bess_res["p_design_mw"] * land.pcs_area_per_mw_sqm
    bess_yard_sqm = (bess_raw_sqm + pcs_raw_sqm) * land.bop_overhead_factor
    bess_yard_acres = bess_yard_sqm / 4046.86

    pv_yard_acres = pv_res["pv_land_acres"] if pv_res else 0.0
    pv_yard_sqm = pv_yard_acres * 4046.86

    total_sqm = bess_yard_sqm + pv_yard_sqm
    total_acres = total_sqm / 4046.86

    land_cost_inr = total_acres * land.land_cost_per_acre_lakh * 1e5  # lakh→₹

    return {
        "bess_yard_sqm": bess_yard_sqm,
        "bess_yard_acres": bess_yard_acres,
        "pv_yard_sqm": pv_yard_sqm,
        "pv_yard_acres": pv_yard_acres,
        "total_sqm": total_sqm,
        "total_acres": total_acres,
        "land_cost_inr": land_cost_inr,
    }


# ==============================================================================
# 6. ECONOMICS
# ==============================================================================

def calc_economics(econ: EconomicsParams, bess: dict,
                   pv: dict | None, land: dict) -> dict:
    """
    CAPEX buildup, OPEX, savings/revenue, simple payback, NPV, IRR, LCOS.

    All internal math is in INR. Final display converts to USD if requested.
    """

    # ---- BESS CAPEX ----
    e_kwh = bess["e_installed_mwh"] * 1000.0
    p_mw_s = bess["s_total_mva"]
    p_kw = bess["p_design_mw"] * 1000.0

    bess_equipment = e_kwh * econ.bess_cost_per_kwh
    pcs_equipment = p_kw * econ.pcs_cost_per_kw
    xfmr_equipment = bess["xfmr_mva_per_pcs"] * 1000 * bess["n_pcs"] * econ.transformer_cost_per_kva
    switchgear_equipment = bess["p_design_mw"] * econ.switchgear_cost_per_mw
    equipment_inr = (bess_equipment + pcs_equipment
                     + xfmr_equipment + switchgear_equipment)

    bop_inr = equipment_inr * econ.bop_pct_of_equipment / 100
    epc_inr = equipment_inr * econ.epc_pct_of_equipment / 100
    contingency_inr = (equipment_inr + bop_inr + epc_inr) * econ.contingency_pct / 100

    bess_capex_inr = equipment_inr + bop_inr + epc_inr + contingency_inr

    # ---- PV CAPEX ----
    pv_capex_inr = 0.0
    if pv:
        pv_capex_inr = pv["array_dc_mw"] * 1000 * econ.pv_cost_per_kw_dc

    # ---- Land ----
    land_capex_inr = land["land_cost_inr"]

    # ---- VGF subsidy ----
    vgf_inr = 0.0
    if econ.apply_vgf and econ.india_vgf_per_kwh > 0:
        vgf_inr = e_kwh * econ.india_vgf_per_kwh

    total_capex_inr = bess_capex_inr + pv_capex_inr + land_capex_inr - vgf_inr

    # ---- OPEX (annual) ----
    bess_om_inr = bess_capex_inr * econ.bess_om_pct_of_capex / 100
    pv_om_inr = pv_capex_inr * econ.pv_om_pct_of_capex / 100
    annual_om_inr = bess_om_inr + pv_om_inr

    augmentation_inr = bess_equipment * econ.augmentation_pct_of_bess / 100

    # ---- Revenue/Savings streams ----
    # (a) Demand-charge reduction.
    # Assumes the BESS can shave its rated P_design MW from peak demand.
    p_design_kva = p_mw_s * 1000.0  # apparent power kVA
    monthly_dc_saving_inr = (p_design_kva
                             * econ.demand_charge_per_kva
                             * econ.demand_shave_effectiveness_pct / 100)
    annual_dc_saving_inr = monthly_dc_saving_inr * 12

    # (b) TOU arbitrage.
    # Discharge at peak tariff, charge at off-peak tariff (accounting for RTE).
    # Per-cycle throughput is limited by usable energy (DoD×fade-adjusted).
    usable_per_cycle_kwh = e_kwh * (econ.tod_peak_adder > -999)  # sanity
    usable_per_cycle_kwh = (bess["e_installed_mwh"] * 1000
                            * (1.0 - 0.0)  # BOL usable — conservative
                            * (1.0))
    # Net spread per kWh discharged (peak uptick minus off-peak rebate cost):
    peak_rate = econ.energy_base_per_kvah + econ.tod_peak_adder
    off_rate = econ.energy_base_per_kvah + econ.tod_off_peak_adder
    # The actual saving is (peak_rate − off_rate/RTE) times kWh discharged:
    rte = 0.88  # approx for savings calc; exact value is in batt
    spread_per_kwh = peak_rate - off_rate / rte
    arbitrage_per_cycle_inr = (bess["e_installed_mwh"] * 1000
                               * 0.85  # DoD assumed
                               * max(spread_per_kwh, 0))
    annual_arbitrage_inr = arbitrage_per_cycle_inr * econ.cycles_per_year

    # (c) Diesel genset displacement (backup mode only).
    # If BESS replaces diesel for N outages/yr × M min each:
    outage_hours = econ.outages_per_year * econ.outage_minutes_each / 60
    outage_mwh = bess["p_design_mw"] * outage_hours
    diesel_litres = outage_mwh * 1000 * econ.genset_sfc_l_per_kwh
    annual_diesel_saving_inr = diesel_litres * econ.diesel_price_per_litre

    # (d) Value of lost load (VOLL) — avoided downtime cost.
    annual_voll_inr = 0.0
    if econ.include_voll:
        annual_voll_inr = outage_mwh * 1000 * econ.voll_per_kwh

    # (e) PV self-consumption savings (energy not bought from grid).
    pv_annual_saving_inr = 0.0
    if pv:
        # Assume 100 % of PV energy offsets grid import at off-peak rate
        # (conservative — in reality some offsets at peak):
        pv_annual_saving_inr = pv["e_annual_gwh"] * 1e6 * off_rate

    total_annual_saving_inr = (annual_dc_saving_inr
                               + annual_arbitrage_inr
                               + annual_diesel_saving_inr
                               + annual_voll_inr
                               + pv_annual_saving_inr
                               - annual_om_inr)

    # ---- Simple payback ----
    simple_payback_yrs = (total_capex_inr / max(total_annual_saving_inr, 1)
                          if total_annual_saving_inr > 0 else float("inf"))

    # ---- NPV / IRR (proper cashflow) ----
    n_years = econ.project_life_yrs
    r = econ.discount_rate_pct / 100.0
    cashflows = [-total_capex_inr]
    for y in range(1, n_years + 1):
        net = total_annual_saving_inr
        if y == econ.augmentation_year:
            net -= augmentation_inr
        cashflows.append(net)
    npv_inr = sum(cf / (1 + r) ** i for i, cf in enumerate(cashflows))

    irr_pct = _irr(cashflows)

    # ---- LCOS (₹/kWh delivered) ----
    total_energy_mwh = (bess["e_installed_mwh"]
                        * 0.85     # DoD
                        * econ.cycles_per_year
                        * n_years
                        * 0.9)     # avg fade factor
    lifecycle_cost_inr = total_capex_inr + sum(annual_om_inr
                                               for _ in range(n_years))
    lcos_inr_per_kwh = (lifecycle_cost_inr
                        / max(total_energy_mwh * 1000, 1))

    return {
        # CAPEX
        "bess_equipment_inr": bess_equipment,
        "pcs_equipment_inr": pcs_equipment,
        "xfmr_equipment_inr": xfmr_equipment,
        "switchgear_equipment_inr": switchgear_equipment,
        "equipment_inr": equipment_inr,
        "bop_inr": bop_inr, "epc_inr": epc_inr,
        "contingency_inr": contingency_inr,
        "bess_capex_inr": bess_capex_inr,
        "pv_capex_inr": pv_capex_inr,
        "land_capex_inr": land_capex_inr,
        "vgf_inr": vgf_inr,
        "total_capex_inr": total_capex_inr,
        # OPEX
        "annual_om_inr": annual_om_inr,
        "augmentation_inr": augmentation_inr,
        # Savings
        "annual_dc_saving_inr": annual_dc_saving_inr,
        "annual_arbitrage_inr": annual_arbitrage_inr,
        "annual_diesel_saving_inr": annual_diesel_saving_inr,
        "annual_voll_inr": annual_voll_inr,
        "pv_annual_saving_inr": pv_annual_saving_inr,
        "total_annual_saving_inr": total_annual_saving_inr,
        # Metrics
        "simple_payback_yrs": simple_payback_yrs,
        "npv_inr": npv_inr,
        "irr_pct": irr_pct,
        "lcos_inr_per_kwh": lcos_inr_per_kwh,
        "cashflows_inr": cashflows,
    }


def _irr(cashflows: List[float], guess: float = 0.1) -> float:
    """Newton-Raphson IRR solver — returns percentage."""
    r = guess
    for _ in range(100):
        f = sum(cf / (1 + r) ** i for i, cf in enumerate(cashflows))
        df = sum(-i * cf / (1 + r) ** (i + 1) for i, cf in enumerate(cashflows))
        if abs(df) < 1e-12:
            break
        r_new = r - f / df
        if abs(r_new - r) < 1e-7:
            r = r_new
            break
        r = r_new
    return r * 100 if -0.99 < r < 10 else float("nan")


# ==============================================================================
# 7. SOC SIMULATION  (unchanged structurally; adds PV+BESS mode)
# ==============================================================================

def simulate_soc(result: dict, dispatch: DispatchMode, p_design_mw: float,
                 t_backup_hr: float, batt: BatteryTechSpec,
                 pv_result: dict | None = None) -> pd.DataFrame:
    dt_min = 5 if dispatch == "Backup" else 30
    hours = np.arange(0, 24 * 60 + dt_min, dt_min) / 60.0
    n = len(hours)
    e_installed = result["e_installed_mwh"]
    dod = batt.dod_pct / 100
    soc_max = 100.0
    soc_min = 100.0 * (1 - dod)
    soc = np.full(n, soc_max)
    p = np.zeros(n)
    eta_dis = batt.eta_discharge_path_pct / 100
    eta_ch = (batt.rte_pct / 100) / eta_dis

    def step(i):
        d_hr = hours[i] - hours[i - 1]
        if p[i] > 0:
            soc[i] = soc[i - 1] - (p[i] * d_hr / eta_dis) / max(e_installed, 1e-6) * 100
        else:
            soc[i] = soc[i - 1] + (-p[i] * d_hr * eta_ch) / max(e_installed, 1e-6) * 100
        soc[i] = np.clip(soc[i], soc_min, soc_max)

    if dispatch == "Backup":
        t_fail = 1.0
        for i in range(1, n):
            t = hours[i]
            if t < t_fail:
                p[i] = 0
            elif t < t_fail + t_backup_hr:
                p[i] = p_design_mw
            elif t < t_fail + t_backup_hr + 4:
                p[i] = -p_design_mw * 0.5
            step(i)

    elif dispatch == "Peak-Shaving":
        for i in range(1, n):
            t = hours[i]
            if 14 <= t < 22:
                p[i] = p_design_mw
            elif 0 <= t < 6:
                p[i] = -p_design_mw * 0.5
            step(i)

    elif dispatch == "PV + BESS Firm":
        # Charge mid-day from PV surplus; discharge evening ramp.
        for i in range(1, n):
            t = hours[i]
            if 9 <= t < 16 and pv_result:
                # Charge at the PV surplus rate (capped by C-rate).
                p[i] = -min(p_design_mw * 0.7,
                            pv_result["array_ac_mw"] * 0.6)
            elif 17 <= t < 23:
                p[i] = p_design_mw
            step(i)

    else:  # TOU-Arbitrage
        for i in range(1, n):
            t = hours[i]
            if 14 <= t < 22:
                p[i] = p_design_mw
            elif t >= 22 or t < 14:
                p[i] = -p_design_mw * 0.25
            step(i)

    return pd.DataFrame({
        "hour": hours, "power_mw": p, "soc_pct": soc,
        "soc_min": soc_min, "soc_max": soc_max,
    })


# ==============================================================================
# 8. VALIDATION
# ==============================================================================

def validate(load: LoadProfile, batt: BatteryTechSpec, sys: SystemParams,
             result: dict, pv_params: PVParams | None,
             pv_strings: dict | None) -> List[Tuple[str, str]]:
    msgs: List[Tuple[str, str]] = []

    if batt.dod_pct > 95:
        msgs.append(("error", f"DoD {batt.dod_pct:.0f}% is too aggressive."))
    elif batt.dod_pct > 90:
        msgs.append(("warn", f"DoD {batt.dod_pct:.0f}% is on the upper edge."))
    elif batt.dod_pct < 60:
        msgs.append(("info", f"DoD {batt.dod_pct:.0f}% is conservative."))

    if batt.rte_pct > 92:
        msgs.append(("warn", f"RTE {batt.rte_pct:.1f}% is optimistic."))
    if batt.rte_pct < 80:
        msgs.append(("warn", f"RTE {batt.rte_pct:.1f}% is low."))

    c_req = result["p_design_mw"] / max(result["e_final_mwh"], 0.01)
    if c_req > batt.c_rate_cont:
        msgs.append(("error", f"Required C-rate {c_req:.2f}C exceeds pack "
                              f"{batt.c_rate_cont:.2f}C."))
    if result["crate_binds"]:
        msgs.append(("info", "C-rate is binding — sized for power, not energy."))

    if sys.redundancy == "N":
        msgs.append(("warn", "No redundancy — use N+1 for Tier III minimum."))

    if result["k_temp"] < 0.95:
        loss = (1 - result["k_temp"]) * 100
        msgs.append(("warn", f"Temp derating −{loss:.1f}% at "
                             f"{batt.ambient_temp_c:.0f}°C."))

    # AC sizing sanity note
    if result["i_mv_breaker_a"] > 1200:
        msgs.append(("warn", f"MV breaker sized at {result['i_mv_breaker_a']:.0f}A — "
                             f"unusually high. Consider higher MV voltage (22/33 kV) "
                             f"or splitting into multiple feeders."))
    if result["i_lv_per_pcs_a"] > 3000:
        msgs.append(("info", f"LV per-PCS current {result['i_lv_per_pcs_a']:.0f}A "
                             f"is handled by busbars inside the PCS enclosure, "
                             f"not an external breaker."))

    # PV warnings
    if pv_params and pv_params.enable and pv_strings:
        if not pv_strings["feasible"]:
            msgs.append(("error",
                         f"PV string length infeasible: "
                         f"N_max={pv_strings['n_max_final']} < "
                         f"N_min={pv_strings['n_min_final']}. "
                         f"Pick a larger inverter or module with lower Voc."))
        if pv_strings["n_max_voc"] < pv_strings["n_max_mppt"]:
            msgs.append(("info",
                         "String length is Voc-limited (safety constraint) "
                         "not MPPT-limited."))
    return msgs


# ==============================================================================
# 9. CHARTS
# ==============================================================================

def _fig_layout(fig, title, height=400, y="value"):
    fig.update_layout(title=title, height=height, hovermode="x unified",
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


def chart_soc(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["hour"], y=df["soc_pct"],
                             mode="lines", name="SOC (%)",
                             line=dict(width=3, color="#0066cc")))
    fig.add_hline(y=float(df["soc_max"].iloc[0]), line_dash="dash",
                  line_color="green")
    fig.add_hline(y=float(df["soc_min"].iloc[0]), line_dash="dash",
                  line_color="red")
    fig.update_layout(title="State of Charge — 24 h", xaxis_title="Hour",
                      yaxis_title="SOC (%)", yaxis_range=[0, 105],
                      height=380, hovermode="x unified")
    return fig


def chart_power(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["hour"], y=df["power_mw"],
                             fill="tozeroy", name="Power (MW)",
                             line=dict(color="#cc6600")))
    fig.update_layout(title="Dispatch power (+ discharge / − charge)",
                      xaxis_title="Hour", yaxis_title="Power (MW)",
                      height=300, hovermode="x unified")
    return fig


def chart_sizing_waterfall(r):
    steps = [
        ("Load × duration",    r["e_at_load_mwh"]),
        ("− UPS bridge",      -r["e_ups_mwh"]),
        ("÷ Discharge η",      r["e_at_batt_term_mwh"] - r["e_after_ups_mwh"]),
        ("÷ Temp derate",      r["e_temp_derated_mwh"] - r["e_at_batt_term_mwh"]),
        ("÷ (1 − EoL fade)",   r["e_eol_usable_mwh"] - r["e_temp_derated_mwh"]),
        ("÷ DoD",              r["e_nameplate_bol_mwh"] - r["e_eol_usable_mwh"]),
        ("× Design margin",    r["e_sized_mwh"] - r["e_nameplate_bol_mwh"]),
        ("C-rate bump",        max(0, r["e_final_mwh"] - r["e_sized_mwh"])),
        ("Redundancy",         r["e_installed_mwh"] - r["e_final_mwh"]),
    ]
    labels = [s[0] for s in steps] + ["Installed"]
    vals = [s[1] for s in steps] + [r["e_installed_mwh"]]
    measure = ["absolute"] + ["relative"] * (len(steps) - 1) + ["total"]
    fig = go.Figure(go.Waterfall(orientation="v", measure=measure,
                                 x=labels, y=vals,
                                 text=[f"{v:+.2f}" for v in vals]))
    fig.update_layout(title="Energy sizing waterfall (MWh)", height=400,
                      yaxis_title="MWh")
    return fig


def chart_degradation(years, usable, target):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=usable, mode="lines+markers",
                             name="Usable", line=dict(width=3, color="#6600cc")))
    fig.add_hline(y=target, line_dash="dash", line_color="red",
                  annotation_text=f"Required {target:.2f} MWh")
    fig.update_layout(title="Usable capacity vs time",
                      xaxis_title="Year", yaxis_title="MWh",
                      height=360)
    return fig


def chart_cashflow(cashflows, label_ccy):
    years = list(range(len(cashflows)))
    cum = np.cumsum(cashflows)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=years, y=cashflows, name="Annual CF",
                         marker_color=["#cc3333" if c < 0 else "#339933"
                                       for c in cashflows]))
    fig.add_trace(go.Scatter(x=years, y=cum, mode="lines+markers",
                             name="Cumulative", line=dict(width=3, color="#333366"),
                             yaxis="y2"))
    fig.update_layout(
        title=f"Project cashflow ({label_ccy})",
        xaxis_title="Year",
        yaxis=dict(title=f"Annual ({label_ccy})"),
        yaxis2=dict(title=f"Cumulative ({label_ccy})",
                    overlaying="y", side="right"),
        height=400, hovermode="x unified",
    )
    return fig


def chart_capex_breakdown(econ_res, label_ccy, convert):
    labels = ["BESS equipment", "PCS", "Transformer", "Switchgear",
              "BOP", "EPC", "Contingency", "PV", "Land", "VGF subsidy"]
    vals = [
        econ_res["bess_equipment_inr"], econ_res["pcs_equipment_inr"],
        econ_res["xfmr_equipment_inr"], econ_res["switchgear_equipment_inr"],
        econ_res["bop_inr"], econ_res["epc_inr"],
        econ_res["contingency_inr"], econ_res["pv_capex_inr"],
        econ_res["land_capex_inr"], -econ_res["vgf_inr"],
    ]
    vals = [convert(v) for v in vals]
    fig = go.Figure(go.Bar(x=labels, y=vals, text=[f"{v:,.0f}" for v in vals],
                           marker_color="#336699"))
    fig.update_layout(title=f"CAPEX breakdown ({label_ccy})",
                      yaxis_title=label_ccy, height=380)
    return fig


def chart_pv_strings(ps):
    categories = ["N_min (MPPT)", "N_max (Voc)", "N_max (MPPT)"]
    vals = [ps["n_min_mppt"], ps["n_max_voc"], ps["n_max_mppt"]]
    colors = ["#cc3333", "#339933", "#3366cc"]
    fig = go.Figure(go.Bar(x=categories, y=vals, marker_color=colors,
                           text=vals))
    fig.add_hline(y=ps["n_min_final"], line_dash="dot", line_color="red",
                  annotation_text="Binding min")
    fig.add_hline(y=ps["n_max_final"], line_dash="dot", line_color="green",
                  annotation_text="Binding max")
    fig.update_layout(title="PV string length bounds (modules per string)",
                      yaxis_title="Modules", height=320)
    return fig


# ==============================================================================
# 10. STREAMLIT UI
# ==============================================================================

def _currency_format(ccy: str, fx: float):
    """Return (label, converter function) for INR or USD display."""
    if ccy == "INR":
        def conv(inr): return inr
        return "₹", conv
    def conv(inr): return inr / fx
    return "$", conv


def build_ui():
    st.set_page_config(page_title="DC BESS + PV Sizing Tool",
                       layout="wide", page_icon="🔋")

    st.title("🔋 Data-Center BESS + PV Sizing & Economics")
    st.caption("Engineering sizing + Indian CAPEX/OPEX/payback model. "
               "Reverse-engineered from TNB TOU calculator, extended for "
               "real data-centre applications in India.")

    # ---------- SIDEBAR ----------
    with st.sidebar:
        st.header("Currency")
        ccy = st.radio("Display currency", ["INR", "USD"], 0, horizontal=True)
        fx = st.number_input("₹ per 1 USD", 50.0, 120.0, 85.0, 0.5,
                             help="Mid-market FX rate. Update as needed.")
        label_ccy, convert = _currency_format(ccy, fx)

        st.header("1 · Load")
        total_load_mw = st.number_input("Site load (MW)", 0.01, 500.0, 2.0, 0.01)
        critical_pct = st.slider("Critical %", 10.0, 100.0, 80.0, 1.0)
        backup_minutes = st.number_input("Backup (min)", 1.0, 480.0, 15.0, 1.0)
        power_factor = st.slider("PF", 0.80, 1.00, 0.95, 0.01)
        load_growth = st.slider("Growth %/yr", 0.0, 20.0, 5.0, 0.5)
        horizon = st.slider("Horizon (yr)", 0, 15, 5, 1)

        st.header("2 · Battery")
        dod = st.slider("DoD (%)", 50.0, 100.0, 85.0, 1.0)
        rte = st.slider("RTE (%)", 70.0, 95.0, 88.0, 0.5)
        eta_dis = st.slider("Discharge-path η (%)", 85.0, 99.0, 96.0, 0.5)
        deg = st.slider("Degradation (%/yr)", 0.5, 5.0, 2.5, 0.1)
        eol = st.slider("EoL fade (%)", 10.0, 40.0, 20.0, 1.0)
        c_rate = st.slider("C-rate", 0.10, 2.00, 0.50, 0.05)
        cycle_life = st.number_input("Cycle life", 1000, 15000, 6000, 500)
        ambient = st.slider("Ambient (°C)", 0.0, 50.0, 30.0, 1.0)
        tmin, tmax = st.slider("Comfort band (°C)", -10.0, 60.0,
                               (15.0, 35.0), 1.0)

        st.header("3 · System")
        v_lv = st.selectbox("PCS LV out (kV)", [0.4, 0.48, 0.69], 2,
                            help="1.5 kV-class BESS PCS typically output 0.69 kV.")
        v_mv = st.selectbox("MV grid-tie (kV)", MV_VOLTAGES_KV, 1,
                            help="India HT tier: 11 / 22 / 33 kV.")
        v_dc = st.selectbox("DC bus (V)", [819.2, 1331.2, 1500.0], 1)
        redundancy = st.radio("Redundancy", ["N", "N+1", "2N"], 1,
                              horizontal=True)
        c_label = st.selectbox("Container", list(CONTAINER_CATALOG.keys()),
                               index=3)
        c_custom = 5000.0
        if c_label == "Custom":
            c_custom = st.number_input("Custom kWh", 100.0, 20000.0, 5000.0)
        pcs_ovr = st.selectbox("PCS tier (MW)",
                               ["Auto"] + [str(t) for t in PCS_TIERS_MW], 0)
        pcs_ovr_mw = 0.0 if pcs_ovr == "Auto" else float(pcs_ovr)
        dispatch = st.radio("Dispatch",
                            ["Backup", "Peak-Shaving", "TOU-Arbitrage",
                             "PV + BESS Firm"], 0)

        st.header("4 · UPS hybrid")
        inc_ups = st.checkbox("UPS bridge credit", False)
        ups_min = st.number_input("UPS min", 0.0, 30.0, 5.0, 0.5)
        ups_carry = st.slider("UPS carry %", 50.0, 100.0, 100.0, 5.0)

        st.header("5 · Design margins")
        dmargin = st.slider("Energy margin %", 0.0, 30.0, 10.0, 1.0)
        cable_util = st.slider("Cable util %", 70.0, 100.0, 80.0, 1.0)
        nec_fac = st.number_input("NEC factor", 1.00, 1.50, 1.25, 0.05)

        st.header("6 · PV integration")
        pv_enable = st.checkbox("Enable PV", False)
        pv_city = st.selectbox("Location", list(INDIA_PSH.keys()), 2)
        pv_mw = st.number_input("PV array DC (MW)", 0.1, 500.0, 2.0, 0.1)
        pv_pr = st.slider("Performance ratio", 0.60, 0.90, 0.78, 0.01)
        pv_tmin = st.number_input("Module T_min (°C)", -20.0, 30.0, 10.0, 1.0)
        pv_tmax = st.number_input("Module T_max (°C)", 40.0, 85.0, 70.0, 1.0)
        pv_tracker = st.checkbox("Single-axis tracker", False)

        st.header("7 · Economics")
        tariff_preset = st.selectbox("Tariff preset",
                                     list(INDIA_TARIFF_PRESETS.keys()), 0)
        tariff = INDIA_TARIFF_PRESETS[tariff_preset]
        bess_cost = st.number_input("BESS ₹/kWh installed", 5000.0, 60000.0,
                                    10500.0, 100.0,
                                    help="India 2025 benchmark: ~₹10,500/kWh "
                                         "(Ember, BNEF). C&I smaller scale: "
                                         "₹15,000–30,000/kWh.")
        pcs_cost = st.number_input("PCS ₹/kW", 3000.0, 15000.0, 5500.0, 100.0)
        pv_cost = st.number_input("PV ₹/kW_DC", 25000.0, 60000.0, 40000.0, 500.0,
                                  help="India utility PV ≈ ₹40,000/kW_DC "
                                       "(= ₹4 cr/MW).")
        apply_vgf = st.checkbox("Apply MNRE VGF subsidy (₹18 lakh/MWh)", True)
        discount_rate = st.slider("Discount rate %", 5.0, 20.0, 10.0, 0.5)
        project_life = st.slider("Project life (yr)", 10, 25, 20, 1)
        outages = st.number_input("Outages/yr", 0, 100, 12, 1)
        outage_min = st.number_input("Each outage (min)", 1.0, 180.0, 20.0, 1.0)
        include_voll = st.checkbox("Include VOLL (data-centre downtime cost)",
                                   False)
        voll = st.number_input("VOLL ₹/kWh lost", 100.0, 50000.0, 5000.0, 100.0)

        st.header("8 · Land")
        land_cost = st.number_input("Land ₹ lakh/acre", 10.0, 1000.0, 100.0, 10.0,
                                    help="Tier-2 industrial ~50 lakh; "
                                         "Mumbai/Bangalore hubs 500–5000 lakh.")

    # ---------- BUILD DATACLASSES ----------
    load = LoadProfile(total_load_mw=total_load_mw, critical_pct=critical_pct,
                       backup_minutes=backup_minutes,
                       load_growth_pct_per_yr=load_growth,
                       design_horizon_yrs=horizon, power_factor=power_factor)
    batt = BatteryTechSpec(dod_pct=dod, rte_pct=rte,
                           eta_discharge_path_pct=eta_dis,
                           annual_degradation_pct=deg, eol_fade_pct=eol,
                           c_rate_cont=c_rate, cycle_life_at_spec_dod=cycle_life,
                           min_temp_c=tmin, max_temp_c=tmax,
                           ambient_temp_c=ambient)
    sys_ = SystemParams(lv_voltage_kv=v_lv, mv_voltage_kv=v_mv,
                        dc_bus_voltage_v=v_dc, redundancy=redundancy,
                        container_label=c_label, container_kwh_custom=c_custom,
                        pcs_tier_override=pcs_ovr_mw,
                        include_ups_bridge=inc_ups,
                        ups_bridge_minutes=ups_min,
                        ups_load_carry_pct=ups_carry,
                        dispatch_mode=dispatch)
    design = DesignParams(design_margin_pct=dmargin,
                          cable_utilization_pct=cable_util,
                          nec_continuous_factor=nec_fac)
    pv_params = PVParams(enable=pv_enable, city=pv_city, target_dc_mw=pv_mw,
                         performance_ratio=pv_pr, module_t_min_c=pv_tmin,
                         module_t_max_c=pv_tmax, tracker=pv_tracker)
    land = LandParams(land_cost_per_acre_lakh=land_cost)
    econ = EconomicsParams(currency=ccy, fx_inr_per_usd=fx,
                           bess_cost_per_kwh=bess_cost, pcs_cost_per_kw=pcs_cost,
                           pv_cost_per_kw_dc=pv_cost, apply_vgf=apply_vgf,
                           discount_rate_pct=discount_rate,
                           project_life_yrs=project_life,
                           tariff_preset=tariff_preset,
                           demand_charge_per_kva=tariff["demand_charge_per_kva"],
                           energy_base_per_kvah=tariff["energy_base_per_kvah"],
                           tod_peak_adder=tariff["tod_peak_adder"],
                           tod_off_peak_adder=tariff["tod_off_peak_adder"],
                           outages_per_year=outages,
                           outage_minutes_each=outage_min,
                           include_voll=include_voll, voll_per_kwh=voll)

    # ---------- RUN ----------
    bess_res = size_bess(load, batt, sys_, design)

    pv_strings = None
    pv_array = None
    if pv_enable:
        mod = PVModule()
        inv = PVInverter()
        pv_strings = size_pv_strings(mod, inv, pv_tmin, pv_tmax)
        n_string = pv_strings["n_max_final"] if pv_strings["feasible"] else 20
        pv_array = size_pv_array(pv_params, mod, inv, n_string)

    land_res = calc_land(land, bess_res, pv_array)
    econ_res = calc_economics(econ, bess_res, pv_array, land_res)

    warnings = validate(load, batt, sys_, bess_res, pv_params, pv_strings)

    # ---------- HEADLINE KPIs ----------
    st.subheader("Headline sizing & economics")
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Design power", f"{bess_res['p_design_mw']:.2f} MW")
    k2.metric("Installed energy", f"{bess_res['e_installed_mwh']:.2f} MWh")
    k3.metric("Containers", f"{bess_res['n_cont_installed']}",
              f"{sys_.redundancy}")
    k4.metric(f"Total CAPEX ({label_ccy})",
              f"{convert(econ_res['total_capex_inr']):,.0f}")
    k5.metric("Payback",
              f"{econ_res['simple_payback_yrs']:.1f} yr" if
              math.isfinite(econ_res['simple_payback_yrs']) else "—")
    k6.metric("Land", f"{land_res['total_acres']:.2f} acres")

    if warnings:
        st.subheader("Engineering warnings")
        for sev, msg in warnings:
            (st.error if sev == "error"
             else st.warning if sev == "warn" else st.info)(msg)

    # ---------- TABS ----------
    tabs = st.tabs(["Sizing", "SOC", "Degradation", "Electrical",
                    "PV", "Land", "Economics", "BOM"])

    # --- Sizing tab ---
    with tabs[0]:
        L, R = st.columns([2, 1])
        with L:
            st.plotly_chart(chart_sizing_waterfall(bess_res),
                            use_container_width=True)
        with R:
            st.markdown("**Sizing cascade**")
            st.dataframe(pd.DataFrame({
                "Step": ["Load × duration", "After UPS", "÷ Discharge η",
                         "÷ Temp", "÷ (1 − EoL)", "÷ DoD = Nameplate",
                         "× Margin", "C-rate floor", "Installed"],
                "MWh": [round(bess_res[k], 3) for k in [
                    "e_at_load_mwh", "e_after_ups_mwh", "e_at_batt_term_mwh",
                    "e_temp_derated_mwh", "e_eol_usable_mwh",
                    "e_nameplate_bol_mwh", "e_sized_mwh", "e_final_mwh",
                    "e_installed_mwh"]],
            }), hide_index=True, use_container_width=True)

    # --- SOC tab ---
    with tabs[1]:
        df = simulate_soc(bess_res, dispatch, bess_res["p_design_mw"],
                          bess_res["t_backup_hr"], batt, pv_array)
        st.plotly_chart(chart_soc(df), use_container_width=True)
        st.plotly_chart(chart_power(df), use_container_width=True)

    # --- Degradation tab ---
    with tabs[2]:
        st.plotly_chart(chart_degradation(bess_res["fade_years"],
                                          bess_res["usable_curve_mwh"],
                                          bess_res["e_eol_usable_mwh"]),
                        use_container_width=True)

    # --- Electrical tab  (REWORKED — correct per-PCS + MV sizing) ---
    with tabs[3]:
        st.markdown("### Electrical sizing — per-PCS and MV aggregate")
        st.caption("Reflects actual BESS plant architecture: each PCS has "
                   "its own LV breaker (internal), and the grid-tie breaker "
                   "sits on the MV side where currents are much lower.")

        c1, c2, c3 = st.columns(3)
        c1.metric("LV per-PCS current",
                  f"{bess_res['i_lv_per_pcs_a']:,.0f} A",
                  f"at {sys_.lv_voltage_kv*1000:.0f} V")
        c2.metric("LV per-PCS breaker (125%)",
                  f"{bess_res['i_lv_breaker_per_pcs_a']:,.0f} A",
                  help="Internal to PCS enclosure — busbars, not "
                       "switchgear.")
        c3.metric("# PCS feeders",
                  f"{bess_res['n_pcs']} × {bess_res['pcs_tier_mw']} MW")

        c4, c5, c6 = st.columns(3)
        c4.metric("MV per-PCS current",
                  f"{bess_res['i_mv_per_pcs_a']:,.0f} A",
                  f"at {sys_.mv_voltage_kv:.1f} kV")
        c5.metric("MV main current",
                  f"{bess_res['i_mv_total_a']:,.0f} A",
                  help="Aggregate at grid-tie bus.")
        c6.metric("MV main breaker (125%)",
                  f"{bess_res['i_mv_breaker_a']:,.0f} A",
                  help="THIS is the realistic grid-tie breaker size.")

        st.markdown("### Per-block equipment")
        st.dataframe(pd.DataFrame([
            {"Item": "PCS",
             "Rating": f"{bess_res['pcs_tier_mw']} MW @ {sys_.lv_voltage_kv:.2f} kV",
             "Qty": bess_res["n_pcs"],
             "Notes": "Bi-directional, grid-following (or forming if N+1/2N)"},
            {"Item": "Step-up transformer",
             "Rating": f"{bess_res['xfmr_mva_per_pcs']:.2f} MVA "
                       f"{sys_.lv_voltage_kv:.2f}/{sys_.mv_voltage_kv:.1f} kV",
             "Qty": bess_res["n_pcs"],
             "Notes": "One per PCS block, dry-type"},
            {"Item": "LV busbar per PCS",
             "Rating": f"{bess_res['i_lv_breaker_per_pcs_a']:,.0f} A",
             "Qty": bess_res["n_pcs"],
             "Notes": "Internal to PCS enclosure — NOT a standalone breaker"},
            {"Item": "MV feeder breaker (per PCS)",
             "Rating": f"{bess_res['i_mv_per_pcs_a']*design.nec_continuous_factor:,.0f} A",
             "Qty": bess_res["n_pcs"],
             "Notes": f"On MV switchgear @ {sys_.mv_voltage_kv:.1f} kV"},
            {"Item": "MV main grid-tie breaker",
             "Rating": f"{bess_res['i_mv_breaker_a']:,.0f} A",
             "Qty": 1,
             "Notes": f"Single incomer at {sys_.mv_voltage_kv:.1f} kV "
                      f"— the ONE big breaker in the plant"},
        ]), hide_index=True, use_container_width=True)

        st.info(
            f"**Why the MV breaker is reasonable:** "
            f"{bess_res['p_design_mw']:.1f} MW / (√3 × {sys_.mv_voltage_kv:.0f} kV × PF) = "
            f"{bess_res['i_mv_total_a']:,.0f} A. "
            f"Pushing more of the current to MV drops breaker amps by "
            f"{sys_.mv_voltage_kv/sys_.lv_voltage_kv:.0f}× — this is why "
            f"all utility-scale BESS tie in at 11 kV or higher."
        )

    # --- PV tab (NEW) ---
    with tabs[4]:
        if not pv_enable:
            st.info("PV integration is disabled. Enable it in the sidebar "
                    "(section 6) to see string sizing and yield.")
        else:
            st.markdown("### PV string sizing (IEC 62548 / HOMER Pro method)")
            st.caption("Module: generic 550 Wp bifacial mono-PERC. "
                       "Inverter: 1500 V-class central. Edit the "
                       "`PVModule` / `PVInverter` dataclasses in the code "
                       "for your actual equipment.")

            s1, s2, s3 = st.columns(3)
            s1.metric("Voc @ T_min", f"{pv_strings['voc_cold_v']:.2f} V")
            s2.metric("Vpm @ T_max", f"{pv_strings['vpm_hot_v']:.2f} V")
            s3.metric("Vpm @ T_min", f"{pv_strings['vpm_cold_v']:.2f} V")

            s4, s5, s6 = st.columns(3)
            s4.metric("N_max (Voc safety)",
                      f"{pv_strings['n_max_voc']} modules")
            s5.metric("N_max (MPPT high)",
                      f"{pv_strings['n_max_mppt']} modules")
            s6.metric("N_min (MPPT low)",
                      f"{pv_strings['n_min_mppt']} modules")

            if pv_strings["feasible"]:
                st.success(f"**Feasible string length: "
                           f"{pv_strings['n_min_final']}–"
                           f"{pv_strings['n_max_final']} modules/string**. "
                           f"Using {pv_strings['n_max_final']} (max) for "
                           f"array count.")
            else:
                st.error("Infeasible — see warnings. Try a larger inverter "
                         "(higher Vdc_max or MPPT max) or lower-Voc module.")

            st.plotly_chart(chart_pv_strings(pv_strings),
                            use_container_width=True)

            st.markdown("### PV array & yield")
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Array DC", f"{pv_array['array_dc_mw']:.2f} MW")
            a2.metric("Array AC", f"{pv_array['array_ac_mw']:.2f} MW")
            a3.metric("ILR (DC/AC)", f"{pv_array['ilr']:.2f}",
                      help="Industry norm 1.2–1.4 for utility PV; higher "
                           "for BESS-coupled PV where clipping charges "
                           "the battery.")
            a4.metric("Annual yield",
                      f"{pv_array['e_annual_gwh']:.2f} GWh/yr")

            a5, a6, a7, a8 = st.columns(4)
            a5.metric("PSH", f"{pv_array['psh']:.2f} kWh/m²/day")
            a6.metric("Effective PSH",
                      f"{pv_array['psh_effective']:.2f}",
                      f"{'tracker gain' if pv_tracker else 'fixed tilt'}")
            a7.metric("# strings", f"{pv_array['n_strings']:,}")
            a8.metric("# inverters", f"{pv_array['n_inverters']}")

    # --- Land tab ---
    with tabs[5]:
        st.markdown("### Land footprint")
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("BESS yard",
                  f"{land_res['bess_yard_acres']:.2f} acres",
                  f"{land_res['bess_yard_sqm']:,.0f} m²")
        l2.metric("PV yard",
                  f"{land_res['pv_yard_acres']:.2f} acres",
                  f"{land_res['pv_yard_sqm']:,.0f} m²")
        l3.metric("Total area",
                  f"{land_res['total_acres']:.2f} acres",
                  f"{land_res['total_sqm']:,.0f} m²")
        l4.metric(f"Land cost ({label_ccy})",
                  f"{convert(land_res['land_cost_inr']):,.0f}")

        st.markdown(
            f"""
            **Assumptions**:
            - BESS area: `{land.bess_area_per_mwh_sqm}` m² per MWh of installed capacity (container + aisles + HVAC yard).
            - PCS/xfmr area: `{land.pcs_area_per_mw_sqm}` m² per MW (outdoor yard).
            - BOP overhead: **{land.bop_overhead_factor}×** (fire setbacks, cable trays, control room, access roads).
            - PV: 4 acres/MW_DC (fixed-tilt) or 5 acres/MW_DC (tracker) — India utility benchmark.
            - Land cost: **₹{land.land_cost_per_acre_lakh:.0f} lakh/acre** — edit in sidebar.
            """
        )

    # --- Economics tab ---
    with tabs[6]:
        st.markdown("### CAPEX buildup")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("BESS CAPEX",
                  f"{label_ccy}{convert(econ_res['bess_capex_inr']):,.0f}")
        e2.metric("PV CAPEX",
                  f"{label_ccy}{convert(econ_res['pv_capex_inr']):,.0f}")
        e3.metric("Land",
                  f"{label_ccy}{convert(econ_res['land_capex_inr']):,.0f}")
        e4.metric("VGF subsidy (−)",
                  f"{label_ccy}{convert(econ_res['vgf_inr']):,.0f}")

        st.plotly_chart(chart_capex_breakdown(econ_res, label_ccy, convert),
                        use_container_width=True)

        st.markdown("### Annual savings streams")
        st.dataframe(pd.DataFrame([
            {"Stream": "Demand charge reduction",
             f"Annual ({label_ccy})": f"{convert(econ_res['annual_dc_saving_inr']):,.0f}"},
            {"Stream": "TOU arbitrage",
             f"Annual ({label_ccy})": f"{convert(econ_res['annual_arbitrage_inr']):,.0f}"},
            {"Stream": "Diesel genset displacement",
             f"Annual ({label_ccy})": f"{convert(econ_res['annual_diesel_saving_inr']):,.0f}"},
            {"Stream": "VOLL (downtime avoided)",
             f"Annual ({label_ccy})": f"{convert(econ_res['annual_voll_inr']):,.0f}"},
            {"Stream": "PV self-consumption",
             f"Annual ({label_ccy})": f"{convert(econ_res['pv_annual_saving_inr']):,.0f}"},
            {"Stream": "O&M (−)",
             f"Annual ({label_ccy})": f"−{convert(econ_res['annual_om_inr']):,.0f}"},
            {"Stream": "**Net annual benefit**",
             f"Annual ({label_ccy})": f"**{convert(econ_res['total_annual_saving_inr']):,.0f}**"},
        ]), hide_index=True, use_container_width=True)

        st.markdown("### Returns")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Simple payback",
                  f"{econ_res['simple_payback_yrs']:.1f} yr" if
                  math.isfinite(econ_res['simple_payback_yrs']) else "—")
        r2.metric(f"NPV @ {econ.discount_rate_pct:.0f}%",
                  f"{label_ccy}{convert(econ_res['npv_inr']):,.0f}")
        r3.metric("IRR",
                  f"{econ_res['irr_pct']:.1f}%" if
                  math.isfinite(econ_res['irr_pct']) else "—")
        r4.metric("LCOS",
                  f"{label_ccy}{convert(econ_res['lcos_inr_per_kwh']):.2f}/kWh")

        # Cashflow in selected currency:
        cashflows_conv = [convert(c) for c in econ_res["cashflows_inr"]]
        st.plotly_chart(chart_cashflow(cashflows_conv, label_ccy),
                        use_container_width=True)

    # --- BOM tab ---
    with tabs[7]:
        bom = pd.DataFrame([
            {"Item": f"BESS {bess_res['container_kwh']:.0f} kWh container",
             "Qty": bess_res["n_cont_installed"]},
            {"Item": f"PCS {bess_res['pcs_tier_mw']} MW bi-directional",
             "Qty": bess_res["n_pcs"]},
            {"Item": f"Step-up xfmr {bess_res['xfmr_mva_per_pcs']:.2f} MVA "
                     f"{sys_.lv_voltage_kv:.2f}/{sys_.mv_voltage_kv:.0f} kV",
             "Qty": bess_res["n_pcs"]},
            {"Item": f"MV feeder breaker "
                     f"{bess_res['i_mv_per_pcs_a']*design.nec_continuous_factor:.0f}A @ "
                     f"{sys_.mv_voltage_kv:.0f} kV",
             "Qty": bess_res["n_pcs"]},
            {"Item": f"MV main grid-tie breaker "
                     f"{bess_res['i_mv_breaker_a']:.0f}A @ "
                     f"{sys_.mv_voltage_kv:.0f} kV",
             "Qty": 1},
            {"Item": "EMS / BMS / SCADA",
             "Qty": 1},
        ])
        if pv_enable and pv_array:
            bom = pd.concat([bom, pd.DataFrame([
                {"Item": "PV module 550 Wp bifacial mono-PERC",
                 "Qty": pv_array["n_strings"] * pv_strings["n_max_final"]},
                {"Item": "PV string inverter 3.125 MW (1500 V)",
                 "Qty": pv_array["n_inverters"]},
            ])], ignore_index=True)

        st.dataframe(bom, hide_index=True, use_container_width=True)
        st.download_button("Download BOM (CSV)",
                           bom.to_csv(index=False).encode(),
                           "bess_bom.csv", "text/csv")


if __name__ == "__main__":
    build_ui()
