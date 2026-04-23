"""
================================================================================
 Data-Center BESS Sizing Tool  (Streamlit)
 ------------------------------------------------------------------------------
 Reverse-engineered from the original TNB / Malaysia TOU arbitrage calculator
 and re-built for hyperscale / colo / enterprise data-center applications.

 Sizing engine covers:
   * Energy sizing with End-of-Life (EoL), DoD, discharge-path efficiency
     and temperature derating — not round-trip-efficiency-twice like the
     original spreadsheet.
   * Power sizing with PF, redundancy (N / N+1 / 2N) and critical-load split.
   * C-rate binding-constraint check  (E_min = P / C).
   * Optional UPS bridging credit (UPS carries load for first T_UPS seconds).
   * Future load-growth factor.
   * Container & PCS counts, transformer kVA, main-breaker A  (NEC 125 %).
   * Day-1 vs EoL nameplate vs installed delta — so you can see what you are
     actually paying for.
   * Hourly SOC simulation for three dispatch modes:
     Backup  |  Peak-Shaving  |  TOU-Arbitrage.

 This file is intentionally a single module so a non-coder can open it,
 read the comments, and tweak defaults without juggling packages.
 Every major formula has a citation back to the engineering basis.

 Run:   streamlit run app.py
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
# ------------------------------------------------------------------------------
# Edit these tables if your vendor catalog differs. They drive the dropdowns
# and the automatic container/PCS tier-selection.
# ==============================================================================

# Standard Li-ion (LFP) container sizes available on the market as of 2024–25.
# Units are kWh nameplate AC-coupled DC-block capacity at BOL.
CONTAINER_CATALOG: dict[str, float] = {
    "261 kWh (compact indoor rack)":        261.0,
    "3,440 kWh (20-ft CATL EnerD G2)":      3440.0,
    "3,727 kWh (20-ft legacy 3.73 MWh)":    3727.36,
    "5,016 kWh (20-ft Sungrow PowerTitan)": 5015.9,
    "5,300 kWh (20-ft CATL TENER)":         5300.0,
    "Custom":                               0.0,   # sentinel for user input
}

# Standard PCS tiers. The original sheet used a hard-coded ladder; we replicate
# it but expose it so you can edit.
PCS_TIERS_MW: List[float] = [1.25, 1.5, 1.75, 2.0, 2.5, 3.45, 5.0]

# Redundancy multipliers on installed nameplate.
REDUNDANCY: dict[str, float] = {"N": 1.00, "N+1": None, "2N": 2.00}
# N+1 is handled specially: add one spare *container* of the chosen size.


# ==============================================================================
# 2. INPUT DATACLASSES
# ------------------------------------------------------------------------------
# Grouping keeps the UI state clean and makes it obvious what each block
# of the calculation depends on.
# ==============================================================================

DispatchMode = Literal["Backup", "Peak-Shaving", "TOU-Arbitrage"]


@dataclass
class LoadProfile:
    """What the BESS has to support."""
    total_load_mw: float = 1.00          # Total IT + cooling + aux load
    critical_pct: float = 100.0          # % of load that needs BESS support
    backup_minutes: float = 15.0         # Backup duration (0–999 min)
    load_growth_pct_per_yr: float = 5.0  # Future growth, compounded
    design_horizon_yrs: int = 5          # Size for year-N load, not year-0
    power_factor: float = 0.95           # AC real/apparent ratio


@dataclass
class BatteryTechSpec:
    """Cell-/pack-level electrochemistry characteristics."""
    chemistry: str = "LFP"
    dod_pct: float = 90.0                # Usable fraction of nameplate
    rte_pct: float = 88.0                # Round-trip efficiency (AC→AC)
    eta_discharge_path_pct: float = 96.0  # PCS + aux on the way out
    annual_degradation_pct: float = 2.5  # Capacity fade per year
    eol_fade_pct: float = 20.0           # Replace / re-augment threshold
    c_rate_cont: float = 0.5             # Continuous max discharge C
    cycle_life_at_spec_dod: int = 6000   # Nameplate cycle life
    min_temp_c: float = 15.0             # Below this: capacity drops
    max_temp_c: float = 35.0             # Above this: capacity drops
    ambient_temp_c: float = 30.0         # Actual operating temperature


@dataclass
class SystemParams:
    """Plant-level electrical context."""
    lv_voltage_kv: float = 0.4
    dc_bus_voltage_v: float = 1331.2       # 1,500 V-class string mid-point
    redundancy: str = "N+1"                # N, N+1, 2N
    container_label: str = "5,016 kWh (20-ft Sungrow PowerTitan)"
    container_kwh_custom: float = 5000.0   # used only if container_label = Custom
    pcs_tier_override: float = 0.0         # 0 = auto-select
    include_ups_bridge: bool = False
    ups_bridge_minutes: float = 5.0
    ups_load_carry_pct: float = 100.0      # % of critical load UPS holds
    dispatch_mode: DispatchMode = "Backup"


@dataclass
class DesignParams:
    """Margins and modifiers applied on top of electrochemistry."""
    design_margin_pct: float = 10.0        # Extra headroom on energy
    cable_utilization_pct: float = 80.0    # 80 % of ampacity (same as Excel)
    nec_continuous_factor: float = 1.25    # NEC 125 % continuous-load rule


# ==============================================================================
# 3. ENGINEERING CALCULATIONS  (pure functions — no Streamlit here)
# ==============================================================================

def temperature_derating(ambient: float, t_min: float, t_max: float) -> float:
    """
    Piecewise temperature-vs-capacity model for Li-ion.

    * Inside the [t_min, t_max] comfort band:       no derating  (=1.00)
    * Below t_min: ~0.6 %/°C lost   (plating / kinetic losses)
    * Above t_max: ~0.4 %/°C lost   (calendar-aging amplifier)

    These slopes bracket the typical LFP-grade-A curves from CATL/EVE/BYD
    datasheets at 0.5 C. The returned multiplier is applied to usable
    capacity *at the time of the discharge event*.
    """
    if t_min <= ambient <= t_max:
        return 1.0
    if ambient < t_min:
        delta = t_min - ambient
        return max(0.70, 1.0 - 0.006 * delta)
    delta = ambient - t_max
    return max(0.75, 1.0 - 0.004 * delta)


def growth_multiplier(growth_pct: float, years: int) -> float:
    """Compounded load-growth multiplier, e.g., 5 %/yr × 5 yr → 1.276."""
    return (1.0 + growth_pct / 100.0) ** years


def ups_bridge_credit_mwh(
    critical_load_mw: float,
    bridge_min: float,
    carry_pct: float,
    include: bool,
) -> float:
    """
    Energy the UPS removes from the BESS requirement.

    In a hybrid UPS + BESS data-center architecture, the UPS carries the
    load during the first few minutes of an outage (its own VRLA / Li-ion
    string). The BESS only has to deliver energy *after* that bridge.
    """
    if not include or bridge_min <= 0:
        return 0.0
    return critical_load_mw * (carry_pct / 100.0) * (bridge_min / 60.0)


def size_bess(
    load: LoadProfile,
    batt: BatteryTechSpec,
    sys: SystemParams,
    design: DesignParams,
) -> dict:
    """
    Core sizing engine. Returns a flat dict of every number the UI needs.

    Sizing cascade (in order of dependency):

        P_crit       = P_total × critical%            [active power, MW]
        P_design     = P_crit × (1 + g)^N             [MW, year-N load]
        E_load       = P_design × t_backup            [MWh, at load bus]
        E_minus_UPS  = E_load − E_UPS_bridge           [MWh]
        E_dis_path   = E_minus_UPS / η_discharge       [MWh, at battery AC side]
        E_temp       = E_dis_path / k_temp             [MWh, derated for temp]
        E_EoL_use    = E_temp / (1 − fade_EoL)         [MWh, usable at EoL]
        E_nameplate  = E_EoL_use / DoD                 [MWh, nameplate BOL]
        E_margin     = E_nameplate × (1 + design%)     [MWh, with margin]

        # Power / C-rate check:
        E_from_C     = P_design / C_rate               [MWh, C-rate binding]
        E_final      = MAX(E_margin, E_from_C)         [MWh installed]

        # Container & PCS counts:
        N_cont       = CEIL(E_final / C_kWh × 1000)
        N_cont_red   = apply redundancy                 [N+1, 2N]
        P_PCS        = P_design / PF                    [MVA]
        N_PCS        = CEIL(P_PCS / PCS_tier)

    Engineering rationale for each line is in comments.
    """

    # ---- 1. POWER SIZING ------------------------------------------------------
    p_total = load.total_load_mw
    p_critical = p_total * (load.critical_pct / 100.0)
    p_growth = p_critical * growth_multiplier(load.load_growth_pct_per_yr,
                                              load.design_horizon_yrs)

    # PCS is sized in apparent power (kVA), not kW. At 0.95 PF you need
    # roughly 5 % more inverter than the active-power load to stay in spec.
    s_pcs_mva = p_growth / load.power_factor

    # ---- 2. ENERGY SIZING -----------------------------------------------------
    t_backup_hr = load.backup_minutes / 60.0
    e_at_load_mwh = p_growth * t_backup_hr

    # UPS carries the first few minutes → subtract that energy.
    e_ups = ups_bridge_credit_mwh(
        p_growth,
        sys.ups_bridge_minutes,
        sys.ups_load_carry_pct,
        sys.include_ups_bridge,
    )
    e_after_ups = max(0.0, e_at_load_mwh - e_ups)

    # Discharge-path efficiency (PCS + aux on the way out). This is what you
    # actually lose between battery terminals and load bus. It is NOT the
    # round-trip efficiency — RTE is for the grid-import bill, not nameplate.
    eta_dis = batt.eta_discharge_path_pct / 100.0
    e_at_batt_term = e_after_ups / max(eta_dis, 0.01)

    # Temperature derating.
    k_temp = temperature_derating(batt.ambient_temp_c,
                                  batt.min_temp_c, batt.max_temp_c)
    e_temp_derated = e_at_batt_term / max(k_temp, 0.5)

    # End-of-life sizing: size the battery so that AFTER the specified
    # degradation the usable capacity still meets the load. This is the single
    # biggest difference vs. the original Excel model.
    fade = batt.eol_fade_pct / 100.0
    e_eol_usable = e_temp_derated / max(1.0 - fade, 0.5)

    # DoD: nameplate is larger than usable by 1/DoD.
    dod = batt.dod_pct / 100.0
    e_nameplate_bol = e_eol_usable / max(dod, 0.1)

    # Engineering margin (contingency).
    e_sized = e_nameplate_bol * (1.0 + design.design_margin_pct / 100.0)

    # ---- 3. C-RATE BINDING CONSTRAINT ----------------------------------------
    # Battery must physically be able to deliver P_design at its rated C-rate.
    # If the energy-sized pack is too small for that, upsize to the C-rate
    # floor. This is the model's E4/E5 logic, generalized.
    e_from_crate = p_growth / max(batt.c_rate_cont, 0.01)
    e_final_mwh = max(e_sized, e_from_crate)
    crate_binds = e_from_crate > e_sized

    # ---- 4. CONTAINER COUNT + REDUNDANCY -------------------------------------
    if sys.container_label == "Custom":
        container_kwh = sys.container_kwh_custom
    else:
        container_kwh = CONTAINER_CATALOG[sys.container_label]
    container_kwh = max(container_kwh, 1.0)

    n_cont_base = math.ceil((e_final_mwh * 1000.0) / container_kwh)

    if sys.redundancy == "2N":
        n_cont_installed = n_cont_base * 2
    elif sys.redundancy == "N+1":
        n_cont_installed = n_cont_base + 1
    else:  # N
        n_cont_installed = n_cont_base

    e_installed_mwh = n_cont_installed * container_kwh / 1000.0

    # ---- 5. PCS SIZING --------------------------------------------------------
    if sys.pcs_tier_override and sys.pcs_tier_override > 0:
        pcs_tier_mw = sys.pcs_tier_override
    else:
        pcs_tier_mw = next(
            (t for t in PCS_TIERS_MW if t >= s_pcs_mva / max(n_cont_base, 1)),
            PCS_TIERS_MW[-1],
        )
    n_pcs = math.ceil(s_pcs_mva / pcs_tier_mw)

    # ---- 6. ELECTRICAL AC SIZING ---------------------------------------------
    # Three-phase balanced line current:  I = P / (√3 × V × PF)
    # Using active-power form matches TNB/IEC sizing conventions; to get the
    # S-based current, divide by PF again. We report both.
    v_lv = sys.lv_voltage_kv
    i_ac_active = (p_growth * 1e6) / (math.sqrt(3) * v_lv * 1e3 * load.power_factor)
    i_ac_apparent = (s_pcs_mva * 1e6) / (math.sqrt(3) * v_lv * 1e3)
    i_breaker = i_ac_apparent * design.nec_continuous_factor

    # DC current per container — using the model's 1331.2 V DC bus default,
    # but exposed so the user can change it for 1500 V systems.
    i_dc_per_container = (p_growth * 1e6) / (
        sys.dc_bus_voltage_v * max(n_cont_base, 1) * (design.cable_utilization_pct / 100.0)
    )

    # Transformer kVA — size each PCS up to the next 0.25 MVA tier.
    xfmr_mva_per_pcs = math.ceil(pcs_tier_mw / 0.25) * 0.25

    # ---- 7. LIFE & DEGRADATION ------------------------------------------------
    cycles_per_day = {"Backup": 0.1, "Peak-Shaving": 1.0, "TOU-Arbitrage": 1.0}
    cpd = cycles_per_day[sys.dispatch_mode]
    cycle_life_yrs = batt.cycle_life_at_spec_dod / max(cpd * 300.0, 1.0)

    # Year-by-year capacity fade curve (linear approximation, which is what
    # most vendor warranties use). For LFP with 2–3 %/yr fade this is within
    # 1 % of the true non-linear curve over the first 10 years.
    years = np.arange(0, 11)
    fade_curve = np.maximum(1.0 - batt.annual_degradation_pct / 100.0 * years, 0.6)
    usable_curve_mwh = e_installed_mwh * dod * fade_curve

    return {
        # power
        "p_total_mw": p_total,
        "p_critical_mw": p_critical,
        "p_design_mw": p_growth,
        "s_pcs_mva": s_pcs_mva,
        # energy cascade
        "t_backup_hr": t_backup_hr,
        "e_at_load_mwh": e_at_load_mwh,
        "e_ups_mwh": e_ups,
        "e_after_ups_mwh": e_after_ups,
        "e_at_batt_term_mwh": e_at_batt_term,
        "k_temp": k_temp,
        "e_temp_derated_mwh": e_temp_derated,
        "e_eol_usable_mwh": e_eol_usable,
        "e_nameplate_bol_mwh": e_nameplate_bol,
        "e_sized_mwh": e_sized,
        "e_from_crate_mwh": e_from_crate,
        "e_final_mwh": e_final_mwh,
        "e_installed_mwh": e_installed_mwh,
        "crate_binds": crate_binds,
        # counts
        "container_kwh": container_kwh,
        "n_cont_base": n_cont_base,
        "n_cont_installed": n_cont_installed,
        "pcs_tier_mw": pcs_tier_mw,
        "n_pcs": n_pcs,
        # electrical
        "i_ac_active_a": i_ac_active,
        "i_ac_apparent_a": i_ac_apparent,
        "i_breaker_a": i_breaker,
        "i_dc_per_container_a": i_dc_per_container,
        "xfmr_mva_per_pcs": xfmr_mva_per_pcs,
        # life
        "cycle_life_yrs": cycle_life_yrs,
        "fade_years": years.tolist(),
        "fade_curve_pct": (fade_curve * 100).tolist(),
        "usable_curve_mwh": usable_curve_mwh.tolist(),
    }


# ==============================================================================
# 4. SOC SIMULATION
# ==============================================================================

def simulate_soc(
    result: dict,
    dispatch: DispatchMode,
    p_design_mw: float,
    t_backup_hr: float,
    batt: BatteryTechSpec,
) -> pd.DataFrame:
    """
    Hour-resolution SOC(t) for the first 24 h of operation under the
    selected dispatch mode. Uses trapezoidal integration.
    """
    dt_min = 5 if dispatch == "Backup" else 30
    hours = np.arange(0, 24 * 60 + dt_min, dt_min) / 60.0
    n = len(hours)

    e_installed = result["e_installed_mwh"]
    dod = batt.dod_pct / 100.0
    soc_max = 100.0
    soc_min = 100.0 * (1.0 - dod)

    soc = np.full(n, soc_max)
    p = np.zeros(n)
    eta_dis = batt.eta_discharge_path_pct / 100.0
    eta_ch = batt.rte_pct / 100.0 / eta_dis  # charge-side piece of RTE

    if dispatch == "Backup":
        # Grid fails at t=1h, discharge for t_backup_hr, then recharge.
        t_fail = 1.0
        for i in range(1, n):
            t = hours[i]
            if t < t_fail:
                p[i] = 0
            elif t < t_fail + t_backup_hr:
                p[i] = p_design_mw                # discharging
            elif t < t_fail + t_backup_hr + 4:
                p[i] = -p_design_mw * 0.5         # recharging at C/2
            else:
                p[i] = 0
            d_hr = (hours[i] - hours[i - 1])
            # kWh → % of nameplate
            denom = max(e_installed, 1e-6)
            if p[i] > 0:
                soc[i] = soc[i - 1] - (p[i] * d_hr / eta_dis) / denom * 100
            else:
                soc[i] = soc[i - 1] + (-p[i] * d_hr * eta_ch) / denom * 100
            soc[i] = np.clip(soc[i], soc_min, soc_max)

    elif dispatch == "Peak-Shaving":
        # Shave load peaks 14:00–22:00; recharge overnight 00:00–06:00.
        for i in range(1, n):
            t = hours[i]
            if 14 <= t < 22:
                p[i] = p_design_mw
            elif 0 <= t < 6:
                p[i] = -p_design_mw * 0.5
            d_hr = hours[i] - hours[i - 1]
            denom = max(e_installed, 1e-6)
            if p[i] > 0:
                soc[i] = soc[i - 1] - (p[i] * d_hr / eta_dis) / denom * 100
            else:
                soc[i] = soc[i - 1] + (-p[i] * d_hr * eta_ch) / denom * 100
            soc[i] = np.clip(soc[i], soc_min, soc_max)

    else:  # TOU-Arbitrage
        # Charge off-peak 22–14 at C/4, discharge peak 14–22 at full P.
        for i in range(1, n):
            t = hours[i]
            if 14 <= t < 22:
                p[i] = p_design_mw
            elif t >= 22 or t < 14:
                p[i] = -p_design_mw * 0.25
            d_hr = hours[i] - hours[i - 1]
            denom = max(e_installed, 1e-6)
            if p[i] > 0:
                soc[i] = soc[i - 1] - (p[i] * d_hr / eta_dis) / denom * 100
            else:
                soc[i] = soc[i - 1] + (-p[i] * d_hr * eta_ch) / denom * 100
            soc[i] = np.clip(soc[i], soc_min, soc_max)

    return pd.DataFrame(
        {"hour": hours, "power_mw": p, "soc_pct": soc,
         "soc_min": soc_min, "soc_max": soc_max}
    )


# ==============================================================================
# 5. INPUT VALIDATION / ENGINEERING WARNINGS
# ==============================================================================

def validate(load: LoadProfile, batt: BatteryTechSpec,
             sys: SystemParams, result: dict) -> List[Tuple[str, str]]:
    """
    Returns a list of (severity, message) tuples.
    severity: "error" | "warn" | "info"
    """
    msgs: List[Tuple[str, str]] = []

    # DoD range check
    if batt.dod_pct > 95:
        msgs.append(("error",
                     f"DoD {batt.dod_pct:.0f}% is too aggressive — LFP "
                     f"calendar life collapses above 95%. Use 80–90%."))
    elif batt.dod_pct > 90:
        msgs.append(("warn",
                     f"DoD {batt.dod_pct:.0f}% is on the upper edge. "
                     f"Expect shorter cycle life; 80% gives ~2× cycles."))
    elif batt.dod_pct < 60:
        msgs.append(("info",
                     f"DoD {batt.dod_pct:.0f}% is conservative — you are "
                     f"over-sizing the pack by ~{(90-batt.dod_pct):.0f}%."))

    # RTE sanity
    if batt.rte_pct > 92:
        msgs.append(("warn",
                     f"RTE {batt.rte_pct:.1f}% (AC→AC) is optimistic; "
                     f"commercial LFP systems typically run 85–90%."))
    if batt.rte_pct < 80:
        msgs.append(("warn",
                     f"RTE {batt.rte_pct:.1f}% is low — verify PCS, aux and "
                     f"thermal losses are correctly separated."))

    # C-rate check
    c_required = result["p_design_mw"] / max(result["e_final_mwh"], 0.01)
    if c_required > batt.c_rate_cont:
        msgs.append(("error",
                     f"Required C-rate {c_required:.2f}C exceeds the pack's "
                     f"{batt.c_rate_cont:.2f}C spec. Either upsize capacity "
                     f"or pick a higher-power chemistry."))
    if result["crate_binds"]:
        msgs.append(("info",
                     "C-rate is the binding constraint — the pack is sized "
                     "for power, not energy. Installed capacity is higher "
                     "than what the backup duration alone would suggest."))

    # Backup-duration sanity
    if load.backup_minutes < 5 and sys.dispatch_mode == "Backup":
        msgs.append(("warn",
                     "Backup <5 min is UPS territory, not BESS — consider "
                     "putting this load on the UPS string instead."))
    if load.backup_minutes > 240 and sys.dispatch_mode == "Backup":
        msgs.append(("info",
                     "Backup >4 hr is unusual for a data center. Verify "
                     "against your Tier / SLA requirements and genset "
                     "start-time assumptions."))

    # Degradation sanity
    if batt.annual_degradation_pct < 1.0:
        msgs.append(("warn",
                     "Annual degradation <1%/yr is optimistic. LFP field "
                     "data averages 2–3%/yr under daily cycling."))
    if batt.annual_degradation_pct > 4.0:
        msgs.append(("warn",
                     "Annual degradation >4%/yr suggests poor thermal "
                     "management or wrong chemistry for this duty cycle."))

    # Redundancy
    if sys.redundancy == "N":
        msgs.append(("warn",
                     "No redundancy (N): a single container failure drops "
                     "load. Use N+1 minimum for Tier III, 2N for Tier IV."))

    # Temperature
    if result["k_temp"] < 0.95:
        loss = (1 - result["k_temp"]) * 100
        msgs.append(("warn",
                     f"Ambient {batt.ambient_temp_c:.0f}°C is outside the "
                     f"{batt.min_temp_c:.0f}–{batt.max_temp_c:.0f}°C "
                     f"comfort band → {loss:.1f}% capacity lost. Improve "
                     f"HVAC or upsize pack."))

    # Power factor
    if load.power_factor < 0.9:
        msgs.append(("info",
                     f"PF {load.power_factor:.2f} — PCS sized at "
                     f"{result['s_pcs_mva']:.2f} MVA to deliver "
                     f"{result['p_design_mw']:.2f} MW active. That's "
                     f"~{(1/load.power_factor - 1)*100:.0f}% extra "
                     f"inverter capex."))

    # Growth
    if load.load_growth_pct_per_yr > 10:
        msgs.append(("info",
                     f"Load growth {load.load_growth_pct_per_yr:.1f}%/yr × "
                     f"{load.design_horizon_yrs} yr = "
                     f"{(growth_multiplier(load.load_growth_pct_per_yr, load.design_horizon_yrs) - 1)*100:.0f}% "
                     f"oversizing relative to today."))

    return msgs


# ==============================================================================
# 6. CHARTS
# ==============================================================================

def chart_soc(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["hour"], y=df["soc_pct"],
                             mode="lines", name="SOC (%)",
                             line=dict(width=3, color="#0066cc")))
    fig.add_hline(y=float(df["soc_max"].iloc[0]), line_dash="dash",
                  line_color="green",
                  annotation_text=f"SOC max {df['soc_max'].iloc[0]:.0f}%")
    fig.add_hline(y=float(df["soc_min"].iloc[0]), line_dash="dash",
                  line_color="red",
                  annotation_text=f"SOC min {df['soc_min'].iloc[0]:.0f}%")
    fig.update_layout(
        title="State of Charge — 24 h profile",
        xaxis_title="Hour of day",
        yaxis_title="SOC (%)",
        yaxis_range=[0, 105],
        height=420,
        hovermode="x unified",
    )
    return fig


def chart_power(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["hour"], y=df["power_mw"],
                             fill="tozeroy", name="Power (MW)",
                             line=dict(color="#cc6600")))
    fig.update_layout(
        title="Dispatch power (+discharge / −charge)",
        xaxis_title="Hour of day",
        yaxis_title="Power (MW)",
        height=320,
        hovermode="x unified",
    )
    return fig


def chart_load_vs_duration(p_design_mw: float, container_kwh: float,
                           dod_pct: float, eta_dis_pct: float,
                           k_temp: float, fade_pct: float,
                           n_cont_base: int) -> go.Figure:
    """Backup duration you can achieve vs. installed container count."""
    counts = np.arange(1, max(n_cont_base * 3, 10) + 1)
    e_installed = counts * container_kwh / 1000.0
    e_usable = (e_installed * dod_pct / 100.0
                * (1 - fade_pct / 100.0)
                * k_temp)
    t_hr = e_usable * (eta_dis_pct / 100.0) / max(p_design_mw, 0.01)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=counts, y=t_hr * 60, mode="lines+markers",
                             name="Backup minutes",
                             line=dict(width=3, color="#006633")))
    fig.add_vline(x=n_cont_base, line_dash="dash",
                  annotation_text=f"Sized = {n_cont_base} containers")
    fig.update_layout(
        title=f"Achievable backup duration @ {p_design_mw:.2f} MW (EoL)",
        xaxis_title="# of containers (base, pre-redundancy)",
        yaxis_title="Backup duration (min)",
        height=360,
        hovermode="x unified",
    )
    return fig


def chart_degradation(years: List[int], usable: List[float],
                      target_mwh: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=years, y=usable, mode="lines+markers",
                             name="Usable capacity",
                             line=dict(width=3, color="#6600cc")))
    fig.add_hline(y=target_mwh, line_dash="dash", line_color="red",
                  annotation_text=f"Required {target_mwh:.2f} MWh")
    fig.update_layout(
        title="Usable capacity vs. time (includes DoD + linear fade)",
        xaxis_title="Year",
        yaxis_title="Usable MWh",
        height=360,
        hovermode="x unified",
    )
    return fig


def chart_sizing_waterfall(r: dict) -> go.Figure:
    """Visualises the energy cascade step-by-step."""
    steps = [
        ("Load × duration",       r["e_at_load_mwh"]),
        ("− UPS bridge",         -r["e_ups_mwh"]),
        ("÷ Discharge η",         r["e_at_batt_term_mwh"] - r["e_after_ups_mwh"]),
        ("÷ Temp derate",         r["e_temp_derated_mwh"] - r["e_at_batt_term_mwh"]),
        ("÷ (1 − EoL fade)",      r["e_eol_usable_mwh"] - r["e_temp_derated_mwh"]),
        ("÷ DoD",                 r["e_nameplate_bol_mwh"] - r["e_eol_usable_mwh"]),
        ("× Design margin",       r["e_sized_mwh"] - r["e_nameplate_bol_mwh"]),
        ("C-rate bump",           max(0, r["e_final_mwh"] - r["e_sized_mwh"])),
        ("Redundancy",            r["e_installed_mwh"] - r["e_final_mwh"]),
    ]
    labels = [s[0] for s in steps] + ["Installed"]
    values = [s[1] for s in steps] + [r["e_installed_mwh"]]
    measure = ["relative"] * (len(steps)) + ["total"]
    # First item is absolute start — override measure
    measure[0] = "absolute"

    fig = go.Figure(go.Waterfall(
        orientation="v",
        measure=measure,
        x=labels,
        y=values,
        text=[f"{v:+.2f}" for v in values],
        connector={"line": {"color": "#888"}},
    ))
    fig.update_layout(
        title="Energy sizing waterfall (MWh)",
        height=420,
        yaxis_title="MWh",
    )
    return fig


# ==============================================================================
# 7. STREAMLIT UI
# ==============================================================================

def build_ui():
    st.set_page_config(
        page_title="Data-Center BESS Sizing Tool",
        layout="wide",
        page_icon="🔋",
    )

    st.title("🔋 Data-Center BESS Sizing Tool")
    st.caption(
        "Engineering-grade sizing for Li-ion battery energy storage in "
        "hyperscale / colo / enterprise data centers. Reverse-engineered "
        "from the TNB TOU arbitrage calculator and re-built for DC backup "
        "+ peak-shaving + arbitrage duty."
    )

    # ---------------------------- SIDEBAR INPUTS ------------------------------
    with st.sidebar:
        st.header("1 ▸ Load profile")
        total_load_mw = st.number_input(
            "Total site load (MW)", 0.01, 500.0, 2.00, 0.01,
            help="Total IT + mechanical + auxiliary active-power load at design point.")
        critical_pct = st.slider(
            "Critical-load share (%)", 10.0, 100.0, 80.0, 1.0,
            help="% of total load that must be backed up by the BESS. The rest "
                 "(e.g. chillers on a separate EDG path) is not sized.")
        backup_minutes = st.number_input(
            "Backup duration (min)", 1.0, 480.0, 15.0, 1.0,
            help="How long the BESS must carry the critical load. "
                 "5–15 min is typical with generators, 2–4 h for gen-less sites.")
        power_factor = st.slider(
            "Power factor", 0.80, 1.00, 0.95, 0.01,
            help="Real / apparent power ratio. Drives PCS and transformer kVA.")
        load_growth = st.slider(
            "Load growth (%/yr)", 0.0, 20.0, 5.0, 0.5,
            help="Compounded annual IT-load growth. Typical DC: 5–15%.")
        horizon_yrs = st.slider(
            "Design horizon (yr)", 0, 15, 5, 1,
            help="Year for which we size the battery (not installation year).")

        st.header("2 ▸ Battery technology")
        chem = st.selectbox("Chemistry", ["LFP", "NMC", "LTO"], 0)
        dod = st.slider(
            "DoD (%)", 50.0, 100.0, 85.0, 1.0,
            help="Usable fraction of nameplate. 80–90% for daily cycling LFP.")
        rte = st.slider(
            "Round-trip efficiency (%)", 70.0, 95.0, 88.0, 0.5,
            help="AC→AC round-trip. Used for arbitrage revenue, not nameplate.")
        eta_dis = st.slider(
            "Discharge-path efficiency (%)", 85.0, 99.0, 96.0, 0.5,
            help="PCS + aux losses ONLY on the way out. Used for nameplate "
                 "sizing — distinct from RTE.")
        degradation = st.slider(
            "Annual degradation (%/yr)", 0.5, 5.0, 2.5, 0.1,
            help="Linear fade rate. LFP typical 2–3%/yr under daily cycling.")
        eol_fade = st.slider(
            "EoL fade threshold (%)", 10.0, 40.0, 20.0, 1.0,
            help="Capacity-fade level at which the pack is 'end of life'. "
                 "Industry standard is 20%.")
        c_rate = st.slider(
            "Continuous C-rate", 0.10, 2.00, 0.50, 0.05,
            help="Max continuous discharge rate. 0.25–0.5C for 2-hr+ ESS.")
        cycle_life = st.number_input(
            "Cycle life @ spec DoD", 1000, 15000, 6000, 500,
            help="Nameplate cycle life at the specified DoD.")
        ambient = st.slider(
            "Ambient operating temp (°C)", 0.0, 50.0, 30.0, 1.0,
            help="Inside the BESS enclosure after HVAC.")
        t_min, t_max = st.slider(
            "Thermal comfort band (°C)", -10.0, 60.0, (15.0, 35.0), 1.0,
            help="No derating inside this band; derating applied outside.")

        st.header("3 ▸ System architecture")
        v_lv = st.selectbox("LV bus voltage (kV)", [0.4, 0.48, 0.69], 0)
        v_dc = st.selectbox(
            "DC bus voltage (V)", [819.2, 1331.2, 1500.0], 1,
            help="Common LFP string voltages. 1500V-class is dominant for new DC BESS.")
        redundancy = st.radio("Redundancy", ["N", "N+1", "2N"], 1,
                              horizontal=True,
                              help="Tier III → N+1 min. Tier IV → 2N.")
        container_label = st.selectbox(
            "Container size", list(CONTAINER_CATALOG.keys()),
            index=3, help="Typical 20-ft liquid-cooled BESS containers.")
        container_custom = 5000.0
        if container_label == "Custom":
            container_custom = st.number_input(
                "Custom container (kWh)", 100.0, 20000.0, 5000.0, 50.0)

        pcs_override = st.selectbox(
            "PCS tier override (MW)", ["Auto"] + [str(t) for t in PCS_TIERS_MW], 0)
        pcs_override_mw = 0.0 if pcs_override == "Auto" else float(pcs_override)

        dispatch = st.radio(
            "Dispatch mode", ["Backup", "Peak-Shaving", "TOU-Arbitrage"], 0,
            help="Backup = rare event. Peak-shaving = shave daily peaks. "
                 "TOU-Arbitrage = charge off-peak, discharge peak.")

        st.header("4 ▸ UPS bridging (hybrid)")
        include_ups = st.checkbox(
            "Include UPS bridge credit", value=False,
            help="If the UPS holds critical load for the first few minutes of an "
                 "outage, the BESS can be sized smaller.")
        ups_min = st.number_input("UPS bridge duration (min)",
                                  0.0, 30.0, 5.0, 0.5)
        ups_carry = st.slider("UPS load-carry %", 50.0, 100.0, 100.0, 5.0)

        st.header("5 ▸ Design margins")
        design_margin = st.slider(
            "Energy design margin (%)", 0.0, 30.0, 10.0, 1.0,
            help="Contingency on top of engineering calc.")
        cable_util = st.slider(
            "Cable utilisation (%)", 70.0, 100.0, 80.0, 1.0,
            help="% of cable ampacity used at design current (same as Excel).")
        nec_factor = st.number_input(
            "Continuous-load factor (breaker)", 1.00, 1.50, 1.25, 0.05,
            help="NEC 125% rule for continuous-duty breakers.")

    # ---------------------------- PACK INPUTS INTO DATACLASSES ----------------
    load = LoadProfile(total_load_mw=total_load_mw, critical_pct=critical_pct,
                       backup_minutes=backup_minutes,
                       load_growth_pct_per_yr=load_growth,
                       design_horizon_yrs=horizon_yrs,
                       power_factor=power_factor)
    batt = BatteryTechSpec(chemistry=chem, dod_pct=dod, rte_pct=rte,
                           eta_discharge_path_pct=eta_dis,
                           annual_degradation_pct=degradation,
                           eol_fade_pct=eol_fade, c_rate_cont=c_rate,
                           cycle_life_at_spec_dod=cycle_life,
                           min_temp_c=t_min, max_temp_c=t_max,
                           ambient_temp_c=ambient)
    sys = SystemParams(lv_voltage_kv=v_lv, dc_bus_voltage_v=v_dc,
                       redundancy=redundancy, container_label=container_label,
                       container_kwh_custom=container_custom,
                       pcs_tier_override=pcs_override_mw,
                       include_ups_bridge=include_ups,
                       ups_bridge_minutes=ups_min,
                       ups_load_carry_pct=ups_carry,
                       dispatch_mode=dispatch)
    design = DesignParams(design_margin_pct=design_margin,
                          cable_utilization_pct=cable_util,
                          nec_continuous_factor=nec_factor)

    # ---------------------------- SIZING --------------------------------------
    r = size_bess(load, batt, sys, design)
    warnings = validate(load, batt, sys, r)

    # ---------------------------- HEADLINE KPIs -------------------------------
    st.subheader("Headline sizing")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Design power", f"{r['p_design_mw']:.2f} MW",
              f"{r['p_design_mw'] - r['p_critical_mw']:+.2f} vs today")
    c2.metric("Installed energy", f"{r['e_installed_mwh']:.2f} MWh",
              f"Nameplate BOL {r['e_nameplate_bol_mwh']:.2f}")
    c3.metric("Containers", f"{r['n_cont_installed']}",
              f"{sys.redundancy} of {r['n_cont_base']}")
    c4.metric("PCS", f"{r['n_pcs']} × {r['pcs_tier_mw']} MW",
              f"{r['s_pcs_mva']:.2f} MVA total")
    c5.metric("Cycle life", f"{r['cycle_life_yrs']:.1f} yr",
              f"{batt.annual_degradation_pct:.1f}%/yr fade")

    # ---------------------------- WARNINGS ------------------------------------
    if warnings:
        st.subheader("Engineering warnings")
        for sev, msg in warnings:
            (st.error if sev == "error"
             else st.warning if sev == "warn"
             else st.info)(msg)

    # ---------------------------- TABS ----------------------------------------
    t_sizing, t_soc, t_deg, t_elec, t_bom = st.tabs(
        ["Sizing cascade", "SOC profile", "Degradation", "Electrical", "BOM"]
    )

    with t_sizing:
        left, right = st.columns([2, 1])
        with left:
            st.plotly_chart(chart_sizing_waterfall(r), use_container_width=True)
        with right:
            st.markdown("**Sizing cascade table**")
            st.dataframe(pd.DataFrame({
                "Step": [
                    "Load × duration",
                    "After UPS bridge",
                    "÷ Discharge η",
                    "÷ Temperature derating",
                    "÷ (1 − EoL fade)",
                    "÷ DoD → Nameplate BOL",
                    "× Design margin",
                    "C-rate floor",
                    "Installed (with redundancy)",
                ],
                "MWh": [
                    round(r["e_at_load_mwh"], 3),
                    round(r["e_after_ups_mwh"], 3),
                    round(r["e_at_batt_term_mwh"], 3),
                    round(r["e_temp_derated_mwh"], 3),
                    round(r["e_eol_usable_mwh"], 3),
                    round(r["e_nameplate_bol_mwh"], 3),
                    round(r["e_sized_mwh"], 3),
                    round(r["e_final_mwh"], 3),
                    round(r["e_installed_mwh"], 3),
                ],
            }), hide_index=True, use_container_width=True)

        st.plotly_chart(
            chart_load_vs_duration(
                r["p_design_mw"], r["container_kwh"],
                batt.dod_pct, batt.eta_discharge_path_pct,
                r["k_temp"], batt.eol_fade_pct, r["n_cont_base"],
            ),
            use_container_width=True,
        )

    with t_soc:
        df_soc = simulate_soc(r, sys.dispatch_mode, r["p_design_mw"],
                              r["t_backup_hr"], batt)
        st.plotly_chart(chart_soc(df_soc), use_container_width=True)
        st.plotly_chart(chart_power(df_soc), use_container_width=True)
        with st.expander("Raw simulation data"):
            st.dataframe(df_soc, hide_index=True)

    with t_deg:
        st.plotly_chart(
            chart_degradation(r["fade_years"], r["usable_curve_mwh"],
                              r["e_eol_usable_mwh"]),
            use_container_width=True,
        )
        st.markdown(
            f"""
            **Interpretation.** The pack is sized so that at **year
            {int(batt.eol_fade_pct / batt.annual_degradation_pct)}**
            (≈ EoL) it still delivers the required {r['e_eol_usable_mwh']:.2f} MWh
            usable. Above the red line → capacity headroom; below → augmentation
            or replacement needed.
            """
        )

    with t_elec:
        c1, c2, c3 = st.columns(3)
        c1.metric("AC line current (active)",
                  f"{r['i_ac_active_a']:,.0f} A",
                  help="I = P / (√3·V·PF)")
        c2.metric("AC line current (apparent)",
                  f"{r['i_ac_apparent_a']:,.0f} A",
                  help="I = S / (√3·V) — this is what the PCS actually sees.")
        c3.metric("Main breaker (NEC 125%)",
                  f"{r['i_breaker_a']:,.0f} A")

        c4, c5, c6 = st.columns(3)
        c4.metric("DC current / container",
                  f"{r['i_dc_per_container_a']:,.0f} A")
        c5.metric("Transformer per PCS",
                  f"{r['xfmr_mva_per_pcs']:.2f} MVA")
        c6.metric("Temp derating factor",
                  f"{r['k_temp']*100:.1f}%",
                  f"Ambient {batt.ambient_temp_c:.0f}°C")

        st.markdown(
            f"""
            **Notes.**
            - AC current is quoted at **{sys.lv_voltage_kv*1000:.0f} V** three-phase.
            - PCS apparent-power sizing is **{r['s_pcs_mva']:.2f} MVA** at
              PF {load.power_factor:.2f}.
            - DC current per container uses a **{sys.dc_bus_voltage_v:.0f} V**
              bus and a **{design.cable_utilization_pct:.0f}%** cable-utilisation
              factor (same convention as the source spreadsheet).
            """
        )

    with t_bom:
        bom = pd.DataFrame([
            {"Item": f"BESS container {r['container_kwh']:.0f} kWh",
             "Qty": r["n_cont_installed"],
             "Remark": f"{sys.redundancy} redundancy; BOL nameplate "
                       f"{r['e_installed_mwh']:.2f} MWh"},
            {"Item": f"PCS {r['pcs_tier_mw']} MW bi-directional",
             "Qty": r["n_pcs"],
             "Remark": "Grid-forming" if sys.redundancy != "N" else "Grid-following"},
            {"Item": f"Transformer {r['xfmr_mva_per_pcs']:.2f} MVA dry-type",
             "Qty": r["n_pcs"],
             "Remark": f"Step {sys.lv_voltage_kv:.2f} kV → site MV"},
            {"Item": f"Main AC breaker {r['i_breaker_a']:,.0f} A",
             "Qty": 1,
             "Remark": "NEC 125% continuous-load rule applied"},
            {"Item": "EMS / BMS / SCADA integration",
             "Qty": 1,
             "Remark": "Per site standard; not sized here"},
        ])
        st.dataframe(bom, hide_index=True, use_container_width=True)

        csv = bom.to_csv(index=False).encode("utf-8")
        st.download_button("Download BOM (CSV)", csv,
                           "bess_bom.csv", "text/csv")

        with st.expander("All calculated parameters (JSON)"):
            st.json({k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in r.items()
                     if not isinstance(v, list)})


# ==============================================================================
# 8. ENTRY POINT
# ==============================================================================

if __name__ == "__main__":
    build_ui()
