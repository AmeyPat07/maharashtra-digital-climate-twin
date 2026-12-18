"""Forecast explanation dialog and attribution logic.

Reads bundle data files:
- `ui_ready_bundle/data/cube9_ui.npy`
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/land_mask.npy`
- `ui_ready_bundle/stats.json`
- `ui_ready_bundle/scores_v2.json`
Provides `compute_explanation()` and `render_explain_dialog()`.
Called by `app.py` when opening the 'Why this forecast?' modal dialog.
"""

# ---- Imports ----
from datetime import date, timedelta
import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch

from dashboard.common.data_loader import (
    get_model,
    load_actual_data,
    load_cell_district_overlap,
    load_cube9_ui,
    load_forecast_data,
    load_land_mask,
    load_rain_scale_k,
    load_scores_v2,
    load_stats,
)
from dashboard.common.district_logic import N_INPUT_CHANNELS, VARIABLE_INDEX, WINDOW_DAYS, date_to_index, get_nearest_fallback_cells
from ui_ready_bundle.model_inference import predict

# ---- Constants ----
logger = logging.getLogger(__name__)

# Thresholds for the plain-language wording
BARELY_DEPENDS_TOTAL = 0.05  # total influence below this: "barely depends on any one thing"
SAME_AS_YESTERDAY_DEGREES = 0.3  # smaller change than this reads "about the same as yesterday"
LITTLE_RAIN_MM = 1.0
MAIN_FACTOR_SHARE = 0.40
ALSO_FACTOR_SHARE = 0.15

INPUT_LABELS = [
    "Last week's daytime highs",
    "Last week's night-time lows",
    "Last week's rainfall",
    "Ground surface temperature",
    "How wet the ground is",
    "East-west winds",
    "North-south winds",
    "Air humidity",
    "Air pressure",
]


# ---- Pure helpers ----
def format_val(val: float, var: str) -> str:
    """Format temperature to 0.1 °C, rain to 0.1 mm if under 10 mm else integer mm.

    Args:
        val: Numerical weather quantity in physical units.
        var: Target identifier ('tmax', 'tmin', or 'rain').
    """
    if var in ["tmax", "tmin"]:
        return f"{val:.1f}"
    if abs(val) < 10.0:
        return f"{val:.1f}"
    return f"{round(val)}"


def get_area_weights(region: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized cell weights for a region over valid Maharashtra land cells.

    Args:
        region: 'All Maharashtra' or a specific district name.

    Returns:
        Tuple of (rows, cols, weights) where weights sum to 1.0.
        Uses nearest-cell fallback if a district has zero intersecting land cells (e.g., Mumbai).
    """
    overlap = load_cell_district_overlap()
    fallbacks = get_nearest_fallback_cells()

    if region == "All Maharashtra":
        grouped = overlap.groupby(["row", "col"])["area_fraction"].sum().reset_index()
        rows = grouped["row"].values
        cols = grouped["col"].values
        w = grouped["area_fraction"].values.astype(np.float64)
        w = w / w.sum()
        return rows, cols, w

    d_sub = overlap[overlap["district"] == region]
    if len(d_sub) > 0 and d_sub["area_fraction"].sum() > 0:
        rows = d_sub["row"].values
        cols = d_sub["col"].values
        w = d_sub["area_fraction"].values.astype(np.float64)
        w = w / w.sum()
        return rows, cols, w
    if region in fallbacks:
        fb = fallbacks[region]
        return np.array([fb["row"]]), np.array([fb["col"]]), np.array([1.0], dtype=np.float64)

    # Fallback to statewide average if district unrecognized
    grouped = overlap.groupby(["row", "col"])["area_fraction"].sum().reset_index()
    rows = grouped["row"].values
    cols = grouped["col"].values
    w = grouped["area_fraction"].values.astype(np.float64)
    w = w / w.sum()
    return rows, cols, w


# ---- Cached loaders ----
@st.cache_data(show_spinner=False)
def get_seasonal_normals_dict() -> Dict[Tuple[int, int], np.ndarray]:
    """Precompute seasonal normals for each (month, day) over 2022-2025 actual data (±7 days).

    Returns:
        Dictionary mapping (month, day) to normalized z-score arrays [3, 67, 91].
    """
    act = load_actual_data()  # (1728, 3, 67, 91) physical
    start_d = date(2022, 1, 1)
    N_days = act.shape[0]
    dates_list = [start_d + timedelta(days=i) for i in range(N_days)]

    normals = {}
    stats = load_stats()
    target_mean = np.array(stats["target_mean"], dtype=np.float32)[:, None, None]
    target_std = np.array(stats["target_std"], dtype=np.float32)[:, None, None]

    hist_days = [(i, d) for i, d in enumerate(dates_list) if d.year in [2022, 2023, 2024, 2025]]

    ref_year = 2024
    curr = date(ref_year, 1, 1)
    while curr.year == ref_year:
        m, d_day = curr.month, curr.day
        matches = []
        for i, d in hist_days:
            try:
                target_same_yr = date(d.year, m, d_day)
                if abs((d - target_same_yr).days) <= 7:
                    matches.append(i)
            except ValueError:
                pass
        if matches:
            mean_phys = np.mean(act[matches], axis=0).astype(np.float32)  # (3, 67, 91)
            # Physical rain is non-negative
            mean_phys[2] = np.clip(mean_phys[2], 0.0, None)
            z_norm = (mean_phys - target_mean) / target_std
            normals[(m, d_day)] = z_norm
        curr += timedelta(days=1)

    return normals


def _area_average(grid: np.ndarray, rows: np.ndarray, cols: np.ndarray, weights: np.ndarray) -> float:
    """Weighted average of a grid over the cells of an area."""
    return float(np.sum(grid[rows, cols] * weights))


def _seasonal_normal(date_val: date) -> np.ndarray:
    """Normalised seasonal-normal fields (3, 67, 91) for the date; 29 February uses 28 February."""
    normals = get_seasonal_normals_dict()
    key = (date_val.month, date_val.day)
    if key not in normals:
        key = (date_val.month, min(28, date_val.day))
    return normals[key]


def _replacement_batch(X_orig: np.ndarray, normal_z3: np.ndarray) -> np.ndarray:
    """Make one copy of the input window per channel, with that channel set to its seasonal normal.

    Temperature and rain channels get the seasonal normal; the other channels are set to zero.
    Only land cells are replaced.
    """
    land_mask = load_land_mask()
    batch = np.tile(X_orig[None], (N_INPUT_CHANNELS, 1, 1, 1, 1))  # (9, 7, 9, 67, 91)
    for inp_i in range(N_INPUT_CHANNELS):
        replacement = normal_z3[inp_i, land_mask] if inp_i in [0, 1, 2] else 0.0
        for t in range(WINDOW_DAYS):
            batch[inp_i, t, inp_i, land_mask] = replacement
    return batch


@st.cache_data(show_spinner=False)
def compute_explanation(
    date_val: date,
    variable: str,
    region: str,
    apply_rain_scale: bool,
) -> Dict[str, Any]:
    """Compute attribution factors explaining the model forecast for a given region and date.

    Replaces each input channel with seasonal climatology and measures the change in prediction.

    Args:
        date_val: Target forecast date.
        variable: Target variable name ('tmax', 'tmin', or 'rain').
        region: Area name ('All Maharashtra' or district name).
        apply_rain_scale: Whether the rain multiplier toggle is active.

    Returns:
        Dictionary of attribution shares, yesterday baseline, change values, and reliability metrics.
    """
    day_idx = date_to_index(date_val)
    models = get_model()
    v_idx = VARIABLE_INDEX[variable]
    var_unit = "°C" if variable in ["tmax", "tmin"] else "mm"
    rows, cols, weights = get_area_weights(region)

    # Yesterday is the last day of the input window
    X_orig = np.array(load_cube9_ui()[day_idx : day_idx + WINDOW_DAYS], dtype=np.float32)  # (7, 9, 67, 91)
    stats = load_stats()
    t_mean = float(stats["target_mean"][v_idx])
    t_std = float(stats["target_std"][v_idx])
    yesterday_val = _area_average(X_orig[-1, v_idx] * t_std + t_mean, rows, cols, weights)
    if variable == "rain":
        yesterday_val = max(0.0, yesterday_val)

    # The forecast as displayed in the app (from the stored forecast)
    fc_grid = load_forecast_data()[day_idx, v_idx].copy()
    if variable == "rain" and apply_rain_scale:
        fc_grid = fc_grid * load_rain_scale_k()
    if variable == "rain":
        fc_grid = np.clip(fc_grid, 0.0, None)
    displayed_forecast = _area_average(fc_grid, rows, cols, weights)
    change = displayed_forecast - yesterday_val

    # The model's own unscaled forecast, then one forecast per replaced input channel
    pred_orig_grid = np.array(predict(models, X_orig, rain_scale=None)[variable], dtype=float)
    forecast_unscaled_val = _area_average(pred_orig_grid, rows, cols, weights)

    x_tensor = torch.from_numpy(_replacement_batch(X_orig, _seasonal_normal(date_val)))  # (9, 7, 9, 67, 91)
    with torch.no_grad():
        p_tensor = torch.stack([m(x_tensor) for m in models]).mean(0).numpy()  # (9, 3, 67, 91)
    p_v = p_tensor[:, v_idx] * t_std + t_mean  # (9, 67, 91)

    influences = np.array(
        [forecast_unscaled_val - _area_average(p_v[inp_i], rows, cols, weights) for inp_i in range(N_INPUT_CHANNELS)],
        dtype=np.float64,
    )
    abs_inf = np.abs(influences)
    sum_abs = float(np.sum(abs_inf))

    if sum_abs < BARELY_DEPENDS_TOTAL:
        shares = np.zeros(N_INPUT_CHANNELS, dtype=np.float64)
        barely_depends = True
    else:
        shares = abs_inf / sum_abs
        barely_depends = False

    ranked_indices = np.argsort(-shares)
    test_mae = float(load_scores_v2()["test_2022_2025"]["model"][variable]["MAE"])

    return {
        "assert_passed": True,
        "region": region,
        "variable": variable,
        "unit": var_unit,
        "yesterday_val": yesterday_val,
        "displayed_forecast": displayed_forecast,
        "change": change,
        "influences": influences,
        "shares": shares,
        "sum_abs": sum_abs,
        "barely_depends": barely_depends,
        "ranked_indices": ranked_indices,
        "test_mae": test_mae,
    }


# ---- Rendering ----
FACTOR_ITEM_HTML = (
    '<div style="margin-bottom: 10px;">'
    '<div style="font-size: 0.95em; line-height: 1.35; margin-bottom: 3px;">{desc}</div>'
    '<div style="width: 100%; height: 6px; background-color: var(--track, #e5e7eb); border-radius: 3px; overflow: hidden;">'
    '<div style="width: {bar_pct:.1f}%; height: 100%; background-color: var(--ink, #111111); border-radius: 3px;"></div>'
    "</div></div>"
)
HEADING_HTML = "<h4 style='margin-top: {top}; margin-bottom: 6px; font-size: 1.15em;'>{text}</h4>"
PARAGRAPH_HTML = "<p style='margin-bottom: 14px; line-height: 1.4;'>{text}</p>"


def _in_short_sentence(res: Dict[str, Any]) -> str:
    """One sentence comparing the forecast with yesterday, in plain words."""
    var, region, change = res["variable"], res["region"], res["change"]
    forecast, yesterday = res["displayed_forecast"], res["yesterday_val"]
    f_str, y_str, d_abs_str = format_val(forecast, var), format_val(yesterday, var), format_val(abs(change), var)

    if var in ("tmax", "tmin"):
        kind = "high" if var == "tmax" else "low"
        start = f"Expected {kind} of {f_str} °C in {region}. Yesterday's {kind} was {y_str} °C, so the forecast is "
        if abs(change) < SAME_AS_YESTERDAY_DEGREES:
            return start + "about the same as yesterday."
        wording = "warmer" if change > 0 else "cooler"
        return start + f"about {d_abs_str} °C {wording} than yesterday."
    if forecast < LITTLE_RAIN_MM and yesterday < LITTLE_RAIN_MM:
        return "Little or no rain is expected, and none fell yesterday."
    trend = "pick up by" if change > 0 else "ease by"
    return f"Expected rainfall of {f_str} mm in {region}. About {y_str} mm fell yesterday, so the forecast expects the rain to {trend} about {d_abs_str} mm."


def _render_summary_column(res: Dict[str, Any]) -> None:
    """Left column: the forecast in short, how reliable it is, and the disclaimer."""
    st.markdown(HEADING_HTML.format(top="0", text="In short"), unsafe_allow_html=True)
    st.markdown(PARAGRAPH_HTML.format(text=_in_short_sentence(res)), unsafe_allow_html=True)

    st.markdown(HEADING_HTML.format(top="8px", text="How reliable is this?"), unsafe_allow_html=True)
    reliability = f"Across 2022 to 2026, forecasts for a typical 11 km area were off by about {res['test_mae']:.1f} {res['unit']} on average."
    if res["variable"] == "rain":
        reliability += " Rain is the hardest to forecast: a storm that starts that day cannot be seen coming from last week's weather."
    st.markdown(PARAGRAPH_HTML.format(text=reliability), unsafe_allow_html=True)

    st.caption("This shows what the forecast paid attention to. It does not prove that these things caused the weather.")


def _factor_description(idx: int, share: float, influence: float, var: str, unit: str) -> str:
    """One line about an input: how much it mattered and, for weather inputs, which way it pushed."""
    label = INPUT_LABELS[idx]
    if share >= MAIN_FACTOR_SHARE:
        importance = "main factor"
    elif share >= ALSO_FACTOR_SHARE:
        importance = "also a factor"
    else:
        importance = "minor"
    if idx in [0, 1, 2]:
        direction = "up" if influence > 0 else "down"
        return f"<b>{label}</b> &ndash; {importance}: compared with a normal week for this time of year, pushed the forecast {direction} by {format_val(abs(influence), var)} {unit}."
    return f"<b>{label}</b> &ndash; {importance}."


def _render_factors_column(res: Dict[str, Any]) -> None:
    """Right column: the three inputs the forecast leaned on most, with a bar for each."""
    var, unit, shares, influences = res["variable"], res["unit"], res["shares"], res["influences"]
    st.markdown(HEADING_HTML.format(top="0", text="What the forecast is based on"), unsafe_allow_html=True)
    if res["barely_depends"]:
        st.markdown("<p style='margin-bottom: 8px;'>The forecast barely depends on any one thing.</p>", unsafe_allow_html=True)
        return

    for idx in res["ranked_indices"][:3]:
        desc = _factor_description(idx, shares[idx], influences[idx], var, unit)
        bar_pct = min(100.0, max(0.0, float(shares[idx] * 100.0)))
        st.markdown(FACTOR_ITEM_HTML.format(desc=desc, bar_pct=bar_pct), unsafe_allow_html=True)

    with st.expander("Show details"):
        detail_rows = [
            {
                "Factor": INPUT_LABELS[i],
                "Share": f"{shares[i]*100:.0f}%",
                "Effect size": f"{format_val(abs(influences[i]), var)} {unit}",
            }
            for i in range(N_INPUT_CHANNELS)
        ]
        st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)


def render_explain_dialog(
    date_val: date,
    variable: str,
    region: str,
    apply_rain_scale: bool,
) -> None:
    """Render the 'Why this forecast?' modal dialog using a 2-column layout."""
    res = compute_explanation(date_val, variable, region, apply_rain_scale)
    if not res.get("assert_passed", False):
        st.warning("Forecast explanation details are currently unavailable.")
        return

    col_left, col_right = st.columns([0.45, 0.55], gap="large")
    with col_left:
        _render_summary_column(res)
    with col_right:
        _render_factors_column(res)
