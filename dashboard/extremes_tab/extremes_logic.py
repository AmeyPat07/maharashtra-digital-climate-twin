"""Extreme climate events logic, threshold definitions, and verification matrices.

Reads bundle data files:
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/recent_sep25_to_today.npz` (optional extension from 2026-09-25 to today)
- `ui_ready_bundle/data/meta.json`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/cell_taluka_overlap.csv`
- `ui_ready_bundle/data/talukas_assigned.geojson`
Provides `get_extreme_events_data()`, `compute_event_matrix()`, and `find_longest_streak()`.
Called by `extremes_view.py`.
"""

# ---- Imports ----
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.common.data_loader import (
    load_actual_data,
    load_cell_district_overlap,
    load_cell_taluka_overlap,
    load_forecast_data,
    load_meta,
    load_rain_scale_k,
    load_talukas_geojson,
)
from dashboard.common.district_logic import FIRST_DATE, VARIABLE_INDEX, get_nearest_fallback_cells

_RECENT_PATH = Path(__file__).resolve().parents[2] / "ui_ready_bundle" / "data" / "recent_sep25_to_today.npz"

# ---- Constants ----
PARTIAL_YEAR = 2026
EVENT_VARIABLES = ("tmax", "rain")  # the variables extreme events are counted for
BASELINE_LAST_YEAR = 2025  # "unusual" limits come from the actual 2022-2025 data
WET_DAY_MM = 1.0  # rain limits use only days with at least this much rain

EVENT_FIXED = [
    ("Very hot days (max temp 40 C or more)", "tmax", 40.0),
    ("Heavy rain days (64.5 mm or more)", "rain", 64.5),
    ("Very heavy rain days (115.6 mm or more)", "rain", 115.6),
]

EVENT_UNUSUAL = [
    ("Hottest 5% of days for this area", "tmax", 95.0),
    ("Rainiest 5% of wet days for this area", "rain", 95.0),
    ("Rainiest 1% of wet days for this area", "rain", 99.0),
    ("Rainiest 0.1% of wet days for this area", "rain", 99.9),
]


# ---- Helpers ----
def _grids_for(ac: np.ndarray, fc: np.ndarray, var: str) -> Tuple[np.ndarray, np.ndarray]:
    """Actual and forecast grids [T, 67, 91] of one variable; rain is clipped at zero."""
    ac_2d = np.nan_to_num(ac[:, VARIABLE_INDEX[var], :, :], nan=0.0)
    fc_2d = np.nan_to_num(fc[:, VARIABLE_INDEX[var], :, :], nan=0.0)
    if var == "rain":
        ac_2d = np.clip(ac_2d, 0.0, None)
        fc_2d = np.clip(fc_2d, 0.0, None)
    return ac_2d, fc_2d


def _district_series(ac: np.ndarray, fc: np.ndarray, districts: List[str]) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Area-weighted daily series per district, for each event variable (actual and forecast)."""
    T = ac.shape[0]
    overlap = load_cell_district_overlap()
    fallbacks = get_nearest_fallback_cells(version="v3")
    series_ac, series_fc = {}, {}
    for var in EVENT_VARIABLES:
        ac_2d, fc_2d = _grids_for(ac, fc, var)
        mat_ac = np.zeros((T, len(districts)), dtype=np.float32)
        mat_fc = np.zeros((T, len(districts)), dtype=np.float32)
        for j, d in enumerate(districts):
            sub = overlap[overlap["district"] == d]
            tot_w = sub["area_fraction"].sum()
            if tot_w > 0:
                rows = sub["row"].values
                cols = sub["col"].values
                w = (sub["area_fraction"].values / tot_w).astype(np.float32)
                mat_ac[:, j] = ac_2d[:, rows, cols] @ w
                mat_fc[:, j] = fc_2d[:, rows, cols] @ w
            else:
                # Mumbai and similar districts have no cell centre of their own
                fb = fallbacks.get(d, {"row": 31, "col": 4})
                mat_ac[:, j] = ac_2d[:, fb["row"], fb["col"]]
                mat_fc[:, j] = fc_2d[:, fb["row"], fb["col"]]
        series_ac[var] = mat_ac
        series_fc[var] = mat_fc
    return series_ac, series_fc


def _taluka_meta_frame() -> pd.DataFrame:
    """One row per taluka with its id, name, district and area."""
    records = []
    for f in load_talukas_geojson()["features"]:
        p = f["properties"]
        records.append({
            "taluka_id": int(p["taluka_id"]),
            "taluka": p["taluka"],
            "district": p["current_district"],
            "area_km2": float(p.get("area_km2", 0.0)),
        })
    return pd.DataFrame(records)


def _taluka_series(
    ac: np.ndarray,
    fc: np.ndarray,
    taluka_meta_df: pd.DataFrame,
    districts: List[str],
    dist_ac: Dict[str, np.ndarray],
    dist_fc: Dict[str, np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Area-weighted daily series per taluka; a taluka with no cell of its own takes its district's series."""
    T = ac.shape[0]
    overlap = load_cell_taluka_overlap()
    series_ac, series_fc = {}, {}
    for var in EVENT_VARIABLES:
        ac_2d, fc_2d = _grids_for(ac, fc, var)
        mat_ac = np.zeros((T, len(taluka_meta_df)), dtype=np.float32)
        mat_fc = np.zeros((T, len(taluka_meta_df)), dtype=np.float32)
        for j, r in taluka_meta_df.iterrows():
            sub = overlap[overlap["taluka_id"] == r["taluka_id"]]
            tot_w = sub["area_fraction"].sum()
            if tot_w > 0:
                rows = sub["row"].values
                cols = sub["col"].values
                w = (sub["area_fraction"].values / tot_w).astype(np.float32)
                mat_ac[:, j] = ac_2d[:, rows, cols] @ w
                mat_fc[:, j] = fc_2d[:, rows, cols] @ w
            else:
                d_idx = districts.index(r["district"]) if r["district"] in districts else 0
                mat_ac[:, j] = dist_ac[var][:, d_idx]
                mat_fc[:, j] = dist_fc[var][:, d_idx]
        series_ac[var] = mat_ac
        series_fc[var] = mat_fc
    return series_ac, series_fc


def _thresholds(series_ac: Dict[str, np.ndarray], baseline: np.ndarray, n_areas: int) -> Dict[str, np.ndarray]:
    """'Unusual for this area' limits per area, from the actual 2022-2025 series.

    Rain limits use wet days only (at least WET_DAY_MM).
    """
    limits = {
        "tmax_95": np.percentile(series_ac["tmax"][baseline], 95.0, axis=0),
        "rain_95": np.zeros(n_areas, dtype=np.float32),
        "rain_99": np.zeros(n_areas, dtype=np.float32),
        "rain_99.9": np.zeros(n_areas, dtype=np.float32),
    }
    for j in range(n_areas):
        rain_vals = series_ac["rain"][baseline, j]
        wet = rain_vals[rain_vals >= WET_DAY_MM]
        if len(wet) > 0:
            limits["rain_95"][j] = np.percentile(wet, 95.0)
            limits["rain_99"][j] = np.percentile(wet, 99.0)
            limits["rain_99.9"][j] = np.percentile(wet, 99.9)
    return limits


# ---- Cached loaders ----
@st.cache_data(show_spinner=False)
def get_extreme_events_data() -> Dict[str, Any]:
    """Precompute area-weighted daily time series for all 36 districts and 360 talukas.

    Computes multi-year arrays (2022-01-01 to latest available 2026 date) for both actual and forecast.
    Baseline percentiles for 'Unusual for this area' are computed from the 2022-2025 actual series.
    """
    ac = load_actual_data()    # [T, 3, 67, 91] physical
    fc = load_forecast_data()
    if _RECENT_PATH.exists():
        ext = np.load(_RECENT_PATH, allow_pickle=True)
        ac = np.concatenate([ac, ext["actual"]], axis=0)
        fc = np.concatenate([fc, ext["forecast"]], axis=0)

    districts = load_meta()["districts"]

    dates = [FIRST_DATE + timedelta(days=i) for i in range(ac.shape[0])]
    years = np.array([d.year for d in dates])
    months = np.array([d.month for d in dates])
    baseline = (years <= BASELINE_LAST_YEAR)

    dist_ac, dist_fc = _district_series(ac, fc, districts)
    taluka_meta_df = _taluka_meta_frame()
    taluka_ac, taluka_fc = _taluka_series(ac, fc, taluka_meta_df, districts, dist_ac, dist_fc)

    return {
        "dates": dates,
        "years": years,
        "months": months,
        "districts": districts,
        "dist_ac": dist_ac,
        "dist_fc": dist_fc,
        "dist_thresholds": _thresholds(dist_ac, baseline, len(districts)),
        "taluka_meta_df": taluka_meta_df,
        "taluka_ac": taluka_ac,
        "taluka_fc": taluka_fc,
        "taluka_thresholds": _thresholds(taluka_ac, baseline, len(taluka_meta_df)),
    }


# ---- Pure helpers ----
def _event_limits(how_to_count: str, event_label: str, data: Dict[str, Any]) -> Tuple[str, Any, Any]:
    """Return (variable, district limit, taluka limit) for the chosen event type.

    A limit is one number for fixed limits, or one number per area for 'Unusual for this area'.
    """
    if how_to_count == "Fixed limits":
        matched = [e for e in EVENT_FIXED if e[0] == event_label]
        _, var, fixed_th = matched[0] if matched else EVENT_FIXED[0]
        return var, fixed_th, fixed_th

    matched = [e for e in EVENT_UNUSUAL if e[0] == event_label]
    _, var, pct = matched[0] if matched else EVENT_UNUSUAL[0]
    key = "tmax_95" if var == "tmax" else {95.0: "rain_95", 99.0: "rain_99", 99.9: "rain_99.9"}.get(pct, "rain_95")
    return var, data["dist_thresholds"][key], data["taluka_thresholds"][key]


def _flag_events(actual: np.ndarray, forecast: np.ndarray, limit: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Mark the days at or above the limit, for the actual and the forecast series."""
    if not np.isscalar(limit):
        limit = limit[None, :]
    return actual >= limit, forecast >= limit


def compute_event_matrix(
    year: int,
    how_to_count: str,
    event_label: str,
    data: Dict[str, Any],
    apply_rain_scale: bool = False,
) -> Dict[str, Any]:
    """Compute binary event indicator matrices and counts for a specified year."""
    yr_mask = (data["years"] == year)
    var, dist_th, taluka_th = _event_limits(how_to_count, event_label, data)
    rain_scale_k = load_rain_scale_k() if (var == "rain" and apply_rain_scale) else 1.0

    # Rain correction applies to the forecast only
    dist_ac_yr = data["dist_ac"][var][yr_mask]
    dist_fc_yr = data["dist_fc"][var][yr_mask] * rain_scale_k
    taluka_ac_yr = data["taluka_ac"][var][yr_mask]
    taluka_fc_yr = data["taluka_fc"][var][yr_mask] * rain_scale_k
    dist_event_ac, dist_event_fc = _flag_events(dist_ac_yr, dist_fc_yr, dist_th)
    taluka_event_ac, taluka_event_fc = _flag_events(taluka_ac_yr, taluka_fc_yr, taluka_th)

    return {
        "dates_yr": [d for d, m in zip(data["dates"], yr_mask) if m],
        "months_yr": data["months"][yr_mask],
        "dist_event_ac": dist_event_ac,
        "dist_event_fc": dist_event_fc,
        "taluka_event_ac": taluka_event_ac,
        "taluka_event_fc": taluka_event_fc,
        "dist_day_counts": dist_event_ac.sum(axis=0),
        "taluka_day_counts": taluka_event_ac.sum(axis=0),
        "dist_ac_yr": dist_ac_yr,
        "dist_fc_yr": dist_fc_yr,
        "taluka_ac_yr": taluka_ac_yr,
        "taluka_fc_yr": taluka_fc_yr,
        "var": var,
    }


def find_longest_streak(binary_vec: np.ndarray) -> int:
    """Calculate the longest consecutive True run in a 1D boolean array."""
    max_streak = 0
    curr = 0
    for val in binary_vec:
        if val:
            curr += 1
            if curr > max_streak:
                max_streak = curr
        else:
            curr = 0
    return max_streak
