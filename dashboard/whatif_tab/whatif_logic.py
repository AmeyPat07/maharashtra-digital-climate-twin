"""What-If scenario simulation logic using live neural network inference.

Reads bundle data files:
- `ui_ready_bundle/data/cube9_ui.npy`
- `ui_ready_bundle/data/recent_sep25_to_today.npz` (optional extension from 2026-09-25 to today)
- `ui_ready_bundle/model.pt`
- `ui_ready_bundle/stats.json`
- `ui_ready_bundle/data/land_mask.npy`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/cell_taluka_overlap.csv`
- `ui_ready_bundle/data/talukas_assigned.geojson`
Provides `run_whatif_scenario()` and `format_sentence()`.
Called by `whatif_view.py`.
"""

# ---- Imports ----
from datetime import datetime, timezone
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.common.data_loader import (
    get_model,
    load_cell_district_overlap,
    load_cell_taluka_overlap,
    load_cube9_ui,
    load_land_mask,
    load_live_forecast_bundle,
    load_meta,
    load_rain_scale_k,
    load_stats,
    load_talukas_geojson,
)
from dashboard.common.district_logic import VARIABLE_INDEX, WINDOW_DAYS, build_grid_assignment
from model import model_defs
from ui_ready_bundle.model_inference import predict

_BUNDLE_DIR = Path(__file__).resolve().parents[2] / "ui_ready_bundle"
_RECENT_PATH = _BUNDLE_DIR / "data" / "recent_sep25_to_today.npz"


def _get_input_window(day_idx: int) -> np.ndarray:
    """Return the normalized (7, 9, 67, 91) lookback window for any supported day_idx."""
    cube9 = load_cube9_ui()  # length 1735 (7 pre-2022 days + 1728 archive days up to 2026-09-24)

    # 1. Base historical bundle (2022-01-01 to 2026-09-24)
    if 0 <= day_idx <= cube9.shape[0] - WINDOW_DAYS:
        win = np.array(cube9[day_idx : day_idx + WINDOW_DAYS], dtype=np.float32)
        return np.nan_to_num(win, nan=0.0)

    # 2. Live Forecast (-3 = Today, -1 = Tomorrow, -2 = Day After Tomorrow)
    if day_idx < 0:
        # Use cached normalized windows from live_forecast_cache.npz
        # This avoids re-fetching from Open-Meteo on every slider interaction
        cache_path = os.path.join(str(_BUNDLE_DIR), "live_forecast_cache.npz")
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        key_map = {
            -3: "norm_window_today",
            -1: "norm_window_tomorrow",
            -2: "norm_window_day_after",
        }
        target_key = key_map.get(day_idx)

        if os.path.exists(cache_path):
            cached = np.load(cache_path, allow_pickle=True)
            if str(cached.get("base_date_utc", "")) == today_str and target_key in cached:
                return np.nan_to_num(cached[target_key], nan=0.0)

        # Fallback: trigger bundle load (uses 1-hr disk cache, populates windows)
        live_res = load_live_forecast_bundle()
        if os.path.exists(cache_path):
            cached = np.load(cache_path, allow_pickle=True)
            if target_key in cached:
                return np.nan_to_num(cached[target_key], nan=0.0)

        # Ultimate fallback: compute on the fly (rare safety net)
        land_mask = load_land_mask().astype(bool)
        from model.live_inference import fetch_open_meteo_grid, leap_year_doy
        dates_utc, tgt3, inp6 = fetch_open_meteo_grid(land_mask)
        doys = np.array([leap_year_doy(datetime.strptime(d, "%Y-%m-%d")) for d in dates_utc])
        norm_all = model_defs.normalize(tgt3, inp6, doys, str(_BUNDLE_DIR)).astype(np.float32)

        if day_idx == -3:
            return np.nan_to_num(norm_all[0:7], nan=0.0)

        # Day -1 (Tomorrow): uses observed window ending today (days 1..7)
        if day_idx == -1:
            return np.nan_to_num(norm_all[1:8], nan=0.0)

        # Day -2 (Day After Tomorrow): uses days 2..8, with tomorrow predicted & rolled in
        models = get_model()
        pred_t1 = predict(models, np.nan_to_num(norm_all[1:8], nan=0.0))
        tgt3_roll2 = tgt3.copy()
        tgt3_roll2[8, 0] = np.array(pred_t1["tmax"], dtype=np.float32)
        tgt3_roll2[8, 1] = np.array(pred_t1["tmin"], dtype=np.float32)
        tgt3_roll2[8, 2] = np.array(pred_t1["rain"], dtype=np.float32)
        norm_roll2 = model_defs.normalize(tgt3_roll2[2:9], inp6[2:9], doys[2:9], str(_BUNDLE_DIR)).astype(np.float32)
        return np.nan_to_num(norm_roll2, nan=0.0)

    # 3. Extended archive (2026-09-25 to today)
    ext = np.load(_RECENT_PATH, allow_pickle=True)
    ext_actual = ext["actual"]  # [N, 3, 67, 91] starting 2026-09-25
    ext_idx = day_idx - (cube9.shape[0] - WINDOW_DAYS)  # 0 = 2026-09-25

    stats = load_stats()
    t_mean = np.array(stats["target_mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    t_std = np.array(stats["target_std"], dtype=np.float32).reshape(1, 3, 1, 1)

    tail_norm = np.array(cube9[-WINDOW_DAYS:, :3], dtype=np.float32)
    ext_norm = (ext_actual - t_mean) / t_std
    combined_tgt_norm = np.concatenate([tail_norm, ext_norm], axis=0)
    win_tgt_norm = combined_tgt_norm[ext_idx : ext_idx + WINDOW_DAYS]

    win_met_norm = np.array(cube9[-WINDOW_DAYS:, 3:], dtype=np.float32)
    win = np.concatenate([win_tgt_norm, win_met_norm], axis=1).astype(np.float32)
    return np.nan_to_num(win, nan=0.0)


# ---- Helpers ----
def _perturbed_window(X_orig: np.ndarray, scenario_var: str, amount: float, scope: str) -> np.ndarray:
    """Copy of the input window with `amount` added to one variable, on land cells only.

    The change is applied in physical units, then converted back to the network's normalised units.
    """
    var_idx = VARIABLE_INDEX[scenario_var]
    stats = load_stats()
    target_mean = float(stats["target_mean"][var_idx])
    target_std = float(stats["target_std"][var_idx])
    land_mask = load_land_mask()
    day_slice = slice(-1, None) if scope == "Yesterday only" else slice(0, WINDOW_DAYS)

    X_scen = X_orig.copy()
    phys = X_scen[day_slice, var_idx] * target_std + target_mean
    phys[:, land_mask] += amount
    if scenario_var == "rain":
        phys[:, land_mask] = np.clip(phys[:, land_mask], 0.0, None)  # rain cannot go below zero
    X_scen[day_slice, var_idx] = (phys - target_mean) / target_std
    return np.nan_to_num(X_scen, nan=0.0)


def _cell_table(base_pred: Dict[str, Any], scen_pred: Dict[str, Any]) -> Tuple[pd.DataFrame, List[str]]:
    """Per-cell baseline, scenario and change columns; also returns the names of those columns."""
    cells = build_grid_assignment(version="v3").copy()
    rows = cells["row"].values
    cols = cells["col"].values

    cell_data = {}
    for v in ["tmax", "tmin", "rain"]:
        b_grid = np.array(base_pred[v], dtype=float)
        s_grid = np.array(scen_pred[v], dtype=float)
        cell_data[f"base_{v}"] = b_grid[rows, cols]
        cell_data[f"scen_{v}"] = s_grid[rows, cols]
        cell_data[f"delta_{v}"] = cell_data[f"scen_{v}"] - cell_data[f"base_{v}"]
    for k, arr in cell_data.items():
        cells[k] = arr
    return cells, list(cell_data.keys())


def _district_summaries(cells: pd.DataFrame, keys: List[str], districts: List[str]) -> pd.DataFrame:
    """Area-weighted district averages of the per-cell columns."""
    overlap = load_cell_district_overlap()
    merged = overlap.merge(cells[["row", "col"] + keys], on=["row", "col"], how="inner")

    rows = []
    for d in districts:
        d_sub = merged[merged["district"] == d]
        total_w = d_sub["area_fraction"].sum()
        d_dict = {"district": d}
        if total_w > 0:
            for k in keys:
                d_dict[k] = float((d_sub[k] * d_sub["area_fraction"]).sum() / total_w)
        else:
            # Mumbai and similar districts have no cell centre of their own
            match = cells[cells["district"] == d]
            for k in keys:
                d_dict[k] = float(match[k].mean()) if not match.empty else 0.0
        rows.append(d_dict)
    return pd.DataFrame(rows)


def _taluka_summaries(cells: pd.DataFrame, keys: List[str]) -> pd.DataFrame:
    """Area-weighted taluka averages of the per-cell columns, joined to each taluka's name and district."""
    overlap = load_cell_taluka_overlap()
    merged = overlap.merge(cells[["row", "col"] + keys], on=["row", "col"], how="inner")

    summary_rows = []
    for t_id, grp in merged.groupby("taluka_id"):
        tot_w = grp["area_fraction"].sum()
        t_dict = {"taluka_id": int(t_id)}
        for k in keys:
            t_dict[k] = float((grp[k] * grp["area_fraction"]).sum() / tot_w) if tot_w > 0 else 0.0
        summary_rows.append(t_dict)

    meta_rows = []
    for f in load_talukas_geojson()["features"]:
        p = f["properties"]
        meta_rows.append({
            "taluka_id": int(p["taluka_id"]),
            "taluka": p["taluka"],
            "district": p["current_district"],
            "area_km2": float(p.get("area_km2", 0.0)),
        })
    return pd.DataFrame(meta_rows).merge(pd.DataFrame(summary_rows), on="taluka_id", how="left")


# ---- Cached loaders ----
@st.cache_data(show_spinner=False)
def run_whatif_scenario(
    day_idx: int,
    scenario_var: str,
    amount: float,
    scope: str,
    apply_rain_scale: bool,
) -> Dict[str, Any]:
    """Run baseline and scenario predictions live using the 8 ResUNet ensemble.

    Applies perturbations in physical units to land cells only, normalizes back to z-scores,
    and runs full forward passes through all 8 models.

    Args:
        day_idx: Integer index of prediction date (0 = 2022-01-01, or -1/-2 for live forecast).
        scenario_var: 'tmax', 'tmin', or 'rain'.
        amount: Shift in physical units (°C or mm).
        scope: 'Yesterday only' or 'The last 7 days'.
        apply_rain_scale: Whether the rain multiplier toggle is active.

    Returns:
        Dict with keys: cells, district_df, taluka_df, statewide_delta.
    """
    models = get_model()
    rain_scale = load_rain_scale_k() if apply_rain_scale else None

    X_orig = _get_input_window(day_idx)  # (7, 9, 67, 91)
    X_scen = _perturbed_window(X_orig, scenario_var, amount, scope)
    base_pred = predict(models, X_orig, rain_scale=rain_scale)
    scen_pred = predict(models, X_scen, rain_scale=rain_scale)

    cells, keys = _cell_table(base_pred, scen_pred)
    land_mask = load_land_mask()
    statewide_delta = {}
    for v in ["tmax", "tmin", "rain"]:
        diff_grid = np.array(scen_pred[v], dtype=float) - np.array(base_pred[v], dtype=float)
        statewide_delta[v] = float(diff_grid[land_mask].mean())

    return {
        "cells": cells,
        "district_df": _district_summaries(cells, keys, load_meta()["districts"]),
        "taluka_df": _taluka_summaries(cells, keys),
        "statewide_delta": statewide_delta,
    }


# ---- Pure helpers ----
def format_sentence(scenario_var: str, amount: float, scope: str, statewide_delta: float) -> str:
    """Generate the user-facing explanation sentence for scenario impacts."""
    var_phrase = {
        "tmax": "yesterday's high" if scope == "Yesterday only" else "the last 7 days' high temperature",
        "tmin": "yesterday's low" if scope == "Yesterday only" else "the last 7 days' low temperature",
        "rain": "yesterday's rain" if scope == "Yesterday only" else "the last 7 days' rainfall",
    }[scenario_var]

    if scenario_var in ["tmax", "tmin"]:
        amt_str = f"{abs(amount):.0f} °C warmer" if amount > 0 else f"{abs(amount):.0f} °C cooler"
    else:
        amt_str = f"{abs(amount):.0f} mm higher" if amount > 0 else f"{abs(amount):.0f} mm lower"

    target_var_word = {
        "tmax": "high",
        "tmin": "low",
        "rain": "rainfall",
    }[scenario_var]

    if scenario_var in ["tmax", "tmin"]:
        if abs(statewide_delta) < 0.2:
            change_str = "about the same"
        elif statewide_delta > 0:
            change_str = f"about {statewide_delta:.1f} °C higher"
        else:
            change_str = f"about {abs(statewide_delta):.1f} °C lower"
    else:
        if abs(statewide_delta) < 0.5:
            change_str = "about the same"
        elif statewide_delta > 0:
            change_str = f"about {round(statewide_delta)} mm higher"
        else:
            change_str = f"about {abs(round(statewide_delta))} mm lower"

    return f"If {var_phrase} had been {amt_str}, tomorrow's {target_var_word} would be {change_str} across Maharashtra."
