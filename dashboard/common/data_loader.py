"""Centralized data, model, and boundary asset loader with caching.

Reads bundle files from `ui_ready_bundle/` (with fallback to root `data/`):
- `model.pt`
- `maharashtra_districts.geojson`
- `meta.json`
- `forecast.npy`
- `actual.npy`
- `cube9_ui.npy`
- `mask.npy`
- `land_mask.npy`
- `district_id.npy`
- `cells_v3.geojson`
- `edge_fill.geojson`
- `mask_v3.npy`
- `cell_district_overlap.csv`
- `talukas_assigned.geojson` (or `maharashtra_talukas.geojson`)
- `cell_taluka_overlap.csv`
Provides cached loaders for all array and geometry data used across the app.
"""

# ---- Imports ----
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st

from ui_ready_bundle.model_inference import load_model

# ---- Constants ----
ROOT = Path(__file__).resolve().parents[2]   # repository root
BUNDLE = ROOT / "ui_ready_bundle"
DATA = BUNDLE / "data"
DEFAULT_RAIN_SCALE_K = 1.164  # used only if the bundle metadata has no rain_scale_k


# ---- Cached loaders ----
@st.cache_resource(show_spinner=False)
def get_model() -> list:
    """Load the 8-model ResUNet ensemble for what-if scenarios and live inference."""
    return load_model(str(BUNDLE / "model.pt"))


@st.cache_data(show_spinner=False)
def load_geojson() -> Dict[str, Any]:
    """Load Maharashtra district boundary geojson."""
    with (BUNDLE / "maharashtra_districts.geojson").open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_meta() -> Dict[str, Any]:
    """Load bundle metadata (districts, grid specifications, rain scale)."""
    with (DATA / "meta.json").open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_stats() -> Dict[str, Any]:
    """Load the normalisation statistics (target mean and standard deviation per variable)."""
    with (BUNDLE / "stats.json").open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_scores_v2() -> Dict[str, Any]:
    """Load model verification scores across test and hindcast splits."""
    with (BUNDLE / "scores_v2.json").open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_model_history() -> Dict[str, Dict[str, float]]:
    """Load step-by-step model evolution history across development milestones."""
    with (BUNDLE / "model_history.json").open(encoding="utf-8") as f:
        return json.load(f)


def load_rain_scale_k() -> float:
    """Return the rain bias multiplier stored in the bundle metadata."""
    return float(load_meta().get("rain_scale_k", DEFAULT_RAIN_SCALE_K))


@st.cache_resource(show_spinner=False)
def load_forecast_data() -> np.ndarray:
    """Load forecast array [T, 3, 67, 91] (physical units, north-up) via memory map."""
    return np.load(DATA / "forecast.npy", mmap_mode="r")


@st.cache_resource(show_spinner=False)
def load_actual_data() -> np.ndarray:
    """Load actual target array [T, 3, 67, 91] (ERA5-Land physical units, north-up) via memory map."""
    return np.load(DATA / "actual.npy", mmap_mode="r")


@st.cache_resource(show_spinner=False)
def load_cube9_ui() -> np.ndarray:
    """Load normalized input cube [T+7, 9, 67, 91] for what-if scenarios via memory map."""
    return np.load(DATA / "cube9_ui.npy", mmap_mode="r")


@st.cache_data(show_spinner=False)
def load_mask() -> np.ndarray:
    """Load boolean mask [67, 91] where True indicates Maharashtra land (legacy 2628 cells)."""
    return np.load(DATA / "mask.npy")


@st.cache_data(show_spinner=False)
def load_land_mask() -> np.ndarray:
    """Load boolean mask [67, 91] for all land cells in the bounding box (5661 cells)."""
    return np.load(DATA / "land_mask.npy")


@st.cache_data(show_spinner=False)
def load_district_id() -> np.ndarray:
    """Load district index grid [67, 91] (-1 for outside cells)."""
    return np.load(DATA / "district_id.npy")


@st.cache_data(show_spinner=False)
def load_cells_v3_geojson() -> Dict[str, Any]:
    """Load clipped grid cell polygons geojson (2,717 cells)."""
    p = DATA / "cells_v3.geojson"
    if not p.exists():
        p = ROOT / "data" / "cells_v3.geojson"
    with p.open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_edge_fill_geojson() -> Dict[str, Any]:
    """Load uncovered border pieces geojson (edge_fill.geojson)."""
    p = DATA / "edge_fill.geojson"
    if not p.exists():
        p = ROOT / "data" / "edge_fill.geojson"
    with p.open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_mask_v3() -> np.ndarray:
    """Load boolean mask [67, 91] for version 3 clipped cells (2,717 cells)."""
    p = DATA / "mask_v3.npy"
    if not p.exists():
        p = ROOT / "data" / "mask_v3.npy"
    return np.load(p)


@st.cache_data(show_spinner=False)
def load_cell_district_overlap() -> pd.DataFrame:
    """Load cell-district spatial overlap area fractions table."""
    p = DATA / "cell_district_overlap.csv"
    if not p.exists():
        p = ROOT / "data" / "cell_district_overlap.csv"
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_talukas_geojson() -> Dict[str, Any]:
    """Load talukas GeoJSON with current_district assigned."""
    p = DATA / "talukas_assigned.geojson"
    if not p.exists():
        p = ROOT / "data" / "talukas_assigned.geojson"
    if not p.exists():
        p = BUNDLE / "maharashtra_talukas.geojson"
    with p.open(encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_cell_taluka_overlap() -> pd.DataFrame:
    """Load cell-taluka spatial overlap area fractions table."""
    p = DATA / "cell_taluka_overlap.csv"
    if not p.exists():
        p = ROOT / "data" / "cell_taluka_overlap.csv"
    return pd.read_csv(p)
@st.cache_data(ttl=3600, show_spinner="Fetching live Maharashtra weather & running 8-model ResUNet...")
def load_live_forecast_bundle() -> Dict[str, Any]:
    """Fetch live 7-day window from Open-Meteo: Today (observed), Tomorrow & Day After Tomorrow (ResUNet predictions)."""
    from model.live_inference import predict_tomorrow_and_day_after
    return predict_tomorrow_and_day_after(str(BUNDLE))
