"""Time-series chart component comparing daily forecasts and actual observations.

Reads bundle data files:
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/recent_sep25_to_today.npz` (optional extension from 2026-09-25 to today)
- `ui_ready_bundle/data/meta.json`
- `ui_ready_bundle/data/cell_district_overlap.csv`
- `ui_ready_bundle/data/cell_taluka_overlap.csv`
- `ui_ready_bundle/data/talukas_assigned.geojson`
Provides `compute_all_area_series()` and `render_forecast_vs_actual_chart()`.
Called by `app.py` inside the Map View tab.
"""

# ---- Imports ----
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import plotly.graph_objects as go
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
from dashboard.common.district_logic import FIRST_DATE, SMALL_TALUKA_KM2, VARIABLES, VARIABLE_INDEX, get_nearest_fallback_cells
from dashboard.common.theme import show_plotly
from dashboard.common.region_picker import ALL_REGION
from dashboard.common.styles import CHART_HEIGHTS, card, chart_slot

_RECENT_PATH = Path(__file__).resolve().parents[2] / "ui_ready_bundle" / "data" / "recent_sep25_to_today.npz"


@st.cache_resource(show_spinner=False)
def _load_full_fc_ac() -> Tuple[np.ndarray, np.ndarray]:
    """Return full forecast and actual cubes (base 2022-01-01..2026-09-24 + optional extension to today)."""
    fc = load_forecast_data()
    ac = load_actual_data()
    if _RECENT_PATH.exists():
        ext = np.load(_RECENT_PATH, allow_pickle=True)
        fc = np.concatenate([fc, ext["forecast"]], axis=0)
        ac = np.concatenate([ac, ext["actual"]], axis=0)
    return fc, ac


# ---- Helpers ----
def _weighted_series(
    fc: np.ndarray, ac: np.ndarray, var_idx: int, rows: np.ndarray, cols: np.ndarray, w: np.ndarray, rain_scale_k: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Area-weighted daily forecast (scaled) and actual series over the given grid cells."""
    fc_cells = fc[:, var_idx, rows, cols]  # [T, N]
    ac_cells = ac[:, var_idx, rows, cols]  # [T, N]
    return (fc_cells @ w) * rain_scale_k, ac_cells @ w


def _state_series(fc, ac, var_idx, rain_scale_k) -> Tuple[np.ndarray, np.ndarray, str, bool]:
    """Series for the whole state: each cell weighted by its area across all districts."""
    cell_weights = load_cell_district_overlap().groupby(["row", "col"], as_index=False)["area_fraction"].sum()
    w = cell_weights["area_fraction"].values
    w = w / w.sum()
    pred, actual = _weighted_series(fc, ac, var_idx, cell_weights["row"].values, cell_weights["col"].values, w, rain_scale_k)
    return pred, actual, ALL_REGION, False


def _district_series(fc, ac, var_idx, rain_scale_k, district: str) -> Tuple[np.ndarray, np.ndarray, str, bool]:
    """Series for one district, falling back to the nearest cell when it has no cell of its own."""
    overlap = load_cell_district_overlap()
    d_sub = overlap[overlap["district"] == district]
    total_w = d_sub["area_fraction"].sum()
    if total_w > 0:
        w = d_sub["area_fraction"].values / total_w
        pred, actual = _weighted_series(fc, ac, var_idx, d_sub["row"].values, d_sub["col"].values, w, rain_scale_k)
        return pred, actual, district.title(), False
    # Coastal districts such as Mumbai have no land cell centroid of their own
    fb = get_nearest_fallback_cells(version="v3").get(district, {"row": 31, "col": 4})
    r, c = fb["row"], fb["col"]
    return fc[:, var_idx, r, c] * rain_scale_k, ac[:, var_idx, r, c], district.title(), True


def _taluka_series(fc, ac, var_idx, rain_scale_k, taluka: str) -> Tuple[np.ndarray, np.ndarray, str, bool]:
    """Series for one taluka, found by id or by name."""
    features = load_talukas_geojson()["features"]
    match = [f for f in features if str(f["properties"].get("taluka_id")) == str(taluka)]
    if not match:
        match = [f for f in features if f["properties"].get("taluka") == str(taluka)]

    small = False
    if match:
        props = match[0]["properties"]
        area_name = props.get("taluka", str(taluka)).title()
        small = float(props.get("area_km2", 0.0)) < SMALL_TALUKA_KM2
        t_id = props["taluka_id"]
    else:
        area_name = str(taluka).title()
        t_id = taluka

    overlap = load_cell_taluka_overlap()
    t_sub = overlap[overlap["taluka_id"] == t_id]
    tot_w = t_sub["area_fraction"].sum()
    if tot_w > 0:
        w = t_sub["area_fraction"].values / tot_w
        pred, actual = _weighted_series(fc, ac, var_idx, t_sub["row"].values, t_sub["col"].values, w, rain_scale_k)
        return pred, actual, area_name, small
    return np.zeros(fc.shape[0]), np.zeros(fc.shape[0]), area_name, True


# ---- Cached loaders ----
@st.cache_data(show_spinner=False)
def compute_all_area_series(
    area_type: str,
    area_id: str,
    variable: str,
    apply_rain_scale: bool,
) -> Dict[str, Any]:
    """Compute the complete multi-day time series for an area via vectorized weighting."""
    fc, ac = _load_full_fc_ac()  # [T, 3, 67, 91]
    var_idx = VARIABLE_INDEX[variable]
    rain_scale_k = load_rain_scale_k() if (variable == "rain" and apply_rain_scale) else 1.0

    if area_type == "state":
        pred, actual, area_name, small = _state_series(fc, ac, var_idx, rain_scale_k)
    elif area_type == "district":
        pred, actual, area_name, small = _district_series(fc, ac, var_idx, rain_scale_k, area_id)
    else:
        pred, actual, area_name, small = _taluka_series(fc, ac, var_idx, rain_scale_k, area_id)

    if variable == "rain":
        actual = np.clip(actual, 0.0, None)
        pred = np.clip(pred, 0.0, None)

    return {
        "predicted": pred,
        "actual": actual,
        "area_name": area_name,
        "is_small_or_fallback": small,
    }


# ---- Rendering ----
def _area_options(loaded_region: str) -> List[str]:
    """Areas the chart can cover: the state's districts, or the loaded district's talukas."""
    if loaded_region == ALL_REGION:
        return [ALL_REGION] + sorted(load_meta()["districts"])
    talukas = {
        f["properties"]["taluka"]
        for f in load_talukas_geojson()["features"]
        if f["properties"].get("current_district") == loaded_region
    }
    return ["Whole district"] + sorted(talukas)


def _resolve_area(loaded_region: str, choice: str) -> Tuple[str, str]:
    """Turn the Area choice into (area type, area id) for `compute_all_area_series`."""
    if loaded_region == ALL_REGION:
        return ("state", ALL_REGION) if choice == ALL_REGION else ("district", choice)
    if choice == "Whole district":
        return "district", loaded_region
    match = [
        f for f in load_talukas_geojson()["features"]
        if f["properties"].get("current_district") == loaded_region and f["properties"].get("taluka") == choice
    ]
    return "taluka", match[0]["properties"]["taluka_id"] if match else choice


def _forecast_figure(dates: list, pred: np.ndarray, actual: np.ndarray, variable: str, selected_date: date) -> go.Figure:
    """Build the forecast-vs-actual chart: bars and a line for rain, two lines for temperature."""
    var_label, unit = VARIABLES[variable]
    fig = go.Figure()
    if variable == "rain":
        fig.add_trace(go.Bar(
            x=dates,
            y=actual,
            name="Actual",
            marker_color="#2b5c8f",
            opacity=0.75,
            hovertemplate="%{x|%Y-%m-%d}<br>Actual: %{y:.1f} " + unit + "<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=dates,
            y=pred,
            name="Predicted",
            mode="lines+markers",
            line=dict(color="#e6550d", width=2.5),
            marker=dict(size=4),
            hovertemplate="%{x|%Y-%m-%d}<br>Predicted: %{y:.1f} " + unit + "<extra></extra>",
        ))
    else:
        accent_col = "#d95f02" if variable == "tmax" else "#3182bd"
        fig.add_trace(go.Scatter(
            x=dates,
            y=pred,
            name="Predicted",
            mode="lines",
            line=dict(color=accent_col, width=2.5, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>Predicted: %{y:.1f} " + unit + "<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=dates,
            y=actual,
            name="Actual",
            mode="lines",
            line=dict(color="#1f2937", width=2.5),
            hovertemplate="%{x|%Y-%m-%d}<br>Actual: %{y:.1f} " + unit + "<extra></extra>",
        ))
    fig.add_vline(x=selected_date, line_width=1.5, line_dash="dot", line_color="#4b5563")
    fig.update_layout(
        height=CHART_HEIGHTS["forecast"],
        margin=dict(l=45, r=20, t=25, b=35),
        xaxis_title="Date",
        yaxis_title=f"{var_label} ({unit})",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        template="plotly_white",
    )
    return fig


def _render_summary(dates: list, pred: np.ndarray, actual: np.ndarray, variable: str, area_name: str) -> None:
    """Write the plain-language summary under the chart: average miss, rain totals and the biggest miss."""
    unit = VARIABLES[variable][1]
    is_rain = variable == "rain"
    diffs = np.abs(pred - actual)
    mae = float(np.mean(diffs))
    miss = f"{round(mae)}" if is_rain else f"{mae:.1f}"
    st.write(f"Across these {len(dates)} days the forecast was off by about {miss} {unit} on average for {area_name}.")

    if is_rain:
        st.write(f"Total rain over the period: {round(float(np.sum(pred)))} mm predicted, {round(float(np.sum(actual)))} mm actual.")

    worst = int(np.argmax(diffs))
    if is_rain:
        st.write(f"Biggest miss: {dates[worst]:%Y-%m-%d}, predicted {round(pred[worst])} mm, actual {round(actual[worst])} mm.")
    else:
        st.write(f"Biggest miss: {dates[worst]:%Y-%m-%d}, predicted {pred[worst]:.1f} {unit}, actual {actual[worst]:.1f} {unit}.")


@st.fragment
def render_forecast_vs_actual_chart(
    selected_date: date,
    variable: str,
    loaded_region: str,
    apply_rain_scale: bool,
) -> None:
    """Render the interactive Plotly time-series comparison chart and summary text."""
    with card("forecast_chart"):
        st.subheader("Forecast vs actual over time")
        col_area, col_window = st.columns([0.6, 0.4])
        with col_area:
            choice = st.selectbox(
                "Area",
                options=_area_options(loaded_region),
                index=0,
                key="chart_area_select",
                help="The area the chart covers. Values are averaged over the whole area.",
            )
        with col_window:
            window_days = st.selectbox(
                "Window",
                options=[30, 90],
                format_func=lambda w: f"{w} days",
                index=0,
                key="chart_window_select",
                help="How many days to show, ending on the selected date.",
            )

        area_type, area_id = _resolve_area(loaded_region, choice)
        # The spinner sits in the chart's reserved space, so the page does not shift
        slot = chart_slot("forecast")
        with slot, st.spinner("Loading chart data..."):
            series_data = compute_all_area_series(
                area_type=area_type,
                area_id=str(area_id),
                variable=variable,
                apply_rain_scale=apply_rain_scale,
            )

        end_idx = (selected_date - FIRST_DATE).days
        start_idx = max(0, end_idx - window_days + 1)
        dates = [FIRST_DATE + timedelta(days=i) for i in range(start_idx, end_idx + 1)]
        pred = series_data["predicted"][start_idx : end_idx + 1]
        actual = series_data["actual"][start_idx : end_idx + 1]

        with slot:
            show_plotly(_forecast_figure(dates, pred, actual, variable, selected_date))

        area_name = loaded_region.title() if choice == "Whole district" else series_data["area_name"]
        _render_summary(dates, pred, actual, variable, area_name)
        if series_data["is_small_or_fallback"]:
            st.caption("This area is smaller than one forecast cell, so its numbers are shared with neighbouring areas.")
