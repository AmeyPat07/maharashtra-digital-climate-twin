"""The Map View tab: forecast summary, map, forecast-vs-actual chart and the explanation dialog.

Reads bundle data files indirectly via `data_loader`, `district_logic`, `map_view` and `chart_view`.
Provides `render_map_view()`.
Called by `app.py`.
"""

# ---- Imports ----
from datetime import date

import streamlit as st
from streamlit_folium import st_folium

from dashboard.common.data_loader import (
    load_cell_district_overlap,
    load_cell_taluka_overlap,
    load_cells_v3_geojson,
    load_edge_fill_geojson,
    load_geojson,
    load_mask_v3,
    load_talukas_geojson,
)
from dashboard.common.district_logic import district_summary
from dashboard.common.styles import MAP_HEIGHT, map_slot
from dashboard.map_tab.chart_view import render_forecast_vs_actual_chart
from dashboard.map_tab.explain_text import render_explain_dialog
from dashboard.map_tab.map_view import build_folium_map
from dashboard.map_tab.summary_view import render_summary_metrics


# ---- Rendering ----
def _warm_up_map_data() -> None:
    """Load every file the map needs once per session, so the first map draws without delay."""
    if st.session_state.get("map_warmed_up", False):
        return
    with st.spinner("Preparing map..."):
        for loader in (
            load_geojson,
            load_cells_v3_geojson,
            load_edge_fill_geojson,
            load_mask_v3,
            load_cell_district_overlap,
            load_talukas_geojson,
            load_cell_taluka_overlap,
        ):
            loader()
        st.session_state.map_warmed_up = True


@st.dialog("Why this forecast?", width="large")
def _show_explain_dialog(selected_date: date, variable: str, apply_rain_scale: bool) -> None:
    """Pop-up that explains which inputs the forecast leaned on."""
    with st.spinner("Analyzing forecast..."):
        render_explain_dialog(
            date_val=selected_date,
            variable=variable,
            region=st.session_state.loaded_district,
            apply_rain_scale=apply_rain_scale,
        )


# Own fragment, so opening the explanation does not rebuild the map
@st.fragment
def _render_explain_button(selected_date: date, variable: str, apply_rain_scale: bool) -> None:
    """Button that opens the explanation dialog."""
    if st.button(
        "Explain this forecast",
        width="stretch",
        help="See which of the past week's conditions influenced this forecast most.",
    ):
        _show_explain_dialog(selected_date, variable, apply_rain_scale)


@st.fragment
def _render_map_and_chart(summary, cells, selected_date: date, sample_index: int, variable: str, apply_rain_scale: bool) -> None:
    """The map, the forecast-vs-actual chart and the folded-away detail."""
    with map_slot("main"):
        with st.spinner("Drawing map..."):
            m = build_folium_map(
                summary_df=summary,
                districts_geojson=load_geojson(),
                variable=variable,
                cells_df=cells,
                selected_district=st.session_state.loaded_district,
                scale_mode="Fit to selection",
                show_cells=st.session_state.show_model_cells,
                day_idx=sample_index,
                apply_rain_scale=apply_rain_scale,
            )
        # returned_objects=[] stops map clicks from triggering a rerun
        st_folium(m, width="stretch", height=MAP_HEIGHT, key="main_map", returned_objects=[])

    try:
        render_forecast_vs_actual_chart(
            selected_date=selected_date,
            variable=variable,
            loaded_region=st.session_state.loaded_district,
            apply_rain_scale=apply_rain_scale,
        )
    except Exception as e:
        st.exception(e)

    with st.expander("More detail"):
        _render_explain_button(selected_date, variable, apply_rain_scale)


def render_map_view(selected_date: date, sample_index: int, variable: str, apply_rain_scale: bool) -> None:
    """Render the Map View tab for the chosen day (historical or live 48h) and variable."""
    _warm_up_map_data()
    summary, cells = district_summary(sample_index, apply_rain_scale=apply_rain_scale)
    if summary.empty:
        st.error("No valid land grid cells for this date.")
        st.stop()

    if sample_index < 0:
        region = st.session_state.loaded_district
        df_sub = summary if region == "All Maharashtra" else summary[summary["district"] == region]
        horizon_map = {-3: "Today (Live Observed)", -1: "Tomorrow (AI Forecast)", -2: "Day After Tomorrow (AI Forecast)"}
        horizon_label = horizon_map.get(sample_index, "Live Weather")
        c1, c2, c3 = st.columns(3)
        c1.metric(f"{horizon_label} · Max Temp", f"{df_sub['tmax'].mean():.1f} °C")
        c2.metric(f"{horizon_label} · Min Temp", f"{df_sub['tmin'].mean():.1f} °C")
        c3.metric(f"{horizon_label} · Rainfall", f"{df_sub['rain'].mean():.1f} mm")

        with map_slot("main"):
            with st.spinner("Drawing live map..."):
                m = build_folium_map(
                    summary_df=summary,
                    districts_geojson=load_geojson(),
                    variable=variable,
                    cells_df=cells,
                    selected_district=region,
                    scale_mode="Fit to selection",
                    show_cells=st.session_state.show_model_cells,
                    day_idx=sample_index,
                    apply_rain_scale=apply_rain_scale,
                )
            st_folium(m, width="stretch", height=MAP_HEIGHT, key="main_map", returned_objects=[])
        return

    render_summary_metrics(selected_date, st.session_state.loaded_district, apply_rain_scale)
    _render_map_and_chart(summary, cells, selected_date, sample_index, variable, apply_rain_scale)
