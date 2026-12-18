"""UI view component for the What-If Simulator tab.

Reads bundle data files indirectly via `whatif_logic`, `whatif_map`, and `data_loader`.
Provides `render_whatif_view()`.
Called by `app.py`.
"""

# ---- Imports ----
from datetime import date
from typing import Any, Dict, Tuple

import streamlit as st
from streamlit_folium import st_folium

from dashboard.common.data_loader import load_geojson, load_live_forecast_bundle
from dashboard.common.district_logic import VARIABLES, index_to_date
from dashboard.common.region_picker import ALL_REGION
from dashboard.common.styles import MAP_HEIGHT, card, map_slot
from dashboard.whatif_tab.whatif_logic import format_sentence, run_whatif_scenario
from dashboard.whatif_tab.whatif_map import build_whatif_folium_map


# ---- Constants ----
SUMMARY_VARIABLES = tuple(VARIABLES)
SCENARIO_VARIABLES = {
    "Yesterday's high temperature": "tmax",
    "Yesterday's low temperature": "tmin",
    "Yesterday's rainfall": "rain",
}
TEMP_AMOUNTS = [2.0, 1.0, -1.0, -2.0]  # °C
RAIN_AMOUNTS = [10.0, 5.0, -5.0, -10.0]  # mm
SUMMARY_HELP = {
    "tmax": "Forecast highest temperature with the changed past weather. The small number is the change from the normal forecast.",
    "tmin": "Forecast lowest temperature with the changed past weather. The small number is the change from the normal forecast.",
    "rain": "Forecast rain with the changed past weather. The small number is the change from the normal forecast.",
}


def _resolve_display_date(sample_index: int) -> date:
    """Return calendar date for either historical archive indices or live forecast (-1/-2)."""
    if sample_index < 0:
        live_res = load_live_forecast_bundle()
        horizon = {(-3): "today", (-1): "tomorrow", (-2): "day_after_tomorrow"}[sample_index]
        return date.fromisoformat(str(live_res[horizon]["date"]))
    return index_to_date(sample_index)


# ---- Rendering ----
def render_scenario_summary(result: Dict[str, Any], region: str, sample_index: int) -> None:
    """Show the scenario forecast for the region, with its change from the normal forecast."""
    if region == ALL_REGION:
        source = result["cells"]
        base = {v: float(source[f"base_{v}"].mean()) for v in SUMMARY_VARIABLES}
        scen = {v: float(source[f"scen_{v}"].mean()) for v in SUMMARY_VARIABLES}
    else:
        row = result["district_df"].set_index("district").loc[region]
        base = {v: float(row[f"base_{v}"]) for v in SUMMARY_VARIABLES}
        scen = {v: float(row[f"scen_{v}"]) for v in SUMMARY_VARIABLES}

    for column, var in zip(st.columns(len(SUMMARY_VARIABLES)), SUMMARY_VARIABLES):
        label, unit = VARIABLES[var]
        column.metric(
            label,
            f"{scen[var]:.1f} {unit}",
            delta=f"{scen[var] - base[var]:+.1f} {unit}",
            delta_color="off",
            help=SUMMARY_HELP[var],
        )
    display_dt = _resolve_display_date(sample_index)
    st.caption(f"Scenario forecast for {region.title()} on {display_dt:%d %B %Y}.")


def _scenario_controls() -> Tuple[str, float, str]:
    """Draw the scenario controls and return (variable changed, amount, scope)."""
    what_changes = st.radio(
        "What changes?",
        options=list(SCENARIO_VARIABLES),
        key="whatif_what_changes",
        help="The past weather to alter before the forecast is run again.",
    )
    scenario_var = SCENARIO_VARIABLES[what_changes]
    if scenario_var in ["tmax", "tmin"]:
        amount = st.selectbox(
            "Amount",
            options=TEMP_AMOUNTS,
            index=0,  # default +2 °C
            format_func=lambda x: f"{x:+.0f} °C",
            key="whatif_temp_amount_select",
            help="How much to raise (+) or lower (-) that temperature everywhere on land.",
        )
    else:
        amount = st.selectbox(
            "Amount",
            options=RAIN_AMOUNTS,
            index=1,  # default +5 mm
            format_func=lambda x: f"{x:+.0f} mm",
            key="whatif_rain_amount_select",
            help="How much rain to add (+) or take away (-) everywhere on land. Rain never goes below zero.",
        )
    scope = st.radio(
        "Applies to",
        options=["Yesterday only", "The last 7 days"],
        index=0,
        key="whatif_scope",
        help="Change only the day before the forecast, or all seven days it looks back on.",
    )
    return scenario_var, amount, scope


def _render_map(result: Dict[str, Any], geojson: Dict[str, Any], viewing_variable: str) -> None:
    """Draw the map of how the scenario changed the forecast."""
    with st.spinner("Drawing map..."):
        m = build_whatif_folium_map(
            scenario_result=result,
            districts_geojson=geojson,
            variable=viewing_variable,
            selected_district=st.session_state.whatif_loaded_district,
            show_cells=st.session_state.whatif_show_cells,
        )
    st_folium(m, width="stretch", height=MAP_HEIGHT, key="whatif_main_map", returned_objects=[])


@st.fragment
def _render_map_and_panel(sample_index: int, viewing_variable: str, apply_rain_scale: bool, geojson: Dict[str, Any]) -> None:
    """Summary on top, the map on the left and the scenario panel on the right; changes apply at once."""
    summary_slot = st.container()
    map_col, right_col = st.columns([0.75, 0.25])
    with map_col:
        whatif_slot = map_slot("whatif")  # reserved first so the spinner below shows inside it

    with right_col:
        with card("scenario"):
            st.subheader("Scenario")
            scenario_var, amount, scope = _scenario_controls()
            with whatif_slot, st.spinner("Running scenario..."):
                result = run_whatif_scenario(
                    day_idx=sample_index,
                    scenario_var=scenario_var,
                    amount=amount,
                    scope=scope,
                    apply_rain_scale=apply_rain_scale,
                )
            sentence = format_sentence(
                scenario_var=scenario_var,
                amount=amount,
                scope=scope,
                statewide_delta=result["statewide_delta"][scenario_var],
            )
            st.markdown(f"*{sentence}*")
            with summary_slot:
                render_scenario_summary(result, st.session_state.whatif_loaded_district, sample_index)
            with st.popover("Help"):
                st.write("This shows how the forecast reacts to a different yesterday. It is not a prediction of real weather.")

    with map_col:
        with whatif_slot:
            _render_map(result, geojson, viewing_variable)


def render_whatif_view(sample_index: int, viewing_variable: str, apply_rain_scale: bool) -> None:
    """Render the What-If tab: a scenario forecast summary, the change map and the scenario controls."""
    _render_map_and_panel(sample_index, viewing_variable, apply_rain_scale, load_geojson())
