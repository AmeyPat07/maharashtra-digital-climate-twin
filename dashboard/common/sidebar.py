"""The sidebar shared by all tabs: title, date, variable, rain correction and region.

Reads no bundle data files directly.
Provides `SidebarChoices` and `render_sidebar()`.
Called by `app.py`.
"""

# ---- Imports ----
from dataclasses import dataclass
from datetime import date
from typing import Tuple

import streamlit as st

from dashboard.common.district_logic import FIRST_DATE, LAST_DATE, VARIABLES, date_to_index
from dashboard.common.rain_toggle import render_rain_toggle
from dashboard.common.region_picker import render_advanced_options, render_region_picker
from dashboard.common.styles import card
from dashboard.results_tab.results_view import render_results_controls

# ---- Constants ----
DEFAULT_DATE = date(2025, 5, 21)
DEFAULT_VARIABLE = "tmax"
TITLE_HTML = "<h1 style='font-size: 1.45em; font-weight: 900; color: var(--ink); line-height: 1.15; margin: -34px 0 18px 0; padding: 0;'>Maharashtra Climate Twin</h1>"
# Session-state keys per tab: (loaded region, show cells, form key). Extreme Events draws its own region box.
REGION_STATE_KEYS = {
    "map": ("loaded_district", "show_model_cells", "region_form"),
    "whatif": ("whatif_loaded_district", "whatif_show_cells", "whatif_region_sidebar_form"),
}


@dataclass
class SidebarChoices:
    """What the user picked in the sidebar."""

    selected_date: date
    sample_index: int
    variable: str
    apply_rain_scale: bool


# ---- Rendering ----
def _init_state() -> None:
    """Give every sidebar choice a starting value on the first run of a session."""
    st.session_state.setdefault("app_selected_date", DEFAULT_DATE)
    st.session_state.setdefault("app_selected_variable", DEFAULT_VARIABLE)
    st.session_state.setdefault("rain_bias_corrected", True)


def _render_date_card() -> Tuple[date, int]:
    """Date picker supporting both Historical Archive and Live 48h Forecast."""
    from datetime import datetime
    from dashboard.common.data_loader import load_live_forecast_bundle

    with card("date"):
        forecast_mode = st.radio(
            "Data source",
            options=["Historical Archive", "Live Forecast (Today / Tomorrow / Day After)"],
            index=1 if st.session_state.get("is_live_mode", False) else 0,
            key="sidebar_forecast_mode",
        )
        is_live = forecast_mode.startswith("Live")
        st.session_state.is_live_mode = is_live

        if not is_live:
            selected_date = st.date_input(
                "Prediction date",
                value=st.session_state.app_selected_date,
                min_value=FIRST_DATE,
                max_value=LAST_DATE,
                key="sidebar_date_input",
                help="The day the forecast is for. It is made using the seven days before it.",
            )
            st.session_state.app_selected_date = selected_date
            st.info(f"**{selected_date:%d %B %Y}**")
            return selected_date, date_to_index(selected_date)

        # Live Weather & Forecast Mode (-3 = Today, -1 = Tomorrow, -2 = Day After Tomorrow)
        live_res = load_live_forecast_bundle()
        horizon = st.radio(
            "Live period",
            options=["today", "tomorrow", "day_after_tomorrow"],
            format_func=lambda k: (
                f"Today · Live Observed ({live_res['today']['date']})"
                if k == "today"
                else f"Tomorrow · AI Forecast ({live_res['tomorrow']['date']})"
                if k == "tomorrow"
                else f"Day After Tomorrow · AI Forecast ({live_res['day_after_tomorrow']['date']})"
            ),
            key="sidebar_live_horizon",
        )
        chosen = live_res[horizon]
        live_date = datetime.strptime(chosen["date"], "%Y-%m-%d").date()
        st.info(f"**LIVE: {live_date:%d %B %Y}** (Base UTC: {live_res['base_date_utc']})")
        return live_date, {"today": -3, "tomorrow": -1, "day_after_tomorrow": -2}[horizon]


def _render_variable_card(mode: str) -> Tuple[str, bool]:
    """Variable choice, plus the rain toggle when it applies. Returns (variable, apply_rain_scale)."""
    with card("variable"):
        current = st.session_state.app_selected_variable
        variable = st.radio(
            "View variable" if mode == "whatif" else "Variable",
            options=list(VARIABLES),
            index=list(VARIABLES).index(current) if current in VARIABLES else 0,
            format_func=lambda v: f"{VARIABLES[v][0]} ({VARIABLES[v][1]})",
            key="sidebar_variable_radio",
            help="What the map shows: the day's highest temperature, its lowest temperature, or its total rain.",
        )
        st.session_state.app_selected_variable = variable
        if mode == "whatif" or variable == "rain":
            return variable, render_rain_toggle()
        return variable, st.session_state.rain_bias_corrected


def render_sidebar(mode: str) -> SidebarChoices:
    """Draw the sidebar for the current tab and return the shared choices."""
    _init_state()
    with st.sidebar:
        st.markdown(TITLE_HTML, unsafe_allow_html=True)

        if mode not in ["extreme", "results"]:
            selected_date, sample_index = _render_date_card()
            variable, apply_rain_scale = _render_variable_card(mode)
        else:
            selected_date = st.session_state.app_selected_date
            sample_index = date_to_index(selected_date)
            variable = st.session_state.app_selected_variable
            apply_rain_scale = st.session_state.rain_bias_corrected
            if mode == "results":
                render_results_controls()

        if mode in REGION_STATE_KEYS:
            loaded_key, cells_key, form_key = REGION_STATE_KEYS[mode]
            render_region_picker(loaded_key, form_key)
            render_advanced_options(loaded_key, cells_key)

    return SidebarChoices(selected_date, sample_index, variable, apply_rain_scale)
