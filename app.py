"""Main Streamlit application entry point for the Maharashtra Digital Climate Twin.

Coordinates global layout, custom styling injection, persistent sidebar controls,
mode navigation, cache warm-up, and tab view routing (Map View, What-If Simulator,
Extreme Events, Results & Models).
"""

# ---- Imports ----
import os
import zipfile
import urllib.request
import shutil
import streamlit as st

BUNDLE_DIR = "ui_ready_bundle"
BUNDLE_URL = "https://github.com/AmeyPat07/maharashtra-digital-climate-twin/releases/download/v1.0.0/ui_ready_bundle.zip"

def prepare_bundle():
    if os.path.exists(os.path.join(BUNDLE_DIR, "clim.npz")):
        return True

    if os.path.exists(BUNDLE_DIR):
        shutil.rmtree(BUNDLE_DIR)

    try:
        urllib.request.urlretrieve(BUNDLE_URL, "bundle.zip")
        with zipfile.ZipFile("bundle.zip") as z:
            z.extractall(".")

        # Rename if the zip contained a different top-level folder
        if not os.path.exists(BUNDLE_DIR):
            for item in os.listdir("."):
                if item.startswith("ui_ready_bundle") and os.path.isdir(item):
                    os.rename(item, BUNDLE_DIR)
                    break

        if os.path.exists("bundle.zip"):
            os.remove("bundle.zip")
        return os.path.exists(os.path.join(BUNDLE_DIR, "clim.npz"))
    except Exception as e:
        print(f"Error: {e}")
        return False

if not prepare_bundle():
    st.error("Data bundle missing or download failed. Please check GitHub Release v1.0.0 for ui_ready_bundle.zip")
    st.stop()

from dashboard.common.intro import mark_app_ready, show_intro_once
from dashboard.common.sidebar import SidebarChoices, render_sidebar
from dashboard.common.styles import inject_custom_css

# ---- Constants ----
MODES = {
    "map": "Map View",
    "whatif": "What-If Scenario",
    "extreme": "Extreme Events",
    "results": "Results & Models",
}

# ---- Page config ----
st.set_page_config(
    page_title="Maharashtra Digital Climate Twin",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---- Rendering ----
def render_mode_switcher() -> None:
    """Row of buttons for choosing the tab; the current tab is drawn as the primary button."""
    for column, (key, label) in zip(st.columns(len(MODES)), MODES.items()):
        with column:
            if st.button(label, type="primary" if st.session_state.mode == key else "secondary", width="stretch"):
                st.session_state.mode = key
                st.rerun()


def render_tab(mode: str, choices: SidebarChoices) -> None:
    """Draw the chosen tab. Each tab is imported here so only the one in use is loaded."""
    if mode == "map":
        from dashboard.map_tab.map_page import render_map_view
        render_map_view(choices.selected_date, choices.sample_index, choices.variable, choices.apply_rain_scale)
    elif mode == "whatif":
        from dashboard.whatif_tab.whatif_view import render_whatif_view
        render_whatif_view(
            sample_index=choices.sample_index,
            viewing_variable=choices.variable,
            apply_rain_scale=choices.apply_rain_scale,
        )
    elif mode == "extreme":
        from dashboard.extremes_tab.extremes_view import render_extreme_events_tab
        render_extreme_events_tab(apply_rain_scale=choices.apply_rain_scale)
    elif mode == "results":
        from dashboard.results_tab.results_view import render_results_tab
        render_results_tab(
            view=st.session_state.get("results_view_select", "Scores"),
            period=st.session_state.get("results_period_select", "2022-2025 test period"),
            measure=st.session_state.get("results_measure_select", "Average miss (MAE)"),
            variable=st.session_state.get("results_var_radio", "Max temp"),
        )


inject_custom_css()
st.session_state.setdefault("mode", "map")
show_intro_once()
render_mode_switcher()
render_tab(st.session_state.mode, render_sidebar(st.session_state.mode))
mark_app_ready()
