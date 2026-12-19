"""Main Streamlit application entry point for the Maharashtra Digital Climate Twin.

Coordinates global layout, custom styling injection, persistent sidebar controls,
mode navigation, cache warm-up, and tab view routing (Map View, What-If Simulator,
Extreme Events, Results & Models).
"""

# ---- Imports ----
import os
import zipfile
import requests
import shutil
import streamlit as st

# ---- Page config (Must be the first Streamlit command) ----
st.set_page_config(
    page_title="Maharashtra Digital Climate Twin",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BUNDLE_DIR = "ui_ready_bundle"
BUNDLE_URL = "https://github.com/AmeyPat07/maharashtra-digital-climate-twin/releases/download/v1.0.0/ui_ready_bundle.zip"

def prepare_bundle():
    target_file = os.path.join(BUNDLE_DIR, "clim.npz")
    if os.path.exists(target_file):
        return True, ""

    if os.path.exists(BUNDLE_DIR):
        shutil.rmtree(BUNDLE_DIR)

    try:
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(BUNDLE_URL, headers=headers)
        response.raise_for_status()

        with open("bundle.zip", "wb") as f:
            f.write(response.content)

        with zipfile.ZipFile("bundle.zip") as z:
            z.extractall(".")

        if os.path.exists("bundle.zip"):
            os.remove("bundle.zip")

        if os.path.exists(target_file):
            return True, ""

        # Fallback if it extracted into root instead of the folder
        if os.path.exists("clim.npz"):
            os.makedirs(BUNDLE_DIR, exist_ok=True)
            for item in ["data", "clim.npz", "model.pt", "model_defs.py", "stats.json"]:
                if os.path.exists(item):
                    shutil.move(item, os.path.join(BUNDLE_DIR, item))
            return True, ""

        return False, f"clim.npz not found at {target_file} after direct extraction."
    except Exception as e:
        return False, str(e)

is_ready, error_msg = prepare_bundle()
if not is_ready:
    st.error(f"Data bundle download failed: {error_msg}")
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
# Already set at the top of the file
# st.set_page_config(...)


# ---- Rendering ----
def render_mode_switcher() -> None:
    """Row of buttons for choosing the tab; the current tab is drawn as the primary button."""
    # Move the container inside a column to see if it helps with the "invisible wall"
    st.write('<div class="mode-switcher-anchor"></div>', unsafe_allow_html=True)
    with st.container(key="mode_switcher"):
        cols = st.columns(len(MODES))
        for i, (key, label) in enumerate(MODES.items()):
            with cols[i]:
                if st.button(label, type="primary" if st.session_state.mode == key else "secondary", use_container_width=True, key=f"mode_{key}_{st.session_state.mode}"):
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
