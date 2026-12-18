"""Sidebar region controls shared by the Map View, What-If and Extreme Events tabs.

Reads bundle data files indirectly via `data_loader`.
Provides `ALL_REGION`, `region_options()`, `render_region_picker()` and `render_advanced_options()`.
Called by `app.py` and `extremes_view.py`.
"""

# ---- Imports ----
from typing import List

import streamlit as st

from dashboard.common.styles import card

from dashboard.common.data_loader import load_geojson

# ---- Constants ----
ALL_REGION = "All Maharashtra"
REGION_HELP = "Choose the whole state or one district, then press Load."
CELLS_HELP = "Show the individual grid squares (about 11 km wide) that the forecast is made on."


# ---- Rendering ----
def region_options() -> List[str]:
    """Return 'All Maharashtra' followed by every district name."""
    districts = sorted({f["properties"]["district"] for f in load_geojson()["features"]})
    return [ALL_REGION] + districts


def render_region_picker(loaded_key: str, form_key: str) -> None:
    """Show the Region box; pressing Load stores the choice in session state under `loaded_key`."""
    if loaded_key not in st.session_state:
        st.session_state[loaded_key] = ALL_REGION
    options = region_options()
    with card("region"):
        with st.form(form_key, clear_on_submit=False):
            choice = st.selectbox(
                "Region",
                options=options,
                index=options.index(st.session_state[loaded_key]),
                help=REGION_HELP,
            )
            load_clicked = st.form_submit_button("Load", type="primary", width="stretch")
        if load_clicked and st.session_state[loaded_key] != choice:
            with st.spinner("Loading map..."):
                st.session_state[loaded_key] = choice


def render_advanced_options(loaded_key: str, cells_key: str) -> None:
    """Show the collapsed Advanced box holding the model-cells toggle (district view only)."""
    if cells_key not in st.session_state:
        st.session_state[cells_key] = False
    with st.expander("Advanced"):
        if st.session_state[loaded_key] != ALL_REGION:
            st.session_state[cells_key] = st.toggle(
                "Show model cells",
                value=st.session_state[cells_key],
                help=CELLS_HELP,
            )
        else:
            st.session_state[cells_key] = False
            st.caption("Pick a district to show the model cells.")
