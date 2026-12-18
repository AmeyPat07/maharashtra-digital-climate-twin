"""The rain bias-correction toggle shared by the sidebar and the Extreme Events controls.

Reads no bundle data files directly.
Provides `render_rain_toggle()`.
Called by `sidebar.py` and `extremes_view.py`.
"""

# ---- Imports ----
import streamlit as st

from dashboard.common.data_loader import load_rain_scale_k
from dashboard.common.help_text import RAIN_SCALE_HELP


# ---- Rendering ----
def render_rain_toggle() -> bool:
    """Show the toggle, remember the choice for every tab, and return it."""
    apply_rain_scale = st.toggle(
        f"Bias-correct rain (x{load_rain_scale_k():.3f})",
        value=st.session_state.rain_bias_corrected,
        key="sidebar_rain_scale",
        help=RAIN_SCALE_HELP,
    )
    st.session_state.rain_bias_corrected = apply_rain_scale
    return apply_rain_scale
