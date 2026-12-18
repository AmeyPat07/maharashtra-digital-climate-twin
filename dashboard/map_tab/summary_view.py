"""Answer-first summary for the Map View: the three forecast values for one place and day.

Reads bundle data files indirectly via `chart_view` and `data_loader`.
Provides `render_summary_metrics()`.
Called by `app.py`.
"""

# ---- Imports ----
from datetime import date

import streamlit as st

from dashboard.common.district_logic import VARIABLES, date_to_index
from dashboard.common.region_picker import ALL_REGION
from dashboard.map_tab.chart_view import compute_all_area_series

# ---- Constants ----
SUMMARY_VARIABLES = tuple(VARIABLES)
SUMMARY_HELP = {
    "tmax": "Forecast highest temperature of the day, averaged over the chosen area.",
    "tmin": "Forecast lowest temperature of the day, averaged over the chosen area.",
    "rain": "Forecast total rain for the day, averaged over the chosen area.",
}


# ---- Rendering ----
def render_summary_metrics(selected_date: date, region: str, apply_rain_scale: bool) -> None:
    """Show forecast max temp, min temp and rain for the region and date, with measured values below."""
    day_idx = date_to_index(selected_date)
    area_type, area_id = ("state", ALL_REGION) if region == ALL_REGION else ("district", region)
    forecasts, measured = {}, {}
    with st.spinner("Loading forecast..."):
        for var in SUMMARY_VARIABLES:
            series = compute_all_area_series(area_type, area_id, var, apply_rain_scale)
            forecasts[var] = float(series["predicted"][day_idx])
            measured[var] = float(series["actual"][day_idx])

    columns = st.columns(len(SUMMARY_VARIABLES))
    for column, var in zip(columns, SUMMARY_VARIABLES):
        label, unit = VARIABLES[var]
        column.metric(label, f"{forecasts[var]:.1f} {unit}", help=SUMMARY_HELP[var])

    measured_text = ", ".join(f"{measured[v]:.1f} {VARIABLES[v][1]}" for v in SUMMARY_VARIABLES)
    st.caption(f"Forecast for {region.title()} on {selected_date:%d %B %Y}. Measured: {measured_text} (max, min, rain).")
