"""The Cozy look (leaf green on warm cream) as plain constants for the page, maps and charts.

Reads no bundle data files.
Provides `COLOURS`, `MAP_COLOURS`, `map_theme()`, `style_figure()` and `show_plotly()`.
Called by `styles.py`, the map builders and the chart views.
"""

# ---- Imports ----
from typing import Any, Dict

import plotly.graph_objects as go
import streamlit as st

# ---- Constants ----
# Page colours become CSS variables (see styles.py). "track" is the empty part of a bar.
COLOURS: Dict[str, Any] = {
    "bg": "#F7F2E3", "panel": "#EDE7D0", "card": "#FFFCF0", "ink": "#2F3B2A", "muted": "#5E6B53",
    "line": "rgba(76, 140, 74, 0.45)", "accent": "#3F7A3D", "on_accent": "#FFFCF0",
    "input": "#FFFCF0", "info_bg": "#E4EFD1", "info_ink": "#2F5B2D", "track": "#DDE5C8",
    "input_radius": "14px", "radius": "999px", "card_radius": "18px", "map_radius": "22px",
    "shadow": "0 4px 14px rgba(76,140,74,0.16)",
    "btn_line": "#3F7A3D", "ring": "rgba(76, 140, 74, 0.25)",
    "btn_face": "#43813F", "btn_edge": "#2A5A28", "focus": "#A8590A",
}
# Colours for chart series that do not set their own
CHART_COLORWAY = ["#3F7A3D", "#D98E2B", "#3B7FA6", "#C4573F", "#8A6BB0"]
PLOTLY_TEMPLATE = "plotly_white"
ORANGE_HEAT = "#d95f02"  # top of the calendar heat scale

# Map colours. "mask" hides the tiles outside the chosen area; "css" recolours the free map tiles.
MAP_COLOURS: Dict[str, str] = {
    "mask": "#F7F2E3", "label_strong": "#2F3B2A", "label": "#2F3B2A",
    "halo": "#FFFCF0", "legend_bg": "#FFFCF0", "legend_ink": "#2F3B2A",
    "css": (
        ".leaflet-tile-pane { filter: sepia(0.45) saturate(0.75) hue-rotate(35deg) brightness(1.02); }"
        " .leaflet-container, html, body { background: #F7F2E3; }"
        " .leaflet-control-attribution { background: rgba(255, 252, 240, 0.9) !important; color: #2F3B2A !important; }"
        " .leaflet-control-attribution a { color: #2F5B2D !important; }"
    ),
}


# ---- Helpers ----
def map_theme() -> Dict[str, str]:
    """Return the map colours."""
    return MAP_COLOURS


def style_figure(fig: go.Figure) -> go.Figure:
    """Recolour a chart in the Cozy colours."""
    colours = COLOURS
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=colours["card"],
        plot_bgcolor=colours["card"],
        font=dict(color=colours["ink"]),
        title_font_color=colours["ink"],
        legend_font_color=colours["ink"],
        colorway=CHART_COLORWAY,
        hoverlabel=dict(bgcolor=colours["card"], font_color=colours["ink"], bordercolor=colours["accent"]),
    )
    # The template's grey tick labels are too faint on the card
    fig.update_xaxes(tickfont_color=colours["ink"], title_font_color=colours["ink"])
    fig.update_yaxes(tickfont_color=colours["ink"], title_font_color=colours["ink"])
    fig.update_traces(colorscale=[[0, colours["track"]], [1, ORANGE_HEAT]], selector=dict(type="heatmap"))
    fig.update_traces(marker_color=colours["track"], selector=dict(name="No data"))
    return fig


def show_plotly(fig: go.Figure) -> None:
    """Show a chart in the Cozy colours without the Plotly toolbar."""
    st.plotly_chart(style_figure(fig), width="stretch", config={"displayModeBar": False})

