"""Interactive Folium map view component for district and taluka spatial exploration.

Reads bundle data files:
- `ui_ready_bundle/maharashtra_districts.geojson`
- `ui_ready_bundle/data/talukas_assigned.geojson`
- `ui_ready_bundle/data/cells_v3.geojson`
- `ui_ready_bundle/data/forecast.npy`
- `ui_ready_bundle/data/actual.npy`
- `ui_ready_bundle/data/meta.json`
Provides `build_folium_map()`, `_build_legend_control()`, `get_fixed_colormap()`,
and constants `VARIABLE_LABELS`, `MH_BOUNDS`.
Called by `app.py`.
"""

# ---- Imports ----
import copy
from typing import Any, Dict, Optional

import branca.colormap as cm
from branca.element import MacroElement
import folium
from jinja2 import Template
import numpy as np
import pandas as pd
from shapely.geometry import shape

from dashboard.common.theme import map_theme
from dashboard.common.district_logic import (
    GRID_COLS,
    GRID_ROWS,
    SMALL_TALUKA_KM2,
    VARIABLE_INDEX,
    VARIABLES,
    compute_taluka_summary,
)
from dashboard.common.data_loader import (
    load_actual_data,
    load_cells_v3_geojson,
    load_forecast_data,
    load_live_forecast_bundle,
    load_rain_scale_k,
    load_talukas_geojson,
)
from dashboard.common.map_shapes import (
    add_cell_layer,
    add_click_highlight,
    add_district_labels,
    add_mask,
    add_taluka_labels,
    copy_features,
    get_state_outline,
    info_popup,
    new_base_map,
    outside_mask,
)
from dashboard.common.region_picker import ALL_REGION

# ---- Constants ----

VARIABLE_LABELS = VARIABLES  # kept under its old name for the other map modules

# Maharashtra bounding box [SW, NE]
MH_BOUNDS = [[15.3, 72.3], [22.2, 81.7]]
LEGEND_STOPS = 8  # colour stops in the legend gradient
LEGEND_BAR_WIDTH = 156  # pixels

# Fixed colormap bounds across all dates
FIXED_LIMITS = {
    "forecast": {
        "tmax": (20.0, 45.0),
        "tmin": (10.0, 32.0),
        "rain": (0.0, 100.0),
    },
    "actual": {
        "tmax": (20.0, 45.0),
        "tmin": (10.0, 32.0),
        "rain": (0.0, 100.0),
    },
    "error": {
        "tmax": (-6.0, 6.0),
        "tmin": (-6.0, 6.0),
        "rain": (-40.0, 40.0),
    },
    "skill_model": {
        "tmax": (0.4, 1.0),
        "tmin": (0.3, 0.9),
        "rain": (1.0, 6.0),
    },
    "skill_persistence": {
        "tmax": (0.4, 1.2),
        "tmin": (0.3, 1.0),
        "rain": (1.0, 8.0),
    },
}


def get_fixed_colormap(variable: str, display_mode: str, apply_rain_scale: bool = False) -> cm.ColorMap:
    """Return fixed linear or diverging colormap depending on variable and display mode."""
    vmin, vmax = FIXED_LIMITS.get(display_mode, FIXED_LIMITS["forecast"]).get(variable, (0.0, 1.0))
    if variable == "rain" and apply_rain_scale:
        rain_scale_k = load_rain_scale_k()
        vmax = vmax * rain_scale_k

    if display_mode == "error":
        return cm.LinearColormap(
            colors=["#0571b0", "#92c5de", "#f7f7f7", "#f4a582", "#ca0020"],
            vmin=vmin,
            vmax=vmax,
            index=[vmin, vmin / 2, 0.0, vmax / 2, vmax],
        )
    elif "skill" in display_mode:
        return cm.linear.Purples_09.scale(vmin, vmax)
    else:
        if variable == "tmax":
            return cm.linear.YlOrRd_09.scale(vmin, vmax)
        elif variable == "tmin":
            return cm.linear.PuBu_09.scale(vmin, vmax)
        else:  # rain
            return cm.linear.Blues_09.scale(vmin, vmax)


def _build_legend_control(colormap, label: str, unit: str):
    """Floating legend via pure Leaflet control."""
    vmin = colormap.vmin
    vmax = colormap.vmax
    stops = []
    for i in range(LEGEND_STOPS):
        val = vmin + (vmax - vmin) * i / (LEGEND_STOPS - 1)
        colour = colormap(val)
        pct = round(i / (LEGEND_STOPS - 1) * 100)
        stops.append(f"{colour} {pct}%")
    gradient = ", ".join(stops)

    bar_width = LEGEND_BAR_WIDTH
    mt = map_theme()
    legend_html = (
        f'<div style="'
        f'width:180px;box-sizing:border-box;'
        f'background:{mt["legend_bg"]};padding:8px;border-radius:6px;'
        f'box-shadow:0 1px 6px rgba(0,0,0,0.35);'
        f'font-family:sans-serif;">'
        f'<div style="font-size:12px;font-weight:700;color:{mt["legend_ink"]};'
        f'margin-bottom:5px;white-space:nowrap;">{label} ({unit})</div>'
        f'<div style="height:12px;width:{bar_width}px;'
        f'background:linear-gradient(to right,{gradient});'
        f'border-radius:3px;margin-bottom:3px;"></div>'
        f'<div style="display:flex;justify-content:space-between;'
        f'width:{bar_width}px;font-size:10px;color:{mt["legend_ink"]};white-space:nowrap;">'
        f'<span>{vmin:.1f}</span><span>{vmax:.1f}</span>'
        f'</div>'
        f'</div>'
    )
    legend_html_js = legend_html.replace("\\", "\\\\").replace("`", "\\`")

    element = MacroElement()
    element._template = Template("""
        {% macro script(this, kwargs) %}
        (function() {
            var legend = L.control({position: 'topright'});
            legend.onAdd = function(map) {
                var div = L.DomUtil.create('div', 'leaflet-legend-control');
                div.innerHTML = `""" + legend_html_js + """`;
                L.DomEvent.disableClickPropagation(div);
                L.DomEvent.disableScrollPropagation(div);
                return div;
            };
            legend.addTo({{ this._parent.get_name() }});
        })();
        {% endmacro %}
    """)
    return element


import streamlit as st

@st.cache_data(show_spinner=False)
def compute_grid_colors(
    day_idx: int,
    variable: str,
    apply_rain_scale: bool = False,
) -> Dict[str, Any]:
    """
    Vectorized computation of 67x91 predicted colors using numpy.
    Returns:
      {
        'color_grid': list of lists (67x91 strings),
        'fc_grid': 67x91 ndarray,
        'act_grid': 67x91 ndarray,
      }
    """
    if day_idx < 0:
        # Live forecast mode (-3 = Today, -1 = Tomorrow, -2 = Day After Tomorrow):
        # source the predicted grid from the live bundle instead of the archive,
        # whose negative indices would silently wrap to old historical days.
        live_res = load_live_forecast_bundle()
        horizon = "today" if day_idx == -3 else ("tomorrow" if day_idx == -1 else "day_after_tomorrow")
        pred = live_res[horizon]
        fc_full = np.array(pred[variable], dtype=float)
        act_full = np.full((GRID_ROWS, GRID_COLS), np.nan)  # no live actuals exist
    else:
        var_idx = VARIABLE_INDEX[variable]
        fc_full = np.array(load_forecast_data()[day_idx][var_idx], dtype=float)
        act_full = np.array(load_actual_data()[day_idx][var_idx], dtype=float)

    # Rain scale is a ResUNet debiasing factor for model predictions;
    # do not artificially multiply actual observed rain for Today (day_idx == -3).
    if variable == "rain" and apply_rain_scale and day_idx != -3:
        rain_scale_k = load_rain_scale_k()
        fc_full = np.clip(fc_full * rain_scale_k, 0, None)

    colormap = get_fixed_colormap(variable, "forecast", apply_rain_scale=apply_rain_scale)
    flat_vals = fc_full.ravel()

    colors_flat = [colormap(v) if not np.isnan(v) else "#cccccc" for v in flat_vals]
    color_grid = [colors_flat[r * GRID_COLS : (r + 1) * GRID_COLS] for r in range(GRID_ROWS)]

    return {
        "color_grid": color_grid,
        "fc_grid": fc_full,
        "act_grid": act_full,
    }


def _choose_colormap(variable: str, taluka_df: Optional[pd.DataFrame], selected_district: str, apply_rain_scale: bool):
    """Colour scale: fitted to the talukas in district view, a fixed per-variable scale for the whole state."""
    if selected_district == ALL_REGION or taluka_df is None or taluka_df.empty:
        return get_fixed_colormap(variable, "forecast", apply_rain_scale=apply_rain_scale)
    t_vals = taluka_df[variable].values
    vmin = float(np.nanmin(t_vals)) if len(t_vals) > 0 else 0.0
    vmax = float(np.nanmax(t_vals)) if len(t_vals) > 0 else 1.0
    if vmax - vmin <= 1e-4:
        vmax = vmin + 1.0
    if variable == "tmax":
        return cm.linear.YlOrRd_09.scale(vmin, vmax)
    if variable == "tmin":
        return cm.linear.PuBu_09.scale(vmin, vmax)
    return cm.linear.Blues_09.scale(vmin, vmax)


def _add_state_view(m: folium.Map, summary_df: pd.DataFrame, districts_geojson: Dict[str, Any], variable: str, colormap, unit: str) -> None:
    """Statewide view: 36 district polygons coloured by the predicted district mean."""
    state_bounds, outer_mask = get_state_outline()
    minx, miny, maxx, maxy = state_bounds
    # Padding keeps both the Konkan coast and the north fully visible
    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(15, 15))
    add_mask(m, outer_mask)

    lookup = {
        r["district"]: {"forecast": r[variable], "actual": r[f"actual_{variable}"]}
        for _, r in summary_df.iterrows()
    }
    features = copy_features(districts_geojson["features"])
    for feat in features:
        d_name = feat["properties"]["district"]
        d_data = lookup.get(d_name, {"forecast": 0.0, "actual": 0.0})
        val = d_data["forecast"]
        feat["properties"]["fillColor"] = colormap(val) if not np.isnan(val) else "#cccccc"
        feat["properties"]["name_html"] = f"<b>{d_name.title()}</b>"
        feat["properties"]["predicted_html"] = f"{d_data['forecast']:.1f} {unit}"
        feat["properties"]["actual_html"] = f"{d_data['actual']:.1f} {unit}"

    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        style_function=lambda x: {
            "fillColor": x["properties"].get("fillColor", "#cccccc"),
            "color": "#222222",
            "weight": 1.5,
            "fillOpacity": 0.85,
        },
        highlight_function=lambda x: {"weight": 3.0, "color": "#000000", "fillOpacity": 0.95},
        popup=info_popup(["name_html", "predicted_html", "actual_html"], ["District:", "Predicted:", "Actual:"]),
    ).add_to(m)
    add_district_labels(m)


def _add_model_cells(m: folium.Map, cells_df: pd.DataFrame, selected_district: str, variable: str, day_idx: int, apply_rain_scale: bool) -> None:
    """Draw the model's own grid cells under the talukas, coloured by the predicted value."""
    color_grid = compute_grid_colors(day_idx=day_idx, variable=variable, apply_rain_scale=apply_rain_scale)["color_grid"]
    d_cells = cells_df[cells_df["district"] == selected_district]
    valid_rc = set(zip(d_cells["row"], d_cells["col"]))
    cell_feats = []
    for feat in load_cells_v3_geojson()["features"]:
        r = feat["properties"]["row"]
        c = feat["properties"]["col"]
        if (r, c) in valid_rc:
            feat_copy = copy.deepcopy(feat)
            feat_copy["properties"]["fillColor"] = color_grid[r][c]
            cell_feats.append(feat_copy)
    if cell_feats:
        add_cell_layer(m, cell_feats)


def _add_district_view(
    m: folium.Map,
    districts_geojson: Dict[str, Any],
    selected_district: str,
    variable: str,
    colormap,
    unit: str,
    taluka_df: Optional[pd.DataFrame],
    cells_df: pd.DataFrame,
    show_cells: bool,
    day_idx: int,
    apply_rain_scale: bool,
) -> None:
    """District view: zoom to the district, hide everything else and draw its talukas."""
    target_feat = next(
        (f for f in districts_geojson["features"] if f["properties"]["district"] == selected_district),
        None,
    )
    if target_feat:
        dist_poly = shape(target_feat["geometry"]).buffer(0)
        bounds = dist_poly.bounds  # minx, miny, maxx, maxy
        m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]], padding=(10, 10))
        add_mask(m, outside_mask(dist_poly))

    if show_cells:
        _add_model_cells(m, cells_df, selected_district, variable, day_idx, apply_rain_scale)

    lookup = {}
    if taluka_df is not None:
        for _, r in taluka_df.iterrows():
            lookup[int(r["taluka_id"])] = {"forecast": r[variable], "actual": r[f"actual_{variable}"]}

    district_talukas = [
        copy.deepcopy(f) for f in load_talukas_geojson()["features"]
        if f["properties"].get("current_district") == selected_district
    ]
    for feat in district_talukas:
        t_name = feat["properties"].get("taluka", "Unknown")
        stats = lookup.get(feat["properties"].get("taluka_id"), {"forecast": 0.0, "actual": 0.0})
        fc_val = stats["forecast"]
        feat["properties"]["fillColor"] = colormap(fc_val) if not np.isnan(fc_val) else "#cccccc"
        feat["properties"]["taluka_html"] = f"<b>{t_name.title()}</b>"
        feat["properties"]["district_html"] = selected_district.title()
        feat["properties"]["predicted_html"] = f"{fc_val:.1f} {unit}"
        feat["properties"]["actual_html"] = f"{stats['actual']:.1f} {unit}"

    folium.GeoJson(
        {"type": "FeatureCollection", "features": district_talukas},
        style_function=lambda x: {
            "fillColor": x["properties"].get("fillColor", "#cccccc"),
            "color": "#111111",
            "weight": 2.0,
            "fillOpacity": 0.85,
        },
        highlight_function=lambda x: {"weight": 3.2, "color": "#000000", "fillOpacity": 0.95},
        popup=info_popup(["taluka_html", "district_html", "predicted_html", "actual_html"], ["Taluka:", "District:", "Predicted:", "Actual:"]),
    ).add_to(m)
    add_taluka_labels(m, district_talukas, SMALL_TALUKA_KM2)


def build_folium_map(
    summary_df: pd.DataFrame,
    districts_geojson: Dict[str, Any],
    variable: str,
    cells_df: pd.DataFrame,
    selected_district: str = "All Maharashtra",
    scale_mode: str = "Fit to selection",
    show_cells: bool = False,
    day_idx: int = 1236,
    apply_rain_scale: bool = False,
) -> folium.Map:
    """
    Build Folium Map designed around district -> taluka drill-down.
    - Map colours are always the PREDICTED values of the selected variable.
    - Statewide view (All Maharashtra): 36 district polygons coloured by predicted district mean.
    - District view: zooms to district, masks everything outside with opaque white polygon,
      draws only that district's talukas coloured by predicted taluka mean with thick outlines (weight 2).
    - Click cards: Name, Predicted, Actual.
    """
    base_label, unit = VARIABLE_LABELS[variable]
    taluka_df = None
    if selected_district != ALL_REGION:
        taluka_df = compute_taluka_summary(cells_df)
        taluka_df = taluka_df[taluka_df["district"] == selected_district]
    colormap = _choose_colormap(variable, taluka_df, selected_district, apply_rain_scale)

    m = new_base_map()
    if selected_district == ALL_REGION:
        _add_state_view(m, summary_df, districts_geojson, variable, colormap, unit)
    else:
        _add_district_view(m, districts_geojson, selected_district, variable, colormap, unit, taluka_df, cells_df, show_cells, day_idx, apply_rain_scale)
    add_click_highlight(m)
    _build_legend_control(colormap, f"Predicted {base_label}", unit).add_to(m)
    return m
