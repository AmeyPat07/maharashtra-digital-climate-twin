"""Folium interactive choropleth map for the Extreme Events tab.

Reads bundle data files:
- `ui_ready_bundle/data/talukas_assigned.geojson`
- `ui_ready_bundle/maharashtra_districts.geojson`
Provides `build_extremes_folium_map()`.
Called by `extremes_view.py`.
"""

# ---- Imports ----
from typing import Any, Dict

import branca.colormap as cm
import folium
from shapely.geometry import mapping, shape
from shapely.ops import unary_union

from dashboard.common.data_loader import load_talukas_geojson
from dashboard.common.district_logic import SMALL_TALUKA_KM2
from dashboard.common.map_shapes import (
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
from dashboard.common.theme import map_theme
from dashboard.map_tab.map_view import _build_legend_control


# ---- Constants ----
ZERO_FILL = "#e5e7eb"  # colour of every area when no event happened anywhere


# ---- Rendering ----
def _build_colormap(counts_dict: Dict[str, int]):
    """Yellow-to-red scale up to the largest count, or None when there were no events at all."""
    max_val = max(counts_dict.values()) if counts_dict else 0
    return None if max_val == 0 else cm.linear.YlOrRd_09.scale(0, max(1, max_val))


def _fill_colour(count: int, colormap) -> str:
    """Fill colour for an event count."""
    return ZERO_FILL if colormap is None else colormap(count)


def _add_state_view(m: folium.Map, counts_dict: Dict[str, int], districts_geojson: Dict[str, Any], colormap) -> None:
    """Statewide view: district polygons shaded by event days."""
    state_bounds, outer_mask = get_state_outline()
    minx, miny, maxx, maxy = state_bounds
    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(15, 15))
    add_mask(m, outer_mask, interactive=False)

    features = copy_features(districts_geojson["features"])
    for feat in features:
        d_name = feat["properties"]["district"]
        count = counts_dict.get(d_name, 0)
        feat["properties"]["fillColor"] = _fill_colour(count, colormap)
        feat["properties"]["name_html"] = f"<b>{d_name.title()}</b>"
        feat["properties"]["count_html"] = f"{count} days"

    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        style_function=lambda x: {
            "fillColor": x["properties"].get("fillColor", "#cccccc"),
            "color": "#222222",
            "weight": 1.5,
            "fillOpacity": 0.85,
        },
        highlight_function=lambda x: {"weight": 3.0, "color": "#000000", "fillOpacity": 0.95},
        popup=info_popup(["name_html", "count_html"], ["District:", "Event days:"]),
        tooltip=folium.GeoJsonTooltip(
            fields=["district", "count_html"],
            aliases=["District:", "Days:"],
            style="font-family:sans-serif;font-size:12px;",
        ),
    ).add_to(m)
    add_district_labels(m)


def _taluka_card_html(t_name: str, district: str, count: int, area_km2: float) -> str:
    """Popup card for a taluka, with a note when it is smaller than one forecast cell."""
    fallback_note = (
        "<div style='font-size:11px; color:#9ca3af; margin-top:4px; font-style:italic;'>"
        "approximate (shares numbers with neighbours)</div>"
        if area_km2 < SMALL_TALUKA_KM2 else ""
    )
    return f"""
                <div style="font-family:-apple-system,BlinkMacSystemFont,sans-serif; padding:4px 8px; min-width:140px;">
                    <div style="font-size:13px; font-weight:700; color:#111;">{t_name.title()}</div>
                    <div style="font-size:11px; color:#6b7280;">Taluka, {district.title()}</div>
                    <div style="font-size:12px; color:#111; margin-top:4px; font-weight:600;">{count} days</div>
                    {fallback_note}
                </div>
                """


def _add_taluka(m: folium.Map, feat: Dict[str, Any], counts_dict: Dict[str, int], district: str, colormap) -> None:
    """Add one taluka polygon shaded by its event days, with a tooltip and a popup card."""
    t_name = feat["properties"]["taluka"]
    count = counts_dict.get(t_name, 0)
    fill_col = _fill_colour(count, colormap)
    card_html = _taluka_card_html(t_name, district, count, float(feat["properties"].get("area_km2", 0.0)))
    folium.GeoJson(
        feat,
        style_function=lambda x, fc=fill_col: {
            "fillColor": fc,
            "color": "#374151",
            "weight": 1.2,
            "fillOpacity": 0.75,
        },
        highlight_function=lambda x: {
            "weight": 2.5,
            "color": "#000000",
            "fillOpacity": 0.95,
        },
        tooltip=folium.Tooltip(f"{t_name.title()}: {count} days"),
        popup=folium.Popup(card_html, max_width=250),
    ).add_to(m)


def _add_district_view(m: folium.Map, counts_dict: Dict[str, int], selected_district: str, colormap) -> None:
    """District view: its talukas shaded by event days, everything else faded out."""
    district_talukas = [
        f for f in load_talukas_geojson()["features"]
        if f["properties"].get("current_district") == selected_district
    ]
    if district_talukas:
        district_shape = unary_union([shape(f["geometry"]).buffer(0) for f in district_talukas])
        minx, miny, maxx, maxy = district_shape.bounds
        m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(20, 20))
        mask_colour = map_theme()["mask"]
        add_mask(
            m,
            outside_mask(district_shape),
            style={"fillColor": mask_colour, "color": mask_colour, "weight": 0, "fillOpacity": 0.85},
            interactive=False,
        )
        for feat in district_talukas:
            _add_taluka(m, feat, counts_dict, selected_district, colormap)
        # District boundary outline on top
        folium.GeoJson(
            mapping(district_shape),
            style_function=lambda x: {"fillColor": "none", "color": "#111111", "weight": 2.5},
            interactive=False,
        ).add_to(m)
    add_taluka_labels(m, district_talukas, SMALL_TALUKA_KM2)


def build_extremes_folium_map(
    counts_dict: Dict[str, int],
    districts_geojson: Dict[str, Any],
    selected_district: str = "All Maharashtra",
) -> folium.Map:
    """Build interactive Folium choropleth map for extreme event occurrences.

    Args:
        counts_dict: Mapping of district or taluka names to breach day counts.
        districts_geojson: GeoJSON FeatureCollection of Maharashtra districts.
        selected_district: Active district selection ('All Maharashtra' or district name).

    Returns:
        Configured folium.Map instance with choropleth shading, tooltips, and floating legend.
    """
    colormap = _build_colormap(counts_dict)
    m = new_base_map()
    if selected_district == ALL_REGION:
        _add_state_view(m, counts_dict, districts_geojson, colormap)
    else:
        _add_district_view(m, counts_dict, selected_district, colormap)
    add_click_highlight(m)
    if colormap is not None:
        _build_legend_control(colormap, "Event days", "days").add_to(m)
    return m
