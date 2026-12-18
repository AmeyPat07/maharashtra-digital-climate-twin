"""Cached map geometry shared by the Map View, What-If and Extreme Events maps.

Reads bundle data files indirectly via `data_loader`.
Provides `get_state_outline()`, `get_district_label_points()`, `new_base_map()`, `add_mask()`,
`outside_mask()`, `add_district_labels()`, `add_taluka_labels()`, `add_click_highlight()`, `add_cell_layer()`, `info_popup()` and `copy_features()`.
Called by `map_view.py`, `whatif_map.py` and `extremes_map.py`.
"""

# ---- Imports ----
from typing import Any, Dict, Iterable, List, Optional, Tuple

import folium
from branca.element import MacroElement
from jinja2 import Template
from shapely.geometry import box, mapping, shape
from shapely.ops import unary_union
import streamlit as st

from dashboard.common.data_loader import load_geojson
from dashboard.common.theme import map_theme


# ---- Cached loaders ----
@st.cache_resource(show_spinner=False)
def get_state_outline() -> Tuple[Tuple[float, float, float, float], Dict[str, Any]]:
    """Return the state bounds and the mask geometry covering everything outside the state.

    The result is shared between reruns, so callers must not modify it.
    """
    state_shape = unary_union(
        [shape(f["geometry"]).buffer(0) for f in load_geojson()["features"]]
    )
    outer_mask = WORLD_BOX.difference(state_shape)
    return state_shape.bounds, mapping(outer_mask)


@st.cache_resource(show_spinner=False)
def get_district_label_points() -> List[Tuple[str, float, float]]:
    """Return (district name, latitude, longitude) for each district name label."""
    points = []
    for feature in load_geojson()["features"]:
        centroid = shape(feature["geometry"]).centroid
        points.append((feature["properties"]["district"], centroid.y, centroid.x))
    return points


# ---- Constants ----
WORLD_BOX = box(-180, -85, 180, 85)
MIN_ZOOM = 6
ZOOM_STEP = 0.25
LABEL_HTML = """
    <div style="font-size:11px; font-weight:700; color:{ink};
                text-shadow: -1px -1px 0 {halo}, 1px -1px 0 {halo},
                             -1px 1px 0 {halo}, 1px 1px 0 {halo};
                white-space:nowrap; pointer-events:none;">
        {text}
    </div>
"""
# Keeps the last clicked area outlined while its popup is open
CLICK_HIGHLIGHT_SCRIPT = """
    {% macro script(this, kwargs) %}
    (function() {
        var map = {{ this._parent.get_name() }};
        var activeLayer = null;
        var originalStyle = null;

        map.on('popupopen', function(e) {
            var layer = e.popup._source;
            if (layer && layer.setStyle) {
                if (activeLayer && activeLayer.setStyle && originalStyle) {
                    activeLayer.setStyle(originalStyle);
                }
                activeLayer = layer;
                originalStyle = {
                    weight: layer.options.weight,
                    color: layer.options.color,
                    fillOpacity: layer.options.fillOpacity
                };
                layer.setStyle({
                    weight: 3.5,
                    color: '#000000',
                    fillOpacity: 0.98
                });
            }
        });

        map.on('popupclose', function(e) {
            if (activeLayer && activeLayer.setStyle && originalStyle) {
                activeLayer.setStyle(originalStyle);
                activeLayer = null;
                originalStyle = null;
            }
        });
    })();
    {% endmacro %}
"""


# The page sizes the frame from the window height, so the map must follow the frame, not a fixed pixel height
FILL_FRAME_CSS = 'div[id^="map_"] { height: 100vh !important; } '

# ---- Pure helpers ----
def style_map(m: folium.Map) -> None:
    """Make the map fill its frame and add the Cozy tile recolouring."""
    css = FILL_FRAME_CSS + map_theme()["css"]
    m.get_root().header.add_child(folium.Element(f"<style>{css}</style>"))


def copy_features(features: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Copy features so their properties can be edited, without copying the coordinates."""
    return [{**f, "properties": dict(f["properties"])} for f in features]


def new_base_map() -> folium.Map:
    """Create an empty map with the shared zoom settings, recoloured in the Cozy colours."""
    m = folium.Map(
        tiles="OpenStreetMap",
        min_zoom=MIN_ZOOM,
        max_bounds=True,
        zoom_control=True,
        zoomDelta=ZOOM_STEP,
        zoomSnap=ZOOM_STEP,
    )
    style_map(m)
    return m


def outside_mask(geometry: Any) -> Dict[str, Any]:
    """GeoJSON of everything on the globe outside `geometry`, used to hide the tiles around an area."""
    return mapping(WORLD_BOX.difference(geometry))


def add_mask(
    m: folium.Map,
    geojson: Dict[str, Any],
    style: Optional[Dict[str, Any]] = None,
    interactive: Optional[bool] = None,
) -> None:
    """Cover the map with the Cozy mask colour wherever `geojson` is, so only the area stays visible.

    `style` replaces the default fully opaque, borderless style.
    """
    mask_style = style or {"fillColor": map_theme()["mask"], "fillOpacity": 1.0, "color": "none", "weight": 0}
    options = {} if interactive is None else {"interactive": interactive}
    folium.GeoJson(geojson, style_function=lambda x: mask_style, **options).add_to(m)


def _add_label(m: folium.Map, lat: float, lon: float, text: str, ink_key: str) -> None:
    """Add a text label with a halo at a point."""
    mt = map_theme()
    html = LABEL_HTML.format(ink=mt[ink_key], halo=mt["halo"], text=text)
    folium.map.Marker([lat, lon], icon=folium.DivIcon(html=html)).add_to(m)


def add_district_labels(m: folium.Map) -> None:
    """Label every district at its centre."""
    for name, lat, lon in get_district_label_points():
        _add_label(m, lat, lon, name.title(), "label_strong")


def add_taluka_labels(m: folium.Map, talukas: Iterable[Dict[str, Any]], min_area_km2: float) -> None:
    """Label the talukas that are big enough to fit a name, at their representative points."""
    for feat in talukas:
        if float(feat["properties"].get("area_km2", 0.0)) < min_area_km2:
            continue
        lat = feat["properties"].get("rep_lat")
        lon = feat["properties"].get("rep_lon")
        if lat and lon:
            _add_label(m, lat, lon, feat["properties"].get("taluka", "").title(), "label")


def add_click_highlight(m: folium.Map) -> None:
    """Keep the clicked area outlined while its popup is open."""
    macro = MacroElement()
    macro._template = Template(CLICK_HIGHLIGHT_SCRIPT)
    m.add_child(macro)


def add_cell_layer(m: folium.Map, cell_features: List[Dict[str, Any]]) -> None:
    """Draw model grid cells as faint squares, each coloured by its own `fillColor` property."""
    folium.GeoJson(
        {"type": "FeatureCollection", "features": cell_features},
        style_function=lambda x: {
            "fillColor": x["properties"].get("fillColor", "#cccccc"),
            "color": "#666666",
            "weight": 0.5,
            "fillOpacity": 0.45,
        },
    ).add_to(m)


def info_popup(fields: List[str], aliases: List[str]) -> folium.GeoJsonPopup:
    """Click card showing the given properties, in the shared small font."""
    return folium.GeoJsonPopup(
        fields=fields,
        aliases=aliases,
        localize=True,
        labels=True,
        style="font-family:sans-serif;font-size:12px;padding:4px;",
    )
