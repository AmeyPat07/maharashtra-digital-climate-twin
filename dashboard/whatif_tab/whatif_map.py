"""Folium choropleth map renderer for What-If scenario impacts.

Reads bundle data files:
- `ui_ready_bundle/data/talukas_assigned.geojson`
- `ui_ready_bundle/data/cells_v3.geojson`
Provides `build_whatif_folium_map()`.
Called by `whatif_view.py`.
"""

# ---- Imports ----
import copy
from typing import Any, Dict

import branca.colormap as cm
import folium
import numpy as np
from shapely.geometry import shape

from dashboard.common.data_loader import load_cells_v3_geojson, load_talukas_geojson
from dashboard.common.district_logic import SMALL_TALUKA_KM2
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
from dashboard.map_tab.map_view import MH_BOUNDS, VARIABLE_LABELS, _build_legend_control


# ---- Constants ----
MIN_COLOUR_SPAN = 0.05  # a smaller change is shown on the default span instead
DEFAULT_COLOUR_SPAN = 0.5
NO_CHANGE = {"base": 0.0, "scen": 0.0, "delta": 0.0}  # for areas missing from the scenario result


# ---- Rendering ----
def _build_colormap(scenario_result: Dict[str, Any], variable: str, selected_district: str):
    """Diverging colour scale centred on 0 and fitted to the changes being shown."""
    delta_col = f"delta_{variable}"
    if selected_district == ALL_REGION:
        vals = scenario_result["district_df"][delta_col].dropna().values
    else:
        taluka_df = scenario_result["taluka_df"]
        d_talukas = taluka_df[taluka_df["district"] == selected_district]
        vals = d_talukas[delta_col].dropna().values if not d_talukas.empty else np.array([0.0])

    max_abs = float(np.nanmax(np.abs(vals))) if len(vals) > 0 else DEFAULT_COLOUR_SPAN
    if max_abs < MIN_COLOUR_SPAN or np.isnan(max_abs):
        max_abs = DEFAULT_COLOUR_SPAN
    # Blue (cooler or drier) through light grey to red (warmer or wetter)
    return cm.LinearColormap(
        colors=["#0571b0", "#92c5de", "#f7f7f7", "#f4a582", "#ca0020"],
        vmin=-max_abs,
        vmax=max_abs,
        index=[-max_abs, -max_abs / 2, 0.0, max_abs / 2, max_abs],
    )


def _set_change_properties(props: Dict[str, Any], names: Dict[str, str], stats: Dict[str, float], colormap, unit: str) -> None:
    """Fill a feature's colour and click-card text: its name lines, then baseline, scenario and change."""
    delta_val = stats["delta"]
    sign = "+" if delta_val > 0 else ""
    props["fillColor"] = colormap(delta_val) if not np.isnan(delta_val) else "#cccccc"
    props.update(names)
    props["baseline_html"] = f"{stats['base']:.1f} {unit}"
    props["scenario_html"] = f"{stats['scen']:.1f} {unit}"
    props["change_html"] = f"<b>{sign}{delta_val:.2f} {unit}</b>"


def _changes_by(df, key: str, variable: str) -> Dict[Any, Dict[str, float]]:
    """Baseline, scenario and change for each row of `df`, keyed by its `key` column."""
    return {
        r[key]: {"base": r[f"base_{variable}"], "scen": r[f"scen_{variable}"], "delta": r[f"delta_{variable}"]}
        for _, r in df.iterrows()
    }


def _add_state_view(m: folium.Map, scenario_result: Dict[str, Any], districts_geojson: Dict[str, Any], variable: str, colormap, unit: str) -> None:
    """Statewide view: district polygons coloured by the scenario's change."""
    m.fit_bounds(MH_BOUNDS, padding=(5, 5))
    _, outer_mask = get_state_outline()
    add_mask(m, outer_mask)

    lookup = _changes_by(scenario_result["district_df"], "district", variable)
    features = copy_features(districts_geojson["features"])
    for feat in features:
        d_name = feat["properties"]["district"]
        names = {"name_html": f"<b>{d_name.title()}</b>"}
        _set_change_properties(feat["properties"], names, lookup.get(d_name, NO_CHANGE), colormap, unit)

    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        style_function=lambda x: {
            "fillColor": x["properties"].get("fillColor", "#cccccc"),
            "color": "#222222",
            "weight": 1.5,
            "fillOpacity": 0.85,
        },
        highlight_function=lambda x: {"weight": 3.0, "color": "#000000", "fillOpacity": 0.95},
        popup=info_popup(
            ["name_html", "baseline_html", "scenario_html", "change_html"],
            ["District:", "Baseline:", "Scenario:", "Change:"],
        ),
    ).add_to(m)
    add_district_labels(m)


def _add_model_cells(m: folium.Map, cells_df, selected_district: str, variable: str, colormap) -> None:
    """Draw the model's grid cells under the talukas, coloured by the scenario's change."""
    d_cells = cells_df[cells_df["district"] == selected_district]
    valid_rc = set(zip(d_cells["row"], d_cells["col"]))
    cell_delta = {(r["row"], r["col"]): r[f"delta_{variable}"] for _, r in d_cells.iterrows()}
    cell_feats = []
    for feat in load_cells_v3_geojson()["features"]:
        r = feat["properties"]["row"]
        c = feat["properties"]["col"]
        if (r, c) in valid_rc:
            feat_copy = copy.deepcopy(feat)
            feat_copy["properties"]["fillColor"] = colormap(cell_delta.get((r, c), 0.0))
            cell_feats.append(feat_copy)
    if cell_feats:
        add_cell_layer(m, cell_feats)


def _add_district_view(
    m: folium.Map,
    scenario_result: Dict[str, Any],
    districts_geojson: Dict[str, Any],
    selected_district: str,
    variable: str,
    colormap,
    unit: str,
    show_cells: bool,
) -> None:
    """District view: zoom to the district, hide everything else and colour its talukas."""
    target_feat = next(
        (f for f in districts_geojson["features"] if f["properties"]["district"] == selected_district),
        None,
    )
    if target_feat:
        dist_poly = shape(target_feat["geometry"]).buffer(0)
        bounds = dist_poly.bounds
        m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]], padding=(10, 10))
        add_mask(m, outside_mask(dist_poly))

    if show_cells:
        _add_model_cells(m, scenario_result["cells"], selected_district, variable, colormap)

    taluka_df = scenario_result["taluka_df"]
    changes = _changes_by(taluka_df[taluka_df["district"] == selected_district], "taluka_id", variable)
    lookup = {int(k): v for k, v in changes.items()}
    district_talukas = [
        copy.deepcopy(f) for f in load_talukas_geojson()["features"]
        if f["properties"].get("current_district") == selected_district
    ]
    for feat in district_talukas:
        props = feat["properties"]
        names = {
            "taluka_html": f"<b>{props.get('taluka', 'Unknown').title()}</b>",
            "district_html": selected_district.title(),
        }
        _set_change_properties(props, names, lookup.get(props.get("taluka_id"), NO_CHANGE), colormap, unit)

    folium.GeoJson(
        {"type": "FeatureCollection", "features": district_talukas},
        style_function=lambda x: {
            "fillColor": x["properties"].get("fillColor", "#cccccc"),
            "color": "#111111",
            "weight": 2.0,
            "fillOpacity": 0.85,
        },
        highlight_function=lambda x: {"weight": 3.2, "color": "#000000", "fillOpacity": 0.95},
        popup=info_popup(
            ["taluka_html", "district_html", "baseline_html", "scenario_html", "change_html"],
            ["Taluka:", "District:", "Baseline:", "Scenario:", "Change:"],
        ),
    ).add_to(m)
    add_taluka_labels(m, district_talukas, SMALL_TALUKA_KM2)


def build_whatif_folium_map(
    scenario_result: Dict[str, Any],
    districts_geojson: Dict[str, Any],
    variable: str,
    selected_district: str = "All Maharashtra",
    show_cells: bool = False,
) -> folium.Map:
    """
    Build Folium Map for What-If Scenarios.
    - Colors districts/talukas by the CHANGE (scenario minus baseline).
    - Symmetric diverging colormap centered on 0, fitted to the selection.
    - Click cards: Baseline, Scenario, Change with units.
    """
    base_label, unit = VARIABLE_LABELS[variable]
    colormap = _build_colormap(scenario_result, variable, selected_district)

    m = new_base_map()
    if selected_district == ALL_REGION:
        _add_state_view(m, scenario_result, districts_geojson, variable, colormap, unit)
    else:
        _add_district_view(m, scenario_result, districts_geojson, selected_district, variable, colormap, unit, show_cells)
    add_click_highlight(m)
    _build_legend_control(colormap, f"Δ {base_label}", unit).add_to(m)
    return m
