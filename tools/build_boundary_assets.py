#!/usr/bin/env python3
"""Offline script, not imported by the app.

build_boundary_assets.py

Offline script (no Streamlit) to build boundary assets matching Maharashtra state/district outlines:
- State polygon = unary union of maharashtra_districts.geojson features.
- Grid from meta.json: north-up, 0.1 deg cells centred on lat_grid/lon_grid.
- Land cells from data/land_mask.npy.
- Include a land cell if at least threshold% (default 25%) of its area is inside the state polygon.
- Prints cell count for thresholds 10%, 25%, 50%.
- Generates:
    - ui_ready_bundle/data/cells_v3.geojson (each cell clipped to state polygon; properties row, col, lat, lon, frac_inside)
    - ui_ready_bundle/data/mask_v3.npy
    - ui_ready_bundle/data/cell_district_overlap.csv (row, col, district, area_fraction in that district)
- Prints: cell count before and after, share of state area not covered by any cell, and confirms no cell is outside the state.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # allow running this file directly

import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from shapely.geometry import shape, box, mapping
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]   # repository root
BUNDLE = ROOT / "ui_ready_bundle"
DATA_DIR = BUNDLE / "data"


def load_inputs():
    districts_geojson_path = BUNDLE / "maharashtra_districts.geojson"
    meta_path = DATA_DIR / "meta.json"
    land_mask_path = DATA_DIR / "land_mask.npy"
    old_mask_path = DATA_DIR / "mask.npy"

    with districts_geojson_path.open("r", encoding="utf-8") as f:
        districts_gj = json.load(f)

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    land_mask = np.load(land_mask_path)
    old_mask = np.load(old_mask_path)

    return districts_gj, meta, land_mask, old_mask


def main():
    parser = argparse.ArgumentParser(description="Build boundary assets for Maharashtra digital twin.")
    parser.add_argument("--threshold", type=float, default=0.25, help="Area fraction threshold inside state (default: 0.25)")
    args = parser.parse_args()

    districts_gj, meta, land_mask, old_mask = load_inputs()

    lat_grid = meta["lat_grid"]
    lon_grid = meta["lon_grid"]
    n_rows = len(lat_grid)
    n_cols = len(lon_grid)

    print("Building Maharashtra state union polygon...")
    district_geoms = {}
    for feat in districts_gj["features"]:
        d_name = feat["properties"]["district"]
        geom = shape(feat["geometry"]).buffer(0)
        district_geoms[d_name] = geom

    state_polygon = unary_union(list(district_geoms.values()))
    state_area = state_polygon.area
    print(f"Total state polygon area: {state_area:.6f} deg^2 across {len(district_geoms)} districts.")

    # Cell bounds: centred on lat_grid/lon_grid with 0.1 deg spacing
    # lat range: [lat - 0.05, lat + 0.05]
    # lon range: [lon - 0.05, lon + 0.05]
    d_deg = 0.1
    half = d_deg / 2.0
    cell_nominal_area = d_deg * d_deg  # 0.01 deg^2

    # Compute cell intersections for all land cells
    land_rows, land_cols = np.where(land_mask)
    print(f"Total candidate land cells: {len(land_rows)}")

    cell_records = []
    threshold_counts = {0.10: 0, 0.25: 0, 0.50: 0}

    for r, c in zip(land_rows, land_cols):
        lat = lat_grid[r]
        lon = lon_grid[c]
        cell_geom = box(lon - half, lat - half, lon + half, lat + half)

        # Quick bbox intersection check before exact intersection
        if not state_polygon.intersects(cell_geom):
            continue

        inter = cell_geom.intersection(state_polygon)
        if inter.is_empty:
            continue

        frac_inside = inter.area / cell_nominal_area

        for th in [0.10, 0.25, 0.50]:
            if frac_inside >= th:
                threshold_counts[th] += 1

        cell_records.append({
            "row": int(r),
            "col": int(c),
            "lat": float(lat),
            "lon": float(lon),
            "cell_geom": cell_geom,
            "clipped_geom": inter,
            "frac_inside": float(frac_inside),
        })

    print("\n--- Cell Count by Threshold ---")
    print(f"  10% threshold: {threshold_counts[0.10]} cells")
    print(f"  25% threshold: {threshold_counts[0.25]} cells")
    print(f"  50% threshold: {threshold_counts[0.50]} cells")

    # Filter by chosen threshold
    chosen_threshold = args.threshold
    selected_cells = [c for c in cell_records if c["frac_inside"] >= chosen_threshold]

    count_before = int(old_mask.sum())
    count_after = len(selected_cells)
    print(f"\nCell count before: {count_before}")
    print(f"Cell count after (threshold={chosen_threshold}): {count_after}")

    # Build mask_v3.npy
    mask_v3 = np.zeros((n_rows, n_cols), dtype=bool)
    for c in selected_cells:
        mask_v3[c["row"], c["col"]] = True

    # Check coverage of state polygon
    all_clipped = [c["clipped_geom"] for c in selected_cells]
    cells_union = unary_union(all_clipped)
    covered_area = cells_union.intersection(state_polygon).area
    uncovered_area = state_area - covered_area
    uncovered_share = uncovered_area / state_area
    print(f"Share of state area not covered by any cell: {uncovered_share * 100:.3f}% ({uncovered_area:.6f} / {state_area:.6f} deg^2)")

    # Confirm no cell is drawn outside state
    outside_area = cells_union.difference(state_polygon).area
    print(f"Area of clipped cells outside state: {outside_area:.10f} deg^2")
    assert outside_area < 1e-9, f"Warning: Found area outside state: {outside_area}"
    print("✓ Confirmed: No cell is drawn outside the state polygon.")

    # Generate cells_v3.geojson
    features = []
    overlap_rows = []

    for c in selected_cells:
        r = c["row"]
        col = c["col"]
        lat = c["lat"]
        lon = c["lon"]
        frac_inside = c["frac_inside"]
        clipped_geom = c["clipped_geom"]

        # GeoJSON feature
        feat = {
            "type": "Feature",
            "geometry": mapping(clipped_geom),
            "properties": {
                "row": r,
                "col": col,
                "lat": lat,
                "lon": lon,
                "frac_inside": round(frac_inside, 4),
            }
        }
        features.append(feat)

        # Compute cell-district overlaps
        # Calculate area fraction of the cell in each district
        # Fraction is relative to the nominal cell area (or relative to cell area)
        for d_name, d_geom in district_geoms.items():
            if clipped_geom.intersects(d_geom):
                inter_d = clipped_geom.intersection(d_geom)
                if not inter_d.is_empty and inter_d.area > 1e-12:
                    frac_in_district = inter_d.area / cell_nominal_area
                    overlap_rows.append({
                        "row": r,
                        "col": col,
                        "district": d_name,
                        "area_fraction": frac_in_district,
                    })

    cells_v3_geojson = {
        "type": "FeatureCollection",
        "features": features
    }

    # Save to ui_ready_bundle/data
    cells_v3_path = DATA_DIR / "cells_v3.geojson"
    mask_v3_path = DATA_DIR / "mask_v3.npy"
    overlap_csv_path = DATA_DIR / "cell_district_overlap.csv"

    print(f"\nWriting {cells_v3_path}...")
    with cells_v3_path.open("w", encoding="utf-8") as f:
        json.dump(cells_v3_geojson, f)

    print(f"Writing {mask_v3_path}...")
    np.save(mask_v3_path, mask_v3)

    overlap_df = pd.DataFrame(overlap_rows)
    print(f"Writing {overlap_csv_path}...")
    overlap_df.to_csv(overlap_csv_path, index=False)
    print(f"Overlap records written: {len(overlap_df)}")

    # ---------------------------------------------------------
    # Edge fill layer: pieces of state polygon not covered by
    # any drawn cell, larger than 1 km2. Mapped to nearest land cell.
    # ---------------------------------------------------------
    print("\nComputing edge fill layer for uncovered state areas...")
    uncovered = state_polygon.difference(cells_union)
    uncovered_geoms = []
    if uncovered.geom_type == "Polygon":
        uncovered_geoms = [uncovered]
    elif uncovered.geom_type == "MultiPolygon":
        uncovered_geoms = list(uncovered.geoms)
    elif hasattr(uncovered, "geoms"):
        uncovered_geoms = [g for g in uncovered.geoms if g.geom_type in ("Polygon", "MultiPolygon")]

    # Land cell coordinates
    land_lats = np.array([lat_grid[r] for r in land_rows])
    land_lons = np.array([lon_grid[c] for c in land_cols])

    edge_features = []
    for geom in uncovered_geoms:
        if geom.is_empty:
            continue
        c = geom.centroid
        lat_rad = np.radians(c.y)
        area_km2 = geom.area * (111.0 * 111.0 * np.cos(lat_rad))
        if area_km2 < 1.0:
            continue

        # Find nearest land cell (r, c)
        dists_sq = (land_lats - c.y) ** 2 + (land_lons - c.x) ** 2
        nearest_idx = np.argmin(dists_sq)
        nr = int(land_rows[nearest_idx])
        nc = int(land_cols[nearest_idx])

        # Find best district
        best_d = "Maharashtra"
        best_a = 0.0
        for d_name, d_geom in district_geoms.items():
            inter = geom.intersection(d_geom).area
            if inter > best_a:
                best_a = inter
                best_d = d_name

        edge_feat = {
            "type": "Feature",
            "geometry": mapping(geom),
            "properties": {
                "row": nr,
                "col": nc,
                "lat": float(lat_grid[nr]),
                "lon": float(lon_grid[nc]),
                "district": best_d,
                "area_km2": round(area_km2, 2),
                "is_edge_fill": True,
            }
        }
        edge_features.append(edge_feat)

    edge_geojson = {
        "type": "FeatureCollection",
        "features": edge_features
    }
    edge_fill_path = DATA_DIR / "edge_fill.geojson"
    print(f"Writing {edge_fill_path} ({len(edge_features)} pieces > 1 km2)...")
    with edge_fill_path.open("w", encoding="utf-8") as f:
        json.dump(edge_geojson, f)

    # Also write / symlink to ROOT / data if directory exists or create it so data/ paths work
    root_data_dir = ROOT / "data"
    root_data_dir.mkdir(parents=True, exist_ok=True)
    with (root_data_dir / "cells_v3.geojson").open("w", encoding="utf-8") as f:
        json.dump(cells_v3_geojson, f)
    with (root_data_dir / "edge_fill.geojson").open("w", encoding="utf-8") as f:
        json.dump(edge_geojson, f)
    np.save(root_data_dir / "mask_v3.npy", mask_v3)
    overlap_df.to_csv(root_data_dir / "cell_district_overlap.csv", index=False)

    # ---------------------------------------------------------
    # Talukas Layer: Assign each taluka to current district by
    # max spatial overlap and precompute cell_taluka_overlap.csv
    # ---------------------------------------------------------
    print("\nProcessing talukas layer (maharashtra_talukas.geojson)...")
    talukas_path = BUNDLE / "maharashtra_talukas.geojson"
    if talukas_path.exists():
        with talukas_path.open("r", encoding="utf-8") as f:
            talukas_gj = json.load(f)

        talukas_info = []
        for idx, f in enumerate(talukas_gj["features"]):
            t_geom = shape(f["geometry"]).buffer(0)
            t_name = f["properties"]["taluka"]
            area_km2 = float(f["properties"].get("area_km2", 0.0))

            best_d = None
            best_overlap = -1.0
            for d_name, d_geom in district_geoms.items():
                if t_geom.intersects(d_geom):
                    inter_a = t_geom.intersection(d_geom).area
                    if inter_a > best_overlap:
                        best_overlap = inter_a
                        best_d = d_name

            if best_d is None:
                best_d = min(district_geoms.keys(), key=lambda d: t_geom.centroid.distance(district_geoms[d]))

            talukas_info.append({
                "taluka_id": idx,
                "taluka": t_name,
                "district": best_d,
                "area_km2": area_km2,
                "geom": t_geom,
            })
            f["properties"]["current_district"] = best_d
            f["properties"]["taluka_id"] = idx

        # Precompute cell_taluka_overlap
        taluka_overlap_rows = []
        for feat in features:
            r = feat["properties"]["row"]
            c = feat["properties"]["col"]
            c_geom = shape(feat["geometry"]).buffer(0)

            for t_info in talukas_info:
                t_geom = t_info["geom"]
                if c_geom.intersects(t_geom):
                    inter = c_geom.intersection(t_geom)
                    if not inter.is_empty and inter.area > 1e-12:
                        taluka_overlap_rows.append({
                            "row": r,
                            "col": c,
                            "taluka_id": t_info["taluka_id"],
                            "taluka": t_info["taluka"],
                            "district": t_info["district"],
                            "area_fraction": inter.area / cell_nominal_area,
                        })

        taluka_overlap_df = pd.DataFrame(taluka_overlap_rows)
        taluka_overlap_path = DATA_DIR / "cell_taluka_overlap.csv"
        print(f"Writing {taluka_overlap_path} ({len(taluka_overlap_df)} overlap records across {len(talukas_info)} talukas)...")
        taluka_overlap_df.to_csv(taluka_overlap_path, index=False)
        taluka_overlap_df.to_csv(root_data_dir / "cell_taluka_overlap.csv", index=False)

        # Save assigned talukas GeoJSON
        talukas_assigned_path = DATA_DIR / "talukas_assigned.geojson"
        with talukas_assigned_path.open("w", encoding="utf-8") as f:
            json.dump(talukas_gj, f)
        with (root_data_dir / "talukas_assigned.geojson").open("w", encoding="utf-8") as f:
            json.dump(talukas_gj, f)

        # Print 10 smallest talukas
        print("\n--- 10 Smallest Talukas ---")
        smallest_10 = (
            pd.DataFrame(talukas_info)
            .sort_values("area_km2")
            .head(10)[["taluka", "district", "area_km2"]]
        )
        print(smallest_10.to_string(index=False))

    # Check districts representation in overlap table
    districts_in_overlap = overlap_df["district"].unique()
    all_districts = set(meta["districts"])
    missing_districts = all_districts - set(districts_in_overlap)
    print(f"\nDistricts in overlap table: {len(districts_in_overlap)} / {len(all_districts)}")
    if missing_districts:
        print(f"Districts with 0 cells in overlap table: {missing_districts}")
    else:
        print("All districts have overlapping cells in overlap table!")

    print("\n✓ Boundary assets build completed successfully.")


if __name__ == "__main__":
    main()
