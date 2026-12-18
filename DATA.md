# Data

## Source

ERA5-Land `ECMWF/ERA5_LAND/DAILY_AGGR` accessed through Google Earth Engine. Daily values are UTC days.
Wide-domain rain networks additionally use NOAA OISST sea-surface-temperature indices.

| Item | Value |
|---|---|
| Area | lon 72.5–81.5, lat 15.5–22.1 |
| Grid | 67 × 91 at 0.1°, 5,661 land cells |
| Period | 2000-01-01 to 2026-09-24 (9,764 days) |
| Train / val / test | 2000–2018 / 2019–2021 / 2022–2025 (2026 partial hindcast) |

## The UI bundle (`ui_ready_bundle/`, not in git)

```
ui_ready_bundle/
  model.pt, model_defs.py, model_inference.py   the 8 ResUNets and their loader
  stats.json, scores_v2.json, model_history.json   normalisation stats and published scores
  maharashtra_districts.geojson, maharashtra_talukas.geojson
  HANDOFF.md
  data/
    actual.npy, forecast.npy, cube9_ui.npy      observed, predicted and model-input arrays
    cell_skill.npy                                per-cell skill
    land_mask.npy, mask.npy, mask_v3.npy          land / valid-cell masks
    district_id.npy
    cells.geojson, cells_v3.geojson, edge_fill.geojson, talukas_assigned.geojson
    cell_district_overlap.csv, cell_taluka_overlap.csv
    meta.json
```

The bundle is about 0.5 GB, so it is kept out of the repository (`.gitignore`) and published as a release asset:

**Download:** [`ui_ready_bundle.zip`](https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin/releases/latest/download/ui_ready_bundle.zip)
(from the [latest release](https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin/releases/latest)). Unzip it in the project root.

The trained weights (`model.pt`) live only in the bundle. To build your own bundle instead, see the [rebuild guide](REBUILD.md).

`build_boundary_assets.py` regenerates the GeoJSON cells, masks and overlap tables from the district/taluka
boundaries.

## Google Drive layout (as of this project)

```
MyDrive/
  ERA5_01deg/                 cubes, statistics, checkpoints, bundles
    cube9_f16.npy (1.07 GB)   normalised model inputs [9764, 9, 67, 91], float16
    era5_input_cube.npy       raw inputs (6 variables) [9764, 6, 67, 91]
    era5_target_cube.npy      raw targets (tmax, tmin, rain) [9764, 3, 67, 91]
    flux_f16.npy, terrain_z.npy, phys_clim.npz   heat-flux and terrain inputs (not used in the final system)
    clim.npz, stats.json, grid.json, dates.npy, land_mask.npy, model_defs.py
    scores/                   all_scores.json, baselines.json
    ckpt/                     169 checkpoint and score files (see CHECKPOINTS.md)
    extra/                    sst_idx.npy (3 SST indices), SST and CDS/ARCO downloads (cape, tcwv), offshore indices
    final_bundle/             first final system (rain blended 50/50)
    final_bundle_v2/          final system (8 temperature + 8 wide rain networks)
    figures/                  the four report figures and captions
  ERA5_wide/, ERA5_wide_cube/ wide-domain GeoTIFF exports and the 120x140 cube (1.97 GB)
  ERA5_01deg_Inputs, ERA5_01deg_extra, ERA5_offshore(2)   raw Earth Engine exports
  ERA5_Climate_Twin(_Extra, _Physics), Climate_Twin_SST/NDVI/Terrain   phase-1 inputs (0.25 degree)
  Dataset for Digital Twin/   IMD data and phase-1 windows and models
  ui_ready_bundle_v2/         the dashboard bundle (0.5 GB)
  _archive/                   old checkpoints and 0.25 degree folders moved out of the way
```

Everything in `ERA5_01deg/` can be rebuilt from the Earth Engine exports described in [TRAINING.md](TRAINING.md). The cubes are 100 MB to 2 GB each, so they stay on Drive.

## Regenerating the data

See [TRAINING.md](TRAINING.md): Earth Engine exports GeoTIFFs of the nine variables, which are stacked into cubes and
normalised with training-period climatology.

## Licence note

ERA5-Land is © ECMWF / Copernicus Climate Change Service; cite as Muñoz-Sabater et al. (2021) and follow the Copernicus licence.
