# Architecture Overview

This document describes the structure of the Maharashtra Digital Climate Twin codebase: modules, data loading, data flow per tab, shared state, the Cozy look and conventions.

## Repository layout

```
app.py                      Streamlit entry point (run: streamlit run app.py)
dashboard/
  common/                   data_loader.py, district_logic.py, sidebar.py, region_picker.py, rain_toggle.py,
                            help_text.py, intro.py, map_shapes.py, styles.py, theme.py
  map_tab/                  map_page.py, summary_view.py, map_view.py, chart_view.py, explain_text.py
  whatif_tab/               whatif_logic.py, whatif_map.py, whatif_view.py
  extremes_tab/             extremes_logic.py, extremes_map.py, extremes_view.py
  results_tab/              results_view.py
tools/                      build_boundary_assets.py, regression_check.py, verify_regression.py, regression_baseline.txt
tests/                      test_bundle_smoke.py
model/                      model definitions and the final forecasting system (not used by the app)
notebooks/                  the five Colab notebooks
results/                    saved score files
docs/                       documentation
ui_ready_bundle/            data bundle and model weights (not in git)
```

Run the tools and tests from the repository root, for example `python -m tools.verify_regression` and `python -m tests.test_bundle_smoke`.

---

## 1. Module Inventory

| Module | Purpose | Main public functions |
| :--- | :--- | :--- |
| `app.py` | Entry point: injects the CSS, draws the mode switcher and sidebar, then renders the chosen tab (each tab is imported only when used). | `render_mode_switcher()`, `render_tab()` |
| `dashboard/common/data_loader.py` | Cached loaders for the model, bundle arrays, overlap tables, boundaries and score files. | `get_model()`, `load_*()` (see section 2) |
| `dashboard/common/district_logic.py` | Grid constants, date/index conversion, area-weighted district and taluka aggregation, Mumbai nearest-cell fallback. | `date_to_index()`, `index_to_date()`, `build_grid_assignment()`, `get_daily_cells()`, `district_summary()` |
| `dashboard/common/sidebar.py` | The sidebar shared by all tabs: title, date, variable, rain correction, region. | `SidebarChoices`, `render_sidebar()` |
| `dashboard/common/region_picker.py` | Region box (district form with Load) and the collapsed Advanced box (model cells). | `render_region_picker()`, `render_advanced_options()`, `region_options()` |
| `dashboard/common/rain_toggle.py`, `help_text.py` | The rain-correction toggle and its help text. | `render_rain_toggle()`, `RAIN_SCALE_HELP` |
| `dashboard/common/intro.py` | Opening scene (sun, clouds, rain, sprout; CSS and inline SVG) shown once per session. Plays for about 4.5 s (longer only if the page is not ready) and stays until the page is ready; click anywhere or press Skip to dismiss; a still title when reduced motion is on. | `show_intro_once()`, `mark_app_ready()` |
| `dashboard/common/map_shapes.py` | Folium helpers shared by the three map builders: outlines, labels, masks, legends, click highlight. | `new_base_map()`, `add_mask()`, `add_district_labels()`, `add_cell_layer()`, ... |
| `dashboard/common/theme.py` | The Cozy colours as constants for the page, maps and Plotly charts. | `COLOURS`, `MAP_COLOURS`, `map_theme()`, `style_figure()`, `show_plotly()` |
| `dashboard/common/styles.py` | All CSS: layout, viewport-sized map, raised buttons, spinner ring, CSS variables built from `theme.py`; fixed-height slots. | `inject_custom_css()`, `card()`, `map_slot()`, `chart_slot()`, `CHART_HEIGHTS` |
| `dashboard/map_tab/map_page.py` | Map View layout: summary metrics, map, forecast chart, "More detail" box. | `render_map_view()` |
| `dashboard/map_tab/summary_view.py` | The three forecast numbers shown above the map. | `render_summary_metrics()` |
| `dashboard/map_tab/map_view.py` | Folium choropleth for the Map View. | `build_folium_map()`, `get_fixed_colormap()` |
| `dashboard/map_tab/chart_view.py` | Forecast-vs-actual chart inside an `st.fragment`. | `render_forecast_vs_actual_chart()`, `compute_all_area_series()` |
| `dashboard/map_tab/explain_text.py` | "Why this forecast?" dialog and calculation. | `render_explain_dialog()`, `compute_explanation()` |
| `dashboard/whatif_tab/whatif_logic.py` | Applies a scenario to the 7-day input window and runs live inference. | `run_whatif_scenario()` |
| `dashboard/whatif_tab/whatif_map.py`, `whatif_view.py` | What-If map and tab layout. | `build_whatif_folium_map()`, `render_whatif_view()` |
| `dashboard/extremes_tab/extremes_logic.py` | Daily series and threshold events for actual and forecast data. | `get_extreme_events_data()`, `compute_event_matrix()`, `find_longest_streak()` |
| `dashboard/extremes_tab/extremes_map.py`, `extremes_view.py` | Extreme Events map and tab layout (counts, calendar, monthly bars, timeline). | `build_extremes_folium_map()`, `render_extreme_events_tab()` |
| `dashboard/results_tab/results_view.py` | Results & Models tab and its sidebar controls. | `render_results_controls()`, `render_results_tab()` |
| `tests/test_bundle_smoke.py`, `tools/*` | Offline checks and builders (not imported by the app). | run with `python -m ...` |
| `ui_ready_bundle/model_defs.py`, `model_inference.py` | ResUNet definition and the inference wrapper. | `ResUNet`, `load_model()`, `predict()` |

---

## 2. Data Loader Functions

All loaders live in `dashboard/common/data_loader.py`. Files are read from `ui_ready_bundle/` (`ui_ready_bundle/data/` for arrays and tables).

| Function | File | Used by |
| :--- | :--- | :--- |
| `get_model()` | `model.pt` | `whatif_logic`, `explain_text` |
| `load_meta()` | `data/meta.json` | `district_logic`, `chart_view`, `whatif_logic`, `extremes_logic` |
| `load_stats()` | `stats.json` | `whatif_logic`, `explain_text` |
| `load_scores_v2()`, `load_model_history()` | `scores_v2.json`, `model_history.json` | `results_view` (scores also `explain_text`) |
| `load_rain_scale_k()` | `meta.json` | rain scale factor (k = 1.164) in all calculations and `rain_toggle` |
| `load_geojson()` | `maharashtra_districts.geojson` | maps, region picker, `district_logic` |
| `load_forecast_data()`, `load_actual_data()` | `data/forecast.npy`, `data/actual.npy` | `district_logic`, `chart_view`, `map_view`, `extremes_logic`, `explain_text` |
| `load_cube9_ui()`, `load_land_mask()` | `data/cube9_ui.npy`, `data/land_mask.npy` | `whatif_logic`, `explain_text` |
| `load_mask()`, `load_district_id()` | `data/mask.npy`, `data/district_id.npy` | `district_logic` (older grid fallback) |
| `load_mask_v3()` | `data/mask_v3.npy` | `district_logic`, cache warm-up in `map_page` |
| `load_cells_v3_geojson()`, `load_edge_fill_geojson()` | `cells_v3.geojson`, `edge_fill.geojson` | `map_view`, `whatif_map`; cache warm-up in `map_page` |
| `load_cell_district_overlap()`, `load_cell_taluka_overlap()` | overlap CSVs | aggregation in `district_logic`, `chart_view`, `whatif_logic`, `extremes_logic` |
| `load_talukas_geojson()` | `talukas_assigned.geojson` (or `maharashtra_talukas.geojson`) | maps and taluka aggregation |

Run `grep -rn load_ dashboard` for exact call sites; they move often, so none are listed by line number here.

---

## 3. Import Graph

```text
                                  app.py
                                    |
          +-------------+-----------+-----------+--------------+
          |             |           |           |              |
      styles.py     sidebar.py   map_page.py  whatif_view.py  extremes_view.py  results_view.py
          |             |           |           |              |                 |
       theme.py   region_picker,    |           |              |                 |
                  rain_toggle,  summary_view,   |              |                 |
                  intro         chart_view,     |              |                 |
                                map_view,    whatif_logic,  extremes_logic,      |
                                explain_text whatif_map     extremes_map         |
                                    |           |              |                 |
                                    +-----+-----+--------------+                 |
                                          |                                      |
                                map_shapes.py, theme.py (maps and charts)        |
                                          |                                      |
                                    district_logic.py                            |
                                          |                                      |
                                    data_loader.py <-----------------------------+
                                          |
                                ui_ready_bundle.model_inference -> model_defs
```

---

## 4. Boundary Files and Root `data/` Directory

The repository root contains an untracked `data/` folder containing boundary geometry and overlap assets:
- `data/cell_district_overlap.csv`
- `data/cell_taluka_overlap.csv`
- `data/cells_v3.geojson`
- `data/edge_fill.geojson`
- `data/mask_v3.npy`
- `data/talukas_assigned.geojson`

### File Comparison (`cmp`)
Comparison between root `data/` files and `ui_ready_bundle/data/`:
- Every file in `data/` is byte-for-byte **IDENTICAL** to its counterpart in `ui_ready_bundle/data/`.

### Loader Fallback Logic
In `dashboard/common/data_loader.py`, functions attempt to read from `ui_ready_bundle/data/` first. If absent, they fall back to root `data/`:
```python
p = DATA / "cells_v3.geojson"
if not p.exists():
    p = ROOT / "data" / "cells_v3.geojson"
```
Because all files are present in `ui_ready_bundle/data/`, the running application reads exclusively from **`ui_ready_bundle/data/`**.

### Builder Script and Git Status
- `tools/build_boundary_assets.py` writes identical copies simultaneously to both `ui_ready_bundle/data/` and `data/`.
- The root `data/` directory is **not** tracked by git (`git ls-files data` returns empty) and is untracked in Git status.

---

## 5. Data Flow per Tab

### Map View
- **Bundle Files Read**: `forecast.npy` (`[T, 3, 67, 91]`), `actual.npy` (`[T, 3, 67, 91]`), `maharashtra_districts.geojson`, `cell_district_overlap.csv`, `cell_taluka_overlap.csv`, `meta.json`.
- **Cached Functions**:
  - `load_forecast_data()`, `load_actual_data()` (`st.cache_resource`, mmap).
  - `district_summary(day_idx, apply_rain_scale)`: Area-weighted district averages.
  - `get_daily_cells(day_idx, apply_rain_scale)`: 2,717 land grid cell values.
  - `render_forecast_vs_actual_chart()`: Cached daily series per area inside an `st.fragment`.
- **Computation**: Purely uses precomputed arrays (`forecast.npy` and `actual.npy`). Does **not** run live neural network inference.
- **"Why this forecast?" Dialog**: Opened on button click. Computes live inference using `model_inference.predict` across 9 batched climatology replacements in ~0.6 s.

### What-If Simulator
- **Bundle Files Read**: `cube9_ui.npy` (`[T+7, 9, 67, 91]` normalized float16), `model.pt` (8 ResUNet state dicts), `stats.json`, `land_mask.npy`, `cell_district_overlap.csv`, `cell_taluka_overlap.csv`.
- **Cached Functions**:
  - `get_model()` (`st.cache_resource`).
  - `run_whatif_scenario(day_idx, scenario_var, amount, scope, apply_rain_scale)` (`st.cache_data`).
- **Computation**: **Live inference**. Perturbs input channels on land cells only in physical units, normalizes back to z-scores, and runs all 8 ResUNets via `predict()`.

### Extreme Events
- **Bundle Files Read**: `actual.npy`, `forecast.npy`, `cell_district_overlap.csv`, `cell_taluka_overlap.csv`, `meta.json`.
- **Cached Functions**:
  - `get_extreme_events_data()` (`st.cache_data`): Matrix multiplication computing daily district and taluka series across 1,728 days for both actual and forecast.
  - `compute_event_matrix(year, how_to_count, event_label, apply_rain_scale)` (`st.cache_data`): Evaluates binary masks for Caught, Missed, False Alarms, and persistence baseline.
- **Computation**: Vectorized matrix operations and threshold filtering. Precomputed daily series.

### Results & Models
- **Bundle Files Read**: `scores_v2.json`, `model_history.json`.
- **Cached Functions**:
  - `load_scores_v2()` (`st.cache_data`).
  - `load_model_history()` (`st.cache_data`).
- **Computation**: Static JSON dictionary parsing, formatting into tables and Plotly bar charts.

---

## 6. The Cozy look

The app has a single look, Cozy: leaf green on warm cream, rounded cards, pill buttons, the Nunito font (with a system fallback), and small leaf and sun marks in headings. There is no theme selector. The values live in these places:

- `dashboard/common/theme.py`: plain constants. `COLOURS` (page colours, radii, shadow, button colours), `CHART_COLORWAY`, `MAP_COLOURS` (tile recolouring filter, mask colour, label and legend colours). `style_figure()` and `show_plotly()` apply them to every Plotly chart.
- `dashboard/common/styles.py`: `theme_variables()` writes `COLOURS` as CSS variables (`--bg`, `--accent`, `--input-radius`, ...), and every CSS rule reads those variables. To change a colour or radius, edit `COLOURS` in `theme.py`.
- `.streamlit/config.toml` sets Streamlit's own theme to the same cream and green, so the page does not flash another colour while it loads.

Contrast notes: body text is kept at about 4.5:1 or better. The filled button face is `#43813F` with cream text (4.59:1), the lightest green that passes. Known exception: in-bar value labels on the grouped bar chart.

---

## 7. Layout and sizes

- The map card is sized from the window: `--map-h` in `styles.py` is the window height minus the space above the map (mode bar and metrics), limited to 360 to 1100 px, so the whole map shows on the first screen. The map HTML fills its frame (`FILL_FRAME_CSS` in `map_shapes.py`), and the card has `overflow: hidden`, so corners and the attribution stay inside the border.
- `map_slot()` and `chart_slot()` reserve the same space while a map or chart is loading. Chart heights are in `CHART_HEIGHTS`.
- Narrow screens (under 640 px): three metrics per row, two mode buttons per row.
- Buttons have a raised look (darker bottom edge); hover lifts, press moves down. `prefers-reduced-motion` turns the movement and the loading ring animation off.

---

## 8. Architectural Conventions

1. **Grid Specification**: Dimensions are strictly `67` rows $\times$ `91` columns, at 0.1° resolution.
2. **Orientation**: North-up. Row 0 corresponds to latitude 22.1°N; row 66 corresponds to 15.5°N (`LAT_GRID` is descending). Columns 0 to 90 correspond to 72.5°E to 81.5°E (`LON_GRID` is ascending).
3. **Physical Units**: Forecast and actual arrays store physical values (°C for temperature, mm for rain; rain clipped at 0.0 mm).
4. **Input Cube Normalization**: `cube9_ui.npy` stores normalized z-scores (channels 0–2) and standardized anomalies (channels 3–8).
5. **Spatial Aggregation**: All district and taluka averages use area-weighted fraction sums from `cell_district_overlap.csv` and `cell_taluka_overlap.csv` over land cells only.
6. **Mumbai Fallback**: Districts with zero intersecting land grid cell centroids (such as Mumbai City) fall back to the nearest land cell centroid (`row=31, col=4`, lat 19.0°N, lon 72.9°E).
7. **Rain Bias Multiplier**: Rain scale factor ($k = 1.164$) is applied exclusively to predicted/forecast rainfall. It is never applied to actual observations, temperature, or other variables.

---

## 9. Shared `st.session_state` Keys

| Key | Set in | Read in | Purpose |
| :--- | :--- | :--- | :--- |
| `mode` | `app.py` | `app.py`, `sidebar.py` | Active tab (`map`, `whatif`, `extreme`, `results`). |
| `app_selected_date`, `app_selected_variable` | `sidebar.py` | all tabs | Chosen date and variable; kept across tabs. |
| `rain_bias_corrected` | `rain_toggle.py`, `extremes_view.py` | all tabs | Rain correction on or off (k = 1.164). |
| `loaded_district`, `whatif_loaded_district`, `extreme_loaded_district` | `region_picker.py` (Load button) | the matching tab | Loaded region ("All Maharashtra" or a district). |
| `show_model_cells`, `whatif_show_cells` | `region_picker.py` (Advanced box) | map builders | Show model grid cells in a district view. |
| `results_view_select`, `results_period_select`, `results_measure_select`, `results_var_radio` | `results_view.py` (sidebar) | `app.py`, `results_view.py` | Results tab choices. |
| `intro_shown`, `intro_pending`, `map_warmed_up` | `intro.py`, `map_page.py` | same | One-time flags. |

---

## 10. How to Add a New View

1. Add a module (for example `dashboard/myview_tab/myview_view.py`) with a renderer `render_myview_tab()`.
2. Add the mode key and label to `MODES` in `app.py`, and a branch in `render_tab()` that imports and calls the renderer.
3. Put its sidebar controls in `sidebar.py` (or its own `render_*_controls()` function called from there), guarded by the mode.
4. Draw maps with `map_slot()` and charts with `chart_slot()` and `show_plotly()` so they use the Cozy colours and keep a fixed space.
5. Run `python -m tests.test_bundle_smoke` and `python -m tools.verify_regression`, then look at the new view in the browser.
