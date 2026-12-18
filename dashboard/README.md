# Dashboard

The Streamlit app lives here; `app.py` in the repository root is the entry point (`streamlit run app.py`).

| Folder | Tab or role |
|---|---|
| `common/` | Shared code: data loading, district/taluka aggregation, sidebar and region controls, map helpers, colours (`theme.py`) and CSS (`styles.py`) |
| `map_tab/` | Map View: summary numbers, map, forecast-vs-actual chart, "Why this forecast?" |
| `whatif_tab/` | What-If scenarios |
| `extremes_tab/` | Extreme Events |
| `results_tab/` | Results & Models |

Each tab folder follows the same pattern: `*_logic.py` (calculations), `*_map.py` (maps) and `*_view.py` (layout). See the [architecture guide](../docs/ARCHITECTURE.md).

## Look

The app has one look, Cozy: leaf green on warm cream, rounded cards, pill buttons and the Nunito font. The colours are plain constants in `common/theme.py`, written out as CSS variables by `common/styles.py`; `.streamlit/config.toml` matches them. Edit `COLOURS` in `theme.py` to change the look.
