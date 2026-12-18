# Notebooks guide

The `notebooks/` folder holds the five Google Colab notebooks used to build the project, renamed so that their numbers follow
the order the work was done. Outputs were stripped (so the files are small and contain no personal paths), and secrets were
replaced by placeholders. The numbers each notebook produced are recorded in [PROJECT_HISTORY.md](PROJECT_HISTORY.md).

**These are working notebooks, not a one-click pipeline.** They mount Google Drive, use fixed Drive paths, and were run cell by cell,
sometimes out of order, with some cells re-run after a Colab restart. To reproduce a result, follow the history document for the order
and read the cell you need.

| # | File | Original name | Phase | What it does |
|---|---|---|---|---|
| 1 | `01_imd_baselines_convlstm.ipynb` | Digital_twin | 1 | IMD data → NetCDF, XGBoost baselines, ConvLSTM, terrain, SST (FiLM), ERA5-Land inputs as anomalies, 9-channel model, hyperparameter sweep, 5-model ensemble, uncertainty, linear baselines, first UI bundle |
| 2 | `02_era5_land_rebuild_unet.ipynb` | Digital_twin_2 | 2 | ERA5-Land 0.1° cubes, ConvLSTM variants, patch vs whole-map training, ResNet/U-Net/ResUNet, ensembles, Drive clean-up, UI bundle v2, ERA5 vs IMD rainfall check, Earth Engine export script |
| 3 | `03_bias_sst_arco_experiments.ipynb` | digi_twin_3 | 3–4 | Report figures, final-ensemble scoring tools, isotonic rain correction test, SST download and indices, Copernicus CDS and ARCO-ERA5 downloads (CAPE, tcwv, 850 hPa), `hr_*` rain-network experiments, SiLU test, wide-domain Earth Engine export |
| 4 | `04_rain_networks_first_final.ipynb` | Temp | 4 | Rain-network tuning (`tu_*`), `hr_log` log-rain model and 8 seeds, blend weights, **first final system and `final_bundle`**, wide-domain cube build, first wide networks |
| 5 | `05_wide_domain_v2_final.ipynb` | digi_twin_wide | 5 | Loss-variant check (d25/d100), per-seed scores, baselines and bootstrap tables, library versions, GPU memory, wide-network seeds 4–8, blending, **final system and `final_bundle_v2`**, regional and seasonal analysis, offshore-box test, CSI/ETS and confidence intervals |

## Key cells

**Notebook 1 (`01_…`, 295 cells)**
* Cells 1–22: IMD `.grd` files to NetCDF, 99.9 fill value masking, unified tmax/tmin/rain dataset.
* Cells 26–41: splits (2000–2018 / 2019–2021 / 2022–2025), statistics, XGBoost baseline.
* Cells 89–110: ConvLSTM classes, masked loss, training loop, stacked model.
* Cells 111–141: terrain and SST (FiLM) experiments.
* Cells 142–204: ERA5-Land inputs, climatology anomalies with standard-deviation floors, 19-year training.
* Cells 205–225: dewpoint and pressure, 9-channel model.
* Cells 233–255: hyperparameter sweep, 5-model ensemble, uncertainty calibration.
* Cells 259–269: 12-channel physics experiment (abandoned).
* Cells 270–284: loading the final model, district assignment, clean-up of unused data, and the first UI bundle.
* Cells 285–293: linear baselines and final comparison.

**Notebook 2 (`02_…`, 51 cells)**
* Cells 2–8: build target and input cubes from the GeoTIFFs, land mask, statistics.
* Cells 10–16: ConvLSTM network and training; ensembles of variants.
* Cells 19–33: patch size, whole-map training, extra channels, residual models.
* Cells 34–35: U-Net and ResUNet.
* Cells 38–42: Drive archive and clean-up.
* Cells 43–47: UI bundle v2 and its checks.
* Cell 48–49: ERA5-Land versus IMD rainfall comparison.
* Cell 50: Earth Engine script (JavaScript) for a point rainfall check.

**Notebook 3 (`03_…`, 40 cells)**
* Cells 4–10: load the saved final ensemble and define scoring helpers.
* Cells 11–12: isotonic rain bias correction.
* Cells 17–19: sea-surface-temperature download and the three SST indices.
* Cells 21–23, 31–35: CDS and ARCO-ERA5 downloads and the CAPE/tcwv fields.
* Cells 24–30, 36–37: rain-network (`hr_*`) experiments.
* Cells 38–39: wide-domain Earth Engine export.

**Notebook 4 (`04_…`, 18 cells)**
* Cells 2–5: network tuning and the log-rain network.
* Cell 6: blend weights fitted on 2019–2020, checked on 2021.
* Cell 8: the **first final scoring** of the test set.
* Cells 9–10: package and verify `final_bundle`.
* Cells 11–16: wide-domain download, cube build and first wide networks.

**Notebook 5 (`05_…`, 23 cells)**
* Cells 6–7: scores per seed, baselines and confidence-interval tables.
* Cell 8: environment and library versions (Python 3.13, PyTorch 2.11).
* Cells 11–13: wide networks, seeds 4–8.
* Cell 15: the **final scoring** of the test set and 2026 hindcast.
* Cells 16–17: package and verify `final_bundle_v2`.
* Cells 18–22: regional, seasonal and calibration analysis; offshore-box test; bootstrap CIs.

## Not included

* The notebook (or cells) that trained the eight hub ResUNets (`hub_s1`–`hub_s8`), the control (`ctl`), the Huber-δ runs (`d25`, `d100`) and the attention
  runs (`attn_s*`), and that built the ensemble files `ensemble_v3` … `ensemble_v6`. It is not saved in Google Drive (`Colab Notebooks/` has only the
  notebooks supplied here and an empty `last.ipynb`); the checkpoints and `*_done.json` files of those runs do exist (see [CHECKPOINTS.md](CHECKPOINTS.md)).
  The equivalent training code is in [`model/unet_model.py`](../model/unet_model.py).
* The Earth Engine export script used for the first 0.1° ERA5-Land download (only the later wide-domain export is in the notebooks).

`model_defs.py`, the final-system code and the saved scores are in `model/` and `results/`.

## Setup for running a notebook

1. Open the notebook in Google Colab and select a **T4 GPU** runtime (`Runtime → Change runtime type`).
2. Mount Drive when asked. Paths assume `MyDrive/ERA5_01deg/` for cubes and checkpoints, `ERA5_wide_cube/` for the wide domain, and
   `Dataset for Digital Twin/` for the IMD data.
3. For Earth Engine cells, replace `YOUR_GEE_PROJECT` with your own Google Cloud project and run `ee.Authenticate()`.
4. For Copernicus CDS cells, create an API token at the CDS website and put it in the `TOKEN` placeholder. **Never commit a real token**; if one is
   ever committed, revoke it and create a new one.

## Environment (recorded in notebook 5)

Python 3.13.16, PyTorch 2.11.0 (CPU build in the session where it was recorded), NumPy 2.1.3, pandas 2.2.3, SciPy 1.16.3,
xarray 2025.12.0, rasterio 1.5.2, scikit-learn 1.6.1, matplotlib 3.10.0, gcsfs 2025.12.0, earthengine-api 1.7.39.
Training ran on a Tesla T4.
