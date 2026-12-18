# Rebuild guide: reproducing the system without the bundle

The quickest route is to download `ui_ready_bundle.zip` from the [latest release](https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin/releases/latest)
([setup guide](SETUP.md)). This guide is for building the pieces yourself.

## What you can and cannot reproduce

| Piece | Reproducible? | Notes |
|---|---|---|
| Input data cubes | Yes | From Google Earth Engine; needs a free account and a Cloud project |
| Boundary files, masks, overlap tables | Yes | `python -m tools.build_boundary_assets` (needs the district and taluka boundary files) |
| Trained networks | Approximately | Same recipe and seeds give very similar, not bit-identical, weights. The notebook that trained the 8 hub ResUNets was not saved, so `model/unet_model.py` is a reconstruction |
| Published scores | Approximately | Expect results within about ±0.01 °C / ±0.05 mm of the tables, not exact matches |
| Dashboard arrays (`forecast.npy` etc.) | Yes | Produced by running the trained networks over the cube |

## Steps

1. **Environment.** Follow the [setup guide](SETUP.md) for the dashboard, and use a Google Colab T4 GPU (or any CUDA GPU) for training.
2. **Export ERA5-Land.** In Google Earth Engine, export daily `ECMWF/ERA5_LAND/DAILY_AGGR` bands (tmax, tmin, rain, skin temperature, soil moisture,
   u, v, dewpoint, pressure) for lon 72.5–81.5, lat 15.5–22.1 at 0.1°, 2000-01-01 onward. Cells: [notebooks 2 and 3](NOTEBOOKS.md), details in [DATA.md](DATA.md).
3. **Build cubes and statistics.** Stack the GeoTIFFs into `[days, 9, 67, 91]`, mask the ocean, compute day-of-year climatology (±7-day window) and normalisation statistics ([TRAINING.md](TRAINING.md), steps 1–2).
4. **Train.** Train 8 ResUNets with the hub loss and different seeds, using `train_resunet` in [`model/unet_model.py`](../model/unet_model.py); keep layer names unchanged.
   Train on 2000–2018, choose settings on 2019–2021, and score 2022–2025 only once.
5. **Optional rain networks.** For the full final system, build the wide-domain cube (lat 12–24, lon 70–84) with SST indices and train the `wd_s1…8` networks
   (notebooks 4 and 5).
6. **Create the arrays.** Run the networks over the cube to produce forecast and actual arrays, masks and per-cell skill; then build the boundary assets.
7. **Package.** Arrange the files as in [DATA.md](DATA.md) under `ui_ready_bundle/`, then check:
   ```bash
   python -m tests.test_bundle_smoke
   python -m tools.verify_regression    # will differ if your weights differ; refresh tools/regression_baseline.txt for your bundle
   ```

## Cost

A few hours of GPU time in total (about 10–15 min per temperature network, 15–30 min per wide network), plus Earth Engine export time.
