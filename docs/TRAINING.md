# Training pipeline (Google Colab)

Training was done on a Colab T4 GPU, with Google Drive as persistent storage.

## Drive layout

```
ERA5_01deg/
  cubes, stats.json, climatology, scores
  model_defs.py
  ckpt/                  every checkpoint (per epoch) and ensemble JSONs
ui_ready_bundle_v2/      files copied to the local app
Dataset for Digital Twin/   IMD data and earlier models (not used by the final forecast)
```

## Steps

1. **Export.** Earth Engine exports daily ERA5-Land bands (tmax, tmin, rain, skin temperature, soil moisture, u, v,
   dewpoint, pressure) as GeoTIFFs to Drive. Exports sometimes land in a "(2)" folder.
2. **Build cubes.** Stack GeoTIFFs into `[days, 9, 67, 91]`, mask ocean, compute training-period day-of-year climatology
   (±7-day window) and statistics.
3. **Train.** Load the cube on the GPU, build 7-day windows, train a ResUNet with the hub loss (see MODEL.md).
   `model/unet_model.py` has the standalone training loop (`train_resunet`).
4. **Ensemble.** Train 8 seeds; evaluate each on validation only; average with equal weights.
5. **Evaluate.** MAE/RMSE/bias, % gain over persistence, block-bootstrap confidence intervals, CSI/ETS for heavy rain,
   Brier skill for rain probabilities.
6. **Package.** Copy weights, stats, masks and arrays to `ui_ready_bundle/`.

## Time (rough)

About 10–15 min per network on the Maharashtra grid and 15–30 min on the wide grid (21–24 s/epoch and 28–50 s/epoch measured).
Whole system, roughly 3–6 hours (estimate).

## Environment

Colab used Python 3.13 and PyTorch 2.11; the local app uses Python 3.14.

## Gotchas

* Do not overwrite `H, W`, `land` or `cube9` with other types in the notebook.
* Keep cubes on the GPU; moving them back and forth makes training slow.
* Layer names in `unet_model.py` must not change (weights are keyed by them).
* Save a checkpoint every epoch; Colab sessions disconnect.

## Notebooks

The Colab notebooks are in [`notebooks/`](../notebooks/) and described in the [notebook guide](NOTEBOOKS.md). For the end-to-end route without the prebuilt bundle, see the [rebuild guide](REBUILD.md).
