# Experiment log

This page is the compact table version. The full narrative, including the IMD-based first phase and the rain-network and wide-domain experiments, is in [PROJECT_HISTORY.md](PROJECT_HISTORY.md).

All numbers are from the training logs. "val" = validation 2019–2021 (loss on the normalised scale, lower is better);
"test" = 2022–2025 MAE in physical units. Differences between seeds are around ±0.002 in validation loss.

## 1. Ensemble progression (test MAE)

| System | tmax °C | tmin °C | rain mm | gain vs persistence (tmax / tmin / rain) |
|---|---|---|---|---|
| Persistence | 0.899 | 0.668 | 3.075 | – |
| Simple trend | – | – | – | 3.4 / 2.6 / 3.7 % |
| Single ConvLSTM | 0.834 | 0.634 | 2.759 | 7.3 / 5.0 / 10.3 % |
| 5 ConvLSTMs averaged | 0.800 | 0.589 | 2.714 | 11.0 / 11.8 / 11.7 % |
| 7 averaged | 0.790 | 0.579 | 2.655 | 12.2 / 13.3 / 13.7 % |
| 9 (incl. residual variants) | 0.785 | 0.565 | 2.652 | |
| Mixed ensemble (v4) | 0.769 | 0.556 | 2.553 | 14.5 / 16.7 / 17.0 % |
| Hub loss × 2 ResUNets | 0.709 | 0.519 | 2.417 | |
| × 4 | 0.693 | 0.509 | 2.406 | |
| × 6 | 0.690 | 0.506 | 2.401 | |
| **× 8 (final temperature system)** | **0.687** | **0.506** | **2.395** | 23.6 / 24.2 / 22.1 % |
| + wide-domain rain networks (final) | 0.687 | 0.506 | **2.329** | |

2026 preliminary hindcast gain over persistence: 23.4 / 22.9 / 19.8 %.

## 2. ConvLSTM variants (validation loss)

| Variant | What changed | Why tried | val |
|---|---|---|---|
| base | 2×32, 7-day, 9 channels | baseline | 0.2194 |
| seed2 | new seed | measure noise | 0.2194 |
| h64 | 64 hidden channels | more capacity | 0.2215 (worse) |
| lag14 | 14-day history | longer memory | 0.2192 (no gain) |
| tgt_only | only tmax/tmin/rain as inputs | do the extra channels help? | 0.2324 (worse – extra channels help) |
| p64 | 64×64 patches | more spatial context | 0.2176 |
| full | whole-map training | remove patch edge effects | 0.2142 |
| full2 | whole-map, second seed | | 0.2109 (mean 0.2125) |
| p12 / p14 | 12 / 14 extra input variants | | 0.2192 / 0.2147, 0.2131 / 0.2132 |
| res | residual output | learn only the change | 0.2140 / 0.2160 |

## 3. U-Net family (validation loss)

| Model | val |
|---|---|
| U-Net (2 seeds) | 0.2024 / 0.2025 |
| ResUNet (2 seeds) | 0.1999 / 0.1975 |
| ResUNet, MSE control (regres) | 0.1988 / 0.2004 |

## 4. Loss variants (rain)

| Variant | Huber δ | Rain val MAE (mm) |
|---|---|---|
| ctl | squared error, temperature-weighted (control; val loss 0.204 on a different scale) | – |
| d25 | 0.25 | 2.375 |
| hub (adopted) | 0.5 | 2.397 |
| d100 | 1.0 | 2.454 |

Validation, two networks each: Huber (δ = 0.5, 2:1 temperature weights) 0.728 / 0.517 / 2.397; squared error with the same weights 0.832 / 0.575 / 2.532; squared error with equal weights 0.825 / 0.571 / 2.571. So Huber is about 10–13 % better for temperature and 5–7 % for rain. The choice of δ barely matters.
`ctl` is the squared-error control (confirmed from the figure code in the notebooks and the saved run label), not δ = 0.5.

## 5. What did not help

* Extra radiation / heat data, terrain, 14-day history, larger networks, dropout.
* Mixing older ConvLSTM designs into the final ResUNet average.
* Bias corrections (×1.164 rain scale, constant offsets, isotonic): the rain scale removes the average dry bias
  but costs about 0.11 mm in MAE, so scores are reported **without** correction (the dashboard has an optional toggle).

## 6. What helped, in order of size

1. Whole-map U-Net (sees all of Maharashtra) instead of patch ConvLSTM
2. Hub loss (Huber on rain)
3. Averaging 8 networks
4. Residual output (predict the change from yesterday)
5. Wide domain + SST for rain

## 7. Rain findings

Single-day onset misses are a persistence limitation. ERA5-Land is wetter than IMD on average but lower in the
extreme tail. July 2026 totals (440–494 mm per cell) look overstated against gauge reports (~90–203 mm).
