# Project history: how the system was built

This is the full story of the project, reconstructed from the five Colab notebooks (see [NOTEBOOKS.md](NOTEBOOKS.md)).
It records what was tried, what the numbers were, and why each decision was made. Every number comes from a notebook output.

**Reading the numbers.** MAE = mean absolute error over land cells, in °C for tmax/tmin and mm/day for rain. Scores from
phase 1 (IMD targets, 27×37 grid) and phases 2–5 (ERA5-Land targets, 67×91 grid) are **not comparable**, because the target
data and the grid are different.

---

## Overview

| Phase | Target data | Grid | Notebook | Outcome |
|---|---|---|---|---|
| 1. First system | IMD gridded observations (+ ERA5-Land inputs) | 27×37 at 0.25° | `01_imd_baselines_convlstm` | ConvLSTM ensemble beats linear baselines; first UI bundle |
| 2. Rebuild on ERA5-Land | ERA5-Land only | 67×91 at 0.1° | `02_era5_land_rebuild_unet` | Whole-map U-Net/ResUNet beats patch ConvLSTM; UI bundle v2 |
| 3. Loss, ensembles, bias tests | ERA5-Land | 67×91 | (hub-loss training notebook not included) + `03_bias_sst_arco_experiments` | Huber rain loss; 8-ResUNet ensemble |
| 4. Rain networks | ERA5-Land + SST indices | 67×91 | `04_rain_networks_first_final` and `03` | 84-channel rain network, probabilities, first final system |
| 5. Wide domain (v2) | ERA5-Land + SST indices | 120×140 | `05_wide_domain_v2_final` | Final system, full evaluation |

---

## Phase 1. First system on IMD data (27×37 grid)

**Data.** IMD gridded daily rainfall (0.25°) and IMD maximum/minimum temperature (1°), read with `imdlib`. The IMD fill value
99.9 was masked and negative rain removed. Temperature was interpolated onto the rain grid (129×135 over India) and the grid
cropped to Maharashtra (lat 15.5–22.0, lon 72.5–81.5), giving **27×37 cells at 0.25°**. Normalisation used training-period
mean and standard deviation. Chronological split: train 2000–2018 (6,940 days), validation 2019–2021 (1,096), test 2022–2025 (1,461).

**Baselines.** On validation, XGBoost on lagged values did not beat persistence for tmax (0.846 vs 0.813) or rain
(4.082 vs 4.042). Tuned XGBoost was worse (0.861, 0.630, 4.131).

**ConvLSTM.** A single ConvLSTM layer scored 0.838 / 0.715 / 4.272 (as logged, validation split); two stacked layers
(hidden 32, 32) scored 0.797 / 0.591 / 3.486, and on the test set 0.755 / 0.577 / 3.383. The model was trained on 32×32 patches
with a masked MSE loss (ocean excluded), Adam 5e-4, learning-rate halving on plateau, early stopping.

**Experiments added one at a time (test MAE tmax / tmin / rain):**

| Experiment | Test MAE | Verdict |
|---|---|---|
| 2-layer ConvLSTM, 3 channels (tmax, tmin, rain) | 0.755 / 0.577 / 3.383 | reference |
| + terrain (elevation, slope), 5 channels | 0.752 / 0.593 / 3.466 | no gain |
| + sea-surface temperature through FiLM layers (trained 2015–2019 only, because SST was limited) | control 0.766 / 0.585 / 3.478; FiLM 0.797 / 0.637 / 3.502 | worse than its own control |
| + ERA5-Land variables as raw values (skin temperature etc.) | 0.971 / 0.973 / 3.520 | bias from distribution shift (tmax bias −0.24, tmin −0.57) |
| ERA5-Land as **day-of-year anomalies** (train 2015–2018) | 0.820 / 0.685 / 3.433 | shift removed |
| Anomalies, trained on 19 years (2000–2018), 7 channels | 0.774 / 0.568 / 3.362 | more years helped |
| + dewpoint and pressure, **9 channels** | 0.758 / 0.542 / 3.361 | best single model |
| 12 channels: + solar radiation, sensible and latent heat flux, with an energy-balance penalty | not kept | abandoned, data deleted (2.7 GB) |

**Why anomalies.** The raw skin-temperature input drifted between the training period and the test period, which biased the
forecast. Subtracting the day-of-year climatology (from training years only, ±7-day window, with a floor on the standard
deviation) removed the drift. This is the same input design the final system uses.

**Hyperparameter sweep (9 channels, test):** hidden 48 (0.767 / 0.541 / 3.305), weight decay 1e-5 (0.755 / 0.552 / 3.388),
lr 3e-4 with patience 10 (0.766 / 0.552 / 3.535), all three together (0.756 / 0.576 / 3.396). No variant improved all three
variables, so the baseline [32, 32] was kept.

**Ensemble.** Averaging 5 variants gave **0.729 / 0.518 / 3.297** on the test set. The spread between members was used as an
uncertainty estimate: the correlation between spread and actual error was 0.160 (tmax), 0.133 (tmin) and 0.508 (rain).

**Against linear baselines (test):**

| | tmax | tmin | rain |
|---|---|---|---|
| Persistence | 0.791 | 0.643 | 4.532 |
| Minimal linear | 0.765 | 0.623 | 3.677 |
| Full linear | 0.755 | 0.618 | 3.698 |
| ConvLSTM ensemble | **0.729** | **0.518** | **3.297** |

The first dashboard bundle (27×37 grid) was built at the end of this phase.

---

## Phase 2. Rebuild on ERA5-Land at 0.1° (67×91 grid)

**Why the rebuild.** In phase 1 the targets were IMD observations (temperature originally at 1°, interpolated) while many inputs
were ERA5-Land. Phase 2 put everything on one dataset and one finer grid: ERA5-Land `ECMWF/ERA5_LAND/DAILY_AGGR` exported from
Google Earth Engine as monthly GeoTIFFs, 2000-01-01 to 2026-09-24 (9,764 days), **67×91 cells at 0.1°, 5,661 land cells**.

**Data checks.** Tmax range 15.1–47.3 °C, tmin 3.9–35.3 °C, rain 0–494 mm; no day with tmin > tmax; 30.3 % of land cell-days have
at least 1 mm of rain; skin temperature correlates 0.928 with tmax; dewpoint never exceeds tmax. One missing monthly file
(June 2009) was found and recovered. Tiny negative rain values from the reanalysis were clipped to zero.

**Baselines on this grid (test):** persistence 0.899 / 0.668 / 3.075; linear and ridge-style baselines improve temperature by only a few percent.

**ConvLSTM on ERA5-Land.** Single network: 0.834 / 0.634 / 2.759 (7.3 / 5.0 / 10.3 % better than persistence).

**Variants (validation loss, lower is better):**

| Variant | What changed | Why | Val loss |
|---|---|---|---|
| base | 2×32, 7-day window, 9 channels, patches | reference | 0.2194 |
| seed2 | different seed | measure noise | 0.2194 |
| h64 | hidden 64 | capacity | 0.2215 |
| lag14 | 14-day window | longer memory | 0.2192 |
| tgt_only | only tmax, tmin, rain | do the extra inputs matter? | 0.2324 |
| p64 | 64×64 patches | more context | 0.2176 |
| full, full2 | whole map as one sample, batch 8 | remove patch borders | 0.2142, 0.2109 |
| p12 / p14 | extra heat-flux (12 ch) and terrain (14 ch) inputs | physics and terrain | 0.2192/0.2147, 0.2131/0.2132 |
| res | output = yesterday + learned change | easier target | 0.2140, 0.2160 |

Averaging helps more than any single change: 5 ConvLSTMs 0.800 / 0.589 / 2.714; 7 networks 0.790 / 0.579 / 2.655;
9 with residual variants 0.785 / 0.565 / 2.652 (test).

**U-Net and ResUNet.** Replacing the recurrent network with a 2-D U-Net that takes all 7 × 9 = 63 inputs as channels and sees the
whole state: validation loss 0.2024 / 0.2025 (U-Net), and about 0.198–0.200 for the residual version (ResUNet). Mixing U-Nets into the
ConvLSTM ensemble: test 0.770 / 0.567 / 2.584.

**ERA5-Land versus IMD rainfall** (a check on how far reanalysis rain can be trusted). On the test years ERA5-Land
reaches about 0.72–0.84 of IMD at the 99.9th percentile (by year) and is lower in the extreme tail: of 5,057 cell-days with IMD ≥ 64.5 mm,
ERA5-Land also had ≥ 64.5 mm in 25 %. A one-day timing offset between the datasets (UTC day against IMD's 08:30 IST day) matters:
correlation of 0.555 with ERA5 shifted by −1 day against 0.444 unshifted (southern cells).
July 2026 ERA5-Land totals (440–494 mm per cell) also look overstated against gauge reports (about 90–203 mm).

**Bundle v2.** The 8 ResUNets, their forecasts for 2022-01-01 onward, the observed values and the nine-channel inputs were packaged
as `ui_ready_bundle_v2` (0.51 GB): Maharashtra-only MAE 0.672 / 0.503 / 2.403 against persistence 0.884 / 0.672 / 3.073.
The packaged 8-model forecast reproduces the notebook forecasts to within 0.004 °C / 0.065 mm. Drive was tidied, moving
old checkpoints and the 0.25° folders to `_archive`.

---

## Phase 3. Loss function and ensembles

Training code for this phase is in the standalone [`model/unet_model.py`](../model/unet_model.py); the original notebook cells are
not included in the five supplied notebooks.

* **Hub loss.** `(2·MSE on tmax/tmin + Huber(δ = 0.5) on rain) / 3 + 0.01 · penalty`. The Huber term stops a handful of extreme
  rain cells from dominating the gradient. It was the largest single gain. On validation (two networks each) the Huber run reached tmax 0.728 / tmin 0.517 / rain 2.397, against 0.832 / 0.575 / 2.532 for the squared-error run with the same 2:1 temperature weights, and 0.825 / 0.571 / 2.571 for squared error with equal weights: about 10–13 % better for temperature and 5–7 % for rain.
* **δ comparison (validation).** δ = 0.25 → rain MAE 2.375; δ = 0.5 (adopted) → 2.397; δ = 1.0 → 2.454. The control `ctl` is the
  squared-error run (loss scale 0.204, labelled "Squared error, temperature weighted" in the figure code), not δ = 0.5. The δ choice barely matters.
* **Eight seeds.** Averaging 2, 4, 6 and 8 hub ResUNets: test MAE 0.709 / 0.519 / 2.417; 0.693 / 0.509 / 2.406; 0.690 / 0.506 / 2.401;
  **0.687 / 0.506 / 2.395**.
* **Ensemble selection** always used validation data only; the test set was scored once.
* **Things that did not help:** bias corrections (rain scale ×1.164 removes the average dry bias but costs about 0.11 mm in rain MAE;
  an isotonic rain correction made validation rain worse, 2.379 → 2.491); fitting ensemble weights on validation (0.703 / 0.501 / 2.357,
  in-sample only, not adopted).

On validation the 8 ResUNets reach 0.706 / 0.503 / 2.379 against persistence 0.943 / 0.682 / 3.042 (25.1 / 26.3 / 21.8 % better).

---

## Phase 4. Dedicated rain networks (`hr_*`)

Rain is the hardest variable, so a second family was built: a ResUNet with **84 input channels** (the 9 ERA5-Land channels
plus three sea-surface-temperature indices, as 7 days × 12 maps) and **five outputs**: tmax change, tmin change, rain change on a
`log(1 + mm)` scale, and two logits for rain > 15.5 mm and > 64.5 mm. Loss: heavy-rain weights (2, 4) on days above those
thresholds plus a BCE term (0.3) on the logits; probability biases initialised at −2.8 and −5.5 (the event base rates).

**SST indices** are from NOAA OISST, averaged over the Arabian Sea (east and west boxes) and Bay of Bengal, as anomalies
standardised on the training years.

**Validation results:**

| Model | tmax | tmin | rain | Brier > 15.5 mm |
|---|---|---|---|---|
| Persistence | 0.943 | 0.682 | 3.042 | – |
| 8 hub ResUNets | 0.706 | 0.503 | 2.379 | – |
| `hr_v1` (with SST) | 0.784 | 0.546 | 2.741 | 0.042 |
| `hr_v2` (without SST) | 0.806 | 0.561 | 2.707 | 0.041 |
| `hr_A` | 0.774 | 0.539 | 2.567 | 0.0414 |
| `hr_log` (log1p target) | 0.770 | 0.539 | 2.485 | 0.0413 |
| ensemble of 8 `hr_log` | 0.734 | 0.516 | 2.384 | 0.0398 |

An attention variant of the rain network (three seeds, `attn_s1`–`s3`) added to the eight `hr_log` networks changed the ensemble only from 2.384 to 2.381 mm. Weights (2, 3, 0.1) and (3, 6, 0.1) did not beat the chosen (2, 4, 0.3). Activation, width and learning-rate tuning (`tu_*`: SiLU, ReLU, width 48, lr 3e-4 / 8e-4)
gave no meaningful gain.

**Extra atmosphere fields.** CAPE, total column water vapour, and 850 hPa wind and humidity were downloaded from the ARCO-ERA5 archive
(about 76 s per year) and tested as inputs: `hr_D` (SST + CAPE + tcwv) 0.784 / 0.537 / 2.560 against `hr_A` 0.774 / 0.539 / 2.567, so no gain. The
Copernicus CDS API was also tried first; the ARCO route was faster.

**First final system (test, 2022–2025).** Temperatures from the 8 hub ResUNets, rain blended 50/50 with the `hr_log` ensemble
(`blend_rain = 0.5` in `final_bundle/config.json`; weights fitted on 2019–2020, checked on 2021): 0.687 / 0.506 / **2.352**, with Brier scores for heavy rain below climatology (0.0378 against 0.0663 for > 15.5 mm).
Packaged as `final_bundle`.

---

## Phase 5. Wide domain and the final system (v2)

**Idea.** Rain over Maharashtra depends on moisture and circulation outside the state, so the rain networks were given a larger
domain: **120×140 cells (lat 12–24, lon 70–84)**, 81 Earth Engine export tasks, a 1.97 GB cube. The Maharashtra grid sits inside it at row 19, column 24 and
matches the old data to within 0.002.

**Wide rain networks** (`wd_s1` … `wd_s8`): validation rain 2.399 for one network; ensembles of 4, 6 and 8: 2.301, 2.301, **2.306**
(tmax 0.719, tmin 0.513). The wide-domain ensemble had better heavy-rain skill and lower bias than the narrow one.

**Blending (tested, not adopted).** Rain from the temperature ensemble and the wide ensemble was blended with weights fitted on 2019–2020 and checked on 2021
(a 3-way fit gave old 0.2, `hr_log` 0.0, wide 0.8). The shipped final system uses the wide ensemble alone. A season-dependent blend (monsoon 0.45, rest of year 1.0) changed 2021 MAE only from 2.110 to 2.088 and was
not pursued. Isotonic recalibration of the probabilities made Brier scores slightly worse and was not adopted.

**Offshore moisture boxes** (TCWV, CAPE, 850 hPa wind, sea-level pressure over three boxes) were tried as extra inputs: `of_s1`
2.445 against `wd_s1` 2.398, so no gain.

**Final system.** Temperature from the 8 hub ResUNets; rain amount and the two heavy-rain probabilities from the **8 wide networks alone** (`model/final_system.py`: no blend with the temperature ensemble; the bundle's `config.json` has no blend weight). A blend with the temperature ensemble's rain was tested but not used.

| Period | tmax | tmin | rain | Brier > 15.5 mm (climatology) |
|---|---|---|---|---|
| Test 2022–2025, persistence | 0.899 | 0.668 | 3.075 | – |
| Test 2022–2025, ridge baseline | 0.869 | 0.618 | 3.084 | – |
| Test 2022–2025, 8 ResUNets | 0.687 | 0.506 | 2.394 | – |
| **Test 2022–2025, final system** | **0.687** | **0.506** | **2.329** | 0.0373 (0.0663) |
| 2026 hindcast (267 days), persistence | 0.872 | 0.625 | 2.460 | – |
| **2026 hindcast, final system** | **0.668** | **0.482** | **1.907** | 0.0241 (0.0483) |

Gains over persistence on the test set: **23.6 % (tmax), 24.2 % (tmin), 24.3 % (rain)**, with 95 % block-bootstrap intervals
[22.1, 25.0], [22.5, 25.6] and [22.3, 26.4]. On the 2026 hindcast: 23.3, 22.9 and 22.5 %.

95 % intervals for MAE on the test set: tmax 0.687 [0.658, 0.717], tmin 0.506 [0.486, 0.525], rain 2.329 [1.942, 2.781]. Against ridge
the paired MAE difference is −0.182, −0.111 and −0.755 (final system better in all three).

**Heavy rain (test).** For rain ≥ 15.5 mm the critical success index (CSI) is 0.438 against 0.340 for persistence and 0.329 for ridge;
for rain ≥ 64.5 mm it is 0.136 against 0.121 (persistence), 0.104 (ridge) and 0.000 (climatology). Very heavy rain remains hard to forecast.

**By region (rain MAE, final system / persistence):** north (≥ 20°N) 2.482 / 3.332, middle (18–20°N) 2.361 / 3.119, south (< 18°N) 2.164 / 2.807.

**Resources.** On a Colab T4 a temperature ResUNet uses 0.25 GB at batch 8 and a wide rain network 0.6 GB. Epoch time was about 17–18 s (temperature
ResUNet), 21 s (84-channel Maharashtra grid) and 28–59 s (wide grid).

---

## Decisions in one list

1. Use anomalies, not raw values, for slowly changing inputs (removes distribution shift).
2. Train on the whole map; patches hide spatial context.
3. Predict yesterday + change (residual output).
4. Use Huber loss on rain.
5. Average many networks; choose members on validation only.
6. Score the test set once; report validation and test separately.
7. Do not use bias corrections in the reported scores.
8. Keep terrain, 12-channel physics, FiLM-SST, CAPE/tcwv, 14-day history, bigger networks and offshore boxes out: none improved validation.
9. Use SST indices and a wider domain only for the rain networks.
