# Model and Evaluation Documentation

This document specifies the dataset sources, model architecture, training configuration, evaluation metrics, and ablation findings for the Maharashtra Digital Climate Twin next-day forecasting model.

---

## 1. Overview

The forecasting model predicts next-day surface weather variables across the state of Maharashtra at approximately 11 km spatial resolution ($0.1^\circ$ grid, 67 rows $\times$ 91 columns, EPSG:4326, north-up).

- **Targets**: Maximum daily 2m temperature (`tmax`, $^\circ\text{C}$), minimum daily 2m temperature (`tmin`, $^\circ\text{C}$), and total daily precipitation (`rain`, $\text{mm/day}$).
- **Ensemble Architecture**: 8 residual U-Nets (`hub_s1` through `hub_s8`) trained with different random initializations whose raw physical predictions are averaged.
- **Input Window**: 7 consecutive antecedent days ($t-6$ through $t$) across 9 normalized atmospheric and surface channels ($7 \times 9 = 63$ total input channels).
- **Target Days**: 1-day ahead forecast ($t+1$).

---

## 2. Dataset & Channels

### Source & Grid Specifications
- **Data Source**: ERA5-Land daily aggregated reanalysis extracted via Google Earth Engine (`ECMWF/ERA5_LAND/DAILY_AGGR`).
- **Spatial Grid**: $67 \times 91$ cells covering latitude $15.5^\circ\text{N}$ to $22.1^\circ\text{N}$ and longitude $72.5^\circ\text{E}$ to $81.5^\circ\text{E}$.
- **Grid Resolution**: $0.1^\circ \times 0.1^\circ$ (~11 km).
- **Active Land Domain**: 5,661 valid land cells in the bounding box (`data/land_mask.npy`); ocean and outside bounding cells are masked out.
- **Day Boundary Alignment**: ERA5-Land daily aggregation ends at 00:00 UTC (05:30 IST), whereas IMD standard observational rainfall days end at 08:30 IST (a 3-hour offset). Target values match station records dated $D+1$ morning.

### Input Channels (9 channels per day)
Channel order in `cube9_ui.npy` (`[T, 9, 67, 91]`):
1. **Channel 0 (`tmax`)**: Daily maximum 2m air temperature ($^\circ\text{C}$), normalized via global target z-score: $(x - 31.673) / 4.371$.
2. **Channel 1 (`tmin`)**: Daily minimum 2m air temperature ($^\circ\text{C}$), normalized via global target z-score: $(x - 21.440) / 4.039$.
3. **Channel 2 (`rain`)**: Daily precipitation sum ($\text{mm}$), normalized via global target z-score: $(x - 3.044) / 9.285$.
4. **Channel 3 (`skin_temp`)**: Skin temperature ($^\circ\text{C}$), normalized as day-of-year anomaly in standard deviation units against historical daily climatology (`clim.npz`).
5. **Channel 4 (`soil_moisture`)**: Volumetric soil water layer 1 ($0\text{--}7\,\text{cm}$, $\text{m}^3/\text{m}^3$), normalized as day-of-year anomaly in standard deviation units.
6. **Channel 5 (`u_wind`)**: 10m eastward wind component ($\text{m/s}$), normalized as day-of-year anomaly in standard deviation units.
7. **Channel 6 (`v_wind`)**: 10m northward wind component ($\text{m/s}$), normalized as day-of-year anomaly in standard deviation units.
8. **Channel 7 (`dewpoint`)**: 2m dewpoint temperature ($^\circ\text{C}$), normalized as day-of-year anomaly in standard deviation units.
9. **Channel 8 (`pressure`)**: Surface pressure ($\text{hPa}$), normalized as day-of-year anomaly in standard deviation units.

*(Note: Channels 7 and 8 swap positions relative to legacy v1 channel maps).*

---

## 3. Data Splits

The historical timeline is divided into strictly chronological splits to eliminate temporal leakage:
- **Training Set**: 2000–2018 (19 years, 6,940 days).
- **Validation Set**: 2019–2021 (3 years, 1,096 days) used for early stopping, architectural selection, and calibrating the rain scaling factor ($k = 1.164$).
- **Test Set**: 2022–2025 (4 years, 1,461 days) completely held-out out-of-sample evaluation.
- **Hindcast / Operational Evaluation**: 2026-01-01 to 2026-09-24 (267 days) evaluated as preliminary near-real-time hindcast.

---

## 4. Model Architecture & Training

### Architecture: `ResUNet`
- **Base Architecture**: 2D U-Net with 3 downsampling stages and skip connections (`ui_ready_bundle/model_defs.py`).
- **Base Channels ($b$)**: 32 (stages: $32 \rightarrow 64 \rightarrow 128 \rightarrow 256$).
- **Convolutional Blocks**: Two $3 \times 3$ 2D convolutions per stage with GroupNorm (8 groups) and GELU activations.
- **Residual Formulation**: The network learns the difference from yesterday's target state:
  $$\hat{Y}_{t+1} = X_{t, [0:3]} + \mathcal{F}_{\theta}(X_{t-6:t})$$
  The final projection layer weights and biases are initialized to zero, ensuring training begins exactly from persistence.
- **Parameter Count**: Approximately 1.95M parameters per model instance ($\times 8$ models in ensemble = ~15.6M total ensemble parameters).

### Training Configuration & Loss Function
- **Optimizer**: AdamW with cosine learning rate schedule.
- **Loss Function**: Multi-task composite loss with rain-tolerant loss formulation:
  - $L_{\text{tmax}} = \text{Smooth L1} / \text{Huber}(\delta = 1.0)$
  - $L_{\text{tmin}} = \text{Smooth L1} / \text{Huber}(\delta = 1.0)$
  - $L_{\text{rain}} = \text{Huber}(\delta = 0.5)$
- **Rain-Tolerant Formulation**: The Huber loss on precipitation with delta 0.5 prevents gradient explosion on convective monsoon downpours while preventing the network from collapsing to zero-precipitation predictions.

---

## 5. Evaluation Results

All evaluation metrics are computed over valid Maharashtra land cells against ERA5-Land reanalysis targets.

### Test Period (2022–2025)
*Source: `ui_ready_bundle/scores_v2.json`*

| Target Variable | Metric | Persistence ("Same as yesterday") | Simple Linear Trend | 8-ResUNet Forecast | Improvement vs Persistence |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Max Temp (`tmax`)** | MAE ($^\circ\text{C}$) | 0.899 | 0.869 | **0.687** | **23.6%** |
| | RMSE ($^\circ\text{C}$) | 1.270 | 1.217 | **0.942** | 25.8% |
| | Bias ($^\circ\text{C}$) | -0.001 | +0.092 | +0.036 | — |
| **Min Temp (`tmin`)** | MAE ($^\circ\text{C}$) | 0.668 | 0.650 | **0.506** | **24.1%** |
| | RMSE ($^\circ\text{C}$) | 0.957 | 0.914 | **0.706** | 26.3% |
| | Bias ($^\circ\text{C}$) | +0.002 | -0.027 | -0.008 | — |
| **Rainfall (`rain`)** | MAE ($\text{mm}$) | 3.075 | 2.963 | **2.395** | **22.1%** |
| | RMSE ($\text{mm}$) | 9.181 | 7.935 | **6.949** | 24.3% |
| | Bias ($\text{mm}$) | 0.000 | -0.405 | -0.551 | — |

### Hindcast Period (2026 Jan–Sep 24, Preliminary)
*Source: `ui_ready_bundle/scores_v2.json`*

| Target Variable | Metric | Persistence ("Same as yesterday") | 8-ResUNet Forecast | Improvement vs Persistence |
| :--- | :--- | :---: | :---: | :---: |
| **Max Temp (`tmax`)** | MAE ($^\circ\text{C}$) | 0.872 | **0.668** | **23.3%** |
| | RMSE ($^\circ\text{C}$) | 1.232 | **0.907** | 26.4% |
| | Bias ($^\circ\text{C}$) | -0.006 | -0.005 | — |
| **Min Temp (`tmin`)** | MAE ($^\circ\text{C}$) | 0.625 | **0.482** | **22.9%** |
| | RMSE ($^\circ\text{C}$) | 0.884 | **0.669** | 24.3% |
| | Bias ($^\circ\text{C}$) | -0.036 | -0.035 | — |
| **Rainfall (`rain`)** | MAE ($\text{mm}$) | 2.460 | **1.973** | **19.8%** |
| | RMSE ($\text{mm}$) | 9.129 | **7.086** | 22.4% |
| | Bias ($\text{mm}$) | -0.056 | -0.367 | — |

### Model Iteration History (2022–2025 Test MAE)
*Source: `ui_ready_bundle/model_history.json`*

| Step Description | `tmax` MAE ($^\circ\text{C}$) | `tmin` MAE ($^\circ\text{C}$) | `rain` MAE ($\text{mm}$) |
| :--- | :---: | :---: | :---: |
| 1. Same as yesterday | 0.899 | 0.668 | 3.075 |
| 2. Simple trend | 0.869 | 0.650 | 2.963 |
| 3. One neural network (first design) | 0.834 | 0.634 | 2.759 |
| 4. Five of them averaged | 0.800 | 0.589 | 2.714 |
| 5. Seven averaged, trained on the whole map | 0.790 | 0.579 | 2.655 |
| 6. Mixed designs averaged (adds U-Net) | 0.769 | 0.556 | 2.553 |
| 7. **Final: eight U-Nets, rain-tolerant training** | **0.687** | **0.506** | **2.395** |

---

## 6. Ablation Findings

| Exploration | Measured Outcome |
| :--- | :--- |
| **Helped** | |
| Training on the whole map instead of 32x32 tiles | Validation loss 0.2194 -> 0.2125 (average of two runs) |
| Averaging several networks | Test MAE (max temp / min temp / rain) 0.834/0.634/2.759 for one network -> 0.800/0.589/2.714 for five averaged |
| A U-Net instead of a step-by-step network (ConvLSTM) | Validation loss 0.2125 -> 0.2025 |
| Predicting the change from yesterday (residual output) | U-Net validation loss 0.2025 -> 0.1987 |
| A rain-tolerant training rule (Huber on rain) | Test MAE 0.799/0.569/2.615 -> 0.709/0.519/2.417 (two networks each) |
| Averaging more networks | Test MAE 0.693/0.509/2.406 (4) -> 0.687/0.506/2.395 (8) |
| **Did not help** (within about 0.003 of baseline validation loss, or worse) | |
| Heat and radiation data | 0.2170 vs 0.2125 (no gain) |
| Terrain height | 0.2131 vs 0.2125 (no gain) |
| 14 days of history instead of 7 | 0.2192 vs 0.2194 (no gain) |
| A bigger network (64 instead of 32 channels) | 0.2215 vs 0.2194 (slightly worse) |
| Dropout and weight decay | 0.1996 vs 0.1987 (no gain) |
| Rain-tolerance setting 0.25 or 1.0 instead of 0.5 | Test MAE within noise of 0.5, 1.0 slightly worse |
| Mixing older network designs into the final average | Made it slightly worse |
| **Not tried** | Sea-surface temperature; a wider area than Maharashtra; weather-model forecasts as inputs |

Validation loss is the training score on 2019-2021; the numbers come from single runs or averages of two, differences below about 0.003 are within run-to-run noise.

---

## 7. Rainfall Bias & Calibration

- **Underprediction Bias**: Uncalibrated model forecasts exhibit a systemic dry bias of approximately $-0.55\,\text{mm/day}$ statewide during the test period.
- **Multiplicative Correction Factor**: Fitting a scale factor on the 2019–2021 validation split yields:
  $$k = 1.164$$
- **Trade-off**:
  - `rain_scale = None` (Default): Yields the lowest overall rain MAE ($2.395\,\text{mm}$).
  - `rain_scale = 1.164`: Eliminates total accumulated volume bias across seasons, but increases point-wise MAE by approximately $+0.11\,\text{mm}$.
- This correction is exposed in the UI as an interactive toggle (`Bias-correct rain (x1.164)`).

---

## 8. What-If Scenario Findings

Perturbation experiments with the 8-model ensemble (`whatif_logic.py`) demonstrate physically consistent dynamics:
- **Temperature Persistence**: Perturbing yesterday's maximum temperature statewide by $\pm 2^\circ\text{C}$ shifts tomorrow's forecast by $\approx \pm 1.4^\circ\text{C}$ to $1.6^\circ\text{C}$, reflecting realistic thermal inertia.
- **Rainfall Inertia**: Perturbing rain by $+10\,\text{mm}$ yesterday creates localized persistence along the Konkan coast and Ghats while decaying over the Vidarbha interior.
- **7-day Sustained Anomalies**: Applying anomalies across all 7 antecedent days produces stronger amplification than single-day shifts, demonstrating that the network utilizes temporal lag representations.

---

## 9. Data Caveats & Known Limitations

1. **Reanalysis vs. In-Situ Observations**: Values are ERA5-Land model reanalysis, not ground truth station records. Grid-box averages over ~11 km smooth out convective cloudbursts and localized urban heat islands.
2. **Cold Bias on Extreme Heat**: ERA5-Land runs approximately $1.5^\circ\text{C}$ cooler than IMD station thermometers during summer heatwaves.
3. **Monsoon Tail Suppression**: Heavy point rainfall ($>100\,\text{mm/day}$) is smoothed over the 11 km grid, leading to undercounted extreme threshold days under fixed absolute limits.
4. **2026 Preliminary Status**: 2026 hindcast data is preliminary and subject to retrospective reanalysis revisions by ECMWF.
5. **Mumbai Coastal Fallback**: Mumbai district boundaries fall predominantly over coastal water pixels. In the app, Mumbai is resolved using nearest valid land cells.

---

## 10. Pipeline & Bundle Build Steps

The artifacts in `ui_ready_bundle/` were generated through the following workflow:
1. **GEE Ingestion**: Download 2000–2026 daily ERA5-Land aggregations for the Maharashtra bounding box.
2. **Climatology Calculation**: Calculate leap-year DOY mean and standard deviation matrices (`clim.npz`).
3. **Normalization**: Build normalized input tensor `cube9_ui.npy` using target stats (`stats.json`) and climatology.
4. **Model Training**: Train 8 seeds of `ResUNet` using Huber rain loss and pack weights into `ui_ready_bundle/model.pt` from eight checkpoints `hub_s1_best.pt`..`hub_s8_best.pt` (the individual checkpoints stay in the project's Google Drive, not in this repo).
5. **Evaluation & Export**: Generate `forecast.npy`, evaluate `scores_v2.json`, and compile `HANDOFF.md`.

---

## 11. Not Verified in this Repository

The following components were produced upstream and are not directly runnable or verifiable inside this git repository:
- Training execution script or Google Colab notebook (`Digital_twin_2.ipynb`).
- Raw Google Earth Engine export scripts for downloading `ECMWF/ERA5_LAND/DAILY_AGGR`.
- The uncompressed multi-decade NetCDF/GRIB raw source files preceding `cube9_ui.npy`.
