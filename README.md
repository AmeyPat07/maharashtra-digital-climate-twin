---
title: Maharashtra Digital Climate Twin
emoji: 🌦️
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
---

# Maharashtra Digital Climate Twin

**Next-day temperature and rainfall forecasts for Maharashtra, with an interactive dashboard.**

[![Python](https://img.shields.io/badge/python-3.14%20tested-blue)](docs/SETUP.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20inference-ee4c2c)](docs/MODEL.md)
[![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-ff4b4b)](#the-dashboard)

A deep-learning system that forecasts **maximum temperature, minimum temperature and rainfall** one day ahead for every
~10 km grid cell of Maharashtra (5,661 land cells), using only the previous seven days of ERA5-Land reanalysis.
A Streamlit dashboard lets you explore forecasts by district and taluka, test what-if scenarios and check how well
extreme heat and heavy rain were caught.

<!--
Add screenshots here once taken (save them in docs/images/):
![Map view](docs/images/map_view.png)
-->

## Results

Held-out test period 2022–2025, mean absolute error over all land cells (lower is better).

| Method | Max temp (°C) | Min temp (°C) | Rain (mm/day) |
|---|---|---|---|
| Persistence ("same as yesterday") | 0.899 | 0.668 | 3.075 |
| Single ConvLSTM | 0.834 | 0.634 | 2.759 |
| 8-network ResUNet ensemble | 0.687 | 0.506 | 2.395 |
| **Final system** (adds wide-domain rain networks) | **0.687** | **0.506** | **2.329** |

The final system beats persistence by **23.6 %** (max temperature), **24.2 %** (min temperature) and **24.3 %** (rain),
with 95 % bootstrap intervals that exclude zero. Heavy-rain detection (≥ 15.5 mm) reaches a critical success index of 0.44
against 0.34 for persistence. A preliminary 2026 hindcast gives 0.668 / 0.482 / 1.907, but it may change when ERA5-Land is revised.
The full experiment record is in the [project history](docs/PROJECT_HISTORY.md).

## How it works

```
ERA5-Land (Google Earth Engine)  ->  7-day window of 9 variables  ->  8 ResUNets (temperature)  ->  forecast map
                                        + SST indices, wider area  ->  8 wide-domain nets (rain, heavy-rain probability)
```

* **Inputs:** tmax, tmin, rain, skin temperature, soil moisture, wind (u, v), dewpoint, pressure; slow variables are
  expressed as day-of-year anomalies.
* **Model:** a U-Net that sees the whole state at once and predicts the *change from yesterday*, trained with a Huber loss
  on rain and averaged over eight random seeds.
* **Evaluation:** chronological split (train 2000–2018, validation 2019–2021, test 2022–2025); the test set was scored once.

Details: [model guide](docs/MODEL.md), [architecture](docs/ARCHITECTURE.md).

## The dashboard

| Tab | What it does |
|---|---|
| **Map View** | Forecast by district, drill down to taluka and single cells; forecast-vs-actual chart and a plain-language "Why this forecast?" |
| **What-If** | Change an input such as soil moisture or humidity and see how the forecast responds |
| **Extreme Events** | Very hot days and heavy-rain days by year and area, and whether the forecast caught them |
| **Results & Models** | Verification scores and how the model improved over versions |

## Quick start

```bash
git clone https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin.git
cd Maharashtra-Digital-Climate-Twin
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
curl -L -o ui_ready_bundle.zip https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin/releases/latest/download/ui_ready_bundle.zip
unzip ui_ready_bundle.zip       # creates ./ui_ready_bundle/
streamlit run app.py
```

The trained weights and forecast arrays (about 0.5 GB) are not stored in git; they are attached to the [latest release](https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin/releases/latest).
Prefer to build everything yourself? See the [rebuild guide](docs/REBUILD.md) (Earth Engine account and a GPU needed; results will be close to, but not identical with, the published ones).
More help: [setup guide](docs/SETUP.md).

## Repository map

| Folder | Contents |
|---|---|
| [`dashboard/`](dashboard/) | The Streamlit app, one folder per tab |
| [`model/`](model/) | Network definitions and the final forecasting system |
| [`notebooks/`](notebooks/) | The five Google Colab notebooks used to build and evaluate the models |
| [`results/`](results/) | Saved score files behind every number in the docs |
| [`tools/`](tools/), [`tests/`](tests/) | Boundary-data builder, regression check, smoke test |
| [`docs/`](docs/) | All guides, starting from the [documentation index](docs/README.md) |

## Limitations

* One-day-ahead only. The first day of a rain event is largely unpredictable from yesterday's weather.
* Targets are ERA5-Land reanalysis values, not station observations; heavy-rain totals are lower than IMD in the extreme tail,
  and some July 2026 totals look overstated against gauge reports.
* The dashboard shows the temperature ResUNet ensemble. The wide-domain rain networks and heavy-rain probabilities are part of
  the evaluated system but are not connected to the dashboard yet.
* 2026 figures are a preliminary hindcast and may change when ERA5-Land is revised.

## Data and acknowledgements

Contains modified Copernicus Climate Change Service information. ERA5-Land: Muñoz-Sabater et al. (2021), *Earth System Science Data*.
Sea-surface temperature from NOAA OISST. District and taluka boundaries from public sources (see [docs/DATA.md](docs/DATA.md)).
Developed as an academic project on AI-based regional climate forecasting.
