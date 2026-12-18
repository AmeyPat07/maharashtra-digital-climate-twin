import json
import os
import time
from datetime import datetime, timezone
import numpy as np
import requests
from scipy.interpolate import RegularGridInterpolator

from model import model_defs
from ui_ready_bundle import model_inference as ui_inf

# Cache version - increment if the cache layout or data sources change
# (v3: today comes from Open-Meteo's live observed values, not the ResUNet rollout)
CACHE_VERSION = 3


def leap_year_doy(dt: datetime) -> int:
    """Maps a UTC date to 0..365 on a leap-year template (Mar 1 = 60 always)."""
    leap_dt = datetime(2020, dt.month, dt.day)
    return leap_dt.timetuple().tm_yday - 1


def _get_with_retry(url: str, params: dict, max_retries: int = 4):
    """GET request with automatic backoff if Open-Meteo returns 429 Too Many Requests."""
    for attempt in range(max_retries):
        resp = requests.get(url, params=params, timeout=60)
        if resp.status_code == 429:
            wait = 15 * (attempt + 1)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def fetch_open_meteo_grid(land_mask: np.ndarray, stride: int = 3, batch_size: int = 180):
    """
    Fetches 7 historical days (t-6..t) + 2 forecast days (t+1, t+2) from Open-Meteo
    on a strided grid (0.3 deg -> ~630 pts = 2 API calls) and interpolates onto 67x91.
    """
    # Build coarse 0.3 deg grid covering full 67x91 domain (row 0 = 22.1N, col 0 = 72.5E)
    r_idx = np.arange(0, 67, stride)
    if r_idx[-1] != 66:
        r_idx = np.append(r_idx, 66)
    c_idx = np.arange(0, 91, stride)
    if c_idx[-1] != 90:
        c_idx = np.append(c_idx, 90)

    rr, cc = np.meshgrid(r_idx, c_idx, indexing="ij")
    flat_r = rr.ravel()
    flat_c = cc.ravel()
    lats = [ui_inf.LAT_GRID[r] for r in flat_r]
    lons = [ui_inf.LON_GRID[c] for c in flat_c]
    n_pts = len(flat_r)

    coarse_tgt3 = np.zeros((10, 3, len(r_idx), len(c_idx)), dtype=np.float32)
    coarse_inp6 = np.zeros((10, 6, len(r_idx), len(c_idx)), dtype=np.float32)
    r_pos = {r: i for i, r in enumerate(r_idx)}
    c_pos = {c: j for j, c in enumerate(c_idx)}
    dates_utc = None

    url = "https://api.open-meteo.com/v1/forecast"
    daily_vars = "temperature_2m_max,temperature_2m_min,precipitation_sum"
    hourly_vars = (
        "soil_temperature_0cm,"
        "soil_moisture_0_to_7cm,"
        "wind_speed_10m,wind_direction_10m,"
        "dew_point_2m,"
        "surface_pressure"
    )

    for start in range(0, n_pts, batch_size):
        end = min(start + batch_size, n_pts)
        params = {
            "latitude": ",".join(map(str, lats[start:end])),
            "longitude": ",".join(map(str, lons[start:end])),
            "daily": daily_vars,
            "hourly": hourly_vars,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
            "past_days": 7,
            "forecast_days": 3,
        }
        payload = _get_with_retry(url, params)
        if isinstance(payload, dict):
            payload = [payload]

        if dates_utc is None:
            dates_utc = payload[0]["daily"]["time"][-10:]

        for idx, item in enumerate(payload):
            ri = r_pos[flat_r[start + idx]]
            ci = c_pos[flat_c[start + idx]]
            d = item["daily"]
            h = item["hourly"]

            coarse_tgt3[:, 0, ri, ci] = np.array(d["temperature_2m_max"][-10:], dtype=np.float32)
            coarse_tgt3[:, 1, ri, ci] = np.array(d["temperature_2m_min"][-10:], dtype=np.float32)
            coarse_tgt3[:, 2, ri, ci] = np.array(d["precipitation_sum"][-10:], dtype=np.float32)

            n_hours = 10 * 24
            skin_h = np.array(h["soil_temperature_0cm"][-n_hours:], dtype=np.float32).reshape(10, 24)
            soil_h = np.array(h["soil_moisture_0_to_7cm"][-n_hours:], dtype=np.float32).reshape(10, 24)
            wspd_h = np.array(h["wind_speed_10m"][-n_hours:], dtype=np.float32).reshape(10, 24)
            wdir_h = np.deg2rad(np.array(h["wind_direction_10m"][-n_hours:], dtype=np.float32).reshape(10, 24))
            dewp_h = np.array(h["dew_point_2m"][-n_hours:], dtype=np.float32).reshape(10, 24)
            pres_h = np.array(h["surface_pressure"][-n_hours:], dtype=np.float32).reshape(10, 24)

            coarse_inp6[:, 0, ri, ci] = np.nanmean(skin_h, axis=1)
            coarse_inp6[:, 1, ri, ci] = np.nanmean(soil_h, axis=1)
            coarse_inp6[:, 2, ri, ci] = np.nanmean(-wspd_h * np.sin(wdir_h), axis=1)
            coarse_inp6[:, 3, ri, ci] = np.nanmean(-wspd_h * np.cos(wdir_h), axis=1)
            coarse_inp6[:, 4, ri, ci] = np.nanmean(dewp_h, axis=1)
            coarse_inp6[:, 5, ri, ci] = np.nanmean(pres_h, axis=1)

        if end < n_pts:
            time.sleep(1.0)

    # Bilinear interpolation from coarse grid onto full 67x91 model grid
    full_r = np.arange(67, dtype=np.float32)
    full_c = np.arange(91, dtype=np.float32)
    query_pts = np.stack(np.meshgrid(full_r, full_c, indexing="ij"), axis=-1)

    tgt3 = np.full((10, 3, 67, 91), np.nan, dtype=np.float32)
    inp6 = np.full((10, 6, 67, 91), np.nan, dtype=np.float32)

    for day in range(10):
        for ch in range(3):
            interp = RegularGridInterpolator((r_idx, c_idx), coarse_tgt3[day, ch], bounds_error=False, fill_value=None)
            tgt3[day, ch] = np.where(land_mask, interp(query_pts), np.nan)
        for ch in range(6):
            interp = RegularGridInterpolator((r_idx, c_idx), coarse_inp6[day, ch], bounds_error=False, fill_value=None)
            inp6[day, ch] = np.where(land_mask, interp(query_pts), np.nan)

    return dates_utc, tgt3, inp6


def predict_tomorrow_and_day_after(bundle_dir: str, rain_scale: float = None):
    """
    Produces live weather for Today, Tomorrow, and Day After Tomorrow:
      - TODAY (index 7): Actual live observed weather from Open-Meteo (measured values + outlook).
      - TOMORROW (index 8): ResUNet ensemble prediction using the 7 observed days (days 1..7, ending today).
      - DAY AFTER TOMORROW (index 9): ResUNet ensemble prediction using days 2..8 (rolling in tomorrow's prediction).
    Caches output on disk for 1 hour so page reloads never re-trigger API limits.
    Also caches normalized input windows for what-if scenarios.
    """
    cache_path = os.path.join(bundle_dir, "live_forecast_cache.npz")
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if os.path.exists(cache_path):
        age_sec = time.time() - os.path.getmtime(cache_path)
        if age_sec < 3600:
            cached = np.load(cache_path, allow_pickle=True)
            if str(cached.get("base_date_utc", "")) == today_str and cached.get("cache_version", 0) == CACHE_VERSION:
                return {
                    "base_date_utc": str(cached["base_date_utc"]),
                    "today": {
                        "date": str(cached["t0_date"]),
                        "tmax": cached["t0_tmax"],
                        "tmin": cached["t0_tmin"],
                        "rain": cached["t0_rain"],
                    },
                    "tomorrow": {
                        "date": str(cached["t1_date"]),
                        "tmax": cached["t1_tmax"],
                        "tmin": cached["t1_tmin"],
                        "rain": cached["t1_rain"],
                    },
                    "day_after_tomorrow": {
                        "date": str(cached["t2_date"]),
                        "tmax": cached["t2_tmax"],
                        "tmin": cached["t2_tmin"],
                        "rain": cached["t2_rain"],
                    },
                }

    land_mask = np.load(os.path.join(bundle_dir, "data", "land_mask.npy")).astype(bool)
    models = ui_inf.load_model(os.path.join(bundle_dir, "model.pt"), n_models=8)

    dates_utc, tgt3, inp6 = fetch_open_meteo_grid(land_mask)
    doys = np.array([leap_year_doy(datetime.strptime(d, "%Y-%m-%d")) for d in dates_utc])

    norm_all = model_defs.normalize(tgt3, inp6, doys, bundle_dir).astype(np.float32)

    # --- TODAY (index 7): Actual live observed weather from Open-Meteo ---
    actual_t0 = {
        "tmax": np.where(land_mask, tgt3[7, 0].astype(np.float32), np.nan),
        "tmin": np.where(land_mask, tgt3[7, 1].astype(np.float32), np.nan),
        "rain": np.where(land_mask, np.clip(tgt3[7, 2].astype(np.float32), 0, None), np.nan),
    }
    norm_window_today = norm_all[0:7].copy()

    # --- TOMORROW (index 8): Predict using 7 observed days (days 1..7, ending today) ---
    norm_window_tomorrow = norm_all[1:8].copy()
    pred_t1 = ui_inf.predict(models, norm_window_tomorrow, rain_scale=rain_scale)
    for k in ("tmax", "tmin", "rain"):
        pred_t1[k] = np.where(land_mask, np.array(pred_t1[k], dtype=np.float32), np.nan)

    # --- DAY AFTER TOMORROW (index 9): Predict using days 2..8 (rolling in tomorrow's prediction) ---
    tgt3_roll2 = tgt3.copy()
    tgt3_roll2[8, 0] = np.array(pred_t1["tmax"], dtype=np.float32)
    tgt3_roll2[8, 1] = np.array(pred_t1["tmin"], dtype=np.float32)
    tgt3_roll2[8, 2] = np.array(pred_t1["rain"], dtype=np.float32)

    norm_roll2 = model_defs.normalize(tgt3_roll2[2:9], inp6[2:9], doys[2:9], bundle_dir).astype(np.float32)
    norm_window_day_after = norm_roll2.copy()
    pred_t2 = ui_inf.predict(models, norm_roll2, rain_scale=rain_scale)
    for k in ("tmax", "tmin", "rain"):
        pred_t2[k] = np.where(land_mask, np.array(pred_t2[k], dtype=np.float32), np.nan)

    np.savez_compressed(
        cache_path,
        cache_version=CACHE_VERSION,
        base_date_utc=dates_utc[7],
        t0_date=dates_utc[7],
        t0_tmax=actual_t0["tmax"],
        t0_tmin=actual_t0["tmin"],
        t0_rain=actual_t0["rain"],
        t1_date=dates_utc[8],
        t1_tmax=pred_t1["tmax"],
        t1_tmin=pred_t1["tmin"],
        t1_rain=pred_t1["rain"],
        t2_date=dates_utc[9],
        t2_tmax=pred_t2["tmax"],
        t2_tmin=pred_t2["tmin"],
        t2_rain=pred_t2["rain"],
        # Cached normalized windows for what-if scenarios
        norm_window_today=norm_window_today,
        norm_window_tomorrow=norm_window_tomorrow,
        norm_window_day_after=norm_window_day_after,
    )

    return {
        "base_date_utc": dates_utc[7],
        "today": {"date": dates_utc[7], **actual_t0},
        "tomorrow": {"date": dates_utc[8], **pred_t1},
        "day_after_tomorrow": {"date": dates_utc[9], **pred_t2},
    }
