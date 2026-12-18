import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
from scipy.interpolate import RegularGridInterpolator

from model import model_defs
from ui_ready_bundle import model_inference as ui_inf


def _get_with_retry(url: str, params: dict, max_retries: int = 5):
    for attempt in range(max_retries):
        resp = requests.get(url, params=params, timeout=180)
        if resp.status_code == 429:
            wait = 20 * (attempt + 1)
            print(f"Rate limited (429), waiting {wait}s...")
            time.sleep(wait)
            continue
        if not resp.ok:
            raise RuntimeError(f"API error {resp.status_code}: {resp.text}")
        return resp.json()
    raise RuntimeError(f"Exceeded max retries for {url}")


def _build_coarse_grid(stride: int = 4):
    r_idx = np.arange(0, 67, stride)
    if r_idx[-1] != 66:
        r_idx = np.append(r_idx, 66)
    c_idx = np.arange(0, 91, stride)
    if c_idx[-1] != 90:
        c_idx = np.append(c_idx, 90)
    rr, cc = np.meshgrid(r_idx, c_idx, indexing="ij")
    flat_r, flat_c = rr.ravel(), cc.ravel()
    lats = [ui_inf.LAT_GRID[r] for r in flat_r]
    lons = [ui_inf.LON_GRID[c] for c in flat_c]
    return r_idx, c_idx, flat_r, flat_c, lats, lons


def _fetch_chunk(url: str, base_params: dict, skin_var: str, r_idx, c_idx, flat_r, flat_c, lats, lons, batch_size: int = 180):
    r_pos = {r: i for i, r in enumerate(r_idx)}
    c_pos = {c: j for j, c in enumerate(c_idx)}
    dates_out = None
    coarse_tgt3 = None
    coarse_inp6 = None

    for start in range(0, len(flat_r), batch_size):
        end = min(start + batch_size, len(flat_r))
        print(f"Fetching points {start}..{end} / {len(flat_r)} from {url}...")
        params = {
            **base_params,
            "latitude": ",".join(map(str, lats[start:end])),
            "longitude": ",".join(map(str, lons[start:end])),
        }
        payload = _get_with_retry(url, params)
        if isinstance(payload, dict):
            payload = [payload]

        if dates_out is None:
            dates_out = payload[0]["daily"]["time"]
            n_days = len(dates_out)
            coarse_tgt3 = np.zeros((n_days, 3, len(r_idx), len(c_idx)), dtype=np.float32)
            coarse_inp6 = np.zeros((n_days, 6, len(r_idx), len(c_idx)), dtype=np.float32)

        n_days = len(dates_out)
        for idx, item in enumerate(payload):
            ri = r_pos[flat_r[start + idx]]
            ci = c_pos[flat_c[start + idx]]
            d = item["daily"]
            h = item["hourly"]

            coarse_tgt3[:, 0, ri, ci] = np.array(d["temperature_2m_max"][:n_days], dtype=np.float32)
            coarse_tgt3[:, 1, ri, ci] = np.array(d["temperature_2m_min"][:n_days], dtype=np.float32)
            coarse_tgt3[:, 2, ri, ci] = np.array(d["precipitation_sum"][:n_days], dtype=np.float32)

            wspd = np.array(h["wind_speed_10m"][: n_days * 24], dtype=np.float32).reshape(n_days, 24)
            wdir = np.deg2rad(np.array(h["wind_direction_10m"][: n_days * 24], dtype=np.float32).reshape(n_days, 24))

            coarse_inp6[:, 0, ri, ci] = np.nanmean(np.array(h[skin_var][: n_days * 24], dtype=np.float32).reshape(n_days, 24), axis=1)
            coarse_inp6[:, 1, ri, ci] = np.nanmean(np.array(h["soil_moisture_0_to_7cm"][: n_days * 24], dtype=np.float32).reshape(n_days, 24), axis=1)
            coarse_inp6[:, 2, ri, ci] = np.nanmean(-wspd * np.sin(wdir), axis=1)
            coarse_inp6[:, 3, ri, ci] = np.nanmean(-wspd * np.cos(wdir), axis=1)
            coarse_inp6[:, 4, ri, ci] = np.nanmean(np.array(h["dew_point_2m"][: n_days * 24], dtype=np.float32).reshape(n_days, 24), axis=1)
            coarse_inp6[:, 5, ri, ci] = np.nanmean(np.array(h["surface_pressure"][: n_days * 24], dtype=np.float32).reshape(n_days, 24), axis=1)

        if end < len(flat_r):
            time.sleep(2.0)

    return dates_out, coarse_tgt3, coarse_inp6


def fetch_and_run_recent(bundle_dir: str = "ui_ready_bundle", start_str: str = "2026-09-18"):
    """
    Fetches 2026-09-18 (7 days prior context for Sept 25) through today (UTC),
    interpolates to 67x91, and runs the 8x ResUNet model for every day from 2026-09-25 to today.
    """
    land_mask = np.load(os.path.join(bundle_dir, "data", "land_mask.npy")).astype(bool)
    models = ui_inf.load_model(os.path.join(bundle_dir, "model.pt"), n_models=8)
    r_idx, c_idx, flat_r, flat_c, lats, lons = _build_coarse_grid(stride=4)

    today_utc = datetime.now(timezone.utc).date()
    archive_end = today_utc - timedelta(days=6)

    # 1. Archive API: 2026-09-18 -> archive_end
    arch_dates, arch_tgt3, arch_inp6 = _fetch_chunk(
        url="https://archive-api.open-meteo.com/v1/archive",
        base_params={
            "start_date": start_str,
            "end_date": archive_end.isoformat(),
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "hourly": "soil_temperature_0_to_7cm,soil_moisture_0_to_7cm,wind_speed_10m,wind_direction_10m,dew_point_2m,surface_pressure",
            "models": "era5_land",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        },
        skin_var="soil_temperature_0_to_7cm",
        r_idx=r_idx, c_idx=c_idx, flat_r=flat_r, flat_c=flat_c, lats=lats, lons=lons,
    )

    # 2. Forecast API (past_days=6): bridges the final 6 days up to today
    fc_dates, fc_tgt3, fc_inp6 = _fetch_chunk(
        url="https://api.open-meteo.com/v1/forecast",
        base_params={
            "past_days": 6,
            "forecast_days": 1,
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
            "hourly": "soil_temperature_0cm,soil_moisture_0_to_7cm,wind_speed_10m,wind_direction_10m,dew_point_2m,surface_pressure",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        },
        skin_var="soil_temperature_0cm",
        r_idx=r_idx, c_idx=c_idx, flat_r=flat_r, flat_c=flat_c, lats=lats, lons=lons,
    )

    arch_set = set(arch_dates)
    keep_idx = [i for i, d in enumerate(fc_dates) if d not in arch_set and d <= today_utc.isoformat()]
    all_dates = arch_dates + [fc_dates[i] for i in keep_idx]
    coarse_tgt3 = np.concatenate([arch_tgt3, fc_tgt3[keep_idx]], axis=0)
    coarse_inp6 = np.concatenate([arch_inp6, fc_inp6[keep_idx]], axis=0)

    n_total = len(all_dates)
    full_r = np.arange(67, dtype=np.float32)
    full_c = np.arange(91, dtype=np.float32)
    query_pts = np.stack(np.meshgrid(full_r, full_c, indexing="ij"), axis=-1)

    tgt3 = np.full((n_total, 3, 67, 91), np.nan, dtype=np.float32)
    inp6 = np.full((n_total, 6, 67, 91), np.nan, dtype=np.float32)

    for day in range(n_total):
        for ch in range(3):
            itp = RegularGridInterpolator((r_idx, c_idx), coarse_tgt3[day, ch], bounds_error=False, fill_value=None)
            tgt3[day, ch] = np.where(land_mask, itp(query_pts), np.nan)
        for ch in range(6):
            itp = RegularGridInterpolator((r_idx, c_idx), coarse_inp6[day, ch], bounds_error=False, fill_value=None)
            inp6[day, ch] = np.where(land_mask, itp(query_pts), np.nan)

    doys = np.array([datetime(2020, int(d[5:7]), int(d[8:10])).timetuple().tm_yday - 1 for d in all_dates])
    norm_all = model_defs.normalize(tgt3, inp6, doys, bundle_dir).astype(np.float32)

    target_dates = all_dates[7:]  # starts on 2026-09-25 (exact next day after 2026-09-24!)
    actual_arr = tgt3[7:]         # shape [N, 3, 67, 91]
    forecast_arr = np.full_like(actual_arr, np.nan)

    print(f"Running 8-model ResUNet across {len(target_dates)} days ({target_dates[0]} to {target_dates[-1]})...")
    for idx in range(len(target_dates)):
        pred = ui_inf.predict(models, norm_all[idx : idx + 7])
        forecast_arr[idx, 0] = np.where(land_mask, pred["tmax"], np.nan)
        forecast_arr[idx, 1] = np.where(land_mask, pred["tmin"], np.nan)
        forecast_arr[idx, 2] = np.where(land_mask, pred["rain"], np.nan)

    out_path = os.path.join(bundle_dir, "data", "recent_sep25_to_today.npz")
    np.savez_compressed(
        out_path,
        dates=np.array(target_dates),
        forecast=forecast_arr,
        actual=actual_arr,
    )
    print(f"Saved {out_path} ({len(target_dates)} days: {target_dates[0]} -> {target_dates[-1]})!")


if __name__ == "__main__":
    fetch_and_run_recent("ui_ready_bundle")
