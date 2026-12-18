import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # allow running this file directly
import time
from datetime import date
import os
import sys

# Silence Streamlit runtime warnings in CLI runner
os.environ["STREAMLIT_LOG_LEVEL"] = "error"
import logging
logging.getLogger("streamlit").setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import json

from dashboard.common.district_logic import (
    date_to_index,
    index_to_date,
    district_summary,
    compute_taluka_summary,
    get_daily_cells,
    get_nearest_fallback_cells,
)
from dashboard.map_tab.chart_view import compute_all_area_series
from dashboard.extremes_tab.extremes_logic import (
    get_extreme_events_data,
    compute_event_matrix,
)
from dashboard.map_tab.explain_text import compute_explanation, INPUT_LABELS
from dashboard.common.data_loader import (
    load_mask,
    load_mask_v3,
    load_meta,
)

def run_checks():
    print("=== REGRESSION CHECK ===")

    # 1. Masks, districts, date_to_index
    m1 = load_mask()
    m3 = load_mask_v3()
    meta = load_meta()
    d_count = len(meta["districts"])
    target_dt = date(2025, 5, 21)
    d_idx = date_to_index(target_dt)
    print(f"Mask counts: mask.npy={m1.sum()}, mask_v3.npy={m3.sum()}")
    print(f"District count: {d_count}")
    print(f"date_to_index(2025-05-21): {d_idx}")

    # 2. Malshiras taluka on 2025-05-21
    cells_off = get_daily_cells(d_idx, apply_rain_scale=False)
    tal_off = compute_taluka_summary(cells_off)
    mal_off = tal_off[tal_off["taluka"] == "Malshiras"].iloc[0]

    cells_on = get_daily_cells(d_idx, apply_rain_scale=True)
    tal_on = compute_taluka_summary(cells_on)
    mal_on = tal_on[tal_on["taluka"] == "Malshiras"].iloc[0]

    print(f"Malshiras (2025-05-21) rain uncorrected: {mal_off['rain']:.1f}")
    print(f"Malshiras (2025-05-21) rain corrected: {mal_on['rain']:.1f}")
    print(f"Malshiras (2025-05-21) actual rain: {mal_off['actual_rain']:.1f}")
    print(f"Malshiras (2025-05-21) tmax: {mal_off['tmax']:.2f}")
    print(f"Malshiras (2025-05-21) tmin: {mal_off['tmin']:.2f}")

    # 3. Solapur district summary & Mumbai fallback
    dist_sum, _ = district_summary(d_idx, apply_rain_scale=False)
    sol = dist_sum[dist_sum["district"] == "SOLAPUR"].iloc[0]
    mum = dist_sum[dist_sum["district"] == "MUMBAI"].iloc[0]

    print(f"Solapur summary (2025-05-21): tmax={sol['tmax']:.2f}, tmin={sol['tmin']:.2f}, rain={sol['rain']:.2f}, actual_tmax={sol['actual_tmax']:.2f}, actual_tmin={sol['actual_tmin']:.2f}, actual_rain={sol['actual_rain']:.2f}")
    print(f"Mumbai summary (2025-05-21): tmax={mum['tmax']:.2f}, tmin={mum['tmin']:.2f}, rain={mum['rain']:.2f}, actual_tmax={mum['actual_tmax']:.2f}, actual_tmin={mum['actual_tmin']:.2f}, actual_rain={mum['actual_rain']:.2f}, approx={mum['approximate']}")

    # 4. Extreme events
    # Very hot days 2024 (fixed limits)
    ex_data = get_extreme_events_data()
    ev_hot = compute_event_matrix(2024, "Fixed limits", "Very hot days (max temp 40 C or more)", ex_data, apply_rain_scale=False)
    hot_ac = ev_hot["dist_event_ac"].sum()
    hot_caught = np.sum(ev_hot["dist_event_ac"] & ev_hot["dist_event_fc"])
    hot_fa = np.sum((~ev_hot["dist_event_ac"]) & ev_hot["dist_event_fc"])
    print(f"Extremes 2024 Very hot days: actual={hot_ac}, caught={hot_caught}, false_alarms={hot_fa}")

    # Heavy rain 2025 correction on & off
    ev_rain_on = compute_event_matrix(2025, "Fixed limits", "Heavy rain days (64.5 mm or more)", ex_data, apply_rain_scale=True)
    ron_ac = ev_rain_on["dist_event_ac"].sum()
    ron_caught = np.sum(ev_rain_on["dist_event_ac"] & ev_rain_on["dist_event_fc"])
    ron_fa = np.sum((~ev_rain_on["dist_event_ac"]) & ev_rain_on["dist_event_fc"])
    print(f"Extremes 2025 Heavy rain days [corr ON]: actual={ron_ac}, caught={ron_caught}, false_alarms={ron_fa}")

    ev_rain_off = compute_event_matrix(2025, "Fixed limits", "Heavy rain days (64.5 mm or more)", ex_data, apply_rain_scale=False)
    roff_ac = ev_rain_off["dist_event_ac"].sum()
    roff_caught = np.sum(ev_rain_off["dist_event_ac"] & ev_rain_off["dist_event_fc"])
    roff_fa = np.sum((~ev_rain_off["dist_event_ac"]) & ev_rain_off["dist_event_fc"])
    print(f"Extremes 2025 Heavy rain days [corr OFF]: actual={roff_ac}, caught={roff_caught}, false_alarms={roff_fa}")

    # 5. Results tab figures from scores_v2.json
    with open("ui_ready_bundle/scores_v2.json") as f:
        scores = json.load(f)
    t22 = scores["test_2022_2025"]
    print(f"Results model MAE: tmax={t22['model']['tmax']['MAE']:.3f}, tmin={t22['model']['tmin']['MAE']:.3f}, rain={t22['model']['rain']['MAE']:.3f}")
    print(f"Results persistence MAE: tmax={t22['persistence']['tmax']['MAE']:.3f}, tmin={t22['persistence']['tmin']['MAE']:.3f}, rain={t22['persistence']['rain']['MAE']:.3f}")

    # 6. Forecast vs actual series for Malshiras, rain, 2025-05-20 and 05-21
    # 2025-05-20 is idx 1235, 2025-05-21 is idx 1236
    res_series = compute_all_area_series("taluka", "Malshiras", "rain", apply_rain_scale=False)
    ac_20 = res_series["actual"][1235]
    ac_21 = res_series["actual"][1236]
    fc_20 = res_series["predicted"][1235]
    fc_21 = res_series["predicted"][1236]
    print(f"Chart Malshiras 2025-05-20: actual={ac_20:.1f}, forecast={fc_20:.1f}")
    print(f"Chart Malshiras 2025-05-21: actual={ac_21:.1f}, forecast={fc_21:.1f}")

    # 7. "Why this forecast?" computation for Max temp, All Maharashtra, 2025-05-21
    expl = compute_explanation(target_dt, "tmax", "All Maharashtra", apply_rain_scale=False)
    print(f"Why forecast: yesterday={expl['yesterday_val']:.2f}, forecast={expl['displayed_forecast']:.2f}, change={expl['change']:.2f}")
    top3_shares = [(INPUT_LABELS[idx], round(expl["shares"][idx] * 100, 1)) for idx in expl["ranked_indices"][:3]]
    print(f"Why forecast top three shares: {top3_shares}")

    # 8. Cold and cached timings
    print("\n--- Timings ---")
    # District summary
    t0 = time.perf_counter()
    district_summary(d_idx, apply_rain_scale=False)
    t1 = time.perf_counter()
    district_summary(d_idx, apply_rain_scale=False)
    t2 = time.perf_counter()
    print(f"district_summary: cold/first={(t1-t0)*1000:.2f}ms, cached/second={(t2-t1)*1000:.2f}ms")

    # Taluka values
    t0 = time.perf_counter()
    cells = get_daily_cells(d_idx, apply_rain_scale=False)
    compute_taluka_summary(cells)
    t1 = time.perf_counter()
    compute_taluka_summary(cells)
    t2 = time.perf_counter()
    print(f"taluka_summary: cold/first={(t1-t0)*1000:.2f}ms, cached/second={(t2-t1)*1000:.2f}ms")

    # Extremes series
    t0 = time.perf_counter()
    get_extreme_events_data()
    t1 = time.perf_counter()
    get_extreme_events_data()
    t2 = time.perf_counter()
    print(f"extremes_data: cold/first={(t1-t0)*1000:.2f}ms, cached/second={(t2-t1)*1000:.2f}ms")

    # Chart series
    t0 = time.perf_counter()
    compute_all_area_series("taluka", "Malshiras", "rain", apply_rain_scale=False)
    t1 = time.perf_counter()
    compute_all_area_series("taluka", "Malshiras", "rain", apply_rain_scale=False)
    t2 = time.perf_counter()
    print(f"chart_series: cold/first={(t1-t0)*1000:.2f}ms, cached/second={(t2-t1)*1000:.2f}ms")

if __name__ == "__main__":
    run_checks()
