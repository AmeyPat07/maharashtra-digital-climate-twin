import os
from datetime import date, timedelta
import numpy as np


def build_clim_from_local_bundle(bundle_dir: str):
    """Build ui_ready_bundle/clim.npz locally in <2s from existing cube9_ui.npy (2022-2026)."""
    cube_path = os.path.join(bundle_dir, "data", "cube9_ui.npy")
    land_mask = np.load(os.path.join(bundle_dir, "data", "land_mask.npy")).astype(bool)
    cube = np.load(cube_path, mmap_mode="r")  # shape: [T+7, 9, 67, 91]

    # Channels 3..8 in cube9_ui.npy are the 6 meteorological input features
    n_days = cube.shape[0]
    start_date = date(2022, 1, 1) - timedelta(days=7)

    sum_x = np.zeros((366, 6, 67, 91), dtype=np.float64)
    sum_x2 = np.zeros((366, 6, 67, 91), dtype=np.float64)
    counts = np.zeros((366, 1, 1, 1), dtype=np.int32)

    for i in range(n_days):
        d = start_date + timedelta(days=i)
        doy = date(2020, d.month, d.day).timetuple().tm_yday - 1
        vals = np.nan_to_num(cube[i, 3:9].astype(np.float64), nan=0.0)
        sum_x[doy] += vals
        sum_x2[doy] += vals ** 2
        counts[doy] += 1

    mean = (sum_x / np.maximum(counts, 1)).astype(np.float32)
    var = np.maximum((sum_x2 / np.maximum(counts, 1)) - mean ** 2, 1e-4)
    std = np.sqrt(var).astype(np.float32)

    # Smooth across neighboring calendar days (15-day circular window) so every DOY has a clean seasonal curve
    pad_m = np.concatenate([mean[-7:], mean, mean[:7]], axis=0)
    pad_s = np.concatenate([std[-7:], std, std[:7]], axis=0)
    smooth_mean = np.stack([pad_m[d:d + 15].mean(axis=0) for d in range(366)], axis=0).astype(np.float32)
    smooth_std = np.maximum(np.stack([pad_s[d:d + 15].mean(axis=0) for d in range(366)], axis=0), 1e-2).astype(np.float32)

    smooth_mean[:, :, ~land_mask] = 0.0
    smooth_std[:, :, ~land_mask] = 1.0

    out_path = os.path.join(bundle_dir, "clim.npz")
    np.savez_compressed(out_path, mean=smooth_mean, std=smooth_std)
    print(f"Saved {out_path} locally in seconds! Shape: {smooth_mean.shape}")


if __name__ == "__main__":
    build_clim_from_local_bundle("ui_ready_bundle")
