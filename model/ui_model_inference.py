"""Drop-in model_inference.py for the ERA5-Land 0.1deg model (8 residual U-Nets).
Grid 67x91, NORTH-UP: row 0 = lat 22.1, last row = 15.5, so LAT_GRID is DESCENDING."""
import json, os, numpy as np, torch
try: from . import model_defs
except ImportError: import model_defs
_D = os.path.dirname(os.path.abspath(__file__)); _s = json.load(open(os.path.join(_D, 'stats.json')))
STATS = {v: {"mean": _s["target_mean"][i], "std": _s["target_std"][i]} for i, v in enumerate(["tmax", "tmin", "rain"])}
LAT_GRID = [round(22.1 - 0.1*i, 1) for i in range(67)]
LON_GRID = [round(72.5 + 0.1*j, 1) for j in range(91)]
RAIN_SCALE_K = 1.164   # optional: unbiased rain totals, ~+0.1 mm rain MAE
def load_model(model_path, n_models=8):
    sd = torch.load(model_path, map_location="cpu"); ms = []
    for n in list(sd)[:n_models]:
        m = model_defs.ResUNet(); m.load_state_dict(sd[n]); m.eval(); ms.append(m)
    return ms
def predict(models, X_sample, rain_scale=None):
    """X_sample: (7,9,67,91) normalized. Returns {tmax,tmin,rain}: 67x91 lists, physical units."""
    x = torch.from_numpy(np.asarray(X_sample, dtype="float32")[None])
    with torch.no_grad(): p = torch.stack([m(x) for m in models]).mean(0).numpy()[0]
    out = {}
    for i, v in enumerate(["tmax", "tmin", "rain"]):
        a = p[i] * STATS[v]["std"] + STATS[v]["mean"]
        if v == "rain":
            a = np.clip(a * rain_scale if rain_scale else a, 0, None)
        out[v] = a.tolist()
    return out
