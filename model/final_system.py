
import os, sys, json, numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model_defs as md

class _Wide(md.UNet):
    def __init__(s):
        super().__init__(cin=84); s.out = nn.Conv2d(32, 5, 1)

class FinalSystemV2:
    """tmax/tmin: 8 ResUNets (Maharashtra grid). Rain amount + P(>15.5), P(>64.5): 8 wide networks."""
    def __init__(s, device=None):
        s.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = json.load(open(f"{HERE}/config.json"))
        s.LM, s.LS = c["LMEAN"], c["LSTD"]
        s.R0, s.C0, s.H, s.W = c["R0"], c["C0"], c["H"], c["W"]
        s.sstd = torch.tensor(c["sst_std"], dtype=torch.float32, device=s.dev)
        s.tm, s.ts = md.load_stats(HERE)
        s.land = np.load(f"{HERE}/land_mask.npy")
        s.wland = torch.from_numpy(np.load(f"{HERE}/land_wide.npy").astype("float32")).to(s.dev)
        st = torch.load(f"{HERE}/final_models.pt", map_location=s.dev)
        s.hub, s.wd = [], []
        for i in range(1, 9):
            m = md.ResUNet().to(s.dev); m.load_state_dict(st[f"hub_s{i}"]); m.eval(); s.hub.append(m)
            m = _Wide().to(s.dev); m.load_state_dict(st[f"wd_s{i}"]); m.eval(); s.wd.append(m)

    @torch.no_grad()
    def predict(s, x_wide, sst3, x9=None):
        """x_wide [B,7,9,120,140] normalised (wide cube format); sst3 [B,7,3] raw SST anomaly indices.
        x9 [B,7,9,67,91] optional; if None it is cut out of x_wide."""
        xw = torch.as_tensor(x_wide).float().to(s.dev); B, T, _, HH, WW = xw.shape
        if x9 is None: x9 = xw[:, :, :, s.R0:s.R0 + s.H, s.C0:s.C0 + s.W]
        x9 = torch.as_tensor(x9).float().to(s.dev)
        sn = torch.as_tensor(sst3).float().to(s.dev) / s.sstd
        x84 = torch.cat([xw, sn[..., None, None].expand(-1, -1, -1, HH, WW) * s.wland.view(1, 1, 1, HH, WW)], 2)
        ac = dict(device_type="cuda", dtype=torch.float16, enabled=(s.dev == "cuda"))
        hub = []
        for m in s.hub:
            with torch.autocast(**ac): hub.append(m(x9).float())
        p = torch.stack(hub).mean(0).cpu().numpy()
        t = p * s.ts[None, :, None, None] + s.tm[None, :, None, None]
        yd = torch.clamp(x84[:, -1, 2] * float(s.ts[2]) + float(s.tm[2]), min=0)
        base = (torch.log1p(yd) - s.LM) / s.LS
        rain, prob = [], []
        for m in s.wd:
            with torch.autocast(**ac): o = m(x84)
            o = o.float()
            rain.append(torch.expm1((base + o[:, 2]) * s.LS + s.LM).clamp(min=0))
            prob.append(torch.sigmoid(o[:, 3:]))
        sl = (slice(None), slice(s.R0, s.R0 + s.H), slice(s.C0, s.C0 + s.W))
        r = torch.stack(rain).mean(0)[sl].cpu().numpy()
        pr = torch.stack(prob).mean(0)[(slice(None), slice(None), slice(s.R0, s.R0 + s.H), slice(s.C0, s.C0 + s.W))].cpu().numpy()
        out = dict(tmax=t[:, 0], tmin=t[:, 1], rain=r, p_gt15_5=pr[:, 0], p_gt64_5=pr[:, 1])
        for k in out: out[k] = np.where(s.land[None], out[k], np.nan)
        return out
