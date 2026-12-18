
import os, sys, json, numpy as np, torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import model_defs as md

class _HR(md.UNet):
    def __init__(s):
        super().__init__(cin=84); s.out = nn.Conv2d(32, 5, 1)

class FinalSystem:
    def __init__(s, device=None):
        s.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        c = json.load(open(f"{HERE}/config.json"))
        s.LM, s.LS, s.w = c["LMEAN"], c["LSTD"], c["blend_rain"]
        s.sstd = torch.tensor(c["sst_std"], dtype=torch.float32, device=s.dev)
        s.tm, s.ts = md.load_stats(HERE)
        s.land = np.load(f"{HERE}/land_mask.npy")
        st = torch.load(f"{HERE}/final_models.pt", map_location=s.dev)
        s.hub, s.hrl = [], []
        for i in range(1, 9):
            m = md.ResUNet().to(s.dev); m.load_state_dict(st[f"hub_s{i}"]); m.eval(); s.hub.append(m)
            m = _HR().to(s.dev); m.load_state_dict(st[f"hrl_s{i}"]); m.eval(); s.hrl.append(m)

    @torch.no_grad()
    def predict(s, x9, sst3):
        """x9 [B,7,9,H,W] normalised (cube9 format); sst3 [B,7,3] raw SST anomaly indices."""
        x9 = torch.as_tensor(x9).float().to(s.dev); B, T, _, H, W = x9.shape
        lm = torch.from_numpy(s.land).to(s.dev).float().view(1, 1, 1, H, W)
        sn = torch.as_tensor(sst3).float().to(s.dev) / s.sstd
        x84 = torch.cat([x9, sn[..., None, None].expand(-1, -1, -1, H, W) * lm], 2)
        ac = dict(device_type="cuda", dtype=torch.float16, enabled=(s.dev == "cuda"))
        hub = []
        for m in s.hub:
            with torch.autocast(**ac): hub.append(m(x9).float())
        p = torch.stack(hub).mean(0).cpu().numpy()
        old = p * s.ts[None, :, None, None] + s.tm[None, :, None, None]
        old[:, 2] = np.clip(old[:, 2], 0, None)
        rain, prob = [], []
        yd = torch.clamp(x84[:, -1, 2] * float(s.ts[2]) + float(s.tm[2]), min=0)
        base = (torch.log1p(yd) - s.LM) / s.LS
        for m in s.hrl:
            with torch.autocast(**ac): o = m(x84)
            o = o.float()
            rain.append(torch.expm1((base + o[:, 0 + 2]) * s.LS + s.LM).clamp(min=0))
            prob.append(torch.sigmoid(o[:, 3:]))
        hr = torch.stack(rain).mean(0).cpu().numpy(); pr = torch.stack(prob).mean(0).cpu().numpy()
        out = dict(tmax=old[:, 0], tmin=old[:, 1], rain_old=old[:, 2], rain_hrlog=hr,
                   rain=(1 - s.w) * old[:, 2] + s.w * hr, p_gt15_5=pr[:, 0], p_gt64_5=pr[:, 1])
        for k in out: out[k] = np.where(s.land[None], out[k], np.nan)
        return out
