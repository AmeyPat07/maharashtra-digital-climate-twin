"""ERA5-Land 0.1deg next-day forecast (tmax, tmin, rain), Maharashtra.
Final model: 8x residual U-Net (Huber loss on rain), seeds hub_s1..hub_s8.
Input: 7-day window of 9 normalized channels [B,7,9,H,W]; output physical units [B,3,H,W].
"""
import json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HUB = ['hub_s1', 'hub_s2', 'hub_s3', 'hub_s4', 'hub_s5', 'hub_s6', 'hub_s7', 'hub_s8']
RAIN_SCALE_K = 1.164   # optional, fitted on val 2019-2021 (unbiased totals, ~+0.11 mm rain MAE)

class Cell(nn.Module):
    def __init__(s, cin, ch):
        super().__init__(); s.ch = ch; s.conv = nn.Conv2d(cin + ch, 4*ch, 3, padding=1)
    def forward(s, x, h, c):
        i, f, o, g = s.conv(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f)*c + torch.sigmoid(i)*torch.tanh(g)
        return torch.sigmoid(o)*torch.tanh(c), c

class Net(nn.Module):                       # stacked ConvLSTM (older models)
    def __init__(s, cin=9, hid=(32, 32)):
        super().__init__()
        s.cells = nn.ModuleList([Cell(cin if l == 0 else hid[l-1], h) for l, h in enumerate(hid)])
        s.out = nn.Conv2d(hid[-1], 3, 1)
    def forward(s, x):
        B, T, _, h_, w_ = x.shape
        hs = [x.new_zeros(B, c.ch, h_, w_) for c in s.cells]; cs = [t.clone() for t in hs]
        for t in range(T):
            inp = x[:, t]
            for l, cell in enumerate(s.cells):
                hs[l], cs[l] = cell(inp, hs[l], cs[l]); inp = hs[l]
        return s.out(hs[-1])

class ResNet(Net):
    def __init__(s): super().__init__(cin=9)
    def forward(s, x): return x[:, -1, :3] + super().forward(x)

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())

class UNet(nn.Module):
    def __init__(s, cin=63, b=32):
        super().__init__()
        s.e1, s.e2, s.e3, s.mid = block(cin, b), block(b, 2*b), block(2*b, 4*b), block(4*b, 8*b)
        s.u3, s.d3 = nn.ConvTranspose2d(8*b, 4*b, 2, 2), block(8*b, 4*b)
        s.u2, s.d2 = nn.ConvTranspose2d(4*b, 2*b, 2, 2), block(4*b, 2*b)
        s.u1, s.d1 = nn.ConvTranspose2d(2*b, b, 2, 2), block(2*b, b)
        s.out = nn.Conv2d(b, 3, 1)
    def forward(s, x):                      # x: [B,T,C,H,W]
        B, T, C, h, w = x.shape
        x = x.reshape(B, T*C, h, w)
        ph, pw = (-h) % 8, (-w) % 8
        x = F.pad(x, (0, pw, 0, ph), mode='replicate')
        e1 = s.e1(x); e2 = s.e2(F.max_pool2d(e1, 2)); e3 = s.e3(F.max_pool2d(e2, 2))
        m = s.mid(F.max_pool2d(e3, 2))
        d3 = s.d3(torch.cat([s.u3(m), e3], 1)); d2 = s.d2(torch.cat([s.u2(d3), e2], 1))
        d1 = s.d1(torch.cat([s.u1(d2), e1], 1))
        return s.out(d1)[:, :, :h, :w]

class ResUNet(UNet):                        # output = last day's (tmax,tmin,rain) + learned change
    def __init__(s):
        super().__init__()
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x): return x[:, -1, :3] + super().forward(x)

def load_hub(work_dir, device='cuda', names=HUB):
    """work_dir = .../ERA5_01deg ; returns list of eval-mode models."""
    ms = []
    for n in names:
        m = ResUNet().to(device)
        m.load_state_dict(torch.load(f'{work_dir}/ckpt/{n}_best.pt', map_location=device)); m.eval(); ms.append(m)
    return ms

def load_stats(work_dir):
    st = json.load(open(f'{work_dir}/stats.json'))
    return np.array(st['target_mean'], 'float32'), np.array(st['target_std'], 'float32')

def normalize(tgt3, inp6, doy, work_dir):
    """tgt3 [T,3,H,W] tmax C, tmin C, rain mm/day (physical, NaN over ocean);
    inp6 [T,6,H,W] skin C, soil m3/m3, u m/s, v m/s, dewpoint C, pressure hPa;
    doy [T] day-of-year index 0..365 on the leap-year template (Mar 1 = 60 always).
    Returns float16 [T,9,H,W] exactly as in training (ocean NaN -> 0)."""
    tm, ts = load_stats(work_dir)
    c = np.load(f'{work_dir}/clim.npz'); cm, cs = c['mean'], c['std']
    out = np.zeros((tgt3.shape[0], 9) + tgt3.shape[2:], 'float16')
    tg = tgt3.copy(); tg[:, 2] = np.clip(tg[:, 2], 0, None)
    for k in range(3):
        out[:, k] = np.nan_to_num((tg[:, k] - tm[k]) / ts[k], nan=0.0)
    out[:, 3:] = np.nan_to_num((inp6 - cm[doy]) / cs[doy], nan=0.0)
    return out

@torch.no_grad()
def forecast(models, x, work_dir, rain_scale=None, device='cuda'):
    """x: normalized [B,7,9,H,W] (torch, any dtype). Returns numpy [B,3,H,W]: tmax C, tmin C, rain mm/day.
    rain_scale=RAIN_SCALE_K gives unbiased rain totals; None (default) gives lowest rain MAE."""
    tm, ts = load_stats(work_dir)
    x = x.to(device).float(); preds = []
    for m in models:
        with torch.autocast('cuda', dtype=torch.float16, enabled=(device == 'cuda')):
            preds.append(m(x).float())
    p = torch.stack(preds).mean(0).cpu().numpy()
    p = p * ts[None, :, None, None] + tm[None, :, None, None]
    if rain_scale: p[:, 2] = p[:, 2] * rain_scale
    p[:, 2] = np.clip(p[:, 2], 0, None)
    return p
