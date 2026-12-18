"""U-Net used for the next-day forecast (tmax, tmin, rain) on the ERA5-Land 0.1 degree grid.

Contents
  1. block, UNet, ResUNet : the networks (2D convolutions over latitude/longitude).
  2. loss_hub             : MSE on tmax/tmin + Huber on rain (the loss behind the final forecast).
  3. train_resunet        : the training loop (full 67x91 grid, batch 8, Adam, early stopping).
  4. load_ensemble / predict : load the 8 trained networks and forecast one day.

The layer NAMES (e1, e2, e3, mid, u3, d3, u2, d2, u1, d1, out) must not change: the saved
weights (hub_s*_best.pt / ui_ready_bundle/model.pt) are keyed by them.

Input to every network: x of shape [B, 7, 9, H, W], float32, already normalised.
  channels 0-2 : tmax, tmin, rain as z-scores (training mean/std from stats.json)
  channels 3-8 : skin temp, soil moisture, u wind, v wind, dewpoint, pressure as
                 day-of-year anomalies in standard-deviation units; ocean cells = 0
Output: [B, 3, H, W] normalised tmax, tmin, rain (ResUNet = yesterday's value + learned change).
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- 1. Networks ----------------------------------------------------------------------------

def block(i, o):
    """Two 3x3 convolutions, each followed by group normalisation and GELU."""
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
    )


class UNet(nn.Module):
    """Encoder-decoder with skip connections. 1,945,763 parameters for cin=63, b=32.

    The 7 days x 9 variables are stacked into 63 input channels, so time is handled as extra
    channels (no convolution along time). The grid is padded so height and width divide by 8
    (67x91 -> 72x96), then the output is cropped back.
    """

    def __init__(self, cin=63, b=32):
        super().__init__()
        # encoder: 63 -> 32 -> 64 -> 128, with a 2x max-pool between stages
        self.e1, self.e2, self.e3 = block(cin, b), block(b, 2 * b), block(2 * b, 4 * b)
        self.mid = block(4 * b, 8 * b)                       # bottom of the U: 256 channels
        # decoder: transposed convolutions upsample, then merge with the matching encoder stage
        self.u3, self.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), block(8 * b, 4 * b)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), block(4 * b, 2 * b)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), block(2 * b, b)
        self.out = nn.Conv2d(b, 3, 1)                        # 1x1 conv -> tmax, tmin, rain

    def forward(self, x):                                    # x: [B, T, C, H, W]
        B, T, C, h, w = x.shape
        x = x.reshape(B, T * C, h, w)
        ph, pw = (-h) % 8, (-w) % 8                          # pad to a multiple of 8
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        m = self.mid(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(m), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)[:, :, :h, :w]                    # crop the padding away


class ResUNet(UNet):
    """Residual version used in the final forecast: output = yesterday + learned change.

    The output layer starts at zero, so training begins from "same as yesterday" and only has
    to learn the change. Input channels 0-2 of the last day are yesterday's tmax, tmin, rain.
    """

    def __init__(self, cin=63, b=32):
        super().__init__(cin, b)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return x[:, -1, :3] + super().forward(x)


# ---- 2. Loss --------------------------------------------------------------------------------

def loss_hub(p, y, m, TS, TM, delta=0.5):
    """Loss behind the final forecast.

    p, y : [B, 3, H, W] predicted / true targets (normalised); m : [B, 1, H, W] land mask (1/0)
    TS, TM : target std / mean, shape [1, 3, 1, 1] (from stats.json), to check physical limits
    MSE on tmax and tmin, Huber (delta = 0.5 normalised units, about 4.6 mm) on rain, weighted
    2:1, plus a small penalty when predicted tmin > tmax or predicted rain < 0 (physical units).
    Only land cells count.
    """
    mm = m[:, 0]
    n = mm.sum()
    l01 = (((p[:, :2] - y[:, :2]) ** 2).mean(1) * mm).sum() / n
    l2 = (F.huber_loss(p[:, 2], y[:, 2], reduction="none", delta=delta) * mm).sum() / n
    ph = p.float() * TS + TM
    pen = F.relu(ph[:, 1] - ph[:, 0]) / TS[0, 0, 0, 0] + F.relu(-ph[:, 2]) / TS[0, 2, 0, 0]
    return (2 * l01 + l2) / 3 + 0.01 * (pen * mm).sum() / n


# ---- 3. Training ----------------------------------------------------------------------------

def _batch(cube, days, land, B, lag=7):
    """B random training days on the whole grid. cube: [T, 9, H, W] float16 on the GPU."""
    d = np.random.choice(days, B)
    x = torch.stack([cube[i - lag:i] for i in d]).float()    # [B, 7, 9, H, W]
    y = cube[d, :3].float()                                  # [B, 3, H, W] targets of day d
    m = land.float().expand(B, 1, *land.shape)
    return x, y, m


@torch.no_grad()
def _evaluate(model, cube, days, land, TS, TM, delta, lag=7, step=4, bs=8):
    """Validation loss on every 4th validation day, whole grid (the number printed as 'val')."""
    model.eval()
    sel = days[::step]
    total = 0.0
    for i in range(0, len(sel), bs):
        d = sel[i:i + bs]
        x = torch.stack([cube[j - lag:j] for j in d]).float()
        y = cube[d, :3].float()
        m = land.float().expand(len(d), 1, *land.shape)
        with torch.autocast("cuda", dtype=torch.float16):
            p = model(x)
        total += loss_hub(p.float(), y, m, TS, TM, delta).item() * len(d)
    model.train()
    return total / len(sel)


def train_resunet(cube, train_days, val_days, land, TS, TM, seed, save_path,
                  delta=0.5, bs=8, steps=1000, max_epochs=60, patience=7, device="cuda"):
    """Train one ResUNet (one ensemble member). Run once per seed (the final forecast uses 8).

    cube       [T, 9, H, W] float16 tensor on the GPU: normalised inputs, channels 0-2 are also the targets
    train_days indices of target days 2000-2018 (index >= 7);  val_days: 2019-2021
    land       [H, W] bool tensor;  TS, TM: [1, 3, 1, 1] target std / mean tensors
    Saves the best-validation weights to save_path. Returns the best validation loss.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ResUNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    scaler = torch.amp.GradScaler("cuda")
    best, bad = float("inf"), 0
    for ep in range(max_epochs):
        t0 = time.time()
        run = 0.0
        for _ in range(steps):
            x, y, m = _batch(cube, train_days, land, bs)
            with torch.autocast("cuda", dtype=torch.float16):    # mixed precision
                p = model(x)
            loss = loss_hub(p.float(), y, m, TS, TM, delta)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            run += loss.item()
        vl = _evaluate(model, cube, val_days, land, TS, TM, delta)
        sched.step(vl)                                           # halve the learning rate on a plateau
        if vl < best - 1e-5:
            best, bad = vl, 0
            torch.save(model.state_dict(), save_path)
        else:
            bad += 1
        print(f"ep{ep + 1:2d} train {run / steps:.4f} val {vl:.4f}{' *' if bad == 0 else ''} {time.time() - t0:.0f}s")
        if bad >= patience:                                      # early stopping
            break
    return best


# ---- 4. Using the trained networks ----------------------------------------------------------

def load_ensemble(model_path="ui_ready_bundle/model.pt", device="cpu"):
    """Load the 8 networks packed in model.pt ({'hub_s1': state_dict, ...})."""
    sd = torch.load(model_path, map_location=device)
    models = []
    for name in sd:
        m = ResUNet().to(device)
        m.load_state_dict(sd[name])
        m.eval()
        models.append(m)
    return models


@torch.no_grad()
def predict(models, window, stats_path="ui_ready_bundle/stats.json", rain_scale=None):
    """Forecast one day. window: numpy [7, 9, H, W], normalised. Returns [3, H, W] in tmax C, tmin C, rain mm.

    rain_scale (e.g. 1.164) multiplies the rain forecast to remove its average dry bias.
    """
    st = json.load(open(stats_path))
    mean = np.array(st["target_mean"], dtype="float32")[:, None, None]
    std = np.array(st["target_std"], dtype="float32")[:, None, None]
    x = torch.from_numpy(np.asarray(window, dtype="float32"))[None]
    p = torch.stack([m(x) for m in models]).mean(0).numpy()[0]  # average of the networks
    out = p * std + mean
    if rain_scale:
        out[2] = out[2] * rain_scale
    out[2] = np.clip(out[2], 0, None)                          # rain cannot be negative
    return out
