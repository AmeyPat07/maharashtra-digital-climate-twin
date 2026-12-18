# Model variants, loss and training recipe

Companion to [MODEL.md](MODEL.md): the ConvLSTM baseline, the loss variants, the v2 rain networks and the training recipe.


## Task

Given the last 7 days of nine ERA5-Land channels on the 67 × 91 Maharashtra grid, predict next-day
**tmax, tmin and rain** for every land cell. Ocean/outside cells are set to 0 and excluded from the loss.

## Input representation

Tensor shape `[B, 7, 9, H, W]`, float32.

| Channel | Variable | Normalisation |
|---|---|---|
| 0–2 | tmax, tmin, rain | z-score with training-period mean/std |
| 3 | skin temperature | day-of-year anomaly / std |
| 4 | soil moisture | day-of-year anomaly / std |
| 5, 6 | u, v wind | day-of-year anomaly / std |
| 7 | dewpoint | day-of-year anomaly / std |
| 8 | surface pressure | day-of-year anomaly / std |

Climatology is computed from training years only, pooling a ±7-day window around each day of year, with a
floor on the standard deviation so that near-constant days do not blow up.

## Architectures

### ConvLSTM (baseline)
* Two stacked ConvLSTM layers, 32 hidden channels each, 3×3 kernels, sigmoid gates, tanh candidate.
* 121,315 parameters. Trained on 32×32 patches, batch 16.
* A recurrent model: it reads the 7 days one at a time.

### U-Net
* Treats the 7 × 9 = 63 inputs as channels of a single image (no recurrence).
* Encoder–decoder with skip connections, channel widths 32-64-128-256.
* Each block: Conv3×3 → GroupNorm(8) → GELU, twice. Downsampling by max-pool, upsampling by ConvTranspose2d.
* Input padded to 72 × 96 so the sizes divide evenly; cropped after.
* 1,945,763 parameters. Sees the whole map (receptive field covers the state), unlike patch-trained ConvLSTMs.

### ResUNet (final)
* Same network, but the output is *yesterday's value + a learned change*, with the output layer zero-initialised.
  At the start of training it therefore equals persistence, and learns only the correction. "Res" means a
  residual *output*, not ResNet blocks.

Layer names (`e1, e2, e3, mid, u3, d3, u2, d2, u1, d1, out`) must not change; saved weights are keyed by them.

## Loss

| Name | Definition |
|---|---|
| MSE (control) | masked mean squared error on all three variables |
| **hub (adopted)** | `(2·MSE_tmax/tmin + Huber_rain(δ = 0.5)) / 3 + 0.01 · penalty` |
| d25, d100 | same with Huber δ = 0.25 and δ = 1.0 |

Huber on rain is the single biggest improvement from the loss; rain is heavy-tailed and squared error is dominated
by a few extreme cells.

## Rain networks (v2)

A second family trained on a wider domain (120 × 140, padded to 120 × 144) with 84 input channels, including sea-surface
temperature indices from NOAA OISST. They output five channels: tmax, tmin, change in `log(1+mm)` rain, and two logits for
rain > 15.5 mm and > 64.5 mm. Heavy-rain weights (2, 4), an extra BCE term (weight 0.3) on the logits, output
biases initialised near the event base rates (−2.8, −5.5). 1,951,877 parameters. Used for the final rain forecast
(test MAE 2.329 mm).

## Training recipe

Adam, lr 5e-4, `ReduceLROnPlateau(factor 0.5, patience 3)`, early stopping patience 7, fp16, 1000 steps per epoch,
checkpoint every epoch. Whole-map networks use batch 8. Epoch cap: 60 for the temperature networks, 40 for the
rain networks; early stopping ended every run before the cap.

## Ensembling

Equal-weight average of independently trained networks (different seeds, and for the final system different
variants). Selection of members used the **validation** period only. Averaging is the most reliable gain:
it improves every metric at every stage (see EXPERIMENTS.md).

## Standalone code

`model/unet_model.py` contains the networks, `loss_hub`, `train_resunet`, `load_ensemble` and `predict`.
