# Checkpoints and run names

Every training run saved files in `ERA5_01deg/ckpt/` on Google Drive (169 files; not in git). `X_best.pt` is the weights with the best validation loss,
`X_last.pt` the latest state (used to resume), `X_done.json` the best validation loss and number of epochs, and `X_history.json` the per-epoch log.
Run names and what they were (from the notebooks; items marked * are inferred from the name and surrounding code):

## Temperature / generic forecast (Maharashtra grid, 9 channels)

| Name | What it is |
|---|---|
| `best.pt` | the first ConvLSTM (base) |
| `seed2`, `h64`, `lag14`, `tgt_only` | ConvLSTM variants: second seed, 64 hidden channels, 14-day window, only the three target variables as inputs |
| `p64`, `full`, `full2` | ConvLSTM trained on 64×64 patches, and on the whole map (two seeds) |
| `p12_s1/s2`, `p14_s1/s2` | ConvLSTM with 12 and 14 input channels (extra heat-flux and terrain inputs) |
| `res_s1/s2` | ConvLSTM with residual output |
| `unet_s1/s2` | U-Net |
| `resunet_s1/s2`, `regres_s1/s2` | ResUNet; `regres` = ResUNet rerun as a regression check* |
| `ctl_s1/s2` | control: ResUNet with squared-error loss and temperature weighting |
| `d25_s1/s2`, `d100_s1/s2` | Huber loss with δ = 0.25 and 1.0 |
| **`hub_s1` … `hub_s8`** | **final temperature networks**: ResUNet, Huber δ = 0.5 on rain, residual output |

## Rain networks (84 input channels = 9 + 3 SST indices, 5 outputs)

| Name | What it is |
|---|---|
| `rn_s1/s2/s3` | first rain networks (3 seeds), Maharashtra grid* |
| `hr_v1`, `hr_v2` | first heavy-rain networks with and without SST |
| `hr_A`, `hr_B`, `hr_C` | loss-weight variants for the heavy-rain thresholds (A = 2, 4, 0.3 chosen*; B = 2, 3, 0.1; C = 3, 6, 0.1) |
| `hr_D` | with CAPE and total column water vapour added |
| `hr_log`, `hrl_s2` … `hrl_s8` | log1p rain target; eight seeds (`hr_log` is seed 1) |
| `attn_s1/s2/s3` | attention variant of the rain network |
| `tu_silu`, `tu_relu`, `tu_w48`, `tu_lr3`, `tu_lr8` | tuning runs: SiLU / ReLU activation, width 48, learning rate 3e-4 / 8e-4 |
| `wd_s1` … `wd_s8` | **final rain networks**, wide domain (120×140) |
| `of_s1` | wide domain plus offshore moisture boxes (not adopted) |

## Other files

| File | Content |
|---|---|
| `ensemble_v3` … `ensemble_v6_members.json` | member lists and scores of the successive ensembles |
| `blend_weights.json`, `blend_weights_wide.json`, `ens_weights_val.json` | ensemble and blend weights fitted on validation |
| `final_scores.json`, `final_scores_v2.json` | final test and 2026 scores (copies in `results/`) |
| `baseline_tables.json`, `test_preds_baselines.npz`, `test_preds_v2.npz` | baselines, with confidence intervals, and saved test predictions |
| `*_val_amount.npy`, `*_val_prob.npy`, `hub_member_val_preds_f16.npy`, `final_hub_val_preds.npy` | saved validation predictions used for blending |
| `prob_isotonic_val.pkl` | isotonic probability maps (tested, not adopted) |
| `reliability_v2.png` | probability reliability diagram |

## The final bundles

* `final_bundle/final_models.pt` holds `hub_s1…8` and `hrl_s1…8` (first final system, rain blended 50/50); `model/final_system_v1.py` loads it.
* `final_bundle_v2/final_models.pt` (125 MB) holds `hub_s1…8` and `wd_s1…8`; `model/final_system.py` loads it. Temperature comes from the hub networks,
  rain and the two probabilities from the wide networks.
* `ui_ready_bundle_v2/model.pt` (62 MB) holds the eight hub ResUNets only, which is what the dashboard loads.
