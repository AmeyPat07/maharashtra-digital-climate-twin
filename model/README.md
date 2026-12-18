# model/

| File | Purpose |
|---|---|
| `model_defs.py` | **Authoritative network definitions** (ConvLSTM `Net`, `UNet`, `ResUNet`), `load_hub`, `load_stats`, `normalize`, `forecast`. Every checkpoint was trained with it. Layer names must not change. |
| `final_system.py` | Final system v2: eight ResUNets for tmax/tmin, eight wide-domain networks for rain amount and P(rain > 15.5 mm), P(rain > 64.5 mm). Needs `final_models.pt`, `config.json`, `stats.json`, `land_mask.npy`, `land_wide.npy` from `final_bundle_v2/` on Drive. |
| `final_system_v1.py` | First final system (rain blended 50/50 with the log-rain networks). Kept for history. |
| `ui_model_inference.py` | The `model_inference.py` used by the dashboard (`ui_ready_bundle/`): loads the eight ResUNets from `model.pt`. |
| `unet_model.py` | Standalone sketch of the U-Net, loss and training loop with the same layer names. Use `model_defs.py` for anything that loads saved weights. |
| `final_bundle_configs/` | `config.json` of both bundles (log-rain mean/std, SST scaling, grid offsets), `stats.json`, `grid.json`. |

Final-system input format: `x_wide` `[B, 7, 9, 120, 140]` normalised channels on the wide grid, and `sst3` `[B, 7, 3]` raw SST anomaly indices;
the Maharashtra window is rows 19–85, columns 24–114 of the wide grid.
