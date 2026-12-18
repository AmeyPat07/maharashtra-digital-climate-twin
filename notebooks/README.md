# Notebooks

Five Google Colab notebooks, numbered in the order the work was done. Outputs are stripped and secrets removed.

| Notebook | Phase |
|---|---|
| `01_imd_baselines_convlstm` | First system on IMD data, early ConvLSTMs and baselines |
| `02_era5_land_rebuild_unet` | Rebuild on ERA5-Land at 0.1°, U-Net and ResUNet |
| `03_bias_sst_arco_experiments` | Bias tests, SST, extra atmosphere fields, rain-network experiments |
| `04_rain_networks_first_final` | Rain networks and the first final system |
| `05_wide_domain_v2_final` | Wide domain, final system and full evaluation |

They are working notebooks with Google Drive paths, not a one-click pipeline. See the [notebook guide](../docs/NOTEBOOKS.md) for key cells
and the [project history](../docs/PROJECT_HISTORY.md) for the order and results. Replace the `YOUR_GEE_PROJECT` and `YOUR_CDS_API_TOKEN` placeholders with your own;
never commit real keys.
