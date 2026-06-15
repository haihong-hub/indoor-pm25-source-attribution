# Indoor PM2.5 Source Attribution

Research code for an MPH dissertation project on indoor PM2.5 exposure and source-pattern analysis in London homes.

The project focuses on three analysis layers:

1. **Infiltration and baseline analysis** using hourly derived outdoor-indoor PM2.5 data.
2. **Indoor PM2.5 and temperature event phenotyping** using higher-resolution indoor sensor data.
3. **Event benchmark comparison** against existing peak-summary outputs.

This repository is intended to contain reproducible analysis code, data-audit scripts, and non-sensitive documentation. Private participant-level data and derived outputs are intentionally excluded.

## Repository Structure

```text
scripts/
  data_audit/
    01_wh_inf_bl_followup_checks.R
  layer1_descriptive/
    01_wh_inf_bl_layer1_descriptive.py
src/
docs/
```

## Data Policy

Raw and derived data files are private and must not be committed. The `.gitignore` excludes common private formats including:

```text
*.RData
*.rda
*.rds
*.parquet
*.csv
*.xlsx
data/
processed/
outputs/
```

Scripts should read private data through local paths or environment variables, for example:

```r
Sys.setenv(IAQ_DATA_DIR = "E:/msc_2026_machine_learning_indoor_air/data")
```

```powershell
$env:IAQ_WH_INF_BL_PARQUET="E:/msc_2026_machine_learning_indoor_air/haihong/processed/wh_inf_bl.parquet"
```

## Current Scripts

### `scripts/data_audit/01_wh_inf_bl_followup_checks.R`

Reproduces follow-up checks for `wh_inf_bl.rds`, including:

- quality-filter reproduction;
- post-filter missingness;
- `r` missingness edge cases;
- hourly-grid checks;
- valid-hour coverage by home and room;
- true home-level attrition after correcting for unused factor levels.

Run in R:

```r
setwd("E:/MyCodes/indoor-pm25-source-attribution")
Sys.setenv(IAQ_DATA_DIR = "E:/msc_2026_machine_learning_indoor_air/data")
source("scripts/data_audit/01_wh_inf_bl_followup_checks.R")
```

### `scripts/layer1_descriptive/01_wh_inf_bl_layer1_descriptive.py`

Reproduces the first-pass Layer 1 descriptive analysis for the hourly `wh_inf_bl` infiltration dataset. The script is intentionally descriptive and hypothesis-generating. It does not run significance tests and does not make causal source-attribution claims.

It produces non-private derived summary tables and exploratory figures under `outputs/layer1_descriptive/`, including:

- cohort and valid-hour coverage summaries;
- per-home indoor PM2.5 summaries;
- HomeID × CampaignID × Room summaries for indoor PM2.5 and infiltration factor;
- quality keep-rate summaries;
- heating versus non-heating descriptive checks;
- exploratory baseline overlay plots.

Run in PowerShell:

```powershell
cd E:/MyCodes/indoor-pm25-source-attribution
$env:IAQ_WH_INF_BL_PARQUET="E:/msc_2026_machine_learning_indoor_air/haihong/processed/wh_inf_bl.parquet"
py scripts/layer1_descriptive/01_wh_inf_bl_layer1_descriptive.py
```

Optional output directory override:

```powershell
$env:IAQ_OUTPUT_DIR="E:/msc_2026_machine_learning_indoor_air/haihong/outputs/layer1_descriptive"
```

## Status

Early research-code repository. Methods and algorithms are under active development.
