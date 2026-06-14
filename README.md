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

## Status

Early research-code repository. Methods and algorithms are under active development.

