# Layer 2 feasibility scripts

These scripts contain the public, code-only version of the Layer 2 indoor PM2.5
feasibility work.

## Files

- `00_export_layer2_inputs_to_parquet.R`
  - Runs on the secure server.
  - Reads the private R objects.
  - Exports slim parquet files for a bounded set of homes.
  - The parquet outputs are private and must not be committed.

- `01_layer2_feasibility_core.py`
  - Loads the private slim parquet files.
  - Checks PM/temperature join feasibility.
  - Detects indoor PM2.5 elevation events using a transparent local-baseline rule.
  - Computes matched event versus non-event temperature contrasts.

## Example

```powershell
$env:IAQ_DATA_DIR = "PATH_TO_PRIVATE_DATA"
$env:IAQ_OUT_DIR = "PATH_TO_PRIVATE_PROCESSED_OUTPUTS"
$env:IAQ_TARGET_HOMES = "HomeA,HomeB,HomeC"
Rscript scripts/layer2/00_export_layer2_inputs_to_parquet.R
```

```powershell
python scripts/layer2/01_layer2_feasibility_core.py `
  --pm-parquet PATH_TO_PRIVATE_PROCESSED_OUTPUTS/layer2_pm_slim.parquet `
  --tmp-parquet PATH_TO_PRIVATE_PROCESSED_OUTPUTS/layer2_tmp_slim.parquet `
  --home HomeA `
  --room Kitchen
```

## Methodological boundaries

- Detected events are indoor PM2.5 elevations above a local baseline. They are
  not automatically cooking events or confirmed indoor-source events.
- The selected long-window baseline is retrospective/offline because it uses a
  centered rolling window.
- Temperature is treated as a secondary heat-associated phenotyping feature, not
  a stand-alone source classifier.
- Legacy event summaries can be used as a benchmark, but not as ground truth.

## Privacy

Do not commit raw data, parquet exports, CSV outputs, figures, notebooks with
private outputs, or real participant/home identifiers.
