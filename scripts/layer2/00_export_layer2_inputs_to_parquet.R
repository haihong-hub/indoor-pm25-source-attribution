# Layer 2 input export
#
# Purpose:
#   Convert the private R objects used in the indoor PM2.5 Layer 2 feasibility
#   work into slim parquet files for Python analysis.
#
# Privacy:
#   This script is safe to publish. The parquet outputs are private and should
#   not be committed to GitHub.
#
# Required environment variables:
#   IAQ_DATA_DIR       Folder containing the private R data files.
#   IAQ_OUT_DIR        Folder for parquet outputs. Optional; defaults to
#                      <IAQ_DATA_DIR>/../processed.
#   IAQ_TARGET_HOMES   Comma-separated home identifiers to export for a bounded
#                      feasibility run.
#
# Optional environment variable:
#   IAQ_EXPORT_EVENTS  Set to 1 to export the legacy event benchmark subset.

suppressPackageStartupMessages({
  library(arrow)
})

get_required_env <- function(name) {
  value <- Sys.getenv(name, unset = "")
  if (identical(value, "")) {
    stop(sprintf("Set environment variable %s before running this script.", name))
  }
  value
}

load_gz_rds <- function(path) {
  con <- gzfile(path, "rb")
  on.exit(close(con), add = TRUE)
  readRDS(con)
}

parse_targets <- function(value) {
  targets <- trimws(strsplit(value, ",", fixed = TRUE)[[1]])
  targets <- targets[nzchar(targets)]
  if (length(targets) == 0) {
    stop("IAQ_TARGET_HOMES is empty after parsing.")
  }
  targets
}

data_dir <- get_required_env("IAQ_DATA_DIR")
out_dir <- Sys.getenv("IAQ_OUT_DIR", unset = file.path(data_dir, "..", "processed"))
target_homes <- parse_targets(get_required_env("IAQ_TARGET_HOMES"))
export_events <- identical(Sys.getenv("IAQ_EXPORT_EVENTS", unset = "0"), "1")

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

pm_file <- file.path(data_dir, "wh_pm25_final_minute_clean_April_new.rda")
tmp_file <- file.path(data_dir, "data_TMP.RData")
event_file <- file.path(data_dir, "wh_pm25_emission_rates_update.rda")

message("Loading minute-level indoor PM2.5 data...")
pm_obj <- load_gz_rds(pm_file)

message("Loading indoor temperature data...")
before <- ls()
load(tmp_file)
loaded <- setdiff(ls(), before)
if (!exists("data_TMP")) {
  if (length(loaded) == 1) {
    data_TMP <- get(loaded[[1]])
  } else {
    stop("Could not identify the temperature object loaded from data_TMP.RData.")
  }
}

message("PM data dimensions: ", paste(dim(pm_obj), collapse = " x "))
message("Temperature data dimensions: ", paste(dim(data_TMP), collapse = " x "))
message("Target homes: ", paste(target_homes, collapse = ", "))

pm_cols <- c("HomeID", "CampaignID", "date", "Room", "pm25in", "id")
tmp_cols <- c("HomeID", "CampaignID", "Room", "UnitCode", "DateTime", "TMP")

missing_pm_cols <- setdiff(pm_cols, names(pm_obj))
missing_tmp_cols <- setdiff(tmp_cols, names(data_TMP))
if (length(missing_pm_cols) > 0) {
  stop("PM data missing columns: ", paste(missing_pm_cols, collapse = ", "))
}
if (length(missing_tmp_cols) > 0) {
  stop("Temperature data missing columns: ", paste(missing_tmp_cols, collapse = ", "))
}

pm_slim <- pm_obj[pm_obj$HomeID %in% target_homes, pm_cols]
tmp_slim <- data_TMP[data_TMP$HomeID %in% target_homes, tmp_cols]

pm_out <- file.path(out_dir, "layer2_pm_slim.parquet")
tmp_out <- file.path(out_dir, "layer2_tmp_slim.parquet")

write_parquet(pm_slim, pm_out)
write_parquet(tmp_slim, tmp_out)

message("Wrote PM parquet: ", pm_out)
message("Wrote temperature parquet: ", tmp_out)

if (export_events) {
  message("Loading legacy event benchmark...")
  event_obj <- load_gz_rds(event_file)
  event_cols <- c(
    "HomeID", "CampaignID", "Room", "start_date", "end_date",
    "data_points", "max_value", "avg_value", "time_diff"
  )
  missing_event_cols <- setdiff(event_cols, names(event_obj))
  if (length(missing_event_cols) > 0) {
    stop("Event benchmark missing columns: ", paste(missing_event_cols, collapse = ", "))
  }
  event_slim <- event_obj[event_obj$HomeID %in% target_homes, event_cols]
  event_out <- file.path(out_dir, "layer2_event_benchmark_slim.parquet")
  write_parquet(event_slim, event_out)
  message("Wrote event benchmark parquet: ", event_out)
}

message("Done. Keep parquet outputs private.")
