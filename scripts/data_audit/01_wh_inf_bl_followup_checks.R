# Follow-up audit for wh_inf_bl.rds
#
# Purpose:
#   Reproduce the key Layer 1 infiltration/baseline dataset checks performed on
#   2026-06-14: quality filtering, missingness, r edge cases, hourly-grid checks,
#   valid-hour coverage, and true home-level quality attrition.
#
# Data:
#   This script expects wh_inf_bl.rds to be available in IAQ_DATA_DIR.
#   Data are private and should not be committed to GitHub.
#
# Usage examples:
#   Sys.setenv(IAQ_DATA_DIR = "E:/msc_2026_machine_learning_indoor_air/data")
#   source("scripts/data_audit/01_wh_inf_bl_followup_checks.R")
#
# Notes:
#   - This script uses base R only.
#   - It prints aggregate diagnostics only; it does not export private data.

options(stringsAsFactors = FALSE)

cat("\n=== wh_inf_bl follow-up audit ===\n")

# -------------------------------------------------------------------------
# 0. Locate data
# -------------------------------------------------------------------------

default_data_dirs <- c(
  Sys.getenv("IAQ_DATA_DIR", unset = NA_character_),
  "E:/msc_2026_machine_learning_indoor_air/data",
  "data"
)

default_data_dirs <- default_data_dirs[!is.na(default_data_dirs)]
data_dir <- default_data_dirs[dir.exists(default_data_dirs)][1]

if (is.na(data_dir) || length(data_dir) == 0) {
  stop(
    "Could not locate data directory. Set IAQ_DATA_DIR, e.g. ",
    "Sys.setenv(IAQ_DATA_DIR = 'E:/msc_2026_machine_learning_indoor_air/data')"
  )
}

wh_inf_path <- file.path(data_dir, "wh_inf_bl.rds")

if (!file.exists(wh_inf_path)) {
  stop("Could not find wh_inf_bl.rds at: ", wh_inf_path)
}

cat("Data directory:", data_dir, "\n")
cat("Input file:", wh_inf_path, "\n")

wh_inf_bl <- readRDS(wh_inf_path)

cat("\n--- Raw object ---\n")
cat("Rows:", nrow(wh_inf_bl), "\n")
cat("Columns:", ncol(wh_inf_bl), "\n")
cat("Observed HomeIDs:", length(unique(wh_inf_bl$HomeID)), "\n")

if (is.factor(wh_inf_bl$HomeID)) {
  cat("HomeID factor levels:", length(levels(wh_inf_bl$HomeID)), "\n")
}

# -------------------------------------------------------------------------
# 1. Reproduce quality filter
# -------------------------------------------------------------------------

quality_condition <- with(
  wh_inf_bl,
  r > 0.36 & error < 0.25 & inf > 0 & inf < 1.25
)

wh_inf_bl_quality <- subset(wh_inf_bl, quality_condition)

cat("\n--- Quality-filtered dataset ---\n")
cat("Rows:", nrow(wh_inf_bl_quality), "\n")
cat("Observed HomeIDs:", length(unique(wh_inf_bl_quality$HomeID)), "\n")

cat("\nCampaign distribution after quality filter:\n")
print(table(wh_inf_bl_quality$CampaignID, useNA = "ifany"))

cat("\nRoom distribution after quality filter:\n")
print(table(wh_inf_bl_quality$Room, useNA = "ifany"))

# -------------------------------------------------------------------------
# 2. Missingness after quality filtering
# -------------------------------------------------------------------------

key_cols <- c("pm25i", "pm25o", "pm25s", "inf", "loss", "r", "error")

cat("\n--- Missingness after quality filter ---\n")
print(colSums(is.na(wh_inf_bl_quality[, key_cols])))

layer1_complete <- subset(
  wh_inf_bl_quality,
  !is.na(pm25i) & !is.na(pm25o) & !is.na(inf)
)

cat("\nComplete cases for pm25i + pm25o + inf:\n")
cat("Rows:", nrow(layer1_complete), "\n")
cat("HomeIDs:", length(unique(layer1_complete$HomeID)), "\n")

# -------------------------------------------------------------------------
# 3. r extra-NA edge case
# -------------------------------------------------------------------------

r_extra_na <- subset(
  wh_inf_bl,
  is.na(r) & !is.na(inf) & !is.na(loss) & !is.na(error)
)

cat("\n--- Rows with inf/loss/error present but r missing ---\n")
cat("Rows:", nrow(r_extra_na), "\n")
cat("HomeIDs:", length(unique(r_extra_na$HomeID)), "\n")

if (nrow(r_extra_na) > 0) {
  cat("\nCampaign distribution:\n")
  print(table(r_extra_na$CampaignID, useNA = "ifany"))

  cat("\nRoom distribution:\n")
  print(table(r_extra_na$Room, useNA = "ifany"))

  cat("\nNumeric summary:\n")
  print(summary(r_extra_na[, key_cols]))
}

# -------------------------------------------------------------------------
# 4. Hourly grid check
# -------------------------------------------------------------------------

check_grid <- function(home_id, campaign_id, room) {
  x <- subset(
    wh_inf_bl,
    as.character(HomeID) == home_id &
      as.character(CampaignID) == campaign_id &
      as.character(Room) == room
  )

  x <- x[order(x$date), ]

  cat("\n--- Grid check:", home_id, campaign_id, room, "---\n")
  cat("Rows:", nrow(x), "\n")

  if (nrow(x) < 2) {
    cat("Not enough rows for time-delta check.\n")
    return(invisible(NULL))
  }

  print(range(x$date, na.rm = TRUE))

  delta_h <- as.numeric(diff(x$date), units = "hours")
  cat("\nDelta-hour summary:\n")
  print(summary(delta_h))

  cat("\nMost common delta-hour values:\n")
  print(sort(table(delta_h, useNA = "ifany"), decreasing = TRUE)[1:10])
}

cat("\n--- Representative hourly-grid checks ---\n")
check_grid("WH013", "C1", "Bedroom")
check_grid("WH017", "C2", "Bedroom")
check_grid("WH033", "C2", "Lounge")

# -------------------------------------------------------------------------
# 5. Valid-hour coverage
# -------------------------------------------------------------------------

home_valid_hours <- aggregate(
  date ~ HomeID,
  data = layer1_complete,
  FUN = length
)
names(home_valid_hours)[2] <- "valid_hours"

cat("\n--- Home-level valid-hour coverage ---\n")
cat("\nQuantiles:\n")
print(quantile(home_valid_hours$valid_hours, probs = c(0, 0.1, 0.25, 0.5, 0.75, 0.9, 1)))

cat("\nLowest 15 homes by valid hours:\n")
print(home_valid_hours[order(home_valid_hours$valid_hours), ][1:15, ])

cat("\nHighest 15 homes by valid hours:\n")
print(home_valid_hours[order(-home_valid_hours$valid_hours), ][1:15, ])

home_room_valid_hours <- aggregate(
  date ~ HomeID + Room,
  data = layer1_complete,
  FUN = length
)
names(home_room_valid_hours)[3] <- "valid_hours"

cat("\n--- Home-room valid-hour coverage ---\n")
cat("\nSummary:\n")
print(summary(home_room_valid_hours$valid_hours))

cat("\nLowest 20 home-room combinations by valid hours:\n")
print(home_room_valid_hours[order(home_room_valid_hours$valid_hours), ][1:20, ])

# -------------------------------------------------------------------------
# 6. True home-level attrition and factor-level trap
# -------------------------------------------------------------------------

raw_by_home <- as.data.frame(table(wh_inf_bl$HomeID))
names(raw_by_home) <- c("HomeID", "raw_rows")

quality_by_home <- as.data.frame(table(wh_inf_bl_quality$HomeID))
names(quality_by_home) <- c("HomeID", "quality_rows")

home_quality_summary <- merge(raw_by_home, quality_by_home, by = "HomeID", all.x = TRUE)
home_quality_summary$quality_rows[is.na(home_quality_summary$quality_rows)] <- 0

home_quality_summary$quality_pass_rate <- with(
  home_quality_summary,
  ifelse(raw_rows > 0, quality_rows / raw_rows, NA_real_)
)

cat("\n--- Home-level quality attrition ---\n")
cat("Rows in home summary:", nrow(home_quality_summary), "\n")
cat("Homes with raw_rows > 0:", sum(home_quality_summary$raw_rows > 0), "\n")
cat("Homes with quality_rows > 0:", sum(home_quality_summary$quality_rows > 0), "\n")
cat("True dropouts, raw_rows > 0 and quality_rows == 0:", sum(home_quality_summary$raw_rows > 0 & home_quality_summary$quality_rows == 0), "\n")
cat("Unused factor levels, raw_rows == 0:", sum(home_quality_summary$raw_rows == 0), "\n")

cat("\nLowest 40 homes by pass rate, excluding unused factor levels:\n")
print(
  home_quality_summary[home_quality_summary$raw_rows > 0, ][
    order(home_quality_summary$quality_pass_rate[home_quality_summary$raw_rows > 0]),
  ][1:40, ]
)

true_dropout_summary <- subset(
  home_quality_summary,
  raw_rows > 0 & quality_rows == 0
)

cat("\nTrue dropout homes:\n")
print(true_dropout_summary)

true_dropout_homes <- true_dropout_summary$HomeID
true_dropout_rows <- subset(wh_inf_bl, HomeID %in% true_dropout_homes)

cat("\n--- Profile of true dropout rows ---\n")
cat("Rows:", nrow(true_dropout_rows), "\n")

cat("\nCampaign distribution:\n")
print(table(true_dropout_rows$CampaignID, useNA = "ifany"))

cat("\nRoom distribution:\n")
print(table(true_dropout_rows$Room, useNA = "ifany"))

cat("\nCampaign by room:\n")
print(with(true_dropout_rows, table(CampaignID, Room, useNA = "ifany")))

cat("\nNumeric summary:\n")
print(summary(true_dropout_rows[, key_cols]))

cat("\nMissingness:\n")
print(colSums(is.na(true_dropout_rows[, key_cols])))

cat("\n=== Audit complete ===\n")

