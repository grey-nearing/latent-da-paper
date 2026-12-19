#!/usr/bin/env Rscript
# Download daily volumetric river discharge (m^3 s^-1) for one country via
# RivRetrieve (Riggs et al., 2026; doi:10.32614/CRAN.package.RivRetrieve).
#
# Usage:
#   Rscript scripts/download_streamflow_rivretrieve.R \
#       <country_fn> <stations_csv> <start_date> <end_date> <out_dir>
#
# stations_csv must have columns: basin, agency_station_id.
# Writes one CSV per successfully downloaded basin to <out_dir>/<basin>.csv
# with columns: date, discharge_m3s.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 5) {
  stop("Usage: download_streamflow_rivretrieve.R <country_fn> <stations_csv> <start_date> <end_date> <out_dir>")
}

country_fn <- args[[1]]
stations_csv <- args[[2]]
start_date <- args[[3]]
end_date <- args[[4]]
out_dir <- args[[5]]

if (!requireNamespace("RivRetrieve", quietly = TRUE)) {
  stop("R package 'RivRetrieve' is not installed. Run install.packages('RivRetrieve').")
}

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
stations <- utils::read.csv(stations_csv, stringsAsFactors = FALSE)
fn <- getExportedValue("RivRetrieve", country_fn)

n_ok <- 0L
n_fail <- 0L

for (i in seq_len(nrow(stations))) {
  basin <- stations$basin[[i]]
  station_id <- stations$agency_station_id[[i]]
  out_file <- file.path(out_dir, paste0(basin, ".csv"))
  if (file.exists(out_file) && file.info(out_file)$size > 0) {
    n_ok <- n_ok + 1L
    next
  }
  res <- tryCatch(
    fn(
      site = station_id,
      variable = "discharge",
      start_date = start_date,
      end_date = end_date
    ),
    error = function(e) {
      message(sprintf("[WARN] %s (%s via %s): %s", basin, station_id, country_fn, conditionMessage(e)))
      NULL
    }
  )
  if (!is.null(res) && nrow(res) > 0) {
    date_col <- intersect(c("Date", "date"), names(res))[[1]]
    val_col <- intersect(c("Q", "discharge", "value"), names(res))[[1]]
    df_out <- data.frame(
      date = as.character(res[[date_col]]),
      discharge_m3s = as.numeric(res[[val_col]])
    )
    utils::write.csv(df_out, out_file, row.names = FALSE)
    n_ok <- n_ok + 1L
  } else {
    n_fail <- n_fail + 1L
  }
}

message(sprintf("[%s] Completed: %d succeeded, %d failed/empty", country_fn, n_ok, n_fail))
