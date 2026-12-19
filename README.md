# `da_paper` — Analysis Code & Reproducibility Package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25378561.svg)](https://doi.org/10.5281/zenodo.25378561)

Reproducible analysis code, experiment configurations, data provenance manifests,
streamflow retrieval scripts, and full end-to-end provenance builders for:

> Ruparell, K., Taccari, M. L., Prudhomme, C., Pappenberger, F., and
> Nearing, G.: Bridging global AI hydrological models and local gauge
> observations via latent data assimilation, *Hydrology and Earth System
> Sciences*.

This repository regenerates **every table, figure, statistical test, and prose
statistic** in the manuscript directly from the companion Zenodo archive
([doi:10.5281/zenodo.25378561](https://doi.org/10.5281/zenodo.25378561)) with
**zero hardcoded numbers**.

- **Analysis & reproducibility repository (this repo):**
  https://github.com/grey-nearing/latent-da-paper (release `v1.1.0`)
- **Data, all model predictions, and evaluation archive (Zenodo):**
  https://doi.org/10.5281/zenodo.25378561
- **Open Hydro Net model & variational data assimilation code:**
  https://github.com/google-research/flood-forecasting
  (release `v1.14.0`, archived at
  [doi:10.5281/zenodo.23727465](https://doi.org/10.5281/zenodo.23727465))

---

## Quick Start (Reproduce Every Table and Figure)

Download `evaluation_metrics.zip` and `attributes.zarr.zip` from
[doi:10.5281/zenodo.25378561](https://doi.org/10.5281/zenodo.25378561) (no raw
streamflow observations are required to reproduce the paper's tables and
figures):

```bash
unzip evaluation_metrics.zip
unzip attributes.zarr.zip -d evaluation_metrics/attributes.zarr

pip install -e ".[dev]"   # Python >= 3.12; or export PYTHONPATH=$PWD
export DA_DATA_DIR=/path/to/evaluation_metrics
export DA_OUTPUT_DIR=./outputs

bash scripts/run_all.sh   # writes outputs/{loyo,tables,figures} and outputs/manuscript_ledger.json
pytest                    # runs unit, schema, provenance, and end-to-end checks
```

---

## Evaluation Protocol Summary

- **Evaluation period:** 1 January 2019 through 31 December 2022 (strictly after
  Open Hydro Net's Caravan v1.5 training streamflow targets ending on or before
  31 December 2018; 101 Australian stations with post-2018 Caravan streamflow
  records and 882 duplicate co-located station records are excluded).
- **Algorithmic gauge filtering (`N = 4,499`):** `da_paper.loyo.loyo_basins`
  retains every unique post-exclusion station with at least 30 valid days per
  year and finite, non-zero observed variance over 2019–2022 and every 3-year
  leave-one-year-out (LOYO) calibration fold (**3,094 gauged** through 2018,
  **1,405 ungauged**).
- **Updating methods:**
  - `Global DA` (single global DA setting selected via 4-fold LOYO),
  - `Gauged vs. Ungauged DA` (separate LOYO-selected global DA settings for
    gauged vs. ungauged catchments),
  - `Per-basin DA` (LOYO-selected per-basin DA setting),
  - `Oracle DA` (retrospective in-sample per-basin upper bound),
  - Zero-intercept recursive `AR(30)` post-processing (`Global PP`,
    `Per-basin PP`, `Oracle PP`), plus `AR(1, 2, 3, 7, 30)` and
    `Direct AR(30)` sensitivity in Appendix B,
  - Strictly causal return-period high-flow evaluation (`N = 4,230` gauges with
    `>= 10` complete historical years) in Appendix C,
  - Paired Wilcoxon signed-rank and 2,000-resample paired basin-cluster
    bootstrap tests in Appendix D,
  - Out-of-sample per-basin counterparts in Appendix E.

---

## Manuscript Output → Script → Inputs

| Manuscript Output | Generator Script | Output Stem(s) |
| :--- | :--- | :--- |
| Table 1 (sub-datasets & gauged vs. ungauged counts) | `scripts/make_tables.py` | `table01_subdatasets.{csv,md,tex}` |
| Table 3 (skill by lead time, All / Gauged / Ungauged) | `scripts/make_tables.py` | `table03_skill_by_lead.{csv,md,tex}` |
| Table 4 (marginal hyperparameter sensitivity) | `scripts/make_tables.py` | `table04_marginals.{csv,md,tex}` |
| Table 5 (assimilation window length) | `scripts/make_tables.py` | `table05_window_length.{csv,md,tex}` |
| Table 6 (KGE′ component decomposition) | `scripts/make_tables.py` | `table06_kge_decomposition.{csv,md,tex}` |
| Table 7 (8 catchment & climate characteristics) | `scripts/make_tables.py` | `table07_catchment_characteristics.{csv,md,tex}` |
| Table 8 (case-study summary) | `scripts/make_tables.py` | `table08_case_studies.{csv,md,tex}` |
| Table B1 (AR(p) lag sensitivity) | `scripts/make_tables.py` | `tableB1_arp_sensitivity.{csv,md,tex}` |
| Tables C1–C5 (return-period verification & FHV) | `scripts/make_tables.py` | `tableC1_causal7d`, `tableC2_lead_f1`, `tableC3_5yr_decomp`, `tableC4_phase`, `tableC5_fhv` |
| Tables D1–D3 (Wilcoxon & cluster bootstrap tests) | `scripts/make_tables.py` | `tableD1_wilcoxon_ssnse`, `tableD2_wilcoxon_fhv`, `tableD3_bootstrap_rp` |
| Table E1 (out-of-sample per-basin strata) | `scripts/make_tables.py` | `tableE1_catchment_characteristics_loyo.{csv,md,tex}` |
| Figure 2 (global gauge distribution) | `scripts/make_figures.py` | `fig02_gauge_map.{png,pdf}` |
| Figure 3 (forcing & streamflow archive spans) | `scripts/make_figures.py` | `fig03_forcing_availability.{png,pdf}` |
| Figure 4 (multi-lead-time CDFs & NSE boxplots) | `scripts/make_figures.py` | `fig04_skill_distribution.{png,pdf}` |
| Figure 5 (gauged vs. ungauged skill & window length) | `scripts/make_figures.py` | `fig05_gauged_vs_ungauged.{png,pdf}` |
| Figure 6 (median vs. P10 hyperparameter trade-off) | `scripts/make_figures.py` | `fig06_risk_return.{png,pdf}` |
| Figure 7 (3×2 global maps + NSE/persistence scatterplots) | `scripts/make_figures.py` | `fig07_skill_map.{png,pdf}` |
| Figure 8 (four case-study hydrographs) | `scripts/make_figures.py` | `fig08_case_studies.{png,pdf}` |
| Figure C1 (return-period verification curves) | `scripts/make_figures.py` | `figC1_return_periods.{png,pdf}` |
| Figures E1–E2 (out-of-sample per-basin CDFs & maps) | `scripts/make_figures.py` | `figE1_skill_distribution_loyo`, `figE2_skill_map_loyo` |

*(Figure 1 is a schematic architecture diagram; Tables 2, A1, and A2 list the
112 tested hyperparameters and Open Hydro Net input features documented in
`configs/`.)*

---

## Released Model Predictions (Zenodo Archive)

In addition to the compact sufficient statistics (`evaluation_metrics.zip`),
[doi:10.5281/zenodo.25378561](https://doi.org/10.5281/zenodo.25378561) archives
**all daily model predictions** (`float32` specific discharge in `mm d⁻¹`,
**simulated discharge `y_hat` only — zero restricted agency observations
redistributed**) over 2019–2022 (`1,461` issue dates) across all `N = 4,499`
evaluation gauges in consolidated Zarr v2 `.zarr.zip` bundles:

- `predictions_baseline_and_headline.zarr.zip`: Open Hydro Net without
  assimilation (`baseline`, leads `0–7`) and all 7 stitched headline methods
  (`Global_DA`, `Gauged_vs_Ungauged_DA`, `Per_basin_DA`, `Oracle_DA`,
  `Global_PP`, `Per_basin_PP`, `Oracle_PP`, leads `1–7`).
- `predictions_post_processing_arp.zarr.zip`: All 16 `AR(p)` post-processing
  benchmarks (`AR(1, 2, 3, 7, 30)` × `{Global, Per-basin, Oracle}` +
  `Global Dir-AR(30)`, leads `1–7`).
- `predictions_da_S.zarr.zip`: All 16 static-only (`Es`) DA settings (leads `0–7`).
- `predictions_da_HS_w{7,14,30,90}.zarr.zip`: All 48 hindcast + static
  (`Es + El1`) DA settings (4 files × 12 settings, leads `0–7`).
- `predictions_da_T_w{7,14,30,90}.zarr.zip`: All 48 all-embedding
  (`Es + El1 + El2`) DA settings (4 files × 12 settings, leads `0–7`).

### Forecast Date Convention (Caravan-MultiMet / Open Hydro Net)

Open Hydro Net (`google-research/flood-forecasting`, `v1.14.0`) issues daily
forecasts at **00:00 UTC** on coordinate `date`. For an issue date `d`:

- `lead_0_7 = 0` (the most recent completed hindcast day in the assimilation
  window) corresponds to Caravan / agency calendar date **`d - 1 day`**;
- `lead = L` (`L = 1..7`, or `lead_0_7 = L`) corresponds to Caravan / agency
  calendar date **`d + (L - 1) days`** (`lead = 1` is valid on `d`, `lead = 7`
  is valid on `d + 6 days`).

Every prediction archive can be opened directly without unzipping:

```python
import xarray as xr
import zarr

with zarr.storage.ZipStore("predictions_baseline_and_headline.zarr.zip", mode="r") as store:
    ds = xr.open_zarr(store, consolidated=True)
    q_global_da = ds["Global_DA"].sel(basin="GRDC_4149950", lead=7).load()
```

---

## Raw Data Provenance, Licensing, and Rebuilding `streamflow.zarr`

We strictly follow all source hydrometric agency data licenses. Because several
national agencies and GRDC permit scientific research use but prohibit public
redistribution of raw daily streamflow series, the assembled 2019–2022 daily
streamflow record is **not** redistributed in the Zenodo archive (with the
exception of the four openly licensed illustrative case-study gauges in
`case_studies/`).

### Where Every Raw Input Comes From

| Data Layer | Source | Reference / DOI | Licence |
| :--- | :--- | :--- | :--- |
| Static catchment attributes (84 model inputs + metadata) | Caravan v1.5 & community extensions (HydroATLAS, ERA5-Land) | Kratzert et al. (2023), [doi:10.5281/zenodo.6522634](https://doi.org/10.5281/zenodo.6522634); Linke et al. (2019) | CC-BY-4.0 (see `licenses.zip`) |
| Meteorological forcings & weather forecasts (CPC, IMERG v07, ECMWF HRES, GraphCast, ERA5-Land backfill) | Caravan-MultiMet v1.1 | Shalev & Kratzert (2024), [doi:10.5281/zenodo.14196771](https://doi.org/10.5281/zenodo.14196771), [doi:10.5281/zenodo.14196772](https://doi.org/10.5281/zenodo.14196772) | CC-BY-4.0 / source provider terms |
| Trained Open Hydro Net model weights | `google-research/flood-forecasting` (`v1.14.0`, `model_epoch110.pt`) | Cohen et al. (2026); [doi:10.5281/zenodo.23727465](https://doi.org/10.5281/zenodo.23727465) | Apache-2.0 |
| Köppen–Geiger v2 climate classification (1991–2020) | High-resolution 1 km / 0.1° maps | Beck et al. (2023), [doi:10.1038/s41597-023-02549-6](https://doi.org/10.1038/s41597-023-02549-6) | CC-BY-4.0 |
| Map country boundaries | Natural Earth 1:110m admin-0 | Natural Earth | Public Domain |
| Daily streamflow observations (3,899 / 4,499 gauges = 86.7%) | National agencies via `RivRetrieve` (`usa`, `canada`, `australia`, `southAfrica`, `sweden`, `brazil`, `ireland`) | Riggs et al. (2026), [doi:10.32614/CRAN.package.RivRetrieve](https://doi.org/10.32614/CRAN.package.RivRetrieve) | Respective national agency terms (not redistributed) |
| Daily streamflow observations (274 / 4,499 gauges = 6.1%) | UK National River Flow Archive (`CAMELS-GB`) via public UK NRFA JSON API (`nrfaapps.ceh.ac.uk`, automated in `scripts/download_streamflow_rivretrieve.py`) | Coxon et al. (2020), [doi:10.5194/essd-12-2459-2020](https://doi.org/10.5194/essd-12-2459-2020) | UK Open Government Licence v3.0 (OGL) |
| Daily streamflow observations (326 / 4,499 gauges = 7.2%) | Direct national agencies / GRDC / Caravan community extensions (Germany: 71 via GRDC/German state agencies [note `RivRetrieve::germany()` serves only 30-day rolling stage]; Israel: 67 via Caravan-IL [doi:10.5281/zenodo.12760798](https://doi.org/10.5281/zenodo.12760798); Iceland: 22 via LamaH-Ice [doi:10.5194/essd-16-2741-2024](https://doi.org/10.5194/essd-16-2741-2024); GRDC: NZ 52, EE 37, CZ 28, FI 25, BE 18, JM 3, LR 3 [doi:10.5194/essd-17-4613-2025](https://doi.org/10.5194/essd-17-4613-2025)) | See `data_provenance/basin_data_sources.csv` | Agency / GRDC non-redistribution terms |

The complete gauge-by-gauge provenance table is provided in
`data_provenance/basin_data_sources.csv` (mapping every evaluation gauge to its
`sub_dataset`, `country`, `agency_station_id`, `area_km2`, `hydrometric_agency`,
`retrieval_method`, `rivretrieve_supported` flag, `rivretrieve_function`,
`source_reference`, and `license_summary`). Automated public API retrieval
covers **4,173 / 4,499 gauges (92.8%)**.

### Rebuilding `streamflow.zarr` and Recomputing Every Derived Archive File

Users who wish to re-run Open Hydro Net or independently rebuild **every
derived file in `evaluation_metrics/`** directly from the Zenodo daily
predictions (`predictions_*.zarr.zip`) and a user-rebuilt `streamflow.zarr`
(`targets_data_path` expected by `googlehydrology`: Zarr v2, variable
`streamflow` float32 `mm/d`, dims `(date, basin)`, $q = 86.4 \times Q / A$) can
run:

```bash
# 1. Inspect retrieval plan across all 19 countries (no network calls)
python scripts/download_streamflow_rivretrieve.py --dry-run

# 2. Download via RivRetrieve (3,899 gauges) + UK NRFA JSON API (274 gauges)
#    and write streamflow.zarr (covering 90-day pre-2019 window through t+7 of 2022-12-31)
python scripts/download_streamflow_rivretrieve.py \
    --provenance-csv data_provenance/basin_data_sources.csv \
    --out-zarr ./streamflow.zarr \
    --start-date 2018-09-01 \
    --end-date 2023-01-10

# 3. Independently recompute all sufficient-statistics parquets and rho_Q(1)
python scripts/provenance/rebuild_archive_from_predictions.py \
    --predictions-dir /path/to/zenodo_predictions \
    --streamflow-zarr ./streamflow.zarr \
    --output-dir ./rebuilt_precomputed

# 4. Independently fit all 16 AR(p) post-processing benchmarks from baseline predictions
python scripts/provenance/fit_arp_post_processing.py \
    --predictions-dir /path/to/zenodo_predictions \
    --streamflow-zarr ./streamflow.zarr \
    --warmup-baseline-npz /path/to/evaluation_metrics/precomputed/baseline_lead0_warmup_dec2018.npz \
    --output-dir ./rebuilt_precomputed

# 5. Independently rebuild flood_rp_basin_stats.npz (Appendix C & D high-flow metrics)
python scripts/provenance/build_flood_rp_stats.py \
    --predictions-dir /path/to/zenodo_predictions \
    --streamflow-zarr ./streamflow.zarr \
    --metadata-csv /path/to/evaluation_metrics/evaluation_basins_metadata.csv \
    --thresholds-parquet /path/to/evaluation_metrics/precomputed/return_period_thresholds.parquet \
    --output-npz ./rebuilt_precomputed/flood_rp_basin_stats.npz

# 6. Independently rebuild case_studies/ (Table 8 & Figure 8)
python scripts/provenance/build_case_studies.py \
    --predictions-dir /path/to/zenodo_predictions \
    --streamflow-zarr ./streamflow.zarr \
    --data-dir /path/to/evaluation_metrics \
    --output-dir ./rebuilt_case_studies
```

---

## Repository Layout

- `da_paper/`: core analysis library (`config.py`, `io.py`, `metrics.py`,
  `names.py`, `loyo.py`, `strata.py`, `tables.py`, `flood_rp.py`, `plotting/`).
- `configs/`: Open Hydro Net base `config.yml`, 113-row `da_sweep_grid.csv`,
  and `da_inference_template.yml` (validated against `googlehydrology v1.14.0`).
- `data_provenance/`: per-basin provenance manifest `basin_data_sources.csv`
  covering all 4,502 post-exclusion stations (4,499 final evaluation gauges).
- `scripts/build_loyo_skill.py`: 4-fold LOYO selection and stitching.
- `scripts/make_tables.py`: generates Tables 1, 3–8, B1, C1–C5, D1–D3, E1 and
  `outputs/manuscript_ledger.json`.
- `scripts/make_figures.py`: generates Figures 2–8, C1, E1–E2 (300-dpi PNG/PDF).
- `scripts/run_all.sh`: runs the three steps above end-to-end.
- `scripts/download_streamflow_rivretrieve.{py,R}`: rebuilds `streamflow.zarr`
  via CRAN `RivRetrieve` (3,899 gauges) + native UK NRFA JSON API (274 gauges)
  and converts $Q \to q = 86.4 Q / A$.
- `scripts/provenance/`: portable end-to-end builders that reconstruct every
  precomputed file in `evaluation_metrics/` directly from the Zenodo daily
  prediction archives and a user-rebuilt `streamflow.zarr`:
  - `rebuild_archive_from_predictions.py`
  - `fit_arp_post_processing.py`
  - `build_flood_rp_stats.py`
  - `build_case_studies.py`
- `tests/`: `pytest` unit, schema, provenance, and end-to-end reproducibility
  suite.

## Licence

Code is released under the Apache 2.0 licence (`LICENSE`). Data assets in the
companion Zenodo archive are released under CC-BY-4.0 subject to the source
dataset licences in `licenses.zip`.
