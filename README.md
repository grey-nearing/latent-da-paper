# `da_paper` — Reproducible Analysis Code (`N = 4,499`, `2019–2022`)

Reproduces **every table, figure, statistical test, and prose statistic** of:

> Ruparell, K., Taccari, M. L., Prudhomme, C., Pappenberger, F., and
> Nearing, G.: Bridging global AI hydrological models and local gauge
> observations via latent data assimilation, *Hydrology and Earth System
> Sciences*.

directly from the released Zenodo evaluation archive with **zero hardcoded
numbers**.

## Quick Start

```bash
export DA_DATA_DIR=/path/to/da-paper-archive/evaluation_metrics
export DA_OUTPUT_DIR=/path/to/outputs
export PYTHONPATH=$PWD
bash scripts/run_all.sh
pytest
```

## Protocol Summary

- **Evaluation period:** 2019–2022 (strictly after Caravan training targets
  ending on or before 31 December 2018; 101 Australian gauges with post-2018
  Caravan streamflow are excluded, and 882 duplicate co-located station records
  are removed).
- **Algorithmic gauge filtering (`N = 4,499`):** `da_paper.loyo.loyo_basins`
  retains every unique post-exclusion gauge with at least 30 days of valid
  observations per year and finite, non-zero observed variance over 2019–2022
  and every 3-year leave-one-year-out (LOYO) calibration fold (**3,094 gauged**,
  **1,405 ungauged**).
- **Updating methods:** `Global DA`, `Global DA (gauged/ungauged)`, `Per-basin
  DA`, `Oracle DA`, and zero-intercept recursive `AR(30)` post-processing
  (`Global PP`, `Per-basin PP`, `Oracle PP`), plus `AR(p)` lag sensitivity in
  Appendix B and flood return-period evaluation (`N = 4,230` gauges with
  `>= 10` complete historical years) in Appendix D.

## Repository Layout

- `da_paper/`: core library (`config.py`, `io.py`, `metrics.py`, `names.py`,
  `loyo.py`, `strata.py`, `tables.py`, `flood_rp.py`, `plotting/`).
- `scripts/build_loyo_skill.py`: runs 4-fold LOYO selection and stitching.
- `scripts/make_tables.py`: writes Tables 1, 3–9, B1, C1–C2, D1–D6 (`.csv`,
  `.md`, `.tex`) and `outputs/manuscript_ledger.json`.
- `scripts/make_figures.py`: writes Figures 2–10, C1–C2, D1 (300-dpi `.png`
  and `.pdf`).
- `scripts/provenance/build_archive_from_raw.py`: builds the compact
  Zenodo-releasable `evaluation_metrics/` directory from raw forecast stores
  and observations (zero raw daily streamflow redistributed).
- `tests/`: `pytest` unit and end-to-end reproducibility suite.
