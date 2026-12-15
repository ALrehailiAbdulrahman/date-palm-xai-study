# Skill before explanation: crop-yield models and the reliability of SHAP and LIME explanations

Code, data tables and results for the MS thesis of Abdulrahman Alrehaili (Islamic University of Madinah) and the journal manuscript:

> *Can explainable machine learning identify the drivers of regional crop yield? Evidence from 39 wheat and maize panels and a small-data test on date palm.*

The project has two studies.

| Study | Question | Where |
|---|---|---|
| **Study 1: 39 wheat and maize panels** | Does a frozen model specification beat yield history, and are its SHAP and LIME driver rankings reliable (compared with rankings from shuffled yields and from yields with known drivers)? | `replication_package/`, `rerun_39_panels/` |
| **Study 2: date palm in 11 Saudi regions** | Does the same approach find climate or soil drivers of date palm yield in a small data set (143 region-years, 1999 to 2011)? | `date_palm_study/` |

## Repository layout

```
.
├── date_palm_study/        Study 2: code, tables and results (start with ANALYSIS_PLAN.md)
│   ├── build_yield_tables.py   Phase 1: yield and coverage tables from date_palm_raw/
│   ├── fetch_*.sh / .py        download NASA POWER climate, SoilGrids soil, salinity map
│   ├── build_features.py       Phase 2: climate and soil predictors (reads no yields)
│   ├── models.py, explain.py   models, SHAP and LIME, stability checks
│   ├── thresholds.py, common_anchor.py, detectable_effect.py   later analyses
│   ├── figures.py              figures
│   ├── results/                result tables and figures
│   ├── literature/             literature gap matrix and reference lists
│   ├── ANALYSIS_PLAN.md        written before any model was fitted to date palm yields
│   ├── DEVIATIONS.md           every departure from the plan
│   └── PHASE_1_DATA_DECISION.md
├── date_palm_raw/          raw downloads, unchanged (see SOURCES.txt for URLs and SHA-256)
├── replication_package/    Study 1 code and saved results (see its README.txt)
├── rerun_39_panels/        independent rerun of Study 1 (outputs, logs, checksums)
├── prepared_data_tables/   Study 1 feature and label tables (private copy, see its README.txt)
├── rerun_39_panels.sh      runs the 39-panel rerun
├── compare_rerun.py        compares rerun outputs with the saved ones
└── rerun_39_panels_comparison.csv   result of that comparison
```

`Paper/` (manuscript, thesis, supervisor documents) is kept local and is not part of the repository (see `.gitignore`).
`prepared_data_tables/`, `replication_package/` and `rerun_39_panels/` are also listed in `.gitignore` because of their size and data terms; remove those lines if you want to publish them.

## Setup

Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on Linux and macOS
pip install -r requirements.txt
```

## Reproducing Study 2 (date palm)

Run from the repository root.

```bash
python date_palm_study/build_yield_tables.py   # yield and coverage tables
python date_palm_study/build_features.py       # predictors from the raw climate and soil files
python date_palm_study/models.py               # models and the baselines they must beat
python date_palm_study/explain.py              # SHAP, LIME and ranking stability
python date_palm_study/figures.py              # figures into date_palm_study/results/
```

Climate and soil files can be downloaded again with `fetch_climate.sh`, `fetch_soil.sh` and `fetch_salinity.py`.
Some scripts read the Study 1 results in `replication_package/`; these must be present.

## Reproducing Study 1 (39 panels)

```bash
bash rerun_39_panels.sh      # resumes where it stopped; finished steps are skipped
python compare_rerun.py      # writes rerun_39_panels_comparison.csv
```

The rerun reproduced all 39 panel predictions and the explanation tables (see `rerun_39_panels_comparison.csv`).
Steps that need the 6.2 GB CY-Bench archive or the German district inputs are not regenerated; their saved results are in `replication_package/`.

## Data sources

| Data | Source | Licence |
|---|---|---|
| Crop yields, 39 panels | CY-Bench v1.10, https://doi.org/10.5281/zenodo.17279151; German districts, https://doi.org/10.3220/253-2025-244 | see the sources |
| Date palm yields | GASTAT agricultural bulletins, MEWA yearbook 2017, FAOSTAT, FEWS NET | FAOSTAT CC BY 4.0; GASTAT and ministry terms to be confirmed |
| Climate | NASA POWER daily data, 25 sites | NASA POWER terms |
| Soil | SoilGrids 2.0 (ISRIC) | see ISRIC terms |
| Salinity map (not used in the models) | Ivushkin et al. 2019 | CC BY 4.0 |

`date_palm_raw/SOURCES.txt` lists the exact URLs, download dates and checksums.

## Citation

See `CITATION.cff`. Please cite the manuscript once it is published.

## Licence

Code is released under the MIT licence (see `LICENSE`). Data files keep the terms of their original sources, listed above.
