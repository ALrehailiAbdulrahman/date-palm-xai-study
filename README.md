<div align="center">
  <img src="docs/assets/hero-banner.svg" alt="Skill Before Explanation — Crop-Yield Models and SHAP/LIME Reliability" width="100%" />

  <br /><br />

  <!-- Primary Badges -->
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6366F1?style=for-the-badge&logo=open-source-initiative&logoColor=white" alt="MIT License" /></a>
  <a href="#results"><img src="https://img.shields.io/badge/Study_1-39%2F39_Panels_Verified-10B981?style=for-the-badge&logo=checkmarx&logoColor=white" alt="Study 1: 39/39 Panels Verified" /></a>
  <a href="#study-2"><img src="https://img.shields.io/badge/Study_2-11_Regions_%C2%B7_143_Rows-22D3EE?style=for-the-badge&logo=databricks&logoColor=white" alt="Study 2: 11 Regions, 143 Rows" /></a>

  <br />

  <!-- Tech Stack Strip (strictly from date_palm_study/requirements.txt) -->
  <img src="https://img.shields.io/badge/NumPy-2.1.3-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy 2.1.3" />
  <img src="https://img.shields.io/badge/Pandas-2.2.3-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas 2.2.3" />
  <img src="https://img.shields.io/badge/SciPy-1.15.2-8CAAE6?style=flat-square&logo=scipy&logoColor=white" alt="SciPy 1.15.2" />
  <img src="https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn 1.6.1" />
  <img src="https://img.shields.io/badge/XGBoost-2.1.4-189FDD?style=flat-square&logo=xgboost&logoColor=white" alt="XGBoost 2.1.4" />
  <img src="https://img.shields.io/badge/SHAP-0.46.0-FF0051?style=flat-square&logo=python&logoColor=white" alt="SHAP 0.46.0" />
  <img src="https://img.shields.io/badge/LIME-0.2.0.1-10B981?style=flat-square&logo=python&logoColor=white" alt="LIME 0.2.0.1" />
  <img src="https://img.shields.io/badge/Matplotlib-3.10.1-11557C?style=flat-square&logo=plotly&logoColor=white" alt="Matplotlib 3.10.1" />
  <img src="https://img.shields.io/badge/Numba-0.61.0-00A3E0?style=flat-square&logo=numba&logoColor=white" alt="Numba 0.61.0" />

  <br /><br />

  <!-- Horizontal Quick Navigation -->
  <p>
    <a href="#overview">🧭 Overview</a> •
    <a href="#methodology">🏗️ Methodology</a> •
    <a href="#results">📊 Results</a> •
    <a href="#installation">⚙️ Setup</a> •
    <a href="#study-2">🌴 Study 2</a> •
    <a href="#study-1">🌾 Study 1</a> •
    <a href="#structure">🗂️ Layout</a> •
    <a href="#data-sources">📦 Data</a> •
    <a href="#limitations">⚠️ Limitations</a> •
    <a href="#citation">📝 Citation</a>
  </p>
</div>

<details>
<summary><strong>📑 Full Table of Contents</strong></summary>

- [🧭 Overview & Research Questions](#overview)
- [🏗️ Methodology & Execution Pipeline](#methodology)
- [📊 Key Findings & Verified Results](#results)
- [⚙️ Installation & Environment Setup](#installation)
- [🌴 Reproducing Study 2 (Saudi Date Palm)](#study-2)
- [🌾 Reproducing Study 1 (39 Wheat & Maize Panels)](#study-1)
- [🗂️ Repository Structure & Governance](#structure)
- [📦 Data Sources & Licensing](#data-sources)
- [⚠️ Methodological Notes & Limitations](#limitations)
- [📝 Citation & License](#citation)

</details>

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="overview"></a>
## 🧭 Overview & Research Questions

This repository contains the code, raw and prepared data tables, analysis governance documents, literature audit, and verified outputs for the MS thesis of **Abdulrahman Alrehaili** (Islamic University of Madinah) and the accompanying journal manuscript:

> *Test Before You Explain: SHAP and LIME in Crop Yield Models*

The project evaluates whether post-hoc explainable AI (XAI) methods (**SHAP** and **LIME**) recover reliable environmental drivers of regional crop yield, or whether unstable explanations emerge when predictive models fail to beat simple yield-history baselines.

| Study | Scope | Core Question | Repository Location |
|---|---|---|---|
| ![Study 1](https://img.shields.io/badge/Study_1-39_Panels-10B981?style=flat-square) **Wheat & Maize Panels** | 39 regional crop-yield panels (CY-Bench v1.10 & German districts) | Does a frozen model specification beat yield history, and are its SHAP and LIME driver rankings more stable than rankings from shuffled yields or comparable to synthetic yields with known drivers? | [`rerun_39_panels.sh`](rerun_39_panels.sh), [`compare_rerun.py`](compare_rerun.py), [`rerun_39_panels_comparison.csv`](rerun_39_panels_comparison.csv) |
| ![Study 2](https://img.shields.io/badge/Study_2-Date_Palm-22D3EE?style=flat-square) **Saudi Date Palm** | 11 Saudi regions, 1999–2011 (`143` region-years; `55` rolling test rows) | Does the same evaluation protocol identify climate or soil drivers of regional date palm yield in a small-sample setting? | [`date_palm_study/`](date_palm_study/), [`date_palm_raw/`](date_palm_raw/) |

Specifically, Study 2 tests four questions fixed prior to model fitting (see [`date_palm_study/ANALYSIS_PLAN.md`](date_palm_study/ANALYSIS_PLAN.md)):

1. **Predictive skill:** Does any model estimate post-season regional date palm yield better than past yields alone?
2. **Climate value-add:** Do climate variables add skill beyond harvest year and fixed regional soil properties?
3. **Explanation reliability:** Which factors lead SHAP and LIME rankings, and are those rankings more stable across resampled regions than rankings from shuffled yields?
4. **Thresholds, interactions, and growth stages:** Can non-linear thresholds, pairwise interactions, or growth-stage differences be supported by these data?

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="methodology"></a>
## 🏗️ Methodology & Execution Pipeline

<div align="center">
  <img src="docs/assets/pipeline.gif" alt="Study 2 Execution Pipeline: Raw Data Ingestion to XAI Stability Audit" width="100%" />
</div>

<details>
<summary><strong>📐 Inspectable Mermaid Pipeline Diagram</strong></summary>

```mermaid
flowchart LR
    A["1. Raw Data<br/>date_palm_raw/<br/>GASTAT · MEWA · FEWS NET<br/>NASA POWER · SoilGrids"] --> B["2. Data & Features<br/>build_yield_tables.py<br/>build_features.py<br/>(reads no yields)"]
    B --> C["3. Rolling-Origin Models<br/>models.py --real<br/>RF, Ridge, XGB, SVR<br/>vs. 4 History Baselines"]
    C --> D["4. Robustness Checks<br/>checks.py --real<br/>Year-shifts · Jumps · LOO · N"]
    C --> E["5. XAI & Stability<br/>explain.py --real<br/>Exact SHAP + LIME<br/>30 refits vs. 19 shuffles"]
    E --> F["6. Diagnostics & Power<br/>thresholds.py<br/>panel_comparison.py<br/>common_anchor.py<br/>detectable_effect.py"]
    F --> G["7. Publication Figures<br/>figures.py<br/>date_palm_study/results/"]
```

</details>

### Study 2 Experimental Design

- **Task definition:** Post-season yield estimation (`t/ha`) with known weather (not forecasting). Training rows begin in `2001` so every row has at least two prior years; test years are `2007–2011` (`55` test rows), fitted strictly on earlier years.
- **Predictors (`15` total):** `11` climate anomalies (standard-deviation departures from each region's `1984–1998` reference mean; rainfall log-transformed first) across four date palm growth stages, `3` fixed regional soil variables (`soil_ph`, `soil_clay_pct`, `soil_soc_g_kg`, 0–100 cm), and `harvest_year`.

| Growth Stage / Group | Calendar Window | Variables |
|---|---|---|
| **Flowering** | March – April | Mean temperature (`fl_tmean`), rainfall (`fl_rain`), wind speed (`fl_wind`) |
| **Fruit set** | May – June | Maximum temperature (`fs_tmax`), vapour pressure deficit (`fs_vpd`) |
| **Development** | July – August | Maximum temperature (`dv_tmax`), vapour pressure deficit (`dv_vpd`), solar radiation (`dv_rad`) |
| **Ripening** | September – October | Mean temperature (`rp_tmean`), relative humidity (`rp_rh`), rainfall (`rp_rain`) |
| **Fixed Soil & Time** | Static / Annual | Soil pH, clay %, organic carbon (SoilGrids 2.0), and harvest year |

- **Models & Baselines:** Each learner predicts a shrinkage-scaled departure (`0.25`, `0.5`, or `1.0`) from a yield-history anchor (`all`-year mean, `last5`-year mean, or `last1` yield).
  - **Main models:** Random Forest (`rf`) and Ridge regression (`ridge`).
  - **Secondary models:** XGBoost (`xgb`) and Support Vector Regression (`svr`).
  - **Controls:** `year` only and `year + soil`.
  - **History baselines:** `baseline_all`, `baseline_last5`, `baseline_last1`, and `baseline_trend`.
- **Decision Rules (fixed in [`ANALYSIS_PLAN.md`](date_palm_study/ANALYSIS_PLAN.md)):**
  - **Skill rule:** A model has *skill* only if, against **every** baseline, (1) its RMSE is lower, (2) the 97.5% bootstrap interval of RMSE improvement over 5,000 region resamples is above zero, and (3) its error is lower in at least 4 of 5 test years. *Climate skill* additionally requires passing all three conditions against its `year + soil` control.
  - **Stability rule:** A factor is *stable* only if (1) it appears in the top five in ≥ 80% of 30 region-resampled refits, (2) its direction agrees in ≥ 90% of refits, and (3) its top-five frequency exceeds all 19 shuffled-yield reference sets.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="results"></a>
## 📊 Key Findings & Verified Results

### Study 2 — Predictive Performance (`2007–2011`, `55` test rows)

Results from [`date_palm_study/results/metrics_offset+0.csv`](date_palm_study/results/metrics_offset+0.csv). No model meets the skill rule against the `baseline_last1` (previous year's yield) baseline, despite achieving `R² ≈ 0.90` driven by persistent between-region yield differences.

| Model / Baseline | Type | RMSE (`t/ha`) | RMSE (`%`) | MAE (`t/ha`) | MAPE (`%`) | R² |
|---|---|---:|---:|---:|---:|---:|
| **`baseline_last1`** | ![Baseline](https://img.shields.io/badge/Baseline-F59E0B?style=flat-square) | **0.632** | **9.16%** | **0.412** | **6.30%** | **0.904** |
| `baseline_last5` | ![Baseline](https://img.shields.io/badge/Baseline-F59E0B?style=flat-square) | 1.136 | 16.48% | 0.796 | 12.07% | 0.690 |
| `baseline_trend` | ![Baseline](https://img.shields.io/badge/Baseline-F59E0B?style=flat-square) | 1.424 | 20.66% | 1.053 | 14.91% | 0.513 |
| `baseline_all` | ![Baseline](https://img.shields.io/badge/Baseline-F59E0B?style=flat-square) | 1.440 | 20.88% | 1.155 | 17.37% | 0.503 |
| **`rf_full`** | ![Main](https://img.shields.io/badge/Main-22D3EE?style=flat-square) | 0.643 | 9.33% | 0.414 | 6.30% | 0.901 |
| **`ridge_full`** | ![Main](https://img.shields.io/badge/Main-22D3EE?style=flat-square) | 0.666 | 9.66% | 0.435 | 6.62% | 0.894 |
| `xgb_full` | ![Secondary](https://img.shields.io/badge/Secondary-6366F1?style=flat-square) | 0.643 | 9.33% | 0.417 | 6.35% | 0.901 |
| `svr_full` | ![Secondary](https://img.shields.io/badge/Secondary-6366F1?style=flat-square) | 0.647 | 9.38% | 0.432 | 6.59% | 0.900 |

### Study 2 — Explanation Stability & Detectable-Effect Diagnostics

Verified outputs from [`date_palm_study/results/explain_summary.json`](date_palm_study/results/explain_summary.json) and [`date_palm_study/DEVIATIONS.md`](date_palm_study/DEVIATIONS.md):

- **SHAP top-five stability (common `last1` anchor, year excluded):** Jaccard overlap is **`0.35`** for both Random Forest and Ridge; **`18 / 19`** shuffled-yield sets match or exceed the real-data overlap in each model (whereas all `19 / 19` synthetic known-driver sets exceed it, with medians `0.56` and `0.52`).
- **LIME local fidelity:** Median local surrogate `R²` is **`0.607`** (range `0.350–0.666`) on Random Forest and **`1.000`** on Ridge; RF-SHAP vs. Ridge-SHAP rank correlation is only **`0.264`**.
- **Weather-differences check:** Replacing weather levels with year-to-year weather differences under the `last1` anchor yields no skill for any learner (RMSE `0.658–0.685` vs. `0.632 t/ha`), even though the same rule detects climate skill in `88%` of synthetic datasets at 60% climate variance.
- **Detectable effect size:** Injecting known two-variable climate effects on top of real yields (`detectable_effect.py`) shows that weather-difference models reach `100%` detection at `1.0 t/ha` (`8%` at `0.25`, `33%` at `0.5 t/ha`). This design was chosen after the results were known. The planned design found a planted effect of `1.5 t/ha`, more than twice the typical year-to-year yield change (`0.63 t/ha`), in only `21%` of runs, so no climate effect can be ruled out.

<div align="center">
  <img src="date_palm_study/results/figure_1_stability.png" alt="Figure 1: Top-five SHAP factor frequency across 30 region-resampled refits vs. 19 shuffled-yield sets" width="92%" />
  <br />
  <sub><em>Figure 1 (<code>date_palm_study/results/figure_1_stability.png</code>): Share of 30 region-resampled refits placing each factor in the SHAP top five (blue dots) compared with the min–max range across 19 shuffled-yield sets (grey bars) and the 80% stability threshold.</em></sub>
</div>

### Study 1 — 39-Panel Independent Rerun Verification

Summary of [`rerun_39_panels_comparison.csv`](rerun_39_panels_comparison.csv) produced by [`compare_rerun.py`](compare_rerun.py):

| Verification Outcome | File Count | Details |
|---|---:|---|
| ![Identical](https://img.shields.io/badge/Identical-10B981?style=flat-square) **Byte-identical** | `892` | Exact byte-for-byte match against saved `replication_package/` outputs |
| ![Equal](https://img.shields.io/badge/Equal-22D3EE?style=flat-square) **Numerically equal** | `70` | Within floating-point tolerance (`≤ 1e-9`, zero non-numeric mismatches) |
| ![Skipped](https://img.shields.io/badge/Not_Regenerated-94A3B8?style=flat-square) **Not regenerated** | `15` | Steps requiring the 6.2 GB CY-Bench archive or German district inputs |
| ![Mismatch](https://img.shields.io/badge/Mismatches-0-10B981?style=flat-square) **Mismatches** | `0` | All `39 / 39` main panel prediction files match |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="installation"></a>
## ⚙️ Installation & Environment Setup

**Requirements:** Python **3.11 or newer**. The root [`requirements.txt`](requirements.txt) delegates directly to [`date_palm_study/requirements.txt`](date_palm_study/requirements.txt), which pins exact package versions (`numpy==2.1.3`, `pandas==2.2.3`, `scipy==1.15.2`, `scikit-learn==1.6.1`, `shap==0.46.0`, `numba==0.61.0`, `matplotlib==3.10.1`, `joblib==1.2.0`, `xgboost==2.1.4`, `lime==0.2.0.1`, `pillow`).

<details open>
<summary><strong>🪟 Windows (PowerShell / Command Prompt)</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1     # PowerShell (or .venv\Scripts\activate.bat in cmd)
pip install -r requirements.txt
```

</details>

<details>
<summary><strong>🐧 Linux / 🍎 macOS (Bash / Zsh)</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

</details>

> [!TIP]
> **Quick verification:** After installing dependencies, run the deterministic check script from the repository root to verify that the environment reproduces saved Study 2 predictions:
> ```bash
> python date_palm_study/explain_prediction.py --check
> ```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="study-2"></a>
## 🌴 Reproducing Study 2 (Saudi Date Palm)

Run all commands from the **repository root** with the virtual environment active.

### 1. Core Analysis Pipeline

```bash
# Phase 1: Build regional yield and coverage tables from date_palm_raw/
python date_palm_study/build_yield_tables.py

# Phase 2: Build climate anomalies and soil predictors (reads no yields)
python date_palm_study/build_features.py

# Phase 3: Fit rolling-origin models and evaluate against the four baselines
python date_palm_study/models.py --real

# Phase 4: Compute exact SHAP and LIME rankings + 30-refit stability checks
python date_palm_study/explain.py --real
```

### 2. Robustness, Thresholds & Post-Review Diagnostics

```bash
# Robustness checks: data jumps, leave-one-out, and national nitrogen use
python date_palm_study/checks.py --real

# Thresholds, SHAP interactions, and growth-stage group importance (requires explain.py --real)
python date_palm_study/thresholds.py --real

# Exploratory Study 1 / Study 2 Jaccard overlap comparison (requires explain.py --real)
python date_palm_study/panel_comparison.py

# Common-anchor stability, weather differences, and single-region/year influence
python date_palm_study/common_anchor.py

# Detectable climate-effect power simulation on top of real yields
python date_palm_study/detectable_effect.py

# Single-prediction plain-language explanation (any region & test year 2007–2011)
python date_palm_study/explain_prediction.py Qassim 2010
```

### 3. Synthetic Validation Mode & Publication Figures

<details>
<summary><strong>🧪 Synthetic Sanity Checks (Made-Up Yields Only)</strong></summary>

Each core modeling/explanation script supports a `--synthetic` mode that tests the code and decision rules on synthetic yields with planted drivers without touching real-yield conclusions:

```bash
python date_palm_study/models.py --synthetic
python date_palm_study/checks.py --synthetic
python date_palm_study/explain.py --synthetic        # add --quick for a fast smoke run
python date_palm_study/thresholds.py --synthetic     # optional: --refits N
```

</details>

```bash
# Generate publication figures (PDF & 300-dpi PNG) into date_palm_study/results/
python date_palm_study/figures.py
```

> [!IMPORTANT]
> `date_palm_study/figures.py` requires `explain.py --real`, `thresholds.py --real`, and `panel_comparison.py` to have been run first. It also reads cross-study summary tables from `replication_package/research/reference20261013/results/summary` (which is gitignored in the public repository due to size and upstream data terms). Pre-generated figures are already committed in [`date_palm_study/results/`](date_palm_study/results/).

### 4. Re-Downloading Raw Climate, Soil & Salinity Inputs (Optional)

Raw downloads are already committed in [`date_palm_raw/`](date_palm_raw/) with provenance and SHA-256 checksums in [`date_palm_raw/SOURCES.txt`](date_palm_raw/SOURCES.txt). To fetch them again (Bash required for `.sh` scripts; use Git Bash or WSL on Windows):

```bash
bash date_palm_study/fetch_climate.sh      # NASA POWER daily climate (25 sites)
bash date_palm_study/fetch_soil.sh         # SoilGrids 2.0 rasters (0–100 cm)
python date_palm_study/fetch_salinity.py   # Ivushkin et al. (2019) salinity check
```

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="study-1"></a>
## 🌾 Reproducing Study 1 (39 Wheat & Maize Panels)

> [!NOTE]
> `prepared_data_tables/`, `replication_package/`, and `rerun_39_panels/` are listed in [`.gitignore`](.gitignore) because of their size (~471 MB combined) and upstream data terms. They must be present locally in the repository root before running the Study 1 scripts below.

```bash
# Execute the 40-step resumable rerun (completed steps are tracked in rerun_log/*.ok and skipped)
bash rerun_39_panels.sh

# Compare regenerated outputs in rerun_39_panels/ against replication_package/
python compare_rerun.py
```

- `rerun_39_panels.sh` runs all 40 reproducible steps (skipping only steps requiring the 6.2 GB CY-Bench archive or German district inputs) and invokes `compare_rerun.py` at completion.
- `compare_rerun.py` writes [`rerun_39_panels_comparison.csv`](rerun_39_panels_comparison.csv) summarizing byte-identical and numerically equal outputs.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="structure"></a>
## 🗂️ Repository Structure & Governance

```text
.
├── docs/assets/                       # Animated SVG/GIF documentation visuals
├── date_palm_study/                   # Study 2: code, governance, tables, results & literature
│   ├── ANALYSIS_PLAN.md               # Study plan fixed before model fitting (unregistered)
│   ├── DEVIATIONS.md                  # Timestamped log of every deviation and exploratory check
│   ├── PHASE_1_DATA_DECISION.md       # Yield corrections, unit fixes & regional exclusions
│   ├── build_yield_tables.py          # Phase 1: yield & coverage CSVs from date_palm_raw/
│   ├── build_features.py              # Phase 2: climate anomalies & soil predictors
│   ├── fetch_climate.sh / fetch_soil.sh / fetch_salinity.py
│   ├── models.py                      # Rolling-origin models, baselines & skill rule
│   ├── checks.py                      # Data jumps, LOO, and national nitrogen checks
│   ├── explain.py                     # Exact SHAP, LIME, and 30-refit stability audit
│   ├── thresholds.py                  # Two-segment SHAP thresholds, interactions & stages
│   ├── panel_comparison.py            # Jaccard overlap & 39-panel checklist comparison
│   ├── common_anchor.py               # Post-review common-anchor & weather-difference checks
│   ├── detectable_effect.py           # Injected climate-effect power simulation
│   ├── explain_prediction.py          # Single-row prediction explanation & --check utility
│   ├── figures.py                     # Publication figure generator (PDF & PNG)
│   ├── results/                       # Metrics, predictions, SHAP/LIME tables & figures
│   ├── results_synthetic/             # Synthetic known-driver validation outputs
│   ├── literature/                    # Search logs, extraction sheets, BibTeX & gap matrix
│   └── requirements.txt               # Pinned Python dependencies
├── date_palm_raw/                     # Unmodified raw inputs (see SOURCES.txt for SHA-256)
├── rerun_39_panels.sh                 # Study 1: 40-step resumable rerun script
├── compare_rerun.py                   # Study 1: output verification comparator
├── rerun_39_panels_comparison.csv     # Study 1: verified rerun comparison table
├── CITATION.cff                       # Machine-readable citation metadata
├── LICENSE                            # MIT license for code
└── requirements.txt                   # Root dependency entry point
```

**Local-only (gitignored) directories:** `Paper/` (manuscript, thesis, and supervisor documents), `prepared_data_tables/`, `replication_package/`, and `rerun_39_panels/` are excluded via [`.gitignore`](.gitignore).

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="data-sources"></a>
## 📦 Data Sources & Licensing

Exact download URLs, access dates, and SHA-256 checksums for Study 2 raw files are recorded in [`date_palm_raw/SOURCES.txt`](date_palm_raw/SOURCES.txt).

| Dataset | Source | Licence / Terms |
|---|---|---|
| **Crop yields (Study 1, 39 panels)** | CY-Bench v1.10 (`https://doi.org/10.5281/zenodo.17279151`); German districts (`https://doi.org/10.3220/253-2025-244`) | See upstream source terms |
| **Date palm yields (Study 2)** | GASTAT agricultural bulletins (2018–2025), MEWA yearbook 2017, FAOSTAT, FEWS NET | FAOSTAT CC BY 4.0; GASTAT and ministry terms to be confirmed |
| **Climate (Study 2)** | NASA POWER daily meteorology across 25 Saudi date-growing sites | NASA POWER terms |
| **Soil (Study 2)** | SoilGrids 2.0 (ISRIC), 0.2° box mean, 0–100 cm | See ISRIC terms |
| **Soil salinity (not modeled)** | Ivushkin et al. (2019) global salinity map | CC BY 4.0 |

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="limitations"></a>
## ⚠️ Methodological Notes & Limitations

> [!WARNING]
> **Analysis plan status:** Per [`date_palm_study/DEVIATIONS.md`](date_palm_study/DEVIATIONS.md), the Study 2 analysis plan (`ANALYSIS_PLAN.md`) was fixed before model fitting but was **not** publicly registered on OSF or another registry. Do not describe Study 2 as preregistered.

- **Soil confounding:** SoilGrids provides one fixed value per region (`11` regions → `11` unique soil values), so soil effects cannot be separated from other persistent regional differences; no soil driver is claimed.
- **Unmodeled management factors:** No regional yearly data were available for irrigation volume, cultivar mix, or usable regional soil salinity (the Ivushkin et al. 2019 map reports zero saline land at all Qassim and Al-Ahsa sites); national nitrogen use is tested only as a supplementary check.
- **Anchor sensitivity:** Under a common `last1` anchor, real-data SHAP stability (`0.35` Jaccard) is indistinguishable from shuffled yields (`18 / 19` shuffled sets ≥ real). Switching to a common `all`-year mean anchor raises Random Forest overlap to `0.49` with soil organic carbon leading, likely reflecting regional trends rather than annual weather.
- **Statistical power:** With `143` region-years (`55` test rows), the planned design found a planted climate effect of `1.5 t/ha`, more than twice the typical annual yield change (`0.63 t/ha`), in only `21%` of runs, so no climate effect can be ruled out.
- **Threshold artifacts:** Synthetic straight-line tests in `thresholds.py` showed that Random Forest boundary flattening can trigger false "established" thresholds; threshold outputs are therefore reported strictly as model descriptions, not biological properties of date palm.

<img src="docs/assets/divider.svg" alt="" width="100%" />

<a id="citation"></a>
## 📝 Citation & License

Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff). Please cite the journal manuscript once published.

```bibtex
@software{alrehaili_skill_before_explanation,
  author       = {Alrehaili, Abdulrahman},
  title        = {Skill before explanation: code and results for crop-yield models and the reliability of SHAP and LIME explanations},
  institution  = {Islamic University of Madinah},
  license      = {MIT}
}
```

**License:** Code in this repository is released under the **MIT License** (see [`LICENSE`](LICENSE)). Data files retain the license terms of their respective original providers listed in [Data Sources & Licensing](#data-sources).

<br />

<div align="center">
  <img src="docs/assets/footer-banner.svg" alt="Skill Before Explanation — Research Repository Footer" width="100%" />
</div>
