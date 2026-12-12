<div align="center">

### Penny
# Financial Market Risk & Opportunity Analyzer

**A machine-learning project for identifying elevated-risk periods across global financial markets.**

Digital Egypt Pioneers Initiative (DEPI) · Data Science & AI Track · Graduation Project

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED?style=flat-square&logo=docker&logoColor=white)](https://www.docker.com/)

</div>

---

## Overview

Penny is a financial-market analysis project that uses historical market data and machine-learning models to estimate the likelihood of an unusually high-risk period across global assets.

The project covers **34 assets** across stock indices, currencies, commodities, and cryptocurrencies. It brings together data collection, cleaning, exploratory data analysis, feature engineering, model training, evaluation, and an application layer for exploring model outputs.

> **Disclaimer:** Penny is an educational project. Its outputs are statistical estimates based on historical data, not guaranteed forecasts or investment advice. They should not be used as the sole basis for financial decisions.

## Project at a Glance

| Measure | Value |
|---|---:|
| Assets covered | 34 |
| Asset categories | 4 |
| Daily records | 192,026 |
| Models evaluated | 5 + a neural network (MLP) |
| Features | 28 candidates, 14 selected |
| Best test ROC-AUC / PR-AUC | 0.757 / 0.504 (baseline 0.227) |
| Prediction horizon | Next 21 trading days |

*These figures reflect the project results documented at the time of reporting.*

## The Problem

Financial assets differ in price scales, trading calendars, and market behaviour. Historical market data can also contain missing values, inconsistent volume reporting, and price-bar anomalies.

Penny builds a consistent data workflow and evaluates whether historical price-based features can help identify periods of elevated volatility.

## Project Workflow

```text
Market Data
    ↓
Data Collection
    ↓
Cleaning & Preprocessing
    ↓
Exploratory Data Analysis
    ↓
Feature Engineering
    ↓
Model Training & Evaluation
    ↓
Risk Estimates
    ↓
Dashboard & API
```

## Data

The project dataset contains daily observations for 34 assets from different market categories.

**Raw data fields include:**

`date`, `open`, `high`, `low`, `close`, `volume`, `symbol`, `asset_name`, `asset_type`, `region`

The automated collection script is located at `src/collect_data.py`. It uses Yahoo Finance through the `yfinance` package and writes collected data to:

```text
data/raw/global_financial_markets_raw.csv
```

The `data/` directory also contains the prepared datasets and supporting files used in analysis and model development.

## Data Preparation

The cleaning workflow addresses data-quality issues such as:

- Inconsistent OHLC price bars.
- Missing or unreported trading volume.
- Non-positive prices associated with genuine market events.
- Flat price bars.
- Long gaps in trading dates.
- Extreme returns.

The guiding principle is to distinguish data errors from genuine market events. Unusual observations are not automatically removed simply because they are extreme.

## Feature Engineering & Target (v2)

Features use only past data (`src/02_feature_engineering_v2.py`). 28 candidates were reduced to **14** with three steps: LightGBM gain importance, correlation pruning (|r| > 0.9) and a walk-forward sweep over the number of features (same CV PR-AUC with 14 as with all 28). Raw `close`, `dayofweek` and `month` are not used.

**Target `target_high_risk_v2` (volatility expansion):** 1 if the realised volatility over the next 21 trading days is at least **1.25 x** the current 21-day volatility.

Why it changed: the v1 target used an absolute volatility threshold fixed on 2000-2023 (75th percentile per asset). The positive rate was **23% in train and 14% in test** and swung between 7% and 67% across years (2008 vs 2019), so the data was effectively imbalanced differently in train and test. The v2 target is relative to each asset's current state: **23.7% train / 22.7% test**, stable in every year.

Other fixes: raw `close` price was removed (it identifies the asset and is non-stationary), and a **31-day purge** separates train from test and every walk-forward fold, because labels look 21 trading days ahead.

## Imbalance Handling

The class balance is now about 24 / 76. We compared treatments **without class weights** (`src/resampling_experiments.py`, `results/resampling_results.csv`): Random Under-sampling, Random Over-sampling, SMOTE, plus Balanced Random Forest and class weighting inside the tuned models. All of them fix the default-threshold behaviour (LightGBM F1 at threshold 0.5: 0.34 without treatment, about 0.50 with any treatment), but ROC-AUC (about 0.757) and the tuned-threshold F1 (about 0.50) stay the same. The gap between ROC-AUC and F1 is therefore the difficulty of the task (F1 only scores the positive class), not a leftover imbalance. Because of that we report PR-AUC (baseline 0.227), F1, MCC and balanced accuracy next to ROC-AUC.

## Machine Learning

Five classifiers plus a neural network (sklearn MLP, weaker than the trees) are trained on 2000-2023 and tested on 2024-2026. Hyper-parameters come from a random search on **walk-forward CV with PR-AUC** (`src/tune_models.py`); the decision threshold is chosen on the last 20% of the training dates, never on test. The full workflow is in `notebooks/high_risk_models_v2.ipynb`.

### Test results (2024-2026, test positive rate 22.7%)

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | MCC | Balanced acc. |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.757 | 0.504 | 0.501 | 0.402 | 0.664 | 0.323 | 0.687 |
| XGBoost | 0.756 | 0.505 | 0.499 | 0.408 | 0.644 | 0.322 | 0.684 |
| Random Forest | 0.753 | 0.499 | 0.494 | 0.411 | 0.618 | 0.317 | 0.679 |
| Balanced Random Forest | 0.753 | 0.498 | 0.494 | 0.411 | 0.620 | 0.317 | 0.679 |
| Logistic Regression | 0.720 | 0.428 | 0.464 | 0.374 | 0.613 | 0.270 | 0.655 |

PR-AUC of about 0.50 against a 0.227 baseline is a 2.2x lift. Train/test ROC-AUC gaps are small (about 0.82 vs 0.75 for the trees). The v1 numbers (ROC-AUC 0.846) were inflated by the raw `close` feature and the drifting target and should not be compared with these.

## Dashboard & API

The project includes a web dashboard and a FastAPI backend.

The dashboard package includes the Desk, Model Lab, Screener, and scenario-simulation views. The API exposes the following routes:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/dashboard` | Dashboard data |
| `POST` | `/api/predict` | Generate a prediction |
| `POST` | `/api/batch-shock` | Run batch shock scenarios |

The API loads its model artifacts and dashboard data from the configured artifacts directory. `deployment/api/train.py` trains the five v2 models from `deployment/data/train_v2.csv` and `test_v2.csv` and writes the artifacts during the Docker build. The dashboard input names of v1 (for example `vol_21d`) are still accepted: `vol_21d` rescales the volatility-based features, and removed inputs are ignored and returned in `ignored_overrides`. The target is now a **volatility spike** (future vol vs current vol), so raising current volatility can lower the spike probability because volatility mean-reverts.

**Live dashboard:** [Penny Dashboard](https://penny-dashboard-production-9869c0b5.up.railway.app/)

## Repository Structure

```text
Financial_Market_Risk-DEPI-project-/
│
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/              (v2 modelling notebook + legacy_v1/)
│
├── src/
│   ├── collect_data.py
│   ├── 02_feature_engineering_v2.py   (new target + features)
│   ├── tune_models.py                 (walk-forward random search)
│   ├── resampling_experiments.py      (imbalance study)
│   └── 03_analysis_and_figures.py
│
├── results/
│   └── figures/
│
├── documentation/
├── presentation/
├── assets/
│
└── deployment/
    ├── docker-compose.yml
    ├── render.yaml
    ├── netlify.toml
    ├── .dockerignore
    │
    ├── api/
    │   ├── Dockerfile
    │   ├── __init__.py
    │   ├── assets.json
    │   ├── main.py
    │   ├── requirements.txt
    │   └── train.py
    │
    └── web/
        ├── Dockerfile
        ├── app.js
        ├── config.js
        ├── config.js.template
        ├── dashboard.json
        ├── entrypoint.sh
        ├── index.html
        ├── nginx.conf
        └── styles.css
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/zhamzawyyy/Financial_Market_Risk-DEPI-project-.git
cd Financial_Market_Risk-DEPI-project-
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install the project dependencies

```bash
pip install -r requirements.txt
```

### 4. Explore the notebooks

```bash
jupyter notebook
```

### 5. Optional: collect fresh market data

```bash
python src/collect_data.py
```

This step requires an internet connection and downloads a fresh copy of the raw market data. It is not required just to inspect the existing project files.

## Deployment Notes

Deployment configuration and application source code are kept under `deployment/`, separate from the data-science source code and notebooks.

The deployment package includes Dockerfiles for the API and web dashboard, a Docker Compose file for local orchestration, and configuration files for Render and Netlify.

The API training/build process also requires the training and test datasets and produces model artifacts. Before running the containers or deploying the services, check the data paths and build contexts configured in `deployment/docker-compose.yml` and `deployment/api/Dockerfile`. The v2 build expects `deployment/data/train_v2.csv` and `deployment/data/test_v2.csv` (already included). If the data files are moved, update `PENNY_DATA` or the `COPY data /app/data` line in `deployment/api/Dockerfile`.

## Limitations

- The models rely mainly on historical market-price information and do not include all relevant market drivers, such as news, macroeconomic releases, or company fundamentals.
- Market behaviour can change over time, which can affect model performance.
- Classification alerts can include false positives and should not be treated as trading instructions.
- Probability calibration and sequence models (for example LSTM) are not yet evaluated; walk-forward cross-validation is used for tuning.

## Team

| Member | Contribution |
|---|---|
| **Ziad Sayed** | Data cleaning and preprocessing; project documentation |
| **Ahmed Abdelzaher** | Feature engineering; exploratory data analysis |
| **Amr Ayman** | Machine-learning models |
| **Abdullah Walid** | Machine-learning models |
| **Ahmed Mahmoud** | Dashboard, API integration, and Docker deployment |

**Technical Instructor:** Mahmoud Radwan  
**Program:** Digital Egypt Pioneers Initiative (DEPI) · Data Science & AI Track

---

<div align="center">

**Penny — Financial Market Risk & Opportunity Analyzer**

</div>
