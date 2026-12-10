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
| Models evaluated | 3 |
| Best reported ROC-AUC | 0.846 |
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

## Feature Engineering & Target

The project derives market features from historical observations, including:

- Returns and lagged returns.
- Moving-average relationships.
- RSI and volatility measures.
- Drawdown and distance from recent highs.
- Price-range and candle-shape measures.
- Calendar and asset-category indicators.

The main classification target is `target_high_risk`. It identifies whether an asset's volatility over the following 21 trading days exceeds the asset-specific threshold defined during the project.

Features are calculated using historical information to reduce the risk of look-ahead leakage. Model evaluation uses a time-based train/test split.

## Machine Learning

Three classification models were evaluated:

- Logistic Regression
- Random Forest
- XGBoost

### Reported test results

| Model | Accuracy | ROC-AUC | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.846 | **0.846** | **0.539** | 0.471 | **0.631** |
| XGBoost | **0.860** | 0.837 | 0.530 | **0.507** | 0.555 |
| Logistic Regression | 0.813 | 0.802 | 0.452 | 0.388 | 0.541 |

Random Forest achieved the highest reported ROC-AUC and recall, while XGBoost achieved the highest precision. The more suitable model depends on whether the priority is detecting more high-risk periods or reducing false alerts.

*The metrics are the reported project results. The notebooks and result files contain the supporting workflow and outputs.*

## Dashboard & API

The project includes a web dashboard and a FastAPI backend.

The dashboard package includes the Desk, Model Lab, Screener, and scenario-simulation views. The API exposes the following routes:

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service health check |
| `GET` | `/api/dashboard` | Dashboard data |
| `POST` | `/api/predict` | Generate a prediction |
| `POST` | `/api/batch-shock` | Run batch shock scenarios |

The API loads its model artifacts and dashboard data from the configured artifacts directory. The training script in `deployment/api/train.py` is responsible for producing the model artifacts.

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
├── notebooks/
│
├── src/
│   ├── collect_data.py
│   ├── 02_feature_engineering.py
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

The API training/build process also requires the training and test datasets and produces model artifacts. Before running the containers or deploying the services, check the data paths and build contexts configured in `deployment/docker-compose.yml` and `deployment/api/Dockerfile`. The expected input files must be available at the paths used by that configuration.

## Limitations

- The models rely mainly on historical market-price information and do not include all relevant market drivers, such as news, macroeconomic releases, or company fundamentals.
- Market behaviour can change over time, which can affect model performance.
- Classification alerts can include false positives and should not be treated as trading instructions.
- Further validation, including walk-forward evaluation and probability calibration, would strengthen the assessment.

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
