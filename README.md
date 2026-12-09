<div align="center">

<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
<img src="assets/penny_logo_full.webp" alt="Penny — Financial Market Risk & Opportunity Analyzer" width="85%">

=======
# Penny
>>>>>>> 080ee5666ba460bb5b1b55bbae3c6e3eb23201ac
=======
# Penny
>>>>>>> 080ee5666ba460bb5b1b55bbae3c6e3eb23201ac
=======
<img src="assets/penny_logo_full.webp" alt="Penny — Financial Market Risk & Opportunity Analyzer" width="85%">

>>>>>>> fc4c65e7a554c551cf58f84df1a06a852cb8d037
### Financial Market Risk & Opportunity Analyzer

**A machine-learning project for identifying elevated risk periods across global financial markets.**

Digital Egypt Pioneers Initiative (DEPI) · Data Science & AI Track · Graduation Project

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-2F6F9F?style=flat-square)](#machine-learning)
[![Project](https://img.shields.io/badge/Project-Academic-6C63FF?style=flat-square)](#overview)

</div>

---

## Overview

Penny is a financial-market analysis project that uses historical market data and machine-learning models to estimate the likelihood of an unusually high-risk period for a range of global assets.

The project covers **34 assets** across stock indices, currencies, commodities, and cryptocurrencies. Its workflow includes data collection, cleaning, exploratory analysis, feature engineering, model training, and evaluation.

> **Disclaimer:** Penny is an educational project. Its outputs are statistical estimates based on historical data, not guaranteed forecasts or investment advice. Do not use them as the sole basis for financial decisions.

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

Financial assets differ in price scales, trading calendars, and market behaviour. Their raw data can also contain missing values, inconsistent volume reporting, and price-bar anomalies.

Penny addresses these challenges by building a consistent data workflow and evaluating whether historical price-based features can help identify periods of elevated volatility.

## What the Project Does

1. **Collects market data** — retrieves daily OHLCV data for the selected assets.
2. **Cleans and prepares data** — handles data-quality issues while preserving genuine market events.
3. **Explores the data** — examines returns, volatility, drawdowns, and relationships between assets.
4. **Builds features and targets** — derives historical indicators and defines a high-risk classification target.
5. **Trains and evaluates models** — compares Logistic Regression, Random Forest, and XGBoost using a time-based split.

## Workflow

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
```

## Data

The project dataset contains daily observations for 34 assets from different market categories.

**Raw data fields:**

`date`, `open`, `high`, `low`, `close`, `volume`, `symbol`, `asset_name`, `asset_type`, `region`

The automated collection script is located at `src/collect_data.py`. It uses Yahoo Finance data through the `yfinance` Python package and writes the collected data to:

```text
data/raw/global_financial_markets_raw.csv
```

The processed datasets and supporting data files are organized under `data/`.

## Data Preparation

The cleaning workflow addresses issues such as:

- Inconsistent OHLC price bars.
- Missing or unreported trading volume.
- Non-positive prices associated with genuine market events.
- Flat price bars.
- Long gaps in trading dates.
- Extreme returns.

The guiding principle is to distinguish data errors from real market events. Unusual observations are not automatically removed simply because they are extreme.

## Feature Engineering & Target

The project derives market features from historical observations, including:

- Returns and lagged returns.
- Moving-average relationships.
- RSI and volatility measures.
- Drawdown and distance from recent highs.
- Price-range and candle-shape measures.
- Calendar and asset-category indicators.

The main classification target is `target_high_risk`. It identifies whether an asset's volatility over the following 21 trading days exceeds the asset-specific threshold defined during the project.

Features are calculated using historical information to reduce the risk of look-ahead leakage. The project uses a time-based train/test split.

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

Random Forest achieved the highest reported ROC-AUC and recall, while XGBoost achieved the highest precision among the three models. The choice of model therefore depends on the relative importance of detecting more high-risk periods versus limiting false alerts.

*The metrics above are the reported project results; consult the notebooks and results files for the evaluation workflow and supporting outputs.*

## Repository Structure

The repository is organized by project stage:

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
└── deployment/          # Deployment files can be added when available
```

*The folders contain the corresponding project files and outputs. The deployment folder is reserved for the application/API source and deployment configuration when those files are added to this repository.*

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/zhamzawyyy/Financial_Market_Risk-DEPI-project-.git
cd Financial_Market_Risk-DEPI-project-
```

### 2. Create and activate a virtual environment (recommended)

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Explore the notebooks

Open the notebooks in Jupyter:

```bash
jupyter notebook
```

### 5. Optional: collect fresh market data

The collection script can be run when you want to retrieve a fresh copy of the raw data:

```bash
python src/collect_data.py
```

This step requires an internet connection. It downloads data again; it is not required just to inspect the existing project files.

## Dashboard & Deployment

The project presentation describes a dashboard and API for exploring asset risk estimates and running scenario-based predictions.

**Dashboard demo:** [Open Penny Dashboard](https://penny-dashboard-production-9869c0b5.up.railway.app/)

The dashboard/API source files and deployment configuration are not represented in the repository structure above yet. They can be added to `deployment/` once the project team provides the relevant source files and confirms the final deployment details.

## Limitations

- The models use historical market-price information and do not incorporate all relevant market drivers, such as news, macroeconomic releases, or company fundamentals.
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
