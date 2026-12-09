<p align="center">
  <img src="docs/Penny_Infographic.png" alt="Penny – Financial Market Risk & Opportunity Analyzer" width="100%">
</p>
 
<h1 align="center">Penny · Financial Market Risk &amp; Opportunity Analyzer</h1>
 
<p align="center">
  <b>Predicting high-risk periods across 34 global assets with machine learning</b><br>
  Digital Egypt Pioneers Initiative (DEPI) · Data Scientist &amp; AI Track · Graduation Project
</p>
 
<p align="center">
  <a href="https://penny-dashboard-production-9869c0b5.up.railway.app/"><img src="https://img.shields.io/badge/Live%20Dashboard-Railway-7C4DDB?style=for-the-badge" alt="Live dashboard"></a>
  <img src="https://img.shields.io/badge/Python-3.x-2F55C5?style=for-the-badge" alt="Python">
  <img src="https://img.shields.io/badge/Docker-FastAPI%20%2B%20Nginx-14A3B8?style=for-the-badge" alt="Docker">
  <img src="https://img.shields.io/badge/Best%20ROC--AUC-0.846-2E9E6B?style=for-the-badge" alt="ROC-AUC">
</p>
 
> **Disclaimer:** Penny is an educational research project. Its outputs describe statistical risk patterns in historical data. They are **not** guaranteed forecasts and **not** investment advice.
 
---
 
## Table of Contents
1. [Overview](#overview)
2. [The Business Problem](#the-business-problem)
3. [Our Solution](#our-solution)
4. [Pipeline and Architecture](#pipeline-and-architecture)
5. [Data](#data)
6. [Data Cleaning](#data-cleaning)
7. [Feature Engineering and Target](#feature-engineering-and-target)
8. [Exploratory Data Analysis](#exploratory-data-analysis)
9. [Machine Learning Results](#machine-learning-results)
10. [Dashboard and API](#dashboard-and-api)
11. [Limitations](#limitations)
12. [Repository Structure](#repository-structure)
13. [Run It Yourself](#run-it-yourself)
14. [Team](#team)
 
## Overview
Penny turns 26 years of messy daily market data into a live risk terminal. For each of **34 global assets** (stock indices, currencies, commodities and cryptocurrencies) it estimates the probability that the **next 21 trading days will be unusually volatile** for that asset.
 
| 192,026 | 34 | 4 | 3 | 0.846 |
|:---:|:---:|:---:|:---:|:---:|
| daily records | assets | asset types | models compared | best ROC-AUC |
 
## The Business Problem
- Assets use **different units and trading calendars** (index points, exchange rates, cents per bushel; crypto trades 7 days a week), so raw prices cannot be compared.
- Raw market files **hide errors**: impossible price bars and volume stored as 0 when it was never reported.
- Risk is usually noticed **after** a crash, not before.
- Model outputs are easily misread as promises, so honesty about limits is part of the design.
 
## Our Solution
1. **Clean** the raw data with 12 documented stages and a full cleaning log.
2. **Engineer** 23 past-only features (momentum, trend, risk, candle shape, calendar).
3. **Predict** high-risk periods with Logistic Regression, Random Forest and XGBoost on a time-based split.
4. **Explore and serve** everything in a Dockerised dashboard with a live scenario simulator.
 
## Pipeline and Architecture
```
Raw CSV (192,026 rows) -> Clean & preprocess (12 stages) -> Feature engineering (23 features)
      -> ML training (3 models) -> Docker container [FastAPI + Nginx] -> Railway public link
```
 
## Data
| Item | Value |
|---|---|
| Records | 192,026 daily rows |
| Assets | 34 (indices, currencies, commodities, crypto) |
| Period | January 2000 to November 2026 |
| Raw columns | `date, open, high, low, close, volume, symbol, asset_name, asset_type, region` |
| Train / Test | 2000 to 2023 / 2024 to 2026 |
 
Reference facts per asset (country or area, market region, price unit, trading calendar) are in `data/asset_metadata.csv`; every column is described in `data/data_dictionary.csv`.
 
## Data Cleaning
Every issue and action is recorded in `data/cleaning_log.csv`.
 
| Issue | Rows | Action |
|---|---:|---|
| High below another price / low above another price | 3,533 | OHLC rebuilt, close untouched, row flagged |
| Non-positive prices (WTI, April 2020 – real event) | 2 | Kept and flagged |
| Flat bars (open = high = low = close) | 8,798 | Kept and flagged |
| Currency pairs never report volume | 48,589 | Volume set to missing |
| Zero volume on trading days (indices, commodities) | 5,288 | Treated as missing |
| Calendar gaps over 10 days | 22 | No imputation; returns across the gap set to missing |
| Extreme daily returns (abs z above 6) | 251 | Kept and flagged (real crashes) |
 
**Principle:** real market events are history, not errors. Only logically impossible values are repaired.
 
## Feature Engineering and Target
- **23 numeric features** plus asset type, all computed from past data only: returns over 1/5/21/63 days, distance to 20/50/200-day averages, RSI, 5- and 21-day volatility, volatility ratio, drawdown, distance from the 252-day high, candle shape, calendar fields, and an outlier-safe return.
- **Target `target_high_risk`:** 1 when the asset's volatility over the next 21 trading days is above **that asset's own 75th percentile**, computed on 2000 to 2023 only.
- **No leakage:** time-based split, fitted preprocessing inside pipelines, last training row per asset removed, threshold chosen on validation data.
 
## Exploratory Data Analysis
Eight figures in `figures/` plus `asset_scoreboard.csv` (returns, volatility, Sharpe ratio, drawdown, RSI per asset).
 
| Normalised performance | Correlation heatmap |
|---|---|
| ![performance](figures/03_normalised_performance.png) | ![correlation](figures/04_correlation_heatmap.png) |
 
## Machine Learning Results
Test period 2024 to 2026. Threshold chosen on validation data.
 
| Model | Threshold | Train ROC-AUC | Accuracy | **ROC-AUC** | F1 | Precision | Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.442 | 0.910 | 0.846 | **0.846** | **0.539** | 0.471 | **0.631** |
| XGBoost | 0.536 | 0.872 | 0.860 | 0.837 | 0.530 | **0.507** | 0.555 |
| Logistic Regression | 0.451 | 0.784 | 0.813 | 0.802 | 0.452 | 0.388 | 0.541 |
 
- Random Forest ranks risk best and catches the most risky periods; XGBoost raises fewer false alarms.
- All models beat the baseline, so the engineered features carry real information.
 
## Dashboard and API
**Live:** https://penny-dashboard-production-9869c0b5.up.railway.app/
 
- **Desk:** 34 assets ranked by risk probability, consensus, 21-day volatility, drawdown or name; test-window telemetry (3M / 6M / 1Y / ALL).
- **Model Lab**, **Screener**, **EDA &amp; Corr** tabs.
- **Scenario Stress Simulator:** override features (Vol Shock, Crash, Overbought) and get a live prediction with driver attribution through `POST /api/predict`.
- Health check: `/api/health`.
- Stack: FastAPI + Nginx in Docker, hosted on Railway.
 
## Limitations
1. **Distribution shift:** about 23% of training days are high-risk versus 14% of test days.
2. **Mild overfitting** in Random Forest (train ROC-AUC 0.91 vs test 0.85).
3. **Moderate precision:** roughly half of alerts are false alarms; this is a risk indicator, not a decision rule.
4. **Price-only information:** no news, macro data or fundamentals.
5. The raw closing price is one of the 23 features; a scale-free replacement is a future improvement.
6. A single test window; walk-forward validation would be more robust.
 
**Future work:** Egyptian assets (EGX30, USD/EGP), automated data collection, scheduled retraining, probability calibration.
 
## Repository Structure
```
Financial_Market_Risk-DEPI-project-/
├── README.md
├── requirements.txt
├── docs/          Project documentation (PDF), infographic, presentation
├── data/          raw CSV, train.csv, test.csv, features_list.json,
│                  asset_metadata.csv, data_dictionary.csv, cleaning_log.csv
├── src/           collect_data.py (automated data collection)
├── notebooks/     01_data_cleaning_preprocessing.ipynb, high_risk_models.ipynb
├── code/          02_feature_engineering.py, 03_analysis_and_figures.py
├── figures/       EDA figures
├── results/       high_risk_results.csv
└── dashboard/     FastAPI app, Nginx config, Dockerfile, saved models
```
 
## Run It Yourself
```bash
git clone https://github.com/zhamzawyyy/Financial_Market_Risk-DEPI-project-.git
cd Financial_Market_Risk-DEPI-project-
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter yfinance
 
python src/collect_data.py          # optional: refresh the raw data
jupyter notebook notebooks/         # cleaning and model notebooks
```
Dashboard container (see the `dashboard/` folder for the exact Dockerfile):
```bash
cd dashboard
docker build -t penny .
docker run -p 8080:80 penny         # then open http://localhost:8080
```
 
## Team
| Member | Contribution |
|---|---|
| **Ziad Sayed** | Data cleaning and preprocessing; project documentation |
| **Ahmed Abdelzaher** | Feature engineering; exploratory data analysis |
| **Amr Ayman** | Machine learning |
| **Abdullah Walid** | Machine learning |
| **Ahmed Mahmoud** | Dashboard, API integration and Docker deployment |
 
Technical Instructor: Mahmoud Radwan · Digital Egypt Pioneers Initiative (DEPI)
 
