"""
MarketRadar - Step 2: Feature engineering (beginner friendly)
Input : processed/markets_features.csv   (output of notebook 01)
Output: data/train.csv, data/test.csv, data/features_list.json, data/latest_snapshot.csv
Run   : python 02_feature_engineering.py
"""
import json
import numpy as np
import pandas as pd

SRC = "processed/markets_features.csv"
df = pd.read_csv(SRC, parse_dates=["date"]).sort_values(["symbol", "date"]).reset_index(drop=True)
g = df.groupby("symbol", group_keys=False)

# ---- extra features (all use PAST data only) ----
df["ret_1d_lag1"] = g["log_ret_1d"].shift(1)                       # yesterday's return
df["ret_63d"] = g["close"].pct_change(63)                          # ~3 month momentum
df["close_to_ma20"] = df["close"] / df["ma_20"] - 1                # short trend
df["ma20_vs_ma50"] = df["ma_20"] / df["ma_50"] - 1                 # trend crossover
df["vol_5d"] = g["log_ret_1d"].transform(lambda s: s.rolling(5).std() * np.sqrt(252))
df["vol_ratio"] = df["vol_5d"] / df["vol_21d"]                     # is volatility rising?
df["dist_from_high_252"] = df["close"] / g["close"].transform(lambda s: s.rolling(252).max()) - 1

# ---- targets (look forward on purpose) ----
df["fut_ret_21d"] = g["close"].shift(-21) / df["close"] - 1
df["target_up_21d"] = (df["fut_ret_21d"] > 0).astype(float)
df.loc[df["fut_ret_21d"].isna(), "target_up_21d"] = np.nan
fut_vol = g["log_ret_1d"].transform(lambda s: s[::-1].rolling(21).std()[::-1].shift(-1) * np.sqrt(252))
df["fut_vol_21d"] = fut_vol

# high-risk label: future vol above this asset's 75th percentile (threshold from TRAIN years only)
SPLIT = pd.Timestamp("2023-12-31")
thr = df[df["date"] <= SPLIT].groupby("symbol")["vol_21d"].quantile(0.75).rename("risk_thr")
df = df.join(thr, on="symbol")
df["target_high_risk"] = (df["fut_vol_21d"] > df["risk_thr"]).astype(float)
df.loc[df["fut_vol_21d"].isna(), "target_high_risk"] = np.nan

# ---- asset type one-hot (4 columns) ----
for t in ["Stock Index", "Currency", "Commodity", "Cryptocurrency"]:
    df["is_" + t.split()[0].lower()] = (df["asset_type"] == t).astype(int)

# ---- final 26 features ----
FEATURES = [
    # momentum (5)
    "log_ret_1d", "ret_1d_lag1", "ret_5d", "ret_21d", "ret_63d",
    # trend (5)
    "close_to_ma20", "close_to_ma50", "close_to_ma200", "ma20_vs_ma50", "rsi_14",
    # risk (5)
    "vol_5d", "vol_21d", "vol_ratio", "drawdown", "dist_from_high_252",
    # candle (3)
    "range_pct", "body_pct", "gap_pct",
    # calendar (2)
    "dayofweek", "month",
    # asset type (4)
    "is_stock", "is_currency", "is_commodity", "is_cryptocurrency",
    # clipped so extreme crashes do not dominate (2)
    "ret_1d_winsor", "extreme_return",
]
df["extreme_return"] = df["extreme_return"].astype(int)
assert len(FEATURES) == 26

keep_id = ["date", "symbol", "asset_name", "asset_type", "close"]
TARGETS = ["target_up_next", "target_up_21d", "target_high_risk"]
out = df[keep_id + FEATURES + TARGETS].copy()

# latest snapshot (for the website demo) - keep rows even if targets are NaN
latest = out.sort_values("date").groupby("symbol").tail(1).copy()

# model-ready: drop rows with any missing feature/target, clip infinities
out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + TARGETS)
float_cols = out.select_dtypes("float64").columns
out[float_cols] = out[float_cols].astype("float32").round(5)

train = out[out["date"] <= SPLIT]
test = out[out["date"] > SPLIT]
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
latest.replace([np.inf, -np.inf], np.nan).to_csv("data/latest_snapshot.csv", index=False)
json.dump({"features": FEATURES, "targets": TARGETS, "train_until": str(SPLIT.date())},
          open("data/features_list.json", "w"), indent=2)
print("train", train.shape, "test", test.shape, "features", len(FEATURES))
