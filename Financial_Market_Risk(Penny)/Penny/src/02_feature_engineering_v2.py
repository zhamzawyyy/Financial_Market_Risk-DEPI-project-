"""
Penny v2 - feature engineering + NEW target.
Input : data/processed/train.csv, test.csv   (v1 output; contains the 26 v1 features, close and log_ret_1d)
Output: data/processed/train_v2.csv, test_v2.csv
Run   : python src/02_feature_engineering_v2.py

What changes vs v1
  * target_high_risk_v2 = 1 if realised vol over the NEXT 21 trading days >= 1.25 x current 21d vol
    (stable ~23% positive rate in every period; v1's absolute threshold drifted 23% -> 14%).
  * 8 extra point-in-time volatility features (only past data).
  * 31-calendar-day purge at the end of train (labels look 21 trading days ahead).
"""
import numpy as np, pandas as pd
D = "data/processed/"
SPLIT, PURGE = pd.Timestamp("2023-12-31"), pd.Timedelta(days=31)

tr = pd.read_csv(D + "train.csv", parse_dates=["date"]); te = pd.read_csv(D + "test.csv", parse_dates=["date"])
df = pd.concat([tr, te]).sort_values(["symbol", "date"]).reset_index(drop=True).replace([np.inf, -np.inf], np.nan)
g = df.groupby("symbol")
df["fut_vol_21d"] = g["log_ret_1d"].transform(lambda s: s[::-1].rolling(21).std()[::-1].shift(-1) * np.sqrt(252))

df["vol_63d"] = g["log_ret_1d"].transform(lambda s: s.rolling(63, min_periods=40).std() * np.sqrt(252))
df["vol_ratio_21_63"] = df.vol_21d / df.vol_63d
df["vol_rel_hist"] = df.vol_21d / g["vol_21d"].transform(lambda s: s.expanding(252).median())
df["vol_rank_252"] = g["vol_21d"].transform(lambda s: s.rolling(252, min_periods=126).rank(pct=True))
df["max_abs_ret_21"] = g["log_ret_1d"].transform(lambda s: s.abs().rolling(21, min_periods=15).max())
df["downside_vol_21"] = g["log_ret_1d"].transform(lambda s: np.sqrt((s.clip(upper=0) ** 2).rolling(21, min_periods=15).mean()) * np.sqrt(252))
df["range_mean_21"] = g["range_pct"].transform(lambda s: s.rolling(21, min_periods=15).mean())
df["vol_chg_5"] = df.vol_21d / g["vol_21d"].shift(5)

ok = df.fut_vol_21d.notna() & df.vol_21d.notna() & (df.vol_21d > 0)
df["target_high_risk_v1"] = df["target_high_risk"]
df["target_high_risk_v2"] = (df.fut_vol_21d / df.vol_21d > 1.25).astype(float).where(ok)

BASE = [f for f in ["log_ret_1d","ret_1d_lag1","ret_5d","ret_21d","ret_63d","close_to_ma20","close_to_ma50","close_to_ma200","ma20_vs_ma50","rsi_14",
        "vol_5d","vol_21d","vol_ratio","drawdown","dist_from_high_252","range_pct","body_pct","gap_pct","ret_1d_winsor","extreme_return"]]
NEW = ["vol_63d","vol_ratio_21_63","vol_rel_hist","vol_rank_252","max_abs_ret_21","downside_vol_21","range_mean_21","vol_chg_5"]
cols = ["date","symbol","asset_name","asset_type","close"] + BASE + NEW + ["target_high_risk_v2","target_high_risk_v1"]
out = df.dropna(subset=BASE + NEW + ["target_high_risk_v2"])[cols]
float_cols = out.select_dtypes("float64").columns; out[float_cols] = out[float_cols].astype("float32").round(5)
train, test = out[out.date <= SPLIT - PURGE], out[out.date > SPLIT]
train.to_csv(D + "train_v2.csv", index=False); test.to_csv(D + "test_v2.csv", index=False)
print("train", train.shape, "pos rate %.3f" % train.target_high_risk_v2.mean(), "| test", test.shape, "pos rate %.3f" % test.target_high_risk_v2.mean())
