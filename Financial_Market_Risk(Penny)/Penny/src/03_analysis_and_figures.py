"""
MarketRadar - Step 3: EDA + asset scoreboard + charts (no machine learning)
Run: python 03_analysis_and_figures.py   (needs processed/markets_features.csv and data/ from step 2)
"""
import json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

F = json.load(open("data/features_list.json"))["features"]
full = pd.read_csv("processed/markets_features.csv", parse_dates=["date"]).sort_values(["symbol", "date"])

rows = []
for sym, d in full.groupby("symbol"):
    d = d.set_index("date"); last = d.index[-1]; c = d["close"]
    def ret(days):
        past = c[c.index <= last - pd.Timedelta(days=days)]
        return float(c.iloc[-1] / past.iloc[-1] - 1) if len(past) else np.nan
    y = d[d.index > last - pd.Timedelta(days=365)]; lr = y["log_ret_1d"].dropna()
    rows.append(dict(symbol=sym, name=d["asset_name"].iloc[-1], type=d["asset_type"].iloc[-1], last_date=str(last.date()),
        close=float(c.iloc[-1]), ret_1m=ret(30), ret_3m=ret(91), ret_12m=ret(365), vol_1y=float(lr.std() * np.sqrt(252)),
        sharpe_1y=float(lr.mean() / lr.std() * np.sqrt(252)), maxdd_1y=float((y["close"] / y["close"].cummax() - 1).min()),
        rsi=float(d["rsi_14"].iloc[-1]), vs_ma200=float(d["close_to_ma200"].iloc[-1])))
sb = pd.DataFrame(rows).set_index("symbol")
sb["risk_level"] = pd.cut(sb["vol_1y"], [-1, .15, .40, 99], labels=["Low", "Medium", "High"]).astype(str)
sb["score"] = (sb["ret_3m"].rank(pct=True) + sb["sharpe_1y"].rank(pct=True) + sb["vs_ma200"].rank(pct=True)) / 3 * 100
sb["signal"] = np.where((sb["score"] >= 66) & (sb["ret_3m"] > 0) & (sb["vs_ma200"] > 0) & (sb["rsi"] < 75), "Strong trend",
               np.where((sb["ret_3m"] < 0) & (sb["vs_ma200"] < 0), "Weak trend", "Neutral"))
sb = sb.sort_values("score", ascending=False).round(4)
sb.to_csv("data/asset_scoreboard.csv"); print(sb[["name","ret_12m","vol_1y","sharpe_1y","risk_level","score","signal"]].to_string())

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
col = {"Stock Index": "#2563eb", "Currency": "#16a34a", "Commodity": "#d97706", "Cryptocurrency": "#9333ea"}
leg = dict(handles=[plt.Rectangle((0, 0), 1, 1, color=v) for v in col.values()], labels=list(col.keys()))
s = sb.sort_values("ret_12m")
fig, ax = plt.subplots(figsize=(8, 9)); ax.barh(s["name"], s["ret_12m"] * 100, color=[col[t] for t in s["type"]])
ax.axvline(0, color="k", lw=.8); ax.set_xlabel("Return over the last 12 months (%)"); ax.set_title("Which assets went up / down in the last year")
ax.legend(**leg, loc="lower right"); plt.tight_layout(); plt.savefig("figures/06_last_12m_returns.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(8, 6))
for t, d in sb.groupby("type"): ax.scatter(d["vol_1y"] * 100, d["ret_12m"] * 100, s=60, color=col[t], label=t)
for sym, r in sb.iterrows():
    ax.annotate(sym.replace("=X", "").replace("=F", "").replace("-USD", ""), (r["vol_1y"] * 100, r["ret_12m"] * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.axhline(0, color="k", lw=.6); ax.set_xlabel("Risk: yearly volatility (%)"); ax.set_ylabel("Return last 12 months (%)")
ax.set_title("Risk vs. Return (top-left = better)"); ax.legend(); plt.tight_layout(); plt.savefig("figures/07_risk_vs_return.png", dpi=130); plt.close()

tr = pd.read_csv("data/train.csv", usecols=F)
fig, ax = plt.subplots(figsize=(11, 9)); sns.heatmap(tr.corr(), cmap="coolwarm", center=0, ax=ax, cbar_kws={"shrink": .7})
ax.set_title("Correlation between the 26 engineered features"); plt.tight_layout(); plt.savefig("figures/08_feature_correlation.png", dpi=130); plt.close()
