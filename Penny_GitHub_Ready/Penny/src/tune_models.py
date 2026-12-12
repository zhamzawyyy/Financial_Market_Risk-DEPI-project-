"""Walk-forward random search (scoring = PR-AUC) used to pick the hyper-parameters hard-coded in the notebook / train.py.
Run: python src/tune_models.py "LightGBM" 8      (models: Logistic Regression, Random Forest, XGBoost, LightGBM, Balanced Random Forest)"""
import sys, json, random, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import lightgbm as lgb
from imblearn.ensemble import BalancedRandomForestClassifier

FEATURES = ["vol_rel_hist","vol_rank_252","vol_ratio_21_63","rsi_14","max_abs_ret_21","close_to_ma200","drawdown","dist_from_high_252",
            "vol_63d","range_pct","ma20_vs_ma50","ret_63d","downside_vol_21","close_to_ma20"]
T = "target_high_risk_v2"
tr = pd.read_csv("data/processed/train_v2.csv", parse_dates=["date"]).dropna(subset=[T]).reset_index(drop=True)
for t in ["Stock Index","Currency","Commodity","Cryptocurrency"]: tr["at_"+t.split()[0]] = (tr.asset_type == t).astype(int)
X = tr[FEATURES + [c for c in tr if c.startswith("at_")]]; y = tr[T].astype(int)

def folds(n=4, gap=31):
    u = np.sort(tr.date.unique()); ch = np.array_split(u, n+1)
    return [(np.flatnonzero(tr.date.isin(u[u < ch[i][0] - np.timedelta64(gap,"D")]).values), np.flatnonzero(tr.date.isin(ch[i]).values)) for i in range(1, n+1)]
def pipe(m, scale=False): return Pipeline([("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else []) + [("model", m)])
pw = float((y == 0).sum() / (y == 1).sum())
RF_GRID = {"model__n_estimators":[100,150],"model__max_depth":[6,8,10],"model__min_samples_leaf":[50,100,200],"model__max_features":["sqrt","log2"]}
SPECS = {
 "Logistic Regression": (lambda: pipe(LogisticRegression(max_iter=2000, class_weight="balanced"), True), {"model__C":[0.01,0.1,1,10]}),
 "Random Forest": (lambda: pipe(RandomForestClassifier(class_weight="balanced_subsample", max_samples=0.4, n_jobs=1, random_state=42)), RF_GRID),
 "XGBoost": (lambda: pipe(XGBClassifier(scale_pos_weight=pw, eval_metric="logloss", n_jobs=1, random_state=42, tree_method="hist")),
    {"model__n_estimators":[150,250],"model__max_depth":[3,4,5],"model__learning_rate":[0.03,0.05,0.1],"model__subsample":[0.7,0.9],"model__colsample_bytree":[0.6,0.8],"model__min_child_weight":[20,50,100]}),
 "LightGBM": (lambda: pipe(lgb.LGBMClassifier(class_weight="balanced", subsample_freq=1, verbose=-1, n_jobs=1, random_state=42)),
    {"model__n_estimators":[150,250,350],"model__num_leaves":[7,15,31],"model__learning_rate":[0.03,0.05,0.1],"model__min_child_samples":[100,200,400],"model__subsample":[0.7,0.9],"model__colsample_bytree":[0.6,0.8],"model__reg_lambda":[1,5,20]}),
 "Balanced Random Forest": (lambda: pipe(BalancedRandomForestClassifier(n_jobs=1, random_state=42)), RF_GRID),
}
if __name__ == "__main__":
    name, n_iter = sys.argv[1], int(sys.argv[2]); stride = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    mk, grid = SPECS[name]; rng = random.Random(7); keys = list(grid); tried, best = set(), None
    while len(tried) < min(n_iter, int(np.prod([len(v) for v in grid.values()]))):
        combo = tuple(rng.choice(grid[k]) for k in keys)
        if combo in tried: continue
        tried.add(combo); params = dict(zip(keys, combo)); pr = []
        for a, b in folds():
            m = clone(mk()).set_params(**params).fit(X.iloc[a[::stride]], y.iloc[a[::stride]]); pr.append(average_precision_score(y.iloc[b], m.predict_proba(X.iloc[b])[:,1]))
        score = float(np.mean(pr)); print(name, params, "CV PR-AUC %.4f" % score, flush=True)
        if best is None or score > best[1]: best = (params, score)
    print("BEST", json.dumps(best[0]), best[1])
