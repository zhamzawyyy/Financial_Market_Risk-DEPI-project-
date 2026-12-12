"""Imbalance-treatment experiment (no class_weight anywhere).
For every model x resampling method: fit on the training years (31-day purge), choose the F1 threshold on the last 20% of
training dates, evaluate on 2024-2026.  Usage: python src/resampling_experiments.py SMOTE "LightGBM,XGBoost"
Methods: none | RandomUnderSampler | RandomOverSampler | SMOTE | BorderlineSMOTE | ADASYN
Models : Logistic Regression, Random Forest, XGBoost, LightGBM, MLP (neural net)"""
import sys, json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score, balanced_accuracy_score, matthews_corrcoef, precision_recall_curve
from xgboost import XGBClassifier
import lightgbm as lgb
from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

D = "data/processed/"; T = "target_high_risk_v2"
FEATURES = ["vol_rel_hist","vol_rank_252","vol_ratio_21_63","rsi_14","max_abs_ret_21","close_to_ma200","drawdown","dist_from_high_252",
            "vol_63d","range_pct","ma20_vs_ma50","ret_63d","downside_vol_21","close_to_ma20"]
tr = pd.read_csv(D + "train_v2.csv", parse_dates=["date"]).dropna(subset=[T]).reset_index(drop=True)
te = pd.read_csv(D + "test_v2.csv", parse_dates=["date"]).dropna(subset=[T]).reset_index(drop=True)
for df in (tr, te):
    for t in ["Stock Index","Currency","Commodity","Cryptocurrency"]: df["at_"+t.split()[0]] = (df.asset_type == t).astype(int)
COLS = FEATURES + [c for c in tr if c.startswith("at_")]; med = tr[COLS].median()
X, y = tr[COLS].fillna(med), tr[T].astype(int); Xt, yt = te[COLS].fillna(med), te[T].astype(int)
cut = np.sort(tr.date.unique())[int(len(tr.date.unique()) * .8)]; fit, val = np.flatnonzero(tr.date < cut), np.flatnonzero(tr.date >= cut)
MODELS = {
 "Logistic Regression": lambda: Pipeline([("s",StandardScaler()),("m",LogisticRegression(max_iter=2000,C=0.1))]),
 "Random Forest": lambda: RandomForestClassifier(n_estimators=100,max_depth=10,min_samples_leaf=50,max_samples=0.4,n_jobs=1,random_state=42),
 "XGBoost": lambda: XGBClassifier(n_estimators=150,max_depth=4,learning_rate=0.05,subsample=0.7,colsample_bytree=0.6,min_child_weight=50,eval_metric="logloss",n_jobs=1,random_state=42,tree_method="hist"),
 "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=250,num_leaves=15,learning_rate=0.05,min_child_samples=200,subsample=0.7,subsample_freq=1,colsample_bytree=0.6,reg_lambda=5,verbose=-1,n_jobs=1,random_state=42),
 "MLP (neural net)": lambda: Pipeline([("s",StandardScaler()),("m",MLPClassifier((64,32),alpha=1e-3,early_stopping=True,n_iter_no_change=5,max_iter=60,random_state=42))]),
}
SAMPLERS = {"none":None,"RandomUnderSampler":RandomUnderSampler(random_state=0),"RandomOverSampler":RandomOverSampler(random_state=0),
            "SMOTE":SMOTE(random_state=0),"BorderlineSMOTE":BorderlineSMOTE(random_state=0),"ADASYN":ADASYN(random_state=0)}
def best_thr(y_, p):
    pr, rc, t = precision_recall_curve(y_, p); f = 2*pr[:-1]*rc[:-1]/(pr[:-1]+rc[:-1]+1e-12); return float(t[np.argmax(f)])
if __name__ == "__main__":
    method, names = sys.argv[1], sys.argv[2].split(","); s = SAMPLERS[method]; rows = []
    rs = (lambda a, b: (a, b)) if s is None else (lambda a, b: clone(s).fit_resample(a, b))
    for n in names:
        Xa, ya = rs(X.iloc[fit], y.iloc[fit]); thr = best_thr(y.iloc[val], MODELS[n]().fit(Xa, ya).predict_proba(X.iloc[val])[:,1])
        Xb, yb = rs(X, y); p = MODELS[n]().fit(Xb, yb).predict_proba(Xt)[:,1]; pr = (p >= thr).astype(int); p5 = (p >= .5).astype(int)
        rows.append(dict(method=method, model=n, pos_share_after=round(float(yb.mean()),3), roc_auc=roc_auc_score(yt,p), pr_auc=average_precision_score(yt,p), f1=f1_score(yt,pr),
                         precision=precision_score(yt,pr), recall=recall_score(yt,pr), bal_acc=balanced_accuracy_score(yt,pr), mcc=matthews_corrcoef(yt,pr), f1_at_0p5=f1_score(yt,p5)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(f"results/resampling_{method}.csv", index=False)
