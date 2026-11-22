import numpy as np
import pandas as pd
import mlflow
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("fraudlens-baselines")

df = pd.read_parquet("data/train_merged.parquet").sort_values("TransactionDT").reset_index(drop=True)

# Time-based split: first 70% train, next 15% validation, last 15% test
n = len(df)
train = df.iloc[: int(n * 0.70)]
val = df.iloc[int(n * 0.70): int(n * 0.85)]
test = df.iloc[int(n * 0.85):]

target = "isFraud"
drop_cols = [target, "TransactionID", "TransactionDT"]

# Categorical columns -> category codes (consistent across splits)
cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
for c in cat_cols:
    cats = pd.Categorical(train[c]).categories
    for part in (train, val, test):
        part[c] = pd.Categorical(part[c], categories=cats).codes

feats = [c for c in df.columns if c not in drop_cols]
Xtr, ytr = train[feats], train[target]
Xva, yva = val[feats], val[target]
Xte, yte = test[feats], test[target]

def recall_at_precision(y, p, target_prec=0.90):
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target_prec
    return float(rec[ok].max()) if ok.any() else 0.0

def log_run(name, model, params):
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        model.fit(Xtr, ytr)
        pv = model.predict_proba(Xva)[:, 1]
        pt = model.predict_proba(Xte)[:, 1]
        m = {
            "val_pr_auc": average_precision_score(yva, pv),
            "val_roc_auc": roc_auc_score(yva, pv),
            "val_recall_at_p90": recall_at_precision(yva, pv),
            "test_pr_auc": average_precision_score(yte, pt),
            "test_roc_auc": roc_auc_score(yte, pt),
            "test_recall_at_p90": recall_at_precision(yte, pt),
        }
        mlflow.log_metrics(m)
        print(name, {k: round(v, 4) for k, v in m.items()})

# Baseline 1: logistic regression
lr = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                   LogisticRegression(max_iter=500, class_weight="balanced"))
log_run("logreg", lr, {"model": "logreg", "class_weight": "balanced"})

# Baseline 2: XGBoost
spw = float((ytr == 0).sum() / (ytr == 1).sum())
xp = dict(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
          colsample_bytree=0.8, tree_method="hist", scale_pos_weight=spw, n_jobs=-1)
log_run("xgboost", xgb.XGBClassifier(**xp), {"model": "xgboost", **xp})
