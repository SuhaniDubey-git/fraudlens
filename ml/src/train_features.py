import json
import os
import mlflow
import xgboost as xgb
from ml.src.data import load_sorted, make_splits
from ml.src.evaluate import report

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("fraudlens-ablation")
os.makedirs("models", exist_ok=True)

df = load_sorted()

for fs in ("base", "velocity"):
    d = make_splits(df, fs)
    Xtr, ytr = d["train"]
    Xva, yva = d["val"]
    Xte, yte = d["test"]
    spw = float((ytr == 0).sum() / (ytr == 1).sum())
    params = dict(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
                  colsample_bytree=0.8, tree_method="hist", scale_pos_weight=spw, n_jobs=-1)
    with mlflow.start_run(run_name=f"xgb_{fs}"):
        mlflow.log_params({"feature_set": fs, "n_features": len(d["feats"]), **params})
        model = xgb.XGBClassifier(**params).fit(Xtr, ytr)
        m = {**report("val", yva, model.predict_proba(Xva)[:, 1]),
             **report("test", yte, model.predict_proba(Xte)[:, 1])}
        mlflow.log_metrics(m)
        print(fs, {k: round(v, 4) for k, v in m.items()})
    if fs == "velocity":
        model.save_model("models/xgb_velocity.json")
        with open("models/xgb_velocity_features.json", "w") as f:
            json.dump(d["feats"], f)
