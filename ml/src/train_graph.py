import mlflow
import xgboost as xgb
from ml.src.data import load_sorted, make_splits
from ml.src.evaluate import report
from ml.src.graph import GRAPH_FEATURES

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("fraudlens-graph")
df = load_sorted()
params = dict(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=0)

for fs in ("velocity", "graph"):
    d = make_splits(df, fs)
    Xtr, ytr = d["train"]
    Xva, yva = d["val"]
    Xte, yte = d["test"]
    if fs == "graph":
        for g in ("graph_DeviceInfo_cards", "graph_max_cards_shared"):
            print(f"coverage {g}: train {Xtr[g].notna().mean():.3f}, test {Xte[g].notna().mean():.3f}; "
                  f"share with >=1 other card: {(Xte[g] >= 1).mean():.4f}")
    with mlflow.start_run(run_name=f"xgb_{fs}"):
        mlflow.log_params({"feature_set": fs, "n_features": len(d["feats"])})
        model = xgb.XGBClassifier(**params).fit(Xtr, ytr)
        m = {**report("val", yva, model.predict_proba(Xva)[:, 1]),
             **report("test", yte, model.predict_proba(Xte)[:, 1])}
        mlflow.log_metrics(m)
        print(fs, {k: round(v, 4) for k, v in m.items()}, flush=True)