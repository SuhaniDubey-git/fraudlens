import mlflow
import numpy as np
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from ml.src.data import load_sorted, make_splits
from ml.src.evaluate import report

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("fraudlens-imbalance")

d = make_splits(load_sorted(), "velocity")
Xtr, ytr = d["train"]
Xva, yva = d["val"]
Xte, yte = d["test"]

base = dict(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", n_jobs=-1)
spw = float((ytr == 0).sum() / (ytr == 1).sum())
rng = np.random.default_rng(0)


def undersample(X, y, frac):
    neg = np.where(y.to_numpy() == 0)[0]
    pos = np.where(y.to_numpy() == 1)[0]
    keep = np.sort(np.concatenate([pos, rng.choice(neg, int(len(neg) * frac), replace=False)]))
    return X.iloc[keep], y.iloc[keep]


Xu, yu = undersample(Xtr, ytr, 0.10)
med = Xu.median()
Xs, ys = SMOTE(random_state=0).fit_resample(Xu.fillna(med), yu)

# name: (X_train, y_train, extra params, fill_value_for_eval or None)
configs = {
    "no_weighting": (Xtr, ytr, {}, None),
    "scale_pos_weight": (Xtr, ytr, {"scale_pos_weight": spw}, None),
    "undersample_10pct": (Xu, yu, {}, None),
    "undersample_10pct_smote": (Xs, ys, {}, med),
}

for name, (X, y, extra, fill) in configs.items():
    with mlflow.start_run(run_name=name):
        mlflow.log_params({"strategy": name, "n_train": len(X)})
        model = xgb.XGBClassifier(**base, **extra).fit(X, y)
        ev = (lambda Z: Z.fillna(fill)) if fill is not None else (lambda Z: Z)
        m = {**report("val", yva, model.predict_proba(ev(Xva))[:, 1]),
             **report("test", yte, model.predict_proba(ev(Xte))[:, 1])}
        mlflow.log_metrics(m)
        print(name, {k: round(v, 4) for k, v in m.items()})
