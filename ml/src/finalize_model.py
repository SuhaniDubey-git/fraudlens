import json
import numpy as np
import xgboost as xgb
from ml.src.data import load_sorted, make_splits
from ml.src.evaluate import report

REVIEW_COST = 5
d = make_splits(load_sorted(), "velocity")
Xtr, ytr = d["train"]
Xva, yva = d["val"]
Xte, yte = d["test"]

params = dict(n_estimators=400, max_depth=6, learning_rate=0.08, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=0)
model = xgb.XGBClassifier(**params).fit(Xtr, ytr)
pv, pt = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]

amt = Xva["TransactionAmt"].to_numpy()
y = yva.to_numpy()
grid = np.linspace(0.005, 0.995, 199)
cost = [amt[(pv < t) & (y == 1)].sum() + REVIEW_COST * (pv >= t).sum() for t in grid]
thr = float(grid[int(np.argmin(cost))])

yt, at = yte.to_numpy(), Xte["TransactionAmt"].to_numpy()
flag = pt >= thr
tp = int((flag & (yt == 1)).sum())
metrics = {**report("test", yte, pt), "threshold": thr, "review_cost": REVIEW_COST,
           "test_recall": tp / int((yt == 1).sum()), "test_precision": tp / int(flag.sum()),
           "alerts_per_1000": 1000 * float(flag.mean()),
           "test_cost": float(at[(~flag) & (yt == 1)].sum() + REVIEW_COST * flag.sum())}
print({k: round(v, 4) for k, v in metrics.items()})

model.save_model("models/xgb_velocity.json")
with open("models/model_config.json", "w") as f:
    json.dump({"features": d["feats"], "threshold": thr, "review_cost": REVIEW_COST,
               "metrics": metrics}, f, indent=2)
