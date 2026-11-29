import json
import numpy as np
import pandas as pd
import xgboost as xgb
from ml.src.data import load_sorted, make_splits
from services.scoring_service.online import OnlineVelocity, build_row

N = 300
df = load_sorted()
cfg = json.load(open("models/model_config.json"))
feats, cat_maps = cfg["features"], json.load(open("models/cat_maps.json"))
model = xgb.XGBClassifier()
model.load_model("models/xgb_velocity.json")

Xte, _ = make_splits(df, "velocity")["test"]
offline = model.predict_proba(Xte.iloc[:N][feats])[:, 1]

cut = int(len(df) * 0.85)
vel = OnlineVelocity()
recs = df.to_dict("records")
for r in recs[:cut]:
    vel.update(r)
online = []
for r in recs[cut:cut + N]:
    row = build_row(r, vel.features(r), feats, cat_maps)
    vel.update(r)
    online.append(model.predict_proba(pd.DataFrame([row], columns=feats))[0, 1])
diff = np.abs(np.array(online) - offline)
print(f"rows compared: {N} | max abs score diff: {diff.max():.2e} | rows with diff > 1e-4: {(diff > 1e-4).sum()}")