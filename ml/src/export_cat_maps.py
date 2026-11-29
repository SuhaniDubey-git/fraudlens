import json
import pandas as pd
from ml.src.data import load_sorted, DROP
from ml.src.features import add_velocity_features

df = add_velocity_features(load_sorted())
n = len(df)
train = df.iloc[: int(n * 0.70)]
feats = [c for c in df.columns if c not in DROP]
cat_cols = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
maps = {c: {str(v): i for i, v in enumerate(train[c].dropna().unique())} for c in cat_cols}

cfg = json.load(open("models/model_config.json"))
assert feats == cfg["features"], "feature order differs from the trained model"
with open("models/cat_maps.json", "w") as f:
    json.dump(maps, f)
print(len(cat_cols), "categorical columns saved; feature order matches the model")