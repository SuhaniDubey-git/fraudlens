import pandas as pd
from ml.src.features import add_velocity_features
from ml.src.graph import add_graph_features
DROP = ["isFraud", "TransactionID", "TransactionDT"]


def load_sorted(path="data/train_merged.parquet"):
    df = pd.read_parquet(path)
    return df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)


def make_splits(df, feature_set="base"):
    """Time-ordered 70/15/15 split. Velocity features are computed on the full
    timeline first (they only use past rows), then the frame is split."""
    if feature_set in ("velocity", "graph"):
        df = add_velocity_features(df)
    if feature_set == "graph":
        df = add_graph_features(df)   
    
    n = len(df)
    parts = {
        "train": df.iloc[: int(n * 0.70)].copy(),
        "val": df.iloc[int(n * 0.70): int(n * 0.85)].copy(),
        "test": df.iloc[int(n * 0.85):].copy(),
    }
    feats = [c for c in df.columns if c not in DROP]
    cat_cols = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    for c in cat_cols:
        mapping = {v: i for i, v in enumerate(parts["train"][c].dropna().unique())}
        for p in parts.values():
            p[c] = p[c].map(mapping).fillna(-1).astype("int32")
    out = {"feats": feats}
    for name, p in parts.items():
        out[name] = (p[feats], p["isFraud"])
    return out
