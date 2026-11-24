import numpy as np
import pandas as pd
from ml.src.features import CARD_KEY

GRAPH_KEYS = ["DeviceInfo", "id_19", "id_20", "addr_email"]
GRAPH_FEATURES = [f"graph_{k}_{s}" for k in GRAPH_KEYS for s in ("cards", "txns")] + ["graph_max_cards_shared"]
TRAIN_FRAC = 0.70  # must match make_splits
MAX_TRAIN_COUNT = 1000


def _key_codes(df, key):
    if key == "addr_email":
        s = df["addr1"].astype("string") + "|" + df["addr2"].astype("string") + "|" + df["P_emaildomain"].astype("string")
    else:
        s = df[key].astype("string")
    return pd.factorize(s)[0]  # -1 where missing


def add_graph_features(df, max_train_count=MAX_TRAIN_COUNT):
    """Causal ring features: for each row, how many OTHER cards earlier shared the same
    link value, and how many earlier transactions used it. Each row only sees earlier rows."""
    out = df.copy()
    n = len(out)
    uid = out.groupby(CARD_KEY, dropna=False, sort=False).ngroup().to_numpy()
    order = np.lexsort((out["TransactionID"].to_numpy(), out["TransactionDT"].to_numpy()))
    train_pos = np.zeros(n, dtype=bool)
    train_pos[order[: int(n * TRAIN_FRAC)]] = True

    best = np.full(n, np.nan)
    for key in GRAPH_KEYS:
        codes = _key_codes(out, key)
        counts = np.bincount(codes[train_pos & (codes >= 0)], minlength=max(codes.max() + 1, 1))
        valid = (codes >= 0) & (counts[np.where(codes >= 0, codes, 0)] <= max_train_count)
        rows = order[valid[order]]  # valid rows in time order
        d = pd.DataFrame({"k": codes[rows], "u": uid[rows]})
        first = ~d.duplicated(["k", "u"])  # first time this card is seen with this value
        others = first.groupby(d["k"]).cumsum().to_numpy() - 1  # distinct earlier cards, excluding own
        prev_txns = d.groupby("k").cumcount().to_numpy()
        c, t = np.full(n, np.nan), np.full(n, np.nan)
        c[rows], t[rows] = others, prev_txns
        out[f"graph_{key}_cards"], out[f"graph_{key}_txns"] = c, t
        best = np.fmax(best, c)
    out["graph_max_cards_shared"] = best
    return out