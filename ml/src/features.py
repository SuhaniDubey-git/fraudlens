import numpy as np
import pandas as pd

CARD_KEY = ["card1", "card2", "card3", "card5", "addr1"]
VELOCITY_FEATURES = [
    "card_n_prev", "card_time_since_last",
    "card_cnt_1m", "card_cnt_1h", "card_cnt_24h", "card_amt_logz",
]
_BIG = 10**10


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Causal per-card features: each row only sees strictly earlier rows of the same card."""
    out = df.copy()
    n = len(out)
    uid = out.groupby(CARD_KEY, dropna=False, sort=False).ngroup().to_numpy().astype(np.int64)
    t = out["TransactionDT"].to_numpy().astype(np.int64)
    la = np.log1p(out["TransactionAmt"].to_numpy(dtype=float))

    order = np.lexsort((out["TransactionID"].to_numpy(), t, uid))
    u, ts, la = uid[order], t[order], la[order]
    idx = np.arange(n)

    start = np.searchsorted(u, u, side="left")      # first row of each card's group
    n_prev = idx - start                            # earlier transactions of this card
    prev_ts = np.concatenate(([0], ts[:-1]))
    since = np.where(n_prev > 0, ts - prev_ts, np.nan)

    key = u * _BIG + ts                             # sorted by (card, time)
    counts = {}
    for name, w in (("1m", 60), ("1h", 3600), ("24h", 86400)):
        left = np.searchsorted(key, key - w, side="left")
        counts[name] = idx - left                   # earlier txns of this card within window

    # amount z-score vs the card's own past (on log amount for numerical stability)
    c1 = np.cumsum(la) - la
    c2 = np.cumsum(la ** 2) - la ** 2
    s1 = c1 - c1[start]
    s2 = c2 - c2[start]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / n_prev
        var = s2 / n_prev - mean ** 2
        std = np.sqrt(np.clip(var, 0, None))
        z = (la - mean) / std
    z = np.where((n_prev >= 2) & (std > 1e-3), z, np.nan)

    def back(x):
        r = np.empty(n, dtype=float)
        r[order] = x
        return r

    out["card_n_prev"] = back(n_prev)
    out["card_time_since_last"] = back(since)
    out["card_cnt_1m"] = back(counts["1m"])
    out["card_cnt_1h"] = back(counts["1h"])
    out["card_cnt_24h"] = back(counts["24h"])
    out["card_amt_logz"] = back(z)
    return out
