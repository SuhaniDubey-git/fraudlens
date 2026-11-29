import math
from collections import deque
import numpy as np
from ml.src.features import CARD_KEY

DAY = 86400
NAN = float("nan")


def _norm(v):
    """Missing values (None, NaN, junk) become None so they form one group, as in the offline groupby."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


class OnlineVelocity:
    """Per-card state. features() is read-only; call update() only after the event is stored."""

    def __init__(self):
        self.state = {}

    @staticmethod
    def _key(ev):
        return tuple(_norm(ev.get(k)) for k in CARD_KEY)

    def features(self, ev):
        t = int(ev["TransactionDT"])
        la = math.log1p(float(ev["TransactionAmt"]))
        st = self.state.get(self._key(ev))
        if st is None:
            return {"card_n_prev": 0.0, "card_time_since_last": NAN, "card_cnt_1m": 0.0,
                    "card_cnt_1h": 0.0, "card_cnt_24h": 0.0, "card_amt_logz": NAN}
        n = st["n"]
        c1m = c1h = c24h = 0
        for x in st["recent"]:
            d = t - x
            if d <= 60:
                c1m += 1
            if d <= 3600:
                c1h += 1
            if d <= DAY:
                c24h += 1
        z = NAN
        if n >= 2:
            mean = st["s1"] / n
            std = math.sqrt(max(st["s2"] / n - mean * mean, 0.0))
            if std > 1e-3:
                z = (la - mean) / std
        return {"card_n_prev": float(n), "card_time_since_last": float(t - st["last"]),
                "card_cnt_1m": float(c1m), "card_cnt_1h": float(c1h), "card_cnt_24h": float(c24h),
                "card_amt_logz": z}

    def update(self, ev):
        t = int(ev["TransactionDT"])
        la = math.log1p(float(ev["TransactionAmt"]))
        st = self.state.setdefault(self._key(ev), {"n": 0, "last": None, "s1": 0.0, "s2": 0.0,
                                                   "recent": deque()})
        st["n"] += 1
        st["last"] = t
        st["s1"] += la
        st["s2"] += la * la
        st["recent"].append(t)
        while st["recent"] and st["recent"][0] < t - DAY:
            st["recent"].popleft()


def _num(v):
    if v is None or v != v:
        return NAN
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


def build_row(ev, vel, feats, cat_maps):
    """One model input row in the trained feature order. Unseen or missing categories map to -1, as in training."""
    row = []
    for f in feats:
        if f in vel:
            row.append(vel[f])
        elif f in cat_maps:
            v = ev.get(f)
            row.append(-1.0 if v is None or v != v else float(cat_maps[f].get(str(v), -1)))
        else:
            row.append(_num(ev.get(f)))
    return np.asarray(row, dtype=np.float64)