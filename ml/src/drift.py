import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import xgboost as xgb
from ml.src.data import load_sorted, make_splits

PSI_MODERATE, PSI_MAJOR = 0.10, 0.25
WINDOWS = 5  # equal-size time windows after the training period


def psi(expected, actual, bins=10):
    """PSI with bin edges taken from the training (expected) data. NaN gets its own bin."""
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    e_nan, a_nan = np.isnan(e).mean(), np.isnan(a).mean()
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    if len(e) == 0 or len(a) == 0:
        return 0.0 if e_nan == a_nan else np.nan
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([e.min() - 1, e.max() + 1])
    edges[0], edges[-1] = -np.inf, np.inf
    ep = np.histogram(e, edges)[0] / len(e) * (1 - e_nan)
    ap = np.histogram(a, edges)[0] / len(a) * (1 - a_nan)
    ep, ap = np.append(ep, e_nan), np.append(ap, a_nan)
    ep, ap = np.clip(ep, 1e-4, None), np.clip(ap, 1e-4, None)
    return float(np.sum((ap - ep) * np.log(ap / ep)))


def flag(p):
    return "major" if p >= PSI_MAJOR else "moderate" if p >= PSI_MODERATE else "stable"


if __name__ == "__main__":
    d = make_splits(load_sorted(), "velocity")
    Xtr = d["train"][0]
    later = pd.concat([d["val"][0], d["test"][0]])
    model = xgb.XGBClassifier()
    model.load_model("models/xgb_velocity.json")
    with open("models/xgb_velocity_features.json") as f:
        feats = json.load(f)

    imp = pd.read_csv("docs/shap_global_importance.csv", index_col=0).iloc[:, 0]
    top = [f for f in imp.index[:15] if f in Xtr.columns]

    ptr = model.predict_proba(Xtr[feats])[:, 1]
    chunks = np.array_split(np.arange(len(later)), WINDOWS)
    rows = []
    for w, idx in enumerate(chunks, 1):
        win = later.iloc[idx]
        score_psi = psi(ptr, model.predict_proba(win[feats])[:, 1])
        fp = {f: psi(Xtr[f], win[f]) for f in top}
        ks = {f: ks_2samp(Xtr[f].dropna(), win[f].dropna()).statistic for f in top}
        n_major = sum(v >= PSI_MAJOR for v in fp.values())
        worst = max(fp, key=lambda k: -1 if np.isnan(fp[k]) else fp[k])
        rows.append({"window": w, "n_rows": len(win), "score_psi": round(score_psi, 3),
                     "score_status": flag(score_psi), "top_feats_major_psi": n_major,
                     "worst_feature": worst, "worst_psi": round(fp[worst], 3),
                     "worst_ks": round(ks[worst], 3),
                     "retrain_flag": bool(score_psi >= PSI_MAJOR or n_major >= 3)})
    out = pd.DataFrame(rows)
    out.to_csv("docs/drift_report.csv", index=False)
    print(out.to_string(index=False))