import json
import os
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ml.src.data import load_sorted, make_splits


class Explainer:
    """Loads the saved model and returns score + top-k SHAP reasons per transaction."""

    def __init__(self, model_path="models/xgb_velocity.json",
                 feats_path="models/xgb_velocity_features.json"):
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)
        with open(feats_path) as f:
            self.feats = json.load(f)
        self.explainer = shap.TreeExplainer(self.model)

    def score(self, X):
        return self.model.predict_proba(X[self.feats])[:, 1]

    def top_reasons(self, X, k=5):
        X = X[self.feats]
        sv = self.explainer.shap_values(X)  # log-odds contributions
        results = []
        for i in range(len(X)):
            order = np.argsort(-np.abs(sv[i]))[:k]
            results.append([{
                "feature": self.feats[j],
                "value": None if pd.isna(X.iloc[i, j]) else float(X.iloc[i, j]),
                "shap": round(float(sv[i, j]), 4),
                "effect": "raises risk" if sv[i, j] > 0 else "lowers risk",
            } for j in order])
        return results


if __name__ == "__main__":
    os.makedirs("docs/images", exist_ok=True)
    d = make_splits(load_sorted(), "velocity")
    Xte, yte = d["test"]
    ex = Explainer()

    # Global importance on a random sample of the test set
    sample = Xte.sample(5000, random_state=0)[ex.feats]
    sv = ex.explainer.shap_values(sample)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=ex.feats).sort_values(ascending=False)
    imp.to_csv("docs/shap_global_importance.csv")
    print("Top 15 features by mean |SHAP|:")
    print(imp.head(15).round(4).to_string())

    plt.figure(figsize=(8, 6))
    imp.head(20)[::-1].plot.barh()
    plt.xlabel("mean |SHAP| (log-odds)")
    plt.title("Global feature importance (test sample)")
    plt.tight_layout()
    plt.savefig("docs/images/shap_global.png", dpi=150)

    # Local explanation: the highest-scored real fraud in the test set
    scores = ex.score(Xte)
    fraud_idx = np.where(yte.to_numpy() == 1)[0]
    best = fraud_idx[np.argmax(scores[fraud_idx])]
    row = Xte.iloc[[best]]
    print("\nExample fraud, score =", round(float(scores[best]), 4))
    for r in ex.top_reasons(row, k=5)[0]:
        print(r)
