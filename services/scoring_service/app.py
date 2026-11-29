import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from fastapi import Body, FastAPI, HTTPException

from ml.src.features import CARD_KEY
from services.scoring_service.online import OnlineVelocity, build_row

DB_PATH = os.getenv("FRAUDLENS_DB", "data/scored.db")
MODEL_VERSION = "xgb_velocity_v1"
S = SimpleNamespace()

SCHEMA = """CREATE TABLE IF NOT EXISTS scored_transactions (
    transaction_id INTEGER PRIMARY KEY, event_time INTEGER, amount REAL, score REAL,
    is_alert INTEGER, reasons TEXT, model_version TEXT, true_label INTEGER,
    scored_at TEXT DEFAULT CURRENT_TIMESTAMP)"""


def warm(vel):
    """Replay the history before the test period so card state matches training-time features."""
    cols = ["TransactionID", "TransactionDT", "TransactionAmt"] + CARD_KEY
    df = pd.read_parquet("data/train_merged.parquet", columns=cols)
    df = df.sort_values(["TransactionDT", "TransactionID"]).iloc[: int(len(df) * 0.85)]
    for rec in df.to_dict("records"):
        vel.update(rec)


@asynccontextmanager
async def lifespan(app):
    cfg = json.load(open("models/model_config.json"))
    S.feats, S.threshold = cfg["features"], cfg["threshold"]
    S.cat_maps = json.load(open("models/cat_maps.json"))
    S.mode = "model"
    try:
        S.model = xgb.XGBClassifier()
        S.model.load_model("models/xgb_velocity.json")
        S.explainer = shap.TreeExplainer(S.model)
    except Exception as e:  # graceful degradation to rules only
        print("MODEL LOAD FAILED, rules-only mode:", e)
        S.mode, S.threshold = "rules_only", 0.5
    S.vel = OnlineVelocity()
    if os.getenv("WARMUP", "1") == "1":
        t = time.time()
        warm(S.vel)
        print(f"warm-up done: {len(S.vel.state)} cards in {time.time() - t:.1f}s")
    os.makedirs(os.path.dirname(DB_PATH) or ".", exist_ok=True)
    S.db = sqlite3.connect(DB_PATH)
    S.db.execute("PRAGMA journal_mode=WAL")
    S.db.execute("PRAGMA synchronous=NORMAL")
    S.db.execute(SCHEMA)
    S.db.commit()
    yield
    S.db.close()


app = FastAPI(title="FraudLens scoring service", lifespan=lifespan)


def _reasons(x, k=5):
    sv = S.explainer.shap_values(x)[0]
    out = []
    for j in np.argsort(-np.abs(sv))[:k]:
        v = x.iloc[0, j]
        out.append({"feature": S.feats[j], "value": None if v != v else float(v),
                    "shap": round(float(sv[j]), 4),
                    "effect": "raises risk" if sv[j] > 0 else "lowers risk"})
    return out


@app.get("/health")
async def health():
    n = S.db.execute("SELECT COUNT(*) FROM scored_transactions").fetchone()[0]
    return {"status": "ok", "mode": S.mode, "threshold": S.threshold,
            "cards_tracked": len(S.vel.state), "rows_scored": n}


@app.get("/alerts")
async def alerts(limit: int = 20):
    rows = S.db.execute("SELECT transaction_id, amount, score, reasons FROM scored_transactions "
                        "WHERE is_alert=1 ORDER BY scored_at DESC, transaction_id DESC LIMIT ?",
                        (min(limit, 200),)).fetchall()
    return [{"transaction_id": r[0], "amount": r[1], "score": r[2], "reasons": json.loads(r[3])} for r in rows]


@app.post("/score")
async def score(ev: dict = Body(...)):
    t0 = time.perf_counter()
    for k in ("TransactionID", "TransactionDT", "TransactionAmt"):
        if k not in ev:
            raise HTTPException(422, f"missing field: {k}")
    try:
        tid = int(ev["TransactionID"])
        stored = S.db.execute("SELECT score, is_alert, reasons, model_version FROM scored_transactions "
                              "WHERE transaction_id=?", (tid,)).fetchone()
        if stored:  # idempotent: a replayed event returns the stored result and does not touch card state
            return {"transaction_id": tid, "score": stored[0], "is_alert": bool(stored[1]),
                    "reasons": json.loads(stored[2]), "model_version": stored[3], "duplicate": True,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
        vel = S.vel.features(ev)
        if S.mode == "model":
            x = pd.DataFrame([build_row(ev, vel, S.feats, S.cat_maps)], columns=S.feats)
            p = float(S.model.predict_proba(x)[0, 1])
        else:
            p = 0.9 if (vel["card_cnt_1h"] >= 3 or float(ev["TransactionAmt"]) >= 1000) else 0.0
        alert = p >= S.threshold
        reasons = _reasons(x) if alert and S.mode == "model" else []
        label = ev.get("isFraud")
        S.db.execute("INSERT INTO scored_transactions (transaction_id, event_time, amount, score, is_alert, "
                     "reasons, model_version, true_label) VALUES (?,?,?,?,?,?,?,?)",
                     (tid, int(ev["TransactionDT"]), float(ev["TransactionAmt"]), p, int(alert),
                      json.dumps(reasons), MODEL_VERSION if S.mode == "model" else "rules_only",
                      None if label is None else int(label)))
        S.db.commit()
        S.vel.update(ev)  # only after the result is safely stored
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"could not score event: {type(e).__name__}: {e}")
    return {"transaction_id": tid, "score": round(p, 5), "is_alert": alert, "reasons": reasons,
            "model_version": MODEL_VERSION if S.mode == "model" else "rules_only", "duplicate": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}