import argparse
import time
import httpx
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=3000)
ap.add_argument("--url", default="http://127.0.0.1:8000")
a = ap.parse_args()

df = pd.read_parquet("data/train_merged.parquet").sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
df = df.iloc[int(len(df) * 0.85):].head(a.n)
events = [{k: v for k, v in r.items() if not pd.isna(v)} for r in df.to_dict("records")]

cl = httpx.Client(base_url=a.url, timeout=60)
print("health:", cl.get("/health").json())
client_ms, srv, alert_flags, labels, fails = [], [], [], [], 0
t_all = time.perf_counter()
for ev in events:
    t = time.perf_counter()
    r = cl.post("/score", json=ev)
    client_ms.append((time.perf_counter() - t) * 1000)
    if r.status_code != 200:
        fails += 1
        continue
    j = r.json()
    srv.append(j["latency_ms"])
    alert_flags.append(j["is_alert"])
    labels.append(ev.get("isFraud", 0))
wall = time.perf_counter() - t_all

c, s = np.array(client_ms[20:]), np.array(srv[20:])
al, lab = np.array(alert_flags), np.array(labels)
pct = lambda v: " ".join(f"p{q}={np.percentile(v, q):.1f}" for q in (50, 95, 99))
print(f"\nevents sent: {len(events)} | failures: {fails} | single-client throughput: {len(events) / wall:.1f} events/s")
print("client latency ms :", pct(c))
print("server latency ms :", pct(s))
sa = np.array(srv)
print("server ms, alerts (with SHAP) :", pct(sa[al]) if al.any() else "n/a")
print("server ms, non-alerts         :", pct(sa[~al]) if (~al).any() else "n/a")
print(f"alerts per 1000: {1000 * al.mean():.1f} | fraud in sample: {int(lab.sum())} | "
      f"fraud alerted: {int(((lab == 1) & al).sum())}")

before = cl.get("/health").json()["rows_scored"]
dups = [cl.post("/score", json=ev).json() for ev in events[:50]]
after = cl.get("/health").json()["rows_scored"]
print(f"idempotency: resent 50 events, all flagged duplicate={all(d['duplicate'] for d in dups)}, "
      f"rows before={before}, after={after}")