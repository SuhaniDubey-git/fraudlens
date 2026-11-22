import argparse
import json
import time
import pandas as pd
from confluent_kafka import Producer

ap = argparse.ArgumentParser()
ap.add_argument("--rate", type=float, default=20, help="events per second")
ap.add_argument("--limit", type=int, default=1000, help="number of events to send")
ap.add_argument("--topic", default="transactions")
a = ap.parse_args()

df = pd.read_parquet("data/train_merged.parquet")
df = df.sort_values(["TransactionDT", "TransactionID"]).reset_index(drop=True)
df = df.iloc[int(len(df) * 0.85):]  # held-out test period only

prod = Producer({"bootstrap.servers": "localhost:19092", "enable.idempotence": True})
to_json = lambda o: o.item() if hasattr(o, "item") else str(o)

sent, t0 = 0, time.time()
for rec in df.head(a.limit).to_dict("records"):
    rec = {k: v for k, v in rec.items() if not pd.isna(v)}  # drop nulls to keep messages small
    prod.produce(a.topic, key=str(rec["TransactionID"]), value=json.dumps(rec, default=to_json))
    prod.poll(0)
    sent += 1
    if sent % 100 == 0:
        print(f"sent {sent}", flush=True)
    time.sleep(1.0 / a.rate)
prod.flush()
print(f"done: {sent} events in {time.time() - t0:.1f}s")
