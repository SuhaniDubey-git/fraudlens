import json
import time
import numpy as np
import pandas as pd
from rag.chunking import build_chunks
from rag.retrieve import Index

MINI = "sentence-transformers/all-MiniLM-L6-v2"
BGE = "BAAI/bge-small-en-v1.5"
CONFIGS = [
    ("A", "fixed", 150, 30, MINI, "dense"),
    ("B", "fixed", 60, 15, MINI, "dense"),
    ("C", "structure", 0, 0, MINI, "dense"),
    ("D", "structure", 0, 0, MINI, "bm25"),
    ("E", "structure", 0, 0, MINI, "hybrid"),
    ("F", "structure", 0, 0, BGE, "dense"),
    ("G", "structure", 0, 0, BGE, "hybrid"),
]
gold = [json.loads(line) for line in open("rag/eval/gold.jsonl")]


def is_hit(q, c):
    if q["type"] == "doc":
        return c["doc_id"] == q["gold_doc"] and q["gold_phrase"] in c["text"].lower()
    return c["id"] in set(q["gold_ids"])


cache, rows = {}, []
for name, strat, size, ov, model, mode in CONFIGS:
    key = (strat, size, ov, model)
    if key not in cache:
        chunks = build_chunks(strat, size, ov) if strat == "fixed" else build_chunks("structure")
        cache[key] = Index(chunks, model)
    idx, res = cache[key], {"doc": [], "case": []}
    lat = []
    for q in gold:
        t = time.perf_counter()
        top = idx.search(q["query"], mode, 20)
        lat.append((time.perf_counter() - t) * 1000)
        rank = next((r + 1 for r, c in enumerate(top) if is_hit(q, c)), None)
        res[q["type"]].append((rank is not None and rank <= 5, 1 / rank if rank else 0.0))
    row = {"config": name, "chunking": f"{strat}{size or ''}", "model": model.split("/")[-1], "mode": mode}
    for t in ("doc", "case"):
        row[f"{t}_hit@5"] = round(float(np.mean([h for h, _ in res[t]])), 3)
        row[f"{t}_mrr"] = round(float(np.mean([m for _, m in res[t]])), 3)
    row["p95_ms"] = round(float(np.percentile(lat, 95)), 1)
    rows.append(row)
    print(row, flush=True)

pd.DataFrame(rows).to_csv("docs/rag_ablation.csv", index=False)
print()
print(pd.DataFrame(rows).to_string(index=False))