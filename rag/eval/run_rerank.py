import json
import time
import numpy as np
import pandas as pd
from rag.chunking import build_chunks
from rag.retrieve import Index
from rag.rerank import rerank

MINI = "sentence-transformers/all-MiniLM-L6-v2"
BGE = "BAAI/bge-small-en-v1.5"
gold = [json.loads(line) for line in open("rag/eval/gold.jsonl")]
chunks = build_chunks("structure")


def is_hit(q, c):
    if q["type"] == "doc":
        return c["doc_id"] == q["gold_doc"] and q["gold_phrase"] in c["text"].lower()
    return c["id"] in set(q["gold_ids"])


rows = []
for model, base, rr in ((MINI, "E", "H"), (BGE, "G", "I")):
    idx = Index(chunks, model)
    for name, use_rr in ((base, False), (rr, True)):
        res, lat = {"doc": [], "case": []}, []
        for q in gold:
            t = time.perf_counter()
            top = idx.search(q["query"], "hybrid", 20)
            if use_rr:
                top = rerank(q["query"], top, 20)
            lat.append((time.perf_counter() - t) * 1000)
            rank = next((r + 1 for r, c in enumerate(top) if is_hit(q, c)), None)
            res[q["type"]].append((rank is not None and rank <= 5, 1 / rank if rank else 0.0))
        row = {"config": name, "model": model.split("/")[-1], "reranker": use_rr}
        for t in ("doc", "case"):
            row[f"{t}_hit@5"] = round(float(np.mean([h for h, _ in res[t]])), 3)
            row[f"{t}_mrr"] = round(float(np.mean([m for _, m in res[t]])), 3)
        row["p95_ms"] = round(float(np.percentile(lat, 95)), 1)
        rows.append(row)
        print(row, flush=True)

pd.DataFrame(rows).to_csv("docs/rag_ablation_rerank.csv", index=False)
print()
print(pd.DataFrame(rows).to_string(index=False))