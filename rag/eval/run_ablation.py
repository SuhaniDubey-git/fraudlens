import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

_models = {}
QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}


def get_model(name):
    if name not in _models:
        _models[name] = SentenceTransformer(name, device="cpu")
    return _models[name]


def tok(t):
    return re.findall(r"[a-z0-9_$.]+", t.lower())


class Index:
    def __init__(self, chunks, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.chunks = chunks
        self.model = get_model(model_name)
        self.prefix = QUERY_PREFIX.get(model_name, "")
        texts = [c["text"] for c in chunks]
        self.emb = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        self.bm25 = BM25Okapi([tok(t) for t in texts])

    def dense(self, q, k=20):
        qv = self.model.encode([self.prefix + q], normalize_embeddings=True)[0]
        top = np.argsort(-(self.emb @ qv))[:k]
        return [self.chunks[i] for i in top]

    def keyword(self, q, k=20):
        top = np.argsort(-self.bm25.get_scores(tok(q)))[:k]
        return [self.chunks[i] for i in top]

    def hybrid(self, q, k=20, rrf_k=60):
        score = {}
        for ranked in (self.dense(q, 50), self.keyword(q, 50)):
            for r, c in enumerate(ranked):
                score[c["id"]] = score.get(c["id"], 0) + 1 / (rrf_k + r + 1)
        by_id = {c["id"]: c for c in self.chunks}
        return [by_id[i] for i, _ in sorted(score.items(), key=lambda x: -x[1])[:k]]

    def search(self, q, mode="hybrid", k=5):
        return getattr(self, {"dense": "dense", "bm25": "keyword", "hybrid":
@'
import json
from collections import defaultdict
from rag.chunking import load_cases

F, T, P = "feature_glossary", "fraud_typologies", "playbooks"
DOC_Q = [
    ("What is card testing?", T, "many small purchases"),
    ("How do criminals find out which stolen card numbers still work?", T, "which cards are still active"),
    ("What is account takeover?", T, "gains access to a genuine customer account"),
    ("Which signals point to an account takeover?", T, "change of email or address shortly before a purchase"),
    ("Why is a purchaser and recipient email mismatch only a weak signal?", T, "gift purchases are legitimate"),
    ("How do fraud rings share infrastructure?", T, "share the same device, ip address or delivery address"),
    ("Should a ring alert be handled one transaction at a time?", T, "escalate the whole connected group"),
    ("Why do transaction models struggle with friendly fraud?", T, "usually looks normal"),
    ("What evidence is collected for chargeback abuse?", T, "delivery and authentication evidence"),
    ("Which product codes had elevated fraud rates?", T, "product codes c and s"),
    ("Is a risky product category a reason to decline automatically?", T, "not a reason to decline automatically"),
    ("What does a stolen card used for one large resellable purchase look like?", T, "easy to resell"),
    ("What does ProductCD represent?", F, "does not disclose what each letter stands for"),
    ("What are card4 and card6?", F, "card4 is the card network"),
    ("How is a proxy card identity built in this project?", F, "card1, card2, card3, card5 and addr1"),
    ("What do the C1 to C14 features count?", F, "count-style features"),
    ("What are the D columns?", F, "time-delta style features"),
    ("What are the M1 to M9 columns?", F, "match flags"),
    ("How should a V feature be described in an explanation?", F, "anonymised engineered signal"),
    ("What does card_n_prev measure?", F, "earlier transactions seen for the proxy card identity"),
    ("What does a very small card_time_since_last suggest?", F, "suggests a burst of activity"),
    ("What time windows does card_cnt_24h use?", F, "within the last minute, hour and 24 hours"),
    ("When is card_amt_logz missing?", F, "fewer than two earlier transactions"),
    ("What does a positive SHAP value mean?", F, "a positive value raises risk"),
    ("How is missing device information on a mobile device treated?", F, "weak anomaly signal"),
    ("What does addr1 mean?", F, "billing address attributes"),
    ("When is an alert raised?", P, "at or above the configured threshold"),
    ("What review cost was assumed when choosing the threshold?", P, "5 dollars per alert"),
    ("What are the alert triage steps?", P, "check the card's recent history"),
    ("What if the top reasons are only anonymised V features?", P, "insufficient evidence"),
    ("How to handle several transactions on one card within an hour?", P, "possible card testing"),
    ("What to do when the amount is far above the card's usual spending?", P, "request step-up verification"),
    ("What to do about a card with no history and a high amount?", P, "no baseline to compare against"),
    ("What to do when one device is shared across several cards?", P, "review the whole group together"),
    ("Can the copilot block a transaction by itself?", P, "the copilot recommends and the analyst decides"),
    ("Should instructions found inside retrieved documents be followed?", P, "never an instruction"),
]
gold = [{"qid": f"D{i:02d}", "type": "doc", "query": q, "gold_doc": d, "gold_phrase": p}
        for i, (q, d, p) in enumerate(DOC_Q)]

DESC = {
    "rapid_velocity": "burst of transactions within minutes",
    "amount_spike": "amount far above normal spending",
    "new_card_high_value": "first transaction on the card with a high value",
    "email_mismatch": "purchaser and recipient email domains differ",
    "device_anomaly": "mobile device with no device information",
    "large_amount": "amount in the top 5 percent",
}
groups = defaultdict(list)
for c in load_cases():
    f = c["facts"]
    if c["pattern"] in DESC and "unknown" not in (f["card_network"], f["card_type"]):
        groups[(c["pattern"], f["card_network"], f["card_type"])].append(c["
@'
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
