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
        return getattr(self, {"dense": "dense", "bm25": "keyword", "hybrid": "hybrid"}[mode])(q, k)