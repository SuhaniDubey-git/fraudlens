from sentence_transformers import CrossEncoder

DEFAULT = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_ce = {}


def get_ce(name=DEFAULT):
    if name not in _ce:
        _ce[name] = CrossEncoder(name, device="cpu")
    return _ce[name]


def rerank(query, chunks, top_k=20, name=DEFAULT):
    """Re-score (query, chunk) pairs and return chunks best-first."""
    scores = get_ce(name).predict([(query, c["text"]) for c in chunks])
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    return [chunks[i] for i in order[:top_k]]