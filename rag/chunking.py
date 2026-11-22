import json
import re
from pathlib import Path

DATA = Path("rag/data")


def load_cases():
    with open(DATA / "cases.jsonl") as f:
        return [json.loads(line) for line in f]


def load_docs():
    return {p.stem: p.read_text(encoding="utf-8") for p in sorted((DATA / "docs").glob("*.md"))}


def fixed_chunks(text, doc_id, size=150, overlap=30):
    words = text.split()
    out, start, k = [], 0, 0
    while start < len(words):
        out.append({"id": f"{doc_id}#f{k}", "doc_id": doc_id, "text": " ".join(words[start:start + size])})
        k += 1
        if start + size >= len(words):
            break
        start += size - overlap
    return out


def structure_chunks(text, doc_id):
    """Split a markdown doc into one chunk per ## / ### section, keeping the heading."""
    parts = re.split(r"(?m)^(?=#{2,3} )", text)
    out = []
    for k, p in enumerate(x.strip() for x in parts):
        if p and not p.startswith("# "):
            title = p.splitlines()[0].lstrip("# ").strip()
            out.append({"id": f"{doc_id}#s{k}", "doc_id": doc_id, "title": title, "text": p})
    return out


def build_chunks(strategy="structure", size=150, overlap=30):
    chunks = []
    cases, docs = load_cases(), load_docs()
    if strategy == "structure":
        for c in cases:
            chunks.append({"id": c["id"], "doc_id": c["id"], "text": c["text"]})
        for name, text in docs.items():
            chunks += structure_chunks(text, name)
    else:
        for c in cases:
            chunks.append({"id": c["id"], "doc_id": c["id"], "text": c["text"]})  # a case is already short
        for name, text in docs.items():
            chunks += fixed_chunks(text, name, size, overlap)
    return chunks


if __name__ == "__main__":
    for strat, size in (("structure", 0), ("fixed", 150), ("fixed", 60)):
        ch = build_chunks(strat, size or 150, 30 if size else 0) if size == 0 or size == 150 else build_chunks(strat, size, 15)
        docs_only = [c for c in ch if not c["id"].startswith("C-")]
        print(f"{strat:9s} size={size or '-':>3}: {len(ch)} chunks total, {len(docs_only)} from docs")
