from rag.chunking import build_chunks
from rag.retrieve import Index

idx = Index(build_chunks("structure"))
for q in ["What does card_cnt_1h mean?",
          "What should I do when evidence is weak?",
          "Visa credit card, large amount, product C"]:
    print("\nQ:", q)
    for mode in ("dense", "bm25", "hybrid"):
        print(f"  {mode:7s}", [c["id"] for c in idx.search(q, mode, 3)])
