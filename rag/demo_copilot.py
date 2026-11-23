from rag.chunking import build_chunks
from rag.copilot import answer
from rag.retrieve import Index

index = Index(build_chunks("structure"), "BAAI/bge-small-en-v1.5")

tx = {"amount": 120.0, "product": "W", "card_network": "visa", "card_type": "debit",
      "txns_last_hour": 5, "txns_last_24h": 8, "prior_txns_on_card": 12, "purchaser_email": "gmail.com"}
reasons = [{"feature": "card_cnt_1h", "effect": "raises risk"},
           {"feature": "V258", "effect": "raises risk"},
           {"feature": "TransactionAmt", "effect": "raises risk"}]

runs = [
    ("transaction-driven alert", None),
    ("analyst question", "What should I do when evidence is weak?"),
    ("off-topic question", "What is the best pizza recipe?"),
]
for name, q in runs:
    out, ev = answer(index, tx, reasons, score=0.41, threshold=0.025, question=q)
    print(f"\n=== {name} | top rerank scores: {[round(e['score'], 1) for e in ev[:3]]}")
    print(out["status"], "|", out["likely_pattern"], "| confidence", out["confidence"])
    print(out["summary"])
    print("action:", out["recommended_action"])
    print("citations:", out["citations"])