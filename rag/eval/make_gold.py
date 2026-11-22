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
        groups[(c["pattern"], f["card_network"], f["card_type"])].append(c["id"])
picked = sorted(((k, v) for k, v in groups.items() if len(v) >= 2), key=lambda kv: (-len(kv[1]), kv[0]))[:24]
for i, ((pat, net, typ), ids) in enumerate(picked):
    gold.append({"qid": f"C{i:02d}", "type": "case",
                 "query": f"{net} {typ} card, {DESC[pat]}", "gold_ids": ids})

with open("rag/eval/gold.jsonl", "w") as fh:
    for g in gold:
        fh.write(json.dumps(g) + "\n")
print(sum(g["type"] == "doc" for g in gold), "doc questions,", sum(g["type"] == "case" for g in gold), "case questions")
print("sample case queries:", [g["query"] for g in gold if g["type"] == "case"][:3])