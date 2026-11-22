import json
import random
import pandas as pd
from ml.src.data import load_sorted
from ml.src.features import add_velocity_features

random.seed(0)
df = add_velocity_features(load_sorted())
df = df.iloc[: int(len(df) * 0.70)]  # training period only
fraud = df[df["isFraud"] == 1].sample(1000, random_state=0)

PATTERNS = {
    "rapid_velocity": "burst of transactions on the same card within minutes",
    "amount_spike": "amount far above the card's normal spending",
    "new_card_high_value": "first or second transaction on a card with a high value",
    "email_mismatch": "purchaser and recipient email domains do not match",
    "device_anomaly": "unusual or previously unseen device / browser",
    "other": "no single dominant signal; combination of weak signals",
}
ACTIONS = {
    "rapid_velocity": "Temporarily block the card and contact the cardholder.",
    "amount_spike": "Hold the transaction and request step-up verification.",
    "new_card_high_value": "Decline and flag the card for manual review.",
    "email_mismatch": "Request identity verification before releasing the order.",
    "device_anomaly": "Require re-authentication from a known device.",
    "other": "Escalate to a senior analyst for manual review.",
}


def classify(r):
    if r["card_cnt_1h"] >= 3:
        return "rapid_velocity"
    if pd.notna(r["card_amt_logz"]) and r["card_amt_logz"] > 2:
        return "amount_spike"
    if r["card_n_prev"] <= 1 and r["TransactionAmt"] > 150:
        return "new_card_high_value"
    if pd.notna(r.get("P_emaildomain")) and pd.notna(r.get("R_emaildomain")) \
            and r["P_emaildomain"] != r["R_emaildomain"]:
        return "email_mismatch"
    if pd.notna(r.get("DeviceType")) and r["DeviceType"] == "mobile" and pd.isna(r.get("DeviceInfo")):
        return "device_anomaly"
    return "other"


cases = []
for i, (_, r) in enumerate(fraud.iterrows()):
    p = classify(r)
    facts = {
        "amount": round(float(r["TransactionAmt"]), 2),
        "product": str(r["ProductCD"]),
        "card_type": str(r.get("card6")),
        "card_network": str(r.get("card4")),
        "purchaser_email": str(r.get("P_emaildomain")),
        "txns_last_hour": int(r["card_cnt_1h"]),
        "txns_last_24h": int(r["card_cnt_24h"]),
        "prior_txns_on_card": int(r["card_n_prev"]),
    }
    text = (
        f"Case C-{i:04d}. Confirmed fraud. Pattern: {p.replace('_', ' ')} ({PATTERNS[p]}). "
        f"A {facts['card_network']} {facts['card_type']} card was used for a "
        f"${facts['amount']} purchase (product code {facts['product']}). "
        f"The card had {facts['txns_last_hour']} other transactions in the previous hour, "
        f"{facts['txns_last_24h']} in the previous 24 hours, and {facts['prior_txns_on_card']} earlier "
        f"transactions in total. Purchaser email domain: {facts['purchaser_email']}. "
        f"Outcome: confirmed fraud. Action taken: {ACTIONS[p]}"
    )
    cases.append({"id": f"C-{i:04d}", "type": "case", "pattern": p, "text": text, "facts": facts,
                  "source": "synthetic-from-real-row"})

with open("rag/data/cases.jsonl", "w") as f:
    for c in cases:
        f.write(json.dumps(c) + "\n")
print(len(cases), "cases written")
print(pd.Series([c["pattern"] for c in cases]).value_counts().to_string())
print("\nExample:\n", cases[0]["text"])
