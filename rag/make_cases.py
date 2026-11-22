import json
import pandas as pd
from ml.src.data import load_sorted
from ml.src.features import add_velocity_features

df = add_velocity_features(load_sorted())
train = df.iloc[: int(len(df) * 0.70)]  # training period only
base = train["isFraud"].mean()

# Data-derived risk groups (training period only)
prod = train.groupby("ProductCD")["isFraud"].agg(["mean", "size"])
RISKY_PRODUCTS = set(prod[(prod["mean"] > 1.5 * base) & (prod["size"] >= 500)].index)
em = train.groupby("P_emaildomain")["isFraud"].agg(["mean", "size"])
RISKY_EMAILS = set(em[(em["mean"] > 3 * base) & (em["size"] >= 200)].index)
BIG_AMT = float(train["TransactionAmt"].quantile(0.95))
print("risky products:", RISKY_PRODUCTS, "| risky emails:", RISKY_EMAILS, "| 95th pct amount:", round(BIG_AMT, 2))

PATTERNS = {
    "rapid_velocity": "burst of transactions on the same card within minutes",
    "amount_spike": "amount far above the card's normal spending",
    "new_card_high_value": "first or second transaction on a card with a high value",
    "email_mismatch": "purchaser and recipient email domains do not match",
    "device_anomaly": "mobile device with no recognisable device information",
    "large_amount": "amount in the top 5% of all transactions in the training period",
    "risky_product": "product category with an elevated fraud rate in the training period",
    "risky_email": "purchaser email domain with an elevated fraud rate in the training period",
    "other": "no single dominant signal; combination of weak signals",
}
ACTIONS = {
    "rapid_velocity": "Temporarily block the card and contact the cardholder.",
    "amount_spike": "Hold the transaction and request step-up verification.",
    "new_card_high_value": "Decline and flag the card for manual review.",
    "email_mismatch": "Request identity verification before releasing the order.",
    "device_anomaly": "Require re-authentication from a known device.",
    "large_amount": "Hold the transaction and verify with the cardholder.",
    "risky_product": "Apply enhanced checks for this product category.",
    "risky_email": "Request identity verification for this email domain.",
    "other": "Escalate to a senior analyst for manual review.",
}
s = lambda v: "unknown" if pd.isna(v) else str(v)


def classify(r):
    if r["card_cnt_1h"] >= 3:
        return "rapid_velocity"
    if pd.notna(r["card_amt_logz"]) and r["card_amt_logz"] > 2:
        return "amount_spike"
    if r["card_n_prev"] <= 1 and r["TransactionAmt"] > 150:
        return "new_card_high_value"
    if pd.notna(r["P_emaildomain"]) and pd.notna(r["R_emaildomain"]) and r["P_emaildomain"] != r["R_emaildomain"]:
        return "email_mismatch"
    if r["DeviceType"] == "mobile" and pd.isna(r["DeviceInfo"]):
        return "device_anomaly"
    if r["TransactionAmt"] >= BIG_AMT:
        return "large_amount"
    if r["P_emaildomain"] in RISKY_EMAILS:
        return "risky_email"
    if r["ProductCD"] in RISKY_PRODUCTS:
        return "risky_product"
    return "other"


fraud = train[train["isFraud"] == 1].sample(1000, random_state=0)
cases = []
for i, (_, r) in enumerate(fraud.iterrows()):
    p = classify(r)
    facts = {
        "amount": round(float(r["TransactionAmt"]), 2), "product": s(r["ProductCD"]),
        "card_type": s(r["card6"]), "card_network": s(r["card4"]),
        "purchaser_email": s(r["P_emaildomain"]), "txns_last_hour": int(r["card_cnt_1h"]),
        "txns_last_24h": int(r["card_cnt_24h"]), "prior_txns_on_card": int(r["card_n_prev"]),
    }
    text = (
        f"Case C-{i:04d}. Confirmed fraud. Pattern: {p.replace('_', ' ')} ({PATTERNS[p]}). "
        f"A {facts['card_network']} {facts['card_type']} card was used for a "
        f"${facts['amount']:,.2f} purchase (product code {facts['product']}). "
        f"The card had {facts['txns_last_hour']} other transactions in the previous hour, "
        f"{facts['txns_last_24h']} in the previous 24 hours, and {facts['prior_txns_on_card']} earlier "
        f"transactions in total. Purchaser email domain: {facts['purchaser_email']}. "
        f"Outcome: confirmed fraud. Action taken: {ACTIONS[p]}"
    )
    cases.append({"id": f"C-{i:04d}", "type": "case", "pattern": p, "text": text,
                  "facts": facts, "source": "synthetic-from-real-row"})

with open("rag/data/cases.jsonl", "w") as f:
    for c in cases:
        f.write(json.dumps(c) + "\n")
print(len(cases), "cases written")
print(pd.Series([c["pattern"] for c in cases]).value_counts().to_string())
print("\nExample:\n", cases[0]["text"])
