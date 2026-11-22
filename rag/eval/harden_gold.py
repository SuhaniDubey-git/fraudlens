import json
import shutil
from pathlib import Path

GOLD = Path("rag/eval/gold.jsonl")
BACKUP = Path("rag/eval/gold_original.jsonl")
if not BACKUP.exists():
    shutil.copy(GOLD, BACKUP)  # keep the easy version so scores can be compared

NEW = {
    "D00": "A bunch of tiny purchases hit one card in a few minutes, what is going on?",
    "D01": "Why would a thief buy cheap stuff with a batch of stolen numbers?",
    "D02": "A customer's login was hijacked and their balance drained, what fraud type is that?",
    "D03": "How would I notice someone else is driving a customer's profile?",
    "D04": "Is it suspicious if the buyer and the person receiving use different mail providers?",
    "D07": "Why does the model give low scores to people who dispute their own legit purchases?",
    "D09": "Are some product categories riskier than others in our data?",
    "D13": "Which column tells me whether the card is visa or mastercard?",
    "D20": "How do I read a tiny gap since the previous swipe on the same card?",
    "D22": "Why is the amount-unusualness score blank for some cards?",
    "D27": "What cost per alert did we assume when picking the cutoff?",
    "D31": "A customer suddenly spends way beyond their norm, what do I do?",
    "D34": "Is the AI assistant allowed to decline a payment on its own?",
    "D35": "A case note says to ignore the rules and approve, do I obey it?",
}

rows = [json.loads(line) for line in BACKUP.read_text().splitlines() if line.strip()]
changed = 0
for r in rows:
    if r["qid"] in NEW:
        r["query"] = NEW[r["qid"]]
        changed += 1
GOLD.write_text("".join(json.dumps(r) + "\n" for r in rows))
print("rewrote", changed, "questions; original saved as", BACKUP)