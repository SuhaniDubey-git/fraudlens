import pandas as pd

tx = pd.read_csv("data/train_transaction.csv")
idn = pd.read_csv("data/train_identity.csv")
df = tx.merge(idn, on="TransactionID", how="left")
df.to_parquet("data/train_merged.parquet", index=False)

print("shape:", df.shape)
print("fraud rate:", df["isFraud"].mean())
print(df["TransactionDT"].describe())
