import pandas as pd

df = pd.read_csv("data/raw.csv")

# simple processing
df["amount"] = df["amount"].abs()

df.to_csv("data/processed.csv", index=False)

print("Data processed")