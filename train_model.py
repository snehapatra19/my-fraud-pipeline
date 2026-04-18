import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# load data
df = pd.read_csv("data/processed.csv")

X = df[["amount"]]
y = df["is_fraud"]

# train model
model = RandomForestClassifier()
model.fit(X, y)

# save model
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained")