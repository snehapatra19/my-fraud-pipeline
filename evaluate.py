import pandas as pd
import pickle
from sklearn.metrics import accuracy_score

# load data
df = pd.read_csv("data/processed.csv")

X = df[["amount"]]
y = df["is_fraud"]

# load model
model = pickle.load(open("model.pkl", "rb"))

# predictions
preds = model.predict(X)

# evaluation
acc = accuracy_score(y, preds)

with open("metrics.txt", "w") as f:
    f.write(f"Accuracy: {acc}")

print("Model evaluated")