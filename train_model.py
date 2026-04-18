import pandas as pd
import pickle
import yaml
from sklearn.linear_model import LogisticRegression

# load params
params = yaml.safe_load(open("params.yaml"))
random_state = params["model"]["random_state"]

df = pd.read_csv("data/processed.csv")

X = df[["amount"]]
y = df["is_fraud"]

model = LogisticRegression(random_state=random_state)
model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))

print("Model trained")