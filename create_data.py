import pandas as pd
import numpy as np

n = 1000

data = {
    "transaction_id": range(1, n+1),
    "amount": np.random.uniform(-100, 1000, n),
    "is_fraud": np.random.choice([0,1], size=n, p=[0.95, 0.05])
}

df = pd.DataFrame(data)
df.to_csv("data/raw.csv", index=False)

print("Data created")