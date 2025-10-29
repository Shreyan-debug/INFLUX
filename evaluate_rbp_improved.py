import numpy as np
import pandas as pd

def rbp_at_k(r, k=50, p=0.95):
    r = np.asarray(r, dtype=float)[:k]
    weights = (1 - p) * p ** np.arange(len(r))
    return np.sum(r * weights)

# Load existing file
df = pd.read_csv("ranked_influencers.csv")

# Sort descending by InfluenceScore
df = df.sort_values(by="InfluenceScore", ascending=False)

# Use TrueEngagement as relevance
engagement = df["TrueEngagement"].values

# Evaluate RBP@50 with p=0.95
k = 50
p = 0.95
rbp = rbp_at_k(engagement, k=k, p=p)

print(f"✅ RBP@{k} (p={p}): {rbp:.4f}")
