# evaluate_ndcg.py
import pandas as pd
import numpy as np

def ndcg_at_k(y_true, y_score, k=50):
    """
    Compute Normalized Discounted Cumulative Gain at rank k.
    """
    # Order by predicted scores (highest first)
    order = np.argsort(y_score)[::-1]
    y_true_sorted = np.take(y_true, order[:k])

    # Discounted cumulative gain
    gains = (2 ** y_true_sorted - 1) / np.log2(np.arange(2, k + 2))
    dcg = np.sum(gains)

    # Ideal DCG (sort by true engagement)
    ideal_order = np.argsort(y_true)[::-1]
    ideal_sorted = np.take(y_true, ideal_order[:k])
    ideal_gains = (2 ** ideal_sorted - 1) / np.log2(np.arange(2, k + 2))
    idcg = np.sum(ideal_gains)

    return float(dcg / idcg) if idcg > 0 else 0.0

if __name__ == "__main__":
    # Load influencer rankings
    df = pd.read_csv("influencer_rank_model.csv")
    df = df[df["TrueEngagement"] > 0.0]  # Filter out zero engagement

    y_true = df["TrueEngagement"].values
    y_score = df["InfluenceScore"].values

    k = 50
    ndcg = ndcg_at_k(y_true, y_score, k)
    print(f"✅ NDCG@{k}: {ndcg:.4f}")
