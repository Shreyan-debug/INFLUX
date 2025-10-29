# =========================================================
# File: evaluate_ndcg_advanced.py
# Description: Enhanced influencer ranking evaluation script
# Improvements inspired by Phase-3 PPT (attention weighting, RBP, stability)
# =========================================================

import numpy as np
import pandas as pd

# ---------- NDCG@K ----------
def ndcg_at_k(relevance, k, weights=None):
    """
    Compute Normalized Discounted Cumulative Gain at rank K.
    weights: optional array to simulate attention (higher weights for top relevance)
    """
    r = np.asarray(relevance, dtype=float)[:k]
    if r.size == 0:
        return 0.0

    if weights is None:
        weights = np.ones_like(r)
    else:
        weights = np.asarray(weights[:k])

    # DCG calculation
    dcg = np.sum(weights * (2**r - 1) / np.log2(np.arange(2, r.size + 2)))
    ideal = np.sum((2**np.sort(r)[::-1] - 1) / np.log2(np.arange(2, r.size + 2)))

    return dcg / ideal if ideal > 0 else 0.0


# ---------- Rank-Biased Precision ----------
def rbp(relevance, p=0.95):
    """
    Compute Rank-Biased Precision (RBP)
    relevance: array of true relevance scores (normalized 0–1)
    p: persistence parameter (default=0.95)
    """
    r = np.asarray(relevance, dtype=float)
    weights = (1 - p) * (p ** np.arange(len(r)))
    return np.sum(weights * r)


# ---------- Evaluate Metrics ----------
def evaluate_metrics(df, k_list=[50, 100, 250], p=0.95):
    """
    Evaluate NDCG, Weighted NDCG, RBP, and Stability metrics.
    df: DataFrame with columns ['InfluenceScore', 'TrueEngagement']
    """
    id_col = "Username" if "Username" in df.columns else "InfluencerID"
    df_sorted = df.sort_values(by="InfluenceScore", ascending=False)
    relevance = df_sorted["TrueEngagement"].values

    # Simulated attention weights (like multi-head attention)
    attn_weights = np.linspace(1.5, 1.0, num=len(relevance))

    results = {}
    for k in k_list:
        results[f"NDCG@{k}"] = ndcg_at_k(relevance, k)
        results[f"WeightedNDCG@{k}"] = ndcg_at_k(relevance, k, weights=attn_weights)

    # RBP metric (captures engagement-based rank quality)
    results["RBP"] = rbp(relevance / np.max(relevance), p)

    # Stability metric (similar to Bi-GRU consistency)
    reverse_relevance = relevance[::-1]
    results["NDCG_Stability"] = 1 - abs(
        ndcg_at_k(relevance, k_list[-1]) - ndcg_at_k(reverse_relevance, k_list[-1])
    )

    return results, df_sorted, id_col


# ---------- Main ----------
if __name__ == "__main__":
    # Load influencer ranking results
    df = pd.read_csv("influencer_rank_model.csv")

    # Define evaluation cutoffs
    k_values = [ 50,100,250 ]

    # Run evaluation
    results, df_sorted, id_col = evaluate_metrics(df, k_values)

    # Print results
    print("✅ Enhanced Ranking Evaluation Metrics:\n")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    print("\nTop 10 influencers by predicted score:")
    top_df = df_sorted.head(10)
    print(top_df[[id_col, "InfluenceScore", "TrueEngagement"]])

    # Save results to CSV
    pd.DataFrame([results]).to_csv("evaluation_metrics_enhanced.csv", index=False)
    print("\n📁 Results saved to evaluation_metrics_enhanced.csv")
