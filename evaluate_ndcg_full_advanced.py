"""
==============================================================
File: evaluate_ndcg_full_advanced.py
Description:
Comprehensive Influencer Evaluation and Model with:
- NDCG, Weighted NDCG, RBP, Stability Metrics
- Bi-GRU for Temporal Modeling
- Multi-Head Attention for Focused Feature Learning
- Graph Attention Network (GAT) for Relational Influence
==============================================================
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# 1️⃣ EVALUATION METRICS
# ============================================================

def ndcg_at_k(relevance, k, weights=None):
    r = np.asarray(relevance, dtype=float)[:k]
    if r.size == 0:
        return 0.0
    if weights is None:
        weights = np.ones_like(r)
    else:
        weights = np.asarray(weights[:k])
    dcg = np.sum(weights * (2**r - 1) / np.log2(np.arange(2, r.size + 2)))
    ideal = np.sum((2**np.sort(r)[::-1] - 1) / np.log2(np.arange(2, r.size + 2)))
    return dcg / ideal if ideal > 0 else 0.0


def rbp(relevance, p=0.95):
    r = np.asarray(relevance, dtype=float)
    weights = (1 - p) * (p ** np.arange(len(r)))
    return np.sum(weights * r)


def evaluate_metrics(df, k_list=[50, 100, 250], p=0.95):
    id_col = "Username" if "Username" in df.columns else "InfluencerID"
    df_sorted = df.sort_values(by="InfluenceScore", ascending=False)
    relevance = df_sorted["TrueEngagement"].values
    attn_weights = np.linspace(1.5, 1.0, num=len(relevance))

    results = {}
    for k in k_list:
        results[f"NDCG@{k}"] = ndcg_at_k(relevance, k)
        results[f"WeightedNDCG@{k}"] = ndcg_at_k(relevance, k, weights=attn_weights)
    

    reverse_relevance = relevance[::-1]
    results["NDCG_Stability"] = 1 - abs(
        ndcg_at_k(relevance, k_list[-1]) - ndcg_at_k(reverse_relevance, k_list[-1])
    )
    return results, df_sorted, id_col


# ============================================================
# 2️⃣ MODEL COMPONENTS (Bi-GRU + Multi-Head Attention + GAT)
# ============================================================

# ----- BiGRU Temporal Encoder -----
class BiGRUEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.bigru = nn.GRU(input_dim, hidden_dim, batch_first=True, bidirectional=True)

    def forward(self, x):
        # x: [batch, seq_len, input_dim]
        out, _ = self.bigru(x)
        return out.mean(dim=1)  # Average temporal embeddings


# ----- Multi-Head Self Attention -----
class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)

    def forward(self, x):
        attn_output, _ = self.attn(x, x, x)
        return attn_output.mean(dim=1)


# ----- Simple Graph Attention Layer -----
class SimpleGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        self.attn_fc = nn.Linear(2 * out_dim, 1)

    def forward(self, x, edge_index):
        h = self.fc(x)
        N = h.size(0)
        out = torch.zeros_like(h)

        for src, dst in edge_index.t():
            e = torch.cat([h[src], h[dst]], dim=0)
            alpha = F.leaky_relu(self.attn_fc(e))
            out[dst] += alpha * h[src]

        return F.elu(out)


# ----- Combined Model -----
class InfluenceRankerAdvanced(nn.Module):
    def __init__(self, input_dim=32, hidden_dim=64, attn_heads=4):
        super().__init__()
        self.temporal_encoder = BiGRUEncoder(input_dim, hidden_dim)
        self.attn = MultiHeadAttentionBlock(hidden_dim * 2, attn_heads)
        self.gat = SimpleGATLayer(hidden_dim * 2, hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq, edge_index):
        temporal_out = self.temporal_encoder(x_seq)
        attn_out = self.attn(temporal_out.unsqueeze(1))
        gat_out = self.gat(attn_out, edge_index)
        score = self.out(gat_out)
        return score.squeeze()


# ============================================================
# 3️⃣ MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    # Load influencer ranking results
    df = pd.read_csv("influencer_rank_model.csv")

    # Evaluate metrics
    k_values = [50, 100, 250]
    results, df_sorted, id_col = evaluate_metrics(df, k_values)

    # Print results
    print("✅ Comprehensive Ranking Evaluation:\n")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    print("\nTop 10 influencers by predicted score:")
    print(df_sorted.head(10)[[id_col, "InfluenceScore", "TrueEngagement"]])

    # Save results
    pd.DataFrame([results]).to_csv("evaluation_metrics_full_advanced.csv", index=False)
    print("\n📁 Results saved to evaluation_metrics_full_advanced.csv")

    
