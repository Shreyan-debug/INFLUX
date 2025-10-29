# INFLUX

INFLUX: Intelligent Network for Influence eXtraction

INFLUX is a **hybrid neural framework** designed to model and predict **influence dynamics in social networks**.  
It integrates **Graph Neural Networks (GCN)**, **Bidirectional GRU**, and **Multi-Head Attention** to capture structural, temporal, and contextual signals — delivering a deep understanding of influencer performance.

---

## 🚀 Overview

The model predicts influencer impact and engagement levels using social graph embeddings and temporal ranking strategies.  
INFLUX focuses on **interpretable influence modeling**, helping identify key nodes (influencers) driving engagement in large networks.

---

## 🧠 Model Highlights

- **Graph Encoder (GCN):** Learns structural influence from social connections  
- **Temporal Model (Bi-GRU):** Captures evolving influence trends over time  
- **Multi-Head Attention:** Weighs contextual relevance dynamically  
- **Evaluation Metrics:** Combines NDCG and Rank-Biased Precision (RBP) for robust ranking assessment  

---

## 🧩 Folder Structure

INFLUX/
├── graphs/ # Graph data and edge mappings
├── info/ # Supplementary dataset info
├── splits/ # Training/validation/test splits
├── temporal_graphs/ # Temporal relationship data
├── year_2017/ # Year-specific data
│
├── add_true_engagement.py # Adds engagement data to influencers
├── evaluate_ndcg.py # Basic evaluation
├── evaluate_ndcg_advanced.py # Enhanced version with improvements
├── evaluate_ndcg_full_advanced.py # Final evaluation with all metrics
├── evaluate_rbp_improved.py # Rank Biased Precision metric
├── gcn_encoder.py # Graph Convolutional Encoder
│
├── clean_influencer_stats.csv # Processed influencer dataset
├── influencer_rank_model.csv # Ranked influencer data
├── ranked_influencers.csv # Final influencer ranking output
├── evaluation_metrics_full_advanced.csv # Evaluation summary
├── x_features.pt # Node feature embeddings
├── labels.pt # Ground-truth influence labels
├── edge_index.pt # Graph edge indices
├── gcn_embeddings.pt # Pretrained GCN embeddings
├── ranker_regressor.pt # Saved ranker model weights
└── README.md # Project documentation

yaml
Copy code

---

## 📊 Evaluation Results

✅ **Comprehensive Ranking Evaluation:**

| Metric | Score |
|--------|-------|
| NDCG@50 | 0.5408 |
| Weighted NDCG@50 | 0.8097 |
| NDCG@100 | 0.5794 |
| Weighted NDCG@100 | 0.8658 |
| NDCG@250 | 0.5070 |
| Weighted NDCG@250 | 0.7506 |
| NDCG Stability | 0.9682 |

---

## 🏆 Top 10 Influencers (Predicted)

| Rank | Username | Influence Score | True Engagement |
|------|-----------|----------------|----------------|
| 1 | upanddiemagazine | 0.892 | 0.239 |
| 2 | viva_glam_kay | 0.867 | 0.024 |
| 3 | beautybykiim | 0.855 | 0.192 |
| 4 | thatbritishbetty | 0.831 | 0.722 |
| 5 | allthingscount | 0.807 | 0.001 |
| 6 | bigapplebeauty | 0.806 | 0.017 |
| 7 | theparenttrail | 0.786 | 0.101 |
| 8 | nickinastasia | 0.776 | 0.036 |
| 9 | acottonkandilife | 0.768 | 0.015 |
| 10 | cannamommyonthego | 0.760 | 0.199 |

📁 **Results saved to:** `evaluation_metrics_full_advanced.csv`

---

## ⚙️ How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/Shreyan-debug/INFLUX-Intelligent-Network-for-Influence-eXtraction-.git
   cd INFLUX-Intelligent-Network-for-Influence-eXtraction-
Run the evaluation:

bash
Copy code
python evaluate_ndcg_full_advanced.py
