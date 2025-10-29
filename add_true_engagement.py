# add_true_engagement.py
import pandas as pd
import torch

stats = pd.read_csv("clean_influencer_stats.csv")
labels = torch.load("labels.pt", map_location="cpu").numpy()

# match lengths (cut extra labels if needed)
labels = labels[:len(stats)]
stats["TrueEngagement"] = labels

stats.to_csv("clean_influencer_stats.csv", index=False)
print("✅ Added TrueEngagement column to clean_influencer_stats.csv")
