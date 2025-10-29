import os
import pickle
import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv

# ---------- Utility to load one monthly graph ----------
def load_graph(graph_file):
    """
    Load a monthly graph saved by build_temporal_graphs.py.
    Handles:
      • dict with "graph" key
      • raw NetworkX Graph object
    Returns:
      x          – node features (degree as single feature)
      edge_index – edge index tensor
      node_list  – ordered list of nodes
    """
    with open(graph_file, "rb") as f:
        data = pickle.load(f)

    # Case 1: dict with a "graph" key
    if isinstance(data, dict) and "graph" in data:
        G = data["graph"]
    # Case 2: raw NetworkX graph object
    elif "networkx" in str(type(data)).lower():
        G = data
    else:
        raise ValueError(
            f"Unsupported graph format in {graph_file}. "
            f"Type={type(data)}, Keys={list(data.keys()) if isinstance(data, dict) else 'N/A'}"
        )

    if G.number_of_edges() == 0:
        raise ValueError(f"No edges found in {graph_file}")

    # Build tensors
    node_list = list(G.nodes())
    node_index = {n: i for i, n in enumerate(node_list)}
    edges = [(node_index[u], node_index[v]) for u, v in G.edges()]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    # Use degree as node feature (shape: [num_nodes,1])
    deg = dict(G.degree())
    x = torch.tensor([[deg[n]] for n in node_list], dtype=torch.float)

    return x, edge_index, node_list

# ---------- GCN Encoder ----------
class GCNEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels=128, out_channels=128, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return x

# ---------- Load train/test/val splits ----------
with open("splits/train_graphs.pkl", "rb") as f:
    train_graphs = pickle.load(f)
with open("splits/test_graph.pkl", "rb") as f:
    test_graph = pickle.load(f)
with open("splits/val_graph.pkl", "rb") as f:
    val_graph = pickle.load(f)

print(f"📥 Loaded splits: {len(train_graphs)} train, {len(test_graph)} test, {len(val_graph)} val.")

# ---------- Prepare first training graph to determine feature size ----------
x0, edge_index0, node_list0 = load_graph(train_graphs[0])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x0, edge_index0 = x0.to(device), edge_index0.to(device)

# ---------- Model, optimizer, loss ----------
model = GCNEncoder(in_channels=x0.size(1)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-4)
loss_fn = nn.MSELoss()

# ---------- Dummy labels for unsupervised stabilization ----------
y_dummy = torch.zeros(x0.size(0), 128, device=device)

# ---------- Training loop ----------
model.train()
for epoch in range(5):
    optimizer.zero_grad()
    out = model(x0, edge_index0)
    loss = loss_fn(out, y_dummy)
    loss.backward()
    optimizer.step()
    print(f"Epoch {epoch+1}/5 - Loss: {loss.item():.4f}")

# ---------- Generate embeddings for all train graphs ----------
all_embeddings = {}
model.eval()
with torch.no_grad():
    for gfile in train_graphs + test_graph + val_graph:
        xg, eg, nodes = load_graph(gfile)
        xg, eg = xg.to(device), eg.to(device)
        emb = model(xg, eg).cpu()
        all_embeddings[gfile] = {"nodes": nodes, "embeddings": emb}

# ---------- Save ----------
torch.save(all_embeddings, "gcn_embeddings.pt")
print(f"✅ Saved embeddings for {len(all_embeddings)} graphs to gcn_embeddings.pt")
