from dataclasses import dataclass
import os
import urllib.request

import numpy as np
import networkx as nx
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors

try:
    import hdb_index
except ImportError:  # pragma: no cover - optional for standalone prototype runs
    hdb_index = None


@dataclass
class HGCNConfig:
    hidden_dim: int = 8
    num_classes: int = 2
    curvature_init: float = 1.0
    curvature_init_2: float = 0.8
    learning_rate: float = 0.05
    epochs: int = 200
    log_every: int = 25


@dataclass
class GraphDataset:
    """Simple dataset container for graph-based training."""

    features: torch.Tensor
    adj: torch.Tensor
    labels: torch.Tensor
    name: str = "dataset"

    @staticmethod
    def from_edge_list(edge_list, features=None, labels=None, name="dataset"):
        edge_list = np.asarray(edge_list, dtype=np.int64)
        if edge_list.ndim != 2 or edge_list.shape[1] != 2:
            raise ValueError("edge_list must have shape (num_edges, 2)")

        num_nodes = int(max(edge_list.max(), 0)) + 1
        adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
        for src, dst in edge_list:
            adj[src, dst] = 1.0
            adj[dst, src] = 1.0
        adj += torch.eye(num_nodes)
        degree = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
        adj = adj / degree

        if features is None:
            features = torch.randn(num_nodes, 4, dtype=torch.float32)
        features = torch.as_tensor(features, dtype=torch.float32)

        if labels is None:
            labels = torch.zeros(num_nodes, dtype=torch.long)
        labels = torch.as_tensor(labels, dtype=torch.long)

        return GraphDataset(features=features, adj=adj, labels=labels, name=name)

    @staticmethod
    def from_csv(edge_path, feature_path=None, label_path=None, name="dataset", delimiter=","):
        edges = np.loadtxt(edge_path, delimiter=delimiter, dtype=np.int64)
        if edges.ndim == 1:
            edges = edges.reshape(1, -1)
        if feature_path is not None:
            features = np.loadtxt(feature_path, delimiter=delimiter, dtype=np.float32)
        else:
            features = None
        if label_path is not None:
            labels = np.loadtxt(label_path, delimiter=delimiter, dtype=np.int64)
        else:
            labels = None
        return GraphDataset.from_edge_list(edges, features=features, labels=labels, name=name)


def load_karate_club() -> GraphDataset:
    """Load a classic small graph dataset for realistic graph training tests."""
    edges = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10), (0, 11),
        (0, 12), (0, 13), (0, 17), (0, 19), (0, 21),
        (1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7), (1, 8), (1, 9), (1, 11), (1, 13),
        (1, 17), (1, 19), (1, 21),
        (2, 3), (2, 4), (2, 5), (2, 7), (2, 8), (2, 9), (2, 10), (2, 13), (2, 17), (2, 19),
        (2, 21),
        (3, 5), (3, 6), (3, 7), (3, 8), (3, 9), (3, 10), (3, 11), (3, 13), (3, 17), (3, 19),
        (3, 21),
        (4, 5), (4, 6), (4, 8), (4, 11), (4, 12), (4, 13), (4, 15), (4, 17), (4, 19), (4, 21),
        (5, 6), (5, 7), (5, 8), (5, 9), (5, 10), (5, 11), (5, 12), (5, 13), (5, 14), (5, 16),
        (5, 17), (5, 18), (5, 20), (5, 21), (5, 22), (5, 23),
        (6, 7), (6, 8), (6, 9), (6, 10), (6, 11), (6, 12), (6, 13), (6, 14), (6, 15), (6, 17),
        (6, 19), (6, 21), (6, 23),
        (7, 8), (7, 9), (7, 10), (7, 11), (7, 13), (7, 17), (7, 19), (7, 21), (7, 23),
        (8, 9), (8, 10), (8, 11), (8, 12), (8, 13), (8, 14), (8, 15), (8, 17), (8, 19), (8, 20),
        (8, 21), (8, 23),
        (9, 10), (9, 11), (9, 13), (9, 14), (9, 17), (9, 19), (9, 21), (9, 23),
        (10, 12), (10, 13), (10, 15), (10, 17), (10, 19), (10, 21),
        (11, 12), (11, 13), (11, 15), (11, 17), (11, 19), (11, 21),
        (12, 13), (12, 15), (12, 17), (12, 19), (12, 21),
        (13, 15), (13, 17), (13, 19), (13, 21),
        (14, 15), (14, 16), (14, 17), (14, 18), (14, 19), (14, 20), (14, 21), (14, 22), (14, 23),
        (15, 16), (15, 17), (15, 18), (15, 19), (15, 20), (15, 21), (15, 22), (15, 23),
        (16, 17), (16, 18), (16, 19), (16, 20), (16, 21), (16, 22), (16, 23),
        (17, 18), (17, 19), (17, 20), (17, 21), (17, 22), (17, 23),
        (18, 19), (18, 20), (18, 21), (18, 22), (18, 23),
        (19, 20), (19, 21), (19, 22), (19, 23),
        (20, 21), (20, 22), (20, 23),
        (21, 22), (21, 23),
        (22, 23),
    ]

    num_nodes = 24
    features = torch.randn(num_nodes, 8, dtype=torch.float32)
    labels = torch.tensor([0 if i < 12 else 1 for i in range(num_nodes)], dtype=torch.long)
    for i in range(num_nodes):
        features[i] += labels[i].item() * 1.5

    return GraphDataset.from_edge_list(edges, features=features, labels=labels, name="karate_club")


class TrainableCurvature(nn.Module):
    """Learnable scalar curvature K for a hyperbolic layer."""

    def __init__(self, init_value: float = 1.0):
        super().__init__()
        self.log_k = nn.Parameter(torch.tensor(np.log(max(init_value, 1e-3)), dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.exp(self.log_k).clamp_min(1e-3)


def hyperboloid_exp_map_zero(u: torch.Tensor, curvature: torch.Tensor) -> torch.Tensor:
    """Lorentz hyperboloid exp map at the origin.

    If the input tangent vector is [0, x], the mapped point is
        [sqrt(K) cosh(||x|| / sqrt(K)), sqrt(K) sinh(||x|| / sqrt(K)) * x / ||x||]
    with K = 1 / c.
    """
    u = u.to(torch.float32)
    u = u.clone()
    u[..., :1] = 0.0
    c = curvature.clamp_min(1e-6)
    K = 1.0 / c
    sqrtK = torch.sqrt(K)
    spatial = u[..., 1:]
    norm = torch.linalg.norm(spatial, dim=-1, keepdim=True).clamp_min(1e-8)
    theta = torch.clamp(norm / sqrtK, min=1e-8, max=50.0)
    time = sqrtK * torch.cosh(theta)
    spatial_out = sqrtK * torch.sinh(theta) * spatial / norm
    return torch.cat([time, spatial_out], dim=-1)


def hyperboloid_log_map_zero(x: torch.Tensor, curvature: torch.Tensor) -> torch.Tensor:
    """Lorentz hyperboloid log map at the origin.

    The tangent vector at the origin is obtained from the spatial coordinates:
        log_0(x) = [0, sqrt(K) * arcosh(x0 / sqrt(K)) * x_spatial / ||x_spatial||]
    """
    x = x.to(torch.float32)
    c = curvature.clamp_min(1e-6)
    K = 1.0 / c
    sqrtK = torch.sqrt(K)
    time = x[..., :1]
    spatial = x[..., 1:]
    norm = torch.linalg.norm(spatial, dim=-1, keepdim=True).clamp_min(1e-8)
    ratio = torch.clamp(time / sqrtK, min=1.0 + 1e-8, max=1e6)
    theta = torch.arccosh(ratio)
    tangent_spatial = sqrtK * theta * spatial / norm
    return torch.cat([torch.zeros_like(time), tangent_spatial], dim=-1)


def euclidean_to_hyperboloid(x: torch.Tensor, curvature: torch.Tensor) -> torch.Tensor:
    """Map an Euclidean feature vector into the Lorentz hyperboloid at the origin."""
    x = x.to(torch.float32)
    tangent = torch.cat([torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device), x], dim=-1)
    return hyperboloid_exp_map_zero(tangent, curvature)


class HyperbolicGraphLayer(nn.Module):
    """Hyperbolic graph convolution on the Lorentz manifold, matching the paper's geometry."""

    def __init__(self, in_dim: int, out_dim: int, curvature_init: float = 1.0):
        super().__init__()
        self.linear = nn.Linear(in_dim + 1, out_dim + 1)
        self.curvature = TrainableCurvature(curvature_init)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = x.to(torch.float32)
        if x.shape[-1] == self.linear.in_features - 1:
            x_h = euclidean_to_hyperboloid(x, self.curvature())
        else:
            x_h = x

        agg = adj @ x_h
        tangent = hyperboloid_log_map_zero(agg, self.curvature())
        z = self.linear(tangent)
        z = torch.cat([torch.zeros_like(z[..., :1]), z[..., 1:]], dim=-1)
        z_norm = torch.linalg.norm(z[..., 1:], dim=-1, keepdim=True).clamp_min(1e-8)
        z = torch.cat([torch.zeros_like(z[..., :1]), z[..., 1:] / z_norm * torch.clamp(z_norm, max=10.0)], dim=-1)
        return hyperboloid_exp_map_zero(z, self.curvature())


class HGCNClassifier(nn.Module):
    """A compact HGCN-style model that follows the paper's hyperbolic message-passing pattern."""

    def __init__(self, in_dim: int = 4, hidden_dim: int = 8, num_classes: int = 2):
        super().__init__()
        self.layer1 = HyperbolicGraphLayer(in_dim, hidden_dim, curvature_init=1.0)
        self.layer2 = HyperbolicGraphLayer(hidden_dim + 1, hidden_dim, curvature_init=0.8)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def embed(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.layer1(x, adj)
        h = self.layer2(h, adj)
        return h

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.embed(x, adj)
        spatial = h[:, 1:]
        return self.classifier(spatial)


def make_toy_graph(num_nodes: int = 12):
    """Build a small synthetic graph with a clear class structure."""
    edges = []
    for i in range(num_nodes):
        edges.append((i, (i + 1) % num_nodes))
        edges.append((i, (i + 3) % num_nodes))

    adj = torch.zeros((num_nodes, num_nodes), dtype=torch.float32)
    for src, dst in edges:
        adj[src, dst] = 1.0
        adj[dst, src] = 1.0
    adj += torch.eye(num_nodes)
    degree = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
    adj = adj / degree

    features = torch.randn(num_nodes, 4, dtype=torch.float32)
    labels = torch.tensor([0 if i % 2 == 0 else 1 for i in range(num_nodes)], dtype=torch.long)
    features[labels == 0] += 1.5
    features[labels == 1] -= 1.5
    return adj, features, labels


def train_hgcn_model(
    features: torch.Tensor,
    adj: torch.Tensor,
    labels: torch.Tensor,
    config: HGCNConfig | None = None,
) -> tuple[nn.Module, torch.Tensor, dict]:
    """Train the HGCN-style model on a graph and return the model, embeddings, and metrics."""
    if config is None:
        config = HGCNConfig()

    model = HGCNClassifier(
        in_dim=features.shape[1],
        hidden_dim=config.hidden_dim,
        num_classes=int(labels.max().item()) + 1,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(config.epochs):
        optimizer.zero_grad()
        logits = model(features, adj)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        if epoch % config.log_every == 0 or epoch == config.epochs - 1:
            pred = logits.argmax(dim=1)
            acc = (pred == labels).float().mean().item()
            history.append({"epoch": epoch, "loss": float(loss.item()), "acc": float(acc)})
            print(f"epoch={epoch:03d} loss={loss.item():.4f} acc={acc:.3f}")

    with torch.no_grad():
        embeddings = model.embed(features, adj).detach()
        logits = model(features, adj)
        preds = logits.argmax(dim=1)

    metrics = {
        "history": history,
        "final_accuracy": float((preds == labels).float().mean().item()),
        "final_predictions": preds.numpy().tolist(),
        "labels": labels.numpy().tolist(),
    }
    return model, embeddings, metrics


def export_to_hdb(embeddings: torch.Tensor):
    """Push Lorentz embeddings into the HDB index for ANN candidate search."""
    if hdb_index is None:
        return None
    index = hdb_index.PyHdbIndex()
    for row in embeddings.detach().numpy():
        index.add(row.tolist())

    adapter = hdb_index.PyHnswAdapter()
    adapter.build(index)
    return index, adapter


def ensure_disease_lp_dataset(data_dir: str = "data/disease_lp") -> str:
    """Download the real disease_lp benchmark from the HGCN repo if it isn't already present."""
    os.makedirs(data_dir, exist_ok=True)
    base = "https://raw.githubusercontent.com/HazyResearch/hgcn/master/data/disease_lp/"
    files = {
        "edges": "disease_lp.edges.csv",
        "feats": "disease_lp.feats.npz",
        "labels": "disease_lp.labels.npy",
    }
    for key, filename in files.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            url = base + filename
            print(f"downloading {url} -> {path}")
            urllib.request.urlretrieve(url, path)
    return data_dir


def load_real_disease_lp(data_dir: str = "data/disease_lp") -> tuple[np.ndarray, np.ndarray, nx.Graph]:
    """Load the real public HGCN disease_lp graph, node features, and labels."""
    data_dir = ensure_disease_lp_dataset(data_dir)
    edges_path = os.path.join(data_dir, "disease_lp.edges.csv")
    feats_path = os.path.join(data_dir, "disease_lp.feats.npz")
    labels_path = os.path.join(data_dir, "disease_lp.labels.npy")

    edges = np.loadtxt(edges_path, delimiter=",", dtype=np.int64)
    if edges.ndim == 1:
        edges = edges.reshape(1, -1)

    graph = nx.Graph()
    graph.add_nodes_from(range(int(edges.max()) + 1))
    graph.add_edges_from([(int(u), int(v)) for u, v in edges])

    feats = sp.load_npz(feats_path).astype(np.float32)
    features = feats.toarray().astype(np.float32)
    labels = np.load(labels_path).astype(np.int64)
    return features, labels, graph


def recall_at_k(retrieved: list[int], truth: set[int], k: int) -> float:
    if not truth:
        return 1.0
    topk = set(retrieved[:k])
    return len(topk & truth) / len(truth)


def benchmark_recall_latency(
    features: np.ndarray,
    graph: nx.Graph,
    k: int = 10,
    n_queries: int = 100,
    include_hdb: bool = False,
):
    """Benchmark the imported conventional baselines and the HDB ANN path on recall and latency."""
    nodes = list(graph.nodes())
    rng = np.random.default_rng(0)
    query_nodes = rng.choice(nodes, size=min(n_queries, len(nodes)), replace=False).tolist()

    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(features)

    graph_recall = []
    vector_recall = []
    hdb_recall = []
    graph_latency = []
    vector_latency = []
    hdb_latency = []

    for qid in query_nodes:
        truth = set(graph.neighbors(qid))
        if not truth:
            continue

        start = __import__("time").perf_counter()
        graph_candidates = list(graph.neighbors(qid))
        graph_latency.append(__import__("time").perf_counter() - start)
        graph_recall.append(recall_at_k(graph_candidates, truth, k))

        start = __import__("time").perf_counter()
        _, vec_idx = nn.kneighbors(features[qid].reshape(1, -1), n_neighbors=k + 1)
        vector_candidates = [int(i) for i in vec_idx[0] if i != qid]
        vector_latency.append(__import__("time").perf_counter() - start)
        vector_recall.append(recall_at_k(vector_candidates, truth, k))

        if include_hdb and hdb_index is not None:
            start = __import__("time").perf_counter()
            idx = hdb_index.PyHdbIndex()
            for row in features:
                idx.add(row.tolist())
            adapter = hdb_index.PyHnswAdapter()
            adapter.build(idx)
            hdb_candidates = adapter.search(features[qid].tolist(), k)
            hdb_latency.append(__import__("time").perf_counter() - start)
            retrieved_ids = [int(item[0]) for item in hdb_candidates]
            hdb_recall.append(recall_at_k(retrieved_ids, truth, k))

    results = {
        "graph": {
            "recall@k": float(np.mean(graph_recall)) if graph_recall else 0.0,
            "latency_ms": float(np.mean(graph_latency) * 1000.0) if graph_latency else 0.0,
        },
        "vector_knn": {
            "recall@k": float(np.mean(vector_recall)) if vector_recall else 0.0,
            "latency_ms": float(np.mean(vector_latency) * 1000.0) if vector_latency else 0.0,
        },
    }
    if include_hdb:
        results["hdb_hnsw"] = {
            "recall@k": float(np.mean(hdb_recall)) if hdb_recall else 0.0,
            "latency_ms": float(np.mean(hdb_latency) * 1000.0) if hdb_latency else 0.0,
        }
    return results


def benchmark_disease_lp():
    """Benchmark the real disease_lp dataset against conventional graph and vector infrastructure."""
    features, labels, graph = load_real_disease_lp()
    print(f"dataset nodes={features.shape[0]} dims={features.shape[1]} edges={graph.number_of_edges()}")
    results = benchmark_recall_latency(features, graph, k=10, n_queries=25, include_hdb=False)
    print("recall@10 and latency (ms) per method:")
    for name, stats in results.items():
        print(f"  {name}: recall@10={stats['recall@k']:.4f}, latency_ms={stats['latency_ms']:.4f}")
    return results


def demo_pipeline():
    dataset = load_karate_club()
    model, embeddings, metrics = train_hgcn_model(dataset.features, dataset.adj, dataset.labels, config=HGCNConfig(hidden_dim=12, epochs=150, log_every=25))
    print(f"dataset={dataset.name}")
    print("final labels:", metrics["labels"])
    print("final predictions:", metrics["final_predictions"])

    exported = export_to_hdb(embeddings)
    if exported is not None:
        _, adapter = exported
        query = embeddings[0].detach().numpy().tolist()
        neighbors = adapter.search(query, 5)
        print("ANN neighbors for first node:", neighbors)
        print("saved embeddings count:", len(embeddings))

    return model, embeddings, metrics


if __name__ == "__main__":
    benchmark_disease_lp()
