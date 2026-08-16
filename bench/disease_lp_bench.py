from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable, Iterable
import sys
import urllib.request

import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from HGCN import HGCNConfig, GraphDataset, export_to_hdb, train_hgcn_model


DATA_BASE_URL = "https://raw.githubusercontent.com/HazyResearch/hgcn/master/data/disease_lp/"
DATA_FILES = {
    "edges": "disease_lp.edges.csv",
    "features": "disease_lp.feats.npz",
    "labels": "disease_lp.labels.npy",
}


@dataclass
class BenchmarkRow:
    method: str
    recall_at_k: float
    precision_at_k: float
    mean_latency_ms: float
    p95_latency_ms: float


def download_bytes(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def load_disease_lp(cache_dir: Path) -> GraphDataset:
    cache_dir.mkdir(parents=True, exist_ok=True)
    edge_path = cache_dir / DATA_FILES["edges"]
    feat_path = cache_dir / DATA_FILES["features"]
    label_path = cache_dir / DATA_FILES["labels"]

    for key, path in [("edges", edge_path), ("features", feat_path), ("labels", label_path)]:
        if not path.exists():
            path.write_bytes(download_bytes(DATA_BASE_URL + DATA_FILES[key]))

    edges = pd.read_csv(edge_path, header=None).values.astype(np.int64)
    labels = np.load(label_path)
    sparse = np.load(feat_path)
    features = csr_matrix((sparse["data"], sparse["indices"], sparse["indptr"]), shape=tuple(sparse["shape"]))
    dense_features = torch_from_sparse(features)

    return GraphDataset.from_edge_list(edges, features=dense_features, labels=labels, name="disease_lp")


def torch_from_sparse(matrix: csr_matrix) -> np.ndarray:
    return matrix.toarray().astype(np.float32)


def build_truth_sets(labels: np.ndarray) -> dict[int, np.ndarray]:
    truth_sets: dict[int, np.ndarray] = {}
    for idx, label in enumerate(labels):
        truth_sets.setdefault(int(label), []).append(idx)
    return {label: np.asarray(indices, dtype=np.int64) for label, indices in truth_sets.items()}


def recall_precision_at_k(predicted: Iterable[int], truth: np.ndarray, query_id: int, k: int) -> tuple[float, float]:
    truth_set = set(int(x) for x in truth if int(x) != query_id)
    predicted_list = [int(x) for x in predicted if int(x) != query_id][:k]
    if not truth_set:
        return 1.0, 1.0
    hits = len(set(predicted_list) & truth_set)
    recall = hits / len(truth_set)
    precision = hits / max(len(predicted_list), 1)
    return recall, precision


def summarize_latencies(values_ms: list[float]) -> tuple[float, float]:
    arr = np.asarray(values_ms, dtype=np.float64)
    return float(arr.mean()), float(np.percentile(arr, 95))


def benchmark_queries(
    method: str,
    query_ids: list[int],
    k: int,
    candidate_fn: Callable[[int, int], list[int]],
    truth_sets: dict[int, np.ndarray],
    labels: np.ndarray,
) -> BenchmarkRow:
    recalls: list[float] = []
    precisions: list[float] = []
    latencies_ms: list[float] = []

    for query_id in query_ids:
        start = time.perf_counter()
        candidates = candidate_fn(query_id, k)
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

        truth = truth_sets[int(labels[query_id])]
        recall, precision = recall_precision_at_k(candidates, truth, query_id, k)
        recalls.append(recall)
        precisions.append(precision)

    mean_latency, p95_latency = summarize_latencies(latencies_ms)
    return BenchmarkRow(
        method=method,
        recall_at_k=float(np.mean(recalls)),
        precision_at_k=float(np.mean(precisions)),
        mean_latency_ms=mean_latency,
        p95_latency_ms=p95_latency,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark disease_lp recall and latency.")
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/disease_lp"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--output", type=Path, default=Path("bench/disease_lp_results.csv"))
    args = parser.parse_args()

    print(f"Loading disease_lp dataset from {DATA_BASE_URL}...")
    dataset = load_disease_lp(args.cache_dir)
    truth_sets = build_truth_sets(dataset.labels.numpy())

    print("Training HGCN prototype...")
    model, embeddings, metrics = train_hgcn_model(
        dataset.features,
        dataset.adj,
        dataset.labels,
        HGCNConfig(hidden_dim=16, epochs=args.epochs, log_every=max(args.epochs // 5, 1), learning_rate=0.03),
    )
    print(f"final_accuracy={metrics['final_accuracy']:.4f}")

    print("Building HDB ANN index...")
    exported = export_to_hdb(embeddings)
    if exported is None:
        raise RuntimeError("hdb_index bindings are unavailable; install the Python package first")
    _, adapter = exported

    print("Preparing conventional baselines...")
    feature_matrix = dataset.features.numpy()
    vector_nn = NearestNeighbors(n_neighbors=args.k + 1, metric="cosine")
    vector_nn.fit(feature_matrix)

    graph = nx.Graph()
    graph.add_nodes_from(range(dataset.features.shape[0]))
    graph.add_edges_from((int(src), int(dst)) for src, dst in pd.read_csv(args.cache_dir / DATA_FILES["edges"], header=None).values)

    embedding_matrix = embeddings.detach().numpy()
    exact_nn = NearestNeighbors(n_neighbors=args.k + 1, metric="cosine")
    exact_nn.fit(embedding_matrix)

    query_ids = list(range(0, dataset.features.shape[0], max(dataset.features.shape[0] // args.queries, 1)))[: args.queries]

    def ann_candidates(query_id: int, k: int) -> list[int]:
        neighbors = adapter.search(embedding_matrix[query_id].tolist(), k + 1)
        return [idx for idx, _ in neighbors if idx != query_id][:k]

    def exact_embedding_candidates(query_id: int, k: int) -> list[int]:
        _, indices = exact_nn.kneighbors(embedding_matrix[query_id : query_id + 1], n_neighbors=k + 1)
        return [int(i) for i in indices[0] if int(i) != query_id][:k]

    def vector_candidates(query_id: int, k: int) -> list[int]:
        _, indices = vector_nn.kneighbors(feature_matrix[query_id : query_id + 1], n_neighbors=k + 1)
        return [int(i) for i in indices[0] if int(i) != query_id][:k]

    def graph_candidates(query_id: int, k: int) -> list[int]:
        pairs = [(query_id, other) for other in graph.nodes if other != query_id]
        ranked = sorted(nx.jaccard_coefficient(graph, pairs), key=lambda item: (-item[2], item[1]))
        return [int(other) for _, other, _ in ranked[:k]]

    results = [
        benchmark_queries("HGCN + HDB ANN", query_ids, args.k, ann_candidates, truth_sets, dataset.labels.numpy()),
        benchmark_queries("HGCN exact embeddings", query_ids, args.k, exact_embedding_candidates, truth_sets, dataset.labels.numpy()),
        benchmark_queries("Vector baseline (NearestNeighbors)", query_ids, args.k, vector_candidates, truth_sets, dataset.labels.numpy()),
        benchmark_queries("Graph baseline (NetworkX Jaccard)", query_ids, args.k, graph_candidates, truth_sets, dataset.labels.numpy()),
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["method", "recall_at_k", "precision_at_k", "mean_latency_ms", "p95_latency_ms"],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(row.__dict__)

    print("\nBenchmark summary (recall@k against same-label neighbors):")
    print(f"{'method':36} {'recall@k':>10} {'precision@k':>12} {'mean_ms':>10} {'p95_ms':>10}")
    for row in results:
        print(
            f"{row.method:36} {row.recall_at_k:10.4f} {row.precision_at_k:12.4f} {row.mean_latency_ms:10.3f} {row.p95_latency_ms:10.3f}"
        )

    print(f"\nSaved CSV results to {args.output}")
    print(json.dumps(metrics["history"][-3:], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
