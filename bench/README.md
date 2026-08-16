# disease_lp benchmark

This benchmark downloads the `disease_lp` dataset from the HGCN repository and compares recall@k and latency for:

- `HGCN + HDB ANN` using the local `hdb_index` Python bindings
- `HGCN exact embeddings` using `scikit-learn` nearest neighbors
- `Vector baseline` using `scikit-learn` nearest neighbors on the raw features
- `Graph baseline` using `networkx` Jaccard similarity on the graph

## Run

Install the local `hdb_index` Python package first:

```bash
cd crates/hdb_index-python
maturin develop --release
```

Then run the benchmark from the repository root:

```bash
python bench/disease_lp_bench.py --queries 200 --k 10 --epochs 150
```

The script writes aggregated results to `bench/disease_lp_results.csv`.
