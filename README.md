# hyperbolic-db

A Rust + Python project exploring hyperbolic graph embeddings, nearest-neighbor search, and HDB-style ANN indexing.

## Overview

This repository combines:

- a Rust-backed vector index and ANN search stack
- Lorentz/hyperbolic geometry primitives for embedding work
- Python experiments for HGCN-style graph learning
- benchmarking scripts for disease graph evaluation and recall/latency analysis

The goal is to test whether hyperbolic geometry improves representation quality and retrieval behavior for graph-structured data, while keeping the backend performant and inspectable.

## Repository structure

- `HGCN.py` — experimental hyperbolic graph convolution model and benchmarking helpers
- `bench/` — benchmark scripts and results
- `crates/hdb_index/` — core ANN index implementation in Rust
- `crates/hdb_index-python/` — Python bindings for the HDB index
- `crates/lorentz_vec/` — Lorentz-vector and hyperbolic-geometry utilities
- `scripts/` — data-generation and calibration helpers

## Features

- Hyperbolic graph embedding experiments
- Rust ANN index for efficient candidate lookup
- Python benchmarking harness for recall and latency
- Lorentz-space vector math and geometric transformations
- Graph dataset tooling for disease and synthetic benchmarks

## Getting started

### Prerequisites

- Python 3.10+
- Rust toolchain
- pip / venv for Python dependencies

### Install Python dependencies

```bash
pip install -r requirements-bench.txt
```

### Build the Rust project

```bash
cargo build
```

### Run the benchmark prototype

```bash
python HGCN.py
```

or

```bash
python bench/disease_lp_bench.py
```

## Notes

This project is actively evolving around the question: how faithful can an HGCN-style implementation be to the original paper while still integrating cleanly with an ANN index and evaluation pipeline?

## License

This project is provided as-is for research and development purposes.
