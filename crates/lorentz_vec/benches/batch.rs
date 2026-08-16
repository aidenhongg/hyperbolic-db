//! Phase 8 — `distance_batch` throughput benches.
//!
//! Measures geodesic-distance computation when one query is scored against
//! many candidates — the HNSW-style fan-out pattern the DB index layer
//! consumes. Reports per-element ns (criterion's `Throughput::Elements`),
//! which lets the reader compare across N without doing the division
//! manually.
//!
//! # Sweep dimensions
//!
//! - `N` ∈ `{16, 64, 256, 1024, 4096}` — the candidate-count range a typical
//!   index layer scans per traversal step. Small N exercises per-call
//!   overhead; large N exercises memory-bandwidth and cache-tile behavior.
//! - Storage ∈ `{f32, f64}` — head-to-head on the same direction seeds.
//!   f32 cuts on-disk and in-memory footprint by 2× and may show
//!   bandwidth wins at large N.
//! - Dimension fixed at 128 — the calibration target; the cross-dim story
//!   is `single_query`'s job. Changing dim here would multiply the bench
//!   count without changing the *shape* of the batch-cost curve.
//!
//! # Workload geometry
//!
//! Query at radius 5 in a random direction; candidates at radius 5 in
//! independent random directions. Dispatcher routes the stable form for
//! every pair (symmetric `t_q ≈ t_c`). The asymmetric counterpart sits in
//! `benches/inner_dispatch.rs`, not here — `distance_batch`'s API surface
//! is geometry-agnostic.
//!
//! # Output
//!
//! Criterion writes per-bench HTML reports under `target/criterion/`. The
//! groups are:
//!
//! - `batch/distance_batch/f32` — parametric over `N`
//! - `batch/distance_batch/f64` — parametric over `N`
//!
//! Each group reports throughput in elements/sec (= candidates/sec), so
//! per-element latency `≈ 1 / elements_per_sec`.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use lorentz_vec::{distance_batch, LorentzScalar, LorentzVec};

#[path = "common.rs"]
mod common;
use common::{point_at_radius, Xorshift64Star};

const BENCH_DIM: usize = 128;
const BENCH_RADIUS: f64 = 5.0;
const BENCH_SEED: u64 = 0xBA7C_4BAD_0DDB_A110;

/// Candidate-count sweep. 4096 is the upper end of a per-traversal-step
/// fan-out; beyond that the workload is L2/L3-bound and the right
/// optimization is the cache-tile parking-lot entry, not this scalar bench.
const NS: &[usize] = &[16, 64, 256, 1024, 4096];

fn bench_distance_batch<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("batch/distance_batch/{label}"));
    let max_n = *NS.iter().max().expect("NS non-empty");

    // Build the largest candidate set once; smaller sweeps slice into it.
    // This costs more memory but keeps the bench's per-N input identical at
    // each prefix — no draw-variation between samples.
    let mut rng = Xorshift64Star::new(BENCH_SEED);
    let q_dir = rng.random_dir(BENCH_DIM);
    let q: LorentzVec<S> = point_at_radius(&q_dir, BENCH_RADIUS);
    let cands_owned: Vec<LorentzVec<S>> = (0..max_n)
        .map(|_| {
            let dir = rng.random_dir(BENCH_DIM);
            point_at_radius::<S>(&dir, BENCH_RADIUS)
        })
        .collect();
    let cands_view: Vec<_> = cands_owned.iter().map(LorentzVec::view).collect();

    for &n in NS {
        group.throughput(Throughput::Elements(n as u64));
        let slice = &cands_view[..n];
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |b, _| {
            b.iter(|| {
                black_box(distance_batch(black_box(q.view()), black_box(slice)));
            });
        });
    }
    group.finish();
}

fn bench_all(c: &mut Criterion) {
    bench_distance_batch::<f32>(c, "f32");
    bench_distance_batch::<f64>(c, "f64");
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
