//! Phase 8 — single-query latency benches.
//!
//! Measures per-call latency for every public compute API across a
//! representative dimension sweep (`{8, 32, 128, 512}`) and both storage
//! tiers (`f32`, `f64`). Inputs are constructed *outside* `b.iter` so the
//! measurement is the metric op alone, not the allocation + projection that
//! produced the point. `black_box` brackets prevent LLVM from hoisting the
//! call out of the measurement loop.
//!
//! # Workload geometry
//!
//! Both inputs sit at radius `r = 5` in different random directions.
//! Symmetric `t_x ≈ t_y ≈ cosh(5) ≈ 74`, ratio `≈ 1`, so the hybrid
//! dispatcher routes the [`stable`](lorentz_vec) form. This is the
//! "DB-cluster" regime — the case the metric crate's stable-radius spec
//! is built around. The asymmetric / naive-route counterpart sits in
//! `benches/inner_dispatch.rs`.
//!
//! # Storage tier comparison
//!
//! `f32` and `f64` benches run the same direction seeds and the same radius.
//! Numerical results differ only by storage roundoff; the comparison
//! measures the actual cost delta of `to_f64()` upcasts in the kernel hot
//! path. Expect ≤ 1% gap at dim 128 with `target-cpu=x86-64-v3` (the
//! `f32 → f64` upcast is one `vcvtss2sd` per load, dispatched alongside
//! the FMA).
//!
//! # Output
//!
//! Criterion writes per-bench HTML reports under `target/criterion/`. The
//! groups are:
//!
//! - `single_query/distance_exact/f32`, `…/f64`
//! - `single_query/distance_fast/f32`, `…/f64`
//! - `single_query/exp_map/f32`, `…/f64`
//! - `single_query/log_map/f32`, `…/f64`
//! - `single_query/log_map_strict/f32`, `…/f64`
//! - `single_query/parallel_transport/f32`, `…/f64`
//!
//! within each group, one bench per dim in `DIMS`.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use lorentz_vec::training::log_map_strict;
use lorentz_vec::{
    distance_exact, distance_fast, exp_map, log_map, parallel_transport, LorentzScalar,
};

#[path = "common.rs"]
mod common;
use common::{make_tangent_at, symmetric_pair, Xorshift64Star};

/// Spatial dimensions the bench sweeps. 8 = small graph embeddings, 32 =
/// typical small-model, 128 = typical embedding (the calibration target),
/// 512 = high-dim regime where the inner-product loop dominates.
const DIMS: &[usize] = &[8, 32, 128, 512];

/// Bench radius. Symmetric pair at `r = 5` keeps both inputs in the
/// stable-route regime while exercising a non-trivial geodesic (cosh(5)
/// is ~74, well above the unit ball but well below the documented r=32
/// ceiling). The exact value isn't load-bearing — any radius `r ∈ [1, 25]`
/// with both inputs at the same radius would route the same way.
const BENCH_RADIUS: f64 = 5.0;

/// Single deterministic seed for the whole bench file. Per-storage,
/// per-fn `Xorshift64Star::new(BENCH_SEED)` calls reuse the same direction
/// seeds, so f32 and f64 numbers are head-to-head on identical inputs.
const BENCH_SEED: u64 = 0xD15_EA5E_DEAD_BEEF;

fn bench_distance_exact<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("single_query/distance_exact/{label}"));
    for &dim in DIMS {
        let mut rng = Xorshift64Star::new(BENCH_SEED);
        let (x, y) = symmetric_pair::<S>(&mut rng, dim, BENCH_RADIUS);
        group.bench_with_input(BenchmarkId::from_parameter(dim), &dim, |b, _| {
            b.iter(|| {
                black_box(distance_exact(black_box(x.view()), black_box(y.view())));
            });
        });
    }
    group.finish();
}

fn bench_distance_fast<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("single_query/distance_fast/{label}"));
    for &dim in DIMS {
        let mut rng = Xorshift64Star::new(BENCH_SEED);
        let (x, y) = symmetric_pair::<S>(&mut rng, dim, BENCH_RADIUS);
        group.bench_with_input(BenchmarkId::from_parameter(dim), &dim, |b, _| {
            b.iter(|| {
                black_box(distance_fast(black_box(x.view()), black_box(y.view())));
            });
        });
    }
    group.finish();
}

fn bench_exp_map<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("single_query/exp_map/{label}"));
    for &dim in DIMS {
        let mut rng = Xorshift64Star::new(BENCH_SEED);
        let (x, _) = symmetric_pair::<S>(&mut rng, dim, BENCH_RADIUS);
        // Tangent at x with unit-ish spatial seed (norm ~ √(dim) before
        // tangent projection; small enough that exp lands in stable range).
        // `make_tangent_at` enforces `⟨x, v⟩_L = 0` to fp64 precision.
        let v_spatial: Vec<f64> = rng.random_dir(dim).iter().map(|x| x * 0.1).collect();
        let v = make_tangent_at(&x, &v_spatial);
        group.bench_with_input(BenchmarkId::from_parameter(dim), &dim, |b, _| {
            b.iter(|| {
                // exp_map returns LorentzVec<S> (allocates). black_box the
                // result so the alloc + per-element write isn't DCE'd.
                black_box(exp_map(black_box(x.view()), black_box(&v)));
            });
        });
    }
    group.finish();
}

fn bench_log_map<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("single_query/log_map/{label}"));
    for &dim in DIMS {
        let mut rng = Xorshift64Star::new(BENCH_SEED);
        let (x, y) = symmetric_pair::<S>(&mut rng, dim, BENCH_RADIUS);
        group.bench_with_input(BenchmarkId::from_parameter(dim), &dim, |b, _| {
            b.iter(|| {
                black_box(log_map(black_box(x.view()), black_box(y.view())));
            });
        });
    }
    group.finish();
}

fn bench_log_map_strict<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("single_query/log_map_strict/{label}"));
    for &dim in DIMS {
        let mut rng = Xorshift64Star::new(BENCH_SEED);
        let (x, y) = symmetric_pair::<S>(&mut rng, dim, BENCH_RADIUS);
        group.bench_with_input(BenchmarkId::from_parameter(dim), &dim, |b, _| {
            b.iter(|| {
                black_box(log_map_strict(black_box(x.view()), black_box(y.view())));
            });
        });
    }
    group.finish();
}

fn bench_parallel_transport<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("single_query/parallel_transport/{label}"));
    for &dim in DIMS {
        let mut rng = Xorshift64Star::new(BENCH_SEED);
        let (x, y) = symmetric_pair::<S>(&mut rng, dim, BENCH_RADIUS);
        let v_spatial: Vec<f64> = rng.random_dir(dim).iter().map(|x| x * 0.1).collect();
        let v = make_tangent_at(&x, &v_spatial);
        group.bench_with_input(BenchmarkId::from_parameter(dim), &dim, |b, _| {
            b.iter(|| {
                black_box(parallel_transport(
                    black_box(x.view()),
                    black_box(y.view()),
                    black_box(&v),
                ));
            });
        });
    }
    group.finish();
}

fn bench_all(c: &mut Criterion) {
    bench_distance_exact::<f32>(c, "f32");
    bench_distance_exact::<f64>(c, "f64");
    bench_distance_fast::<f32>(c, "f32");
    bench_distance_fast::<f64>(c, "f64");
    bench_exp_map::<f32>(c, "f32");
    bench_exp_map::<f64>(c, "f64");
    bench_log_map::<f32>(c, "f32");
    bench_log_map::<f64>(c, "f64");
    bench_log_map_strict::<f32>(c, "f32");
    bench_log_map_strict::<f64>(c, "f64");
    bench_parallel_transport::<f32>(c, "f32");
    bench_parallel_transport::<f64>(c, "f64");
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
