//! Phase 8 — hybrid-dispatcher routing comparison.
//!
//! `distance_fast` is the shortest path to the inner-product dispatcher
//! (skips the `asinh ∘ sqrt` chain that `distance_exact` adds). Benching it
//! across both routes pins the cost of each form *and* the dispatch
//! overhead at the same time — a key signal for the parking-lot entries in
//! `.plans/lorentz_vec.md` Open TODOs:
//!
//! - **`inner::neg_inner_minus_one` THRESHOLD-arm-drop**. The dispatcher
//!   currently checks `t_min < THRESHOLD_T || t_max > RATIO · t_min`. The
//!   THRESHOLD-arm is dead on valid on-manifold inputs (`t ≥ 1` always);
//!   keeping it is a defensive route for off-manifold smuggling via
//!   `from_slice_unchecked`. The "drop if ≥ 0.5% throughput win" gate
//!   reads against the *symmetric* configuration here — that is where
//!   the dead branch would otherwise be free. **Phase-8 attempt rejected
//!   2026-05-10** — drop regressed both routes 7–17% under full LTO due to
//!   inliner heuristic interaction. See `.plans/lorentz_vec.md` Open TODOs.
//! - **`inner_naive_dim_128` LANES=8 widening**. Single-stream accumulator
//!   sites (`inner/naive.rs::dot_spatial`, `maps.rs::exp_map::spatial_sq`)
//!   are the only kernels in the crate where lifting LANES from 4 to 8
//!   could move throughput. The *asymmetric* group in this bench is the
//!   `inner::naive::naive` baseline a future LANES=8 variant compares
//!   against.
//!
//! # Workload geometry
//!
//! Dim fixed at 128 (the calibration target). Two regimes:
//!
//! - **symmetric** — both inputs at radius 5 in random directions. Ratio
//!   `t_max / t_min = 1` exactly (same radius means same `cosh(r)`), so the
//!   dispatcher routes the cancellation-free [`inner::stable::stable`] form.
//! - **asymmetric** — one input at the origin (`t = 1`), one at radius 5
//!   (`t = cosh 5 ≈ 74.2`). Ratio 74 ≫ RATIO=1.25, so the dispatcher routes
//!   the [`inner::naive::naive`] form.
//!
//! Both regimes run on both storage tiers. Bench label format:
//! `inner_dispatch/{symmetric,asymmetric}/{f32,f64}`.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use lorentz_vec::{distance_fast, LorentzScalar};

#[path = "common.rs"]
mod common;
use common::{asymmetric_pair, symmetric_pair, Xorshift64Star};

const BENCH_DIM: usize = 128;
const BENCH_RADIUS: f64 = 5.0;
const BENCH_SEED: u64 = 0x00C0_FFEE_C0FF_EEC0;

fn bench_symmetric<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("inner_dispatch/symmetric/{label}"));
    let mut rng = Xorshift64Star::new(BENCH_SEED);
    let (x, y) = symmetric_pair::<S>(&mut rng, BENCH_DIM, BENCH_RADIUS);
    group.bench_with_input(
        BenchmarkId::from_parameter(BENCH_DIM),
        &BENCH_DIM,
        |b, _| {
            b.iter(|| {
                black_box(distance_fast(black_box(x.view()), black_box(y.view())));
            });
        },
    );
    group.finish();
}

fn bench_asymmetric<S: LorentzScalar>(c: &mut Criterion, label: &str) {
    let mut group = c.benchmark_group(format!("inner_dispatch/asymmetric/{label}"));
    let mut rng = Xorshift64Star::new(BENCH_SEED);
    let (x, y) = asymmetric_pair::<S>(&mut rng, BENCH_DIM, BENCH_RADIUS);
    group.bench_with_input(
        BenchmarkId::from_parameter(BENCH_DIM),
        &BENCH_DIM,
        |b, _| {
            b.iter(|| {
                black_box(distance_fast(black_box(x.view()), black_box(y.view())));
            });
        },
    );
    group.finish();
}

fn bench_all(c: &mut Criterion) {
    bench_symmetric::<f32>(c, "f32");
    bench_symmetric::<f64>(c, "f64");
    bench_asymmetric::<f32>(c, "f32");
    bench_asymmetric::<f64>(c, "f64");
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
