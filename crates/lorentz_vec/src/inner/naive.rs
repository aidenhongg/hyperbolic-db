//! Naive Lorentz inner product `t·t' − Σ xᵢyᵢ − 1` — asymmetric-pair half
//! of the [`super`] dispatcher.
//!
//! Production-grade `mul_add`-based implementation. The "naive" name refers
//! to the *algebraic form* (no rationalization), not the implementation
//! quality — every spatial multiplication is one rounded fma, and the
//! `t·t' − dot − 1` accumulation uses a single `mul_add` for the cancellation
//! step.
//!
//! # Why this form is here
//!
//! At asymmetric pairs (one point near origin, one far) the cancellation-free
//! [`super::stable::stable`] chain has worst-case absolute error in `u` of
//! `~ε · cosh²(r_max)`, while this naive form has only `~ε · cosh(r_max)`.
//! For origin-to-r=30 distance, that propagates through the asinh∘sqrt chain
//! to `cosh(r) × ` better d-error. Phase 5.3's boundary breakdown table
//! showed the cost; Phase 5.7's calibration JSON
//! (`crates/lorentz_vec/calibration/inner_dispatch.json`) pinned the
//! cutover threshold.
//!
//! # Why this form is *banned* from symmetric pairs
//!
//! At symmetric high-radius (two clustered points at `r ≈ 30`), `t·t' ≈
//! cosh²(r) ≈ 2.85e25` while `Σ xᵢyᵢ ≈ sinh²(r)` is the same magnitude.
//! Their difference is `O(1)`, and fp64's `ulp(2.85e25) ≈ 3e9` shreds the
//! result. Mishne et al. (2023) put the naive ceiling at `r ≈ 19`. The
//! dispatcher in [`super`] routes only asymmetric pairs here.
//!
//! # Direct external use forbidden
//!
//! `pub(crate)` — go through [`super::neg_inner_minus_one`] which dispatches
//! between this and [`super::stable::stable`] per the calibrated criterion.
//! Direct use at a symmetric pair would silently violate the radius-32
//! customer-facing contract.

use crate::scalar::LorentzScalar;
use crate::vec_ref::LorentzVecRef;

/// Naive Lorentz inner product `-⟨x,y⟩_L − 1 = t·t' − Σ xᵢyᵢ − 1`.
/// Computed in `f64` regardless of storage.
///
/// Returns `u = cosh(d) − 1`. Non-negative for on-manifold inputs; can round
/// to a tiny negative on near-self-pairs.
///
/// # Panics
/// Debug builds only, if `x.dim() != y.dim()`. Release returns a nonsense
/// value (treats one input as truncated/padded).
//
// `#[inline]` so LLVM can CSE the `x.time()` / `y.time()` reads with the
// dispatcher's already-loaded `t_x` / `t_y`. See `super::stable::stable`'s
// `#[inline]` rationale for the full argument.
#[inline]
pub(crate) fn naive<S: LorentzScalar>(x: LorentzVecRef<'_, S>, y: LorentzVecRef<'_, S>) -> f64 {
    debug_assert_eq!(
        x.dim(),
        y.dim(),
        "naive: dim mismatch x.dim={} y.dim={}",
        x.dim(),
        y.dim(),
    );
    let xs = x.spatial();
    let ys = y.spatial();

    // Σ xᵢ·yᵢ — one rounded fma per coord (vs two for mul + add).
    //
    // # Parallel-accumulator unroll (4-way, lane-striped)
    //
    // The single `dot_spatial` accumulator's serial fma chain bottlenecks
    // at FMA latency (~4c on Skylake/Zen) while modern CPUs *issue*
    // 2 fma/cycle — peak with one accumulator is ~0.25 fma/c. Splitting
    // across LANES partial accumulators that run independently lifts to
    // ~1 fma/cycle. Combined with the `+fma` target feature
    // (`.cargo/config.toml`) this is the scalar-ILP step the
    // `pulp`/`wide` SIMD parking-lot entry would build on.
    //
    // ## Lane assignment: position-mod-LANES (load-bearing)
    //
    // Lane `k` accumulates exactly the elements at indices `i ≡ k (mod LANES)`,
    // for any input length. The main loop's chunks_exact already routes
    // chunk-position `k` to lane `k`; the tail loop must route remainder-
    // index `k` to lane `k` as well, not to lane 0. This preserves the
    // `distance_invariant_under_zero_padding` contract (load-bearing for
    // dim-evolution tenants, see `distance.rs::tests`): trailing zeros add
    // `mul_add(0, 0, acc) = acc` to whichever lane they fall into.
    //
    // Bit-symmetric under (x, y) swap is preserved per-lane: IEEE-754
    // multiplication is commutative bit-exactly, so
    // `mul_add(xi, yi, acc) = mul_add(yi, xi, acc)` per pair, per lane.
    // Pairwise reduction is sign-symmetric. Pinned by the
    // `symmetric_under_argument_swap` proptest.
    const LANES: usize = 4;
    let mut dot_spatial_lanes = [0.0_f64; LANES];

    // Single zipped iterator (one induction variable / one end-condition
    // test per iter, vs the two-iterator-state penalty of separate
    // `x.next()` / `y.next()` polls). See `inner/stable.rs` for the
    // detailed rationale.
    for (xc, yc) in xs.chunks_exact(LANES).zip(ys.chunks_exact(LANES)) {
        // Inner loop fully unrolled by LLVM (LANES is const; chunks_exact
        // structurally guarantees slice length == LANES). Each lane's fma
        // chain is a fresh dependency.
        for k in 0..LANES {
            let xi = xc[k].to_f64();
            let yi = yc[k].to_f64();
            dot_spatial_lanes[k] = xi.mul_add(yi, dot_spatial_lanes[k]);
        }
    }

    // Tail: remainder-index `k` routes to lane `k` (load-bearing for
    // zero-pad invariance). Bounded loop (`< LANES` iterations).
    let xs_tail = xs.chunks_exact(LANES).remainder();
    let ys_tail = ys.chunks_exact(LANES).remainder();
    for (k, (&xi_s, &yi_s)) in xs_tail.iter().zip(ys_tail.iter()).enumerate() {
        let xi = xi_s.to_f64();
        let yi = yi_s.to_f64();
        dot_spatial_lanes[k] = xi.mul_add(yi, dot_spatial_lanes[k]);
    }

    // Pairwise reduction. Tighter error bound than serial left-fold; bit-
    // symmetric under argument swap (commutativity holds per-lane, and
    // round-to-nearest-even is sign-symmetric so sums commute under the
    // swap-induced sign flip).
    let dot_spatial = (dot_spatial_lanes[0] + dot_spatial_lanes[1])
        + (dot_spatial_lanes[2] + dot_spatial_lanes[3]);

    let t_x = x.time().to_f64();
    let t_y = y.time().to_f64();

    // u = t·t' − dot − 1. The cancellation between t·t' and dot is exactly
    // what makes this form sensitive to symmetric high-r pairs (where both
    // are O(cosh²(r)) and the result is O(1)). The dispatcher routes only
    // asymmetric pairs here, where one of the two operands is O(t_max) and
    // the other is small — no catastrophic cancellation.
    //
    // `t_x.mul_add(t_y, -dot_spatial)` is one rounded fma; `- 1.0` is one
    // more rounded sub. The subtraction by 1 is well-conditioned at the
    // asymmetric regime — `t_x·t_y − dot` is `O(t_max)`, and subtracting 1
    // costs at most ε relative precision.
    t_x.mul_add(t_y, -dot_spatial) - 1.0
}

#[cfg(test)]
mod tests {
    use super::super::stable;
    use super::*;
    use crate::vec::LorentzVec;
    use proptest::prelude::*;

    // ===== Algebraic correctness, focused on naive's native regime =====

    #[test]
    fn self_pair_at_origin_is_zero() {
        let v = LorentzVec::<f64>::origin(8);
        let u = naive(v.view(), v.view());
        assert_eq!(u, 0.0);
    }

    // Hand-checked asymmetric origin-to-radius geodesic. `x = origin`,
    // `y = (cosh r, sinh r, 0...)` along e₁, so `u = cosh(r) − 1` exactly.
    //
    // This is naive's native regime — `t_x = 1` makes `t_x·t_y = cosh r`
    // cleanly, no cancellation. Naive's relative error here is `≈ ε`,
    // tighter than stable's `ε·cosh r` factor at the same geometry.
    #[test]
    fn matches_cosh_minus_one_at_origin_to_radius() {
        for r in [0.5_f64, 1.0, 5.0, 10.0, 20.0, 30.0] {
            let mut spatial = vec![0.0_f64; 8];
            spatial[0] = r.sinh();
            let y = LorentzVec::<f64>::from_spatial(&spatial);
            let x = LorentzVec::<f64>::origin(8);
            let u = naive(x.view(), y.view());
            let expected = r.cosh() - 1.0;

            // Naive's relative error at origin-to-radius is ~ε; absolute is
            // ε·cosh(r). 8× safety for the two-fma chain.
            let abs_floor = 8.0 * f64::EPSILON * r.cosh().max(1.0);
            let tol = (expected.abs() * 1e-14).max(abs_floor);
            assert!(
                (u - expected).abs() < tol,
                "r={r}: u={u} expected={expected} diff={} tol={tol}",
                (u - expected).abs(),
            );
        }
    }

    // Pins that naive computes the *same* algebraic quantity as stable at low
    // radius (where both are sound). This replaces Phase 1's
    // `agrees_with_naive_at_low_radius` which relied on a `#[cfg(test)]`-only
    // hand-rolled naive impl; the actual `naive::naive` production function
    // now serves as the consistency reference for `stable::stable`. Without
    // this we'd only know the two are individually correct, not that they
    // computed the same algebraic quantity.
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn agrees_with_stable_at_low_radius(
            r_x in 0.0_f64..15.0,
            r_y in 0.0_f64..15.0,
            dir_x_seed in proptest::collection::vec(-1.0_f64..1.0, 2..16),
            dir_y_seed in proptest::collection::vec(-1.0_f64..1.0, 2..16),
        ) {
            let dim = dir_x_seed.len().min(dir_y_seed.len());
            let dx = &dir_x_seed[..dim];
            let dy = &dir_y_seed[..dim];
            let nx: f64 = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
            let ny: f64 = dy.iter().map(|x| x * x).sum::<f64>().sqrt();
            prop_assume!(nx > 1e-3 && ny > 1e-3);
            let x = crate::test_helpers::point_at_radius(dx, r_x);
            let y = crate::test_helpers::point_at_radius(dy, r_y);
            let u_naive = naive(x.view(), y.view());
            let u_stable = stable::stable(x.view(), y.view());
            // Stable's envelope dominates at asymmetric configs:
            // ~ε·max(t_x², t_y²). 16× safety for chain composition.
            let scale = x.time().powi(2).max(y.time().powi(2)).max(1.0);
            let tol = 16.0 * f64::EPSILON * scale;
            prop_assert!(
                (u_stable - u_naive).abs() < tol,
                "stable={u_stable} naive={u_naive} diff={} r_x={r_x} r_y={r_y} tol={tol}",
                (u_stable - u_naive).abs(),
            );
        }
    }

    // Argument swap is bit-symmetric: t_x·t_y = t_y·t_x and Σxᵢyᵢ = Σyᵢxᵢ
    // by fp commutativity (mul_add of (a,b,c) and (b,a,c) round identically
    // by IEEE 754). Result must be bit-equal, not approx.
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn symmetric_under_argument_swap(
            spatial_x in proptest::collection::vec(-100.0_f64..100.0, 2..16),
            spatial_y in proptest::collection::vec(-100.0_f64..100.0, 2..16),
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
            let u_xy = naive(x.view(), y.view());
            let u_yx = naive(y.view(), x.view());
            prop_assert_eq!(u_xy.to_bits(), u_yx.to_bits());
        }
    }
}
