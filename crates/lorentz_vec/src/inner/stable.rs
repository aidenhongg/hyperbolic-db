//! Cancellation-free Lorentz inner product chain — symmetric-pair half of
//! the [`super`] dispatcher.
//!
//! # Why
//!
//! At symmetric high-radius pairs (two clustered points at `r ≈ 30`), the
//! naive form's `t·t' − Σxᵢyᵢ` cancels two `cosh²(r)`-magnitude operands to
//! produce an `O(1)` result, losing 14+ orders to ULP noise. Mishne et al.
//! (2023) put the naive ceiling at `r ≈ 19`. The cancellation-free form here
//! lifts that to `r ≈ 32` for the symmetric regime.
//!
//! # The cancellation-free form
//!
//! ```text
//! u  =  -⟨x,y⟩_L − 1  =  (‖x_s − y_s‖²  −  (x₀ − y₀)²) / 2
//! (x₀ − y₀)  =  ⟨x_s + y_s, x_s − y_s⟩ / (x₀ + y₀)
//! ```
//!
//! Both terms are non-negative same-order squares. The rationalization for
//! `(x₀ − y₀)` replaces a difference of large nearly-equal numbers with a
//! sum-divided-by-sum where every intermediate is well-conditioned.
//!
//! # Error envelope (symmetric pairs)
//!
//! Absolute error in `u` is bounded by `ε_mach · max(t_x², t_y²)`. At
//! symmetric pairs (`t_x ≈ t_y`) this is `ε · cosh²(r)`, which keeps the
//! relative precision tight for the DB-cluster case (`u ≈ ε² · cosh²(r)`,
//! relative err `≈ 1`) and dominates `|u|` only when `u` itself is at the
//! noise floor.
//!
//! # When this form is *worse* than naive
//!
//! At asymmetric pairs (one point near origin, one far) stable's
//! `O(t_max²)` envelope dominates `u`'s `O(t_max)` magnitude, so the naive
//! form is `cosh(r_max)×` tighter. The dispatcher in [`super`] routes those
//! pairs to [`super::naive::naive`] instead. See [`super`]'s docstring and
//! `crates/lorentz_vec/calibration/inner_dispatch.json` for the calibrated
//! cutover criterion.

use crate::scalar::LorentzScalar;
use crate::vec_ref::LorentzVecRef;

/// Cancellation-free `-⟨x,y⟩_L − 1`. Computed in `f64` regardless of storage.
///
/// Returns `u = cosh(d) − 1`. Non-negative for on-manifold inputs; can round
/// to a tiny negative on near-self-pairs (caller's responsibility to clamp;
/// downstream compute APIs use the NaN-preserving `if u < 0.0 { 0.0 }`
/// convention).
///
/// Direct external use is forbidden by `pub(crate)` — go through
/// [`super::neg_inner_minus_one`] which dispatches between this and
/// [`super::naive::naive`] per the calibrated criterion.
///
/// # Panics
/// Debug builds only, if `x.dim() != y.dim()`. Release returns a nonsense
/// value (treats one input as truncated/padded).
//
// `#[inline]` so LLVM can CSE the `x.time()` / `y.time()` reads with the
// dispatcher's `t_x` / `t_y` (already loaded for the asymmetric criterion
// at `super::neg_inner_minus_one`) — without inlining, those become four
// `data[0]` loads per pair on f32 storage instead of two. Spec §8's
// "no `#[inline]` on public APIs" rule does not apply here: this is a
// `pub(crate)` dispatch sub-helper, not a public compute API, and its only
// caller (the dispatcher) is already `#[inline]`.
#[inline]
pub(crate) fn stable<S: LorentzScalar>(x: LorentzVecRef<'_, S>, y: LorentzVecRef<'_, S>) -> f64 {
    debug_assert_eq!(
        x.dim(),
        y.dim(),
        "stable: dim mismatch x.dim={} y.dim={}",
        x.dim(),
        y.dim(),
    );
    let xs = x.spatial();
    let ys = y.spatial();

    // Single pass over (‖x_s − y_s‖², ⟨x_s + y_s, x_s − y_s⟩). Algebraically
    // the second is Σ(xᵢ² − yᵢ²); we keep sum-of-products form so each
    // component stays well-conditioned. Explicit `mul_add` is one rounded FMA
    // (vs. two rounded ops for mul+add) and sidesteps LLVM's contract pass
    // under strict-fp.
    //
    // # Parallel-accumulator unroll (4-way, lane-striped)
    //
    // The two output reductions (`diff_norm_sq`, `sum_diff_dot`) form
    // independent loop-carried fma chains. Each chain's serial dependency
    // bottlenecks at FMA latency (~4c on Skylake/Zen) when modern CPUs can
    // *issue* 2 fma/cycle — peak throughput would be ~0.5 fma/c with one
    // accumulator per reduction. Splitting each chain across LANES partial
    // accumulators that run independently lifts the bottleneck to
    // ~2 fma/cycle on dim ≥ 16. Combined with the `+fma` target feature
    // (`.cargo/config.toml`) this is the scalar-ILP step that the
    // `pulp`/`wide` SIMD parking-lot entry would build on.
    //
    // ## Lane assignment: position-mod-LANES (load-bearing)
    //
    // Lane `k` accumulates exactly the elements at indices `i ≡ k (mod LANES)`,
    // for any input length. The main loop's chunks_exact already routes
    // chunk-position `k` to lane `k`; the **tail loop must route remainder-
    // index `k` to lane `k` as well**, not to lane 0. This preserves the
    // `distance_invariant_under_zero_padding` contract (load-bearing for
    // dim-evolution tenants, see `distance.rs::tests`): trailing zeros add
    // `mul_add(0, 0, acc) = acc` to whichever lane they fall into, so a
    // dim=7 input and dim=7+pad input produce bit-identical partial sums
    // per lane → bit-identical reduction.
    //
    // ## Bit-symmetry under (x, y) swap is preserved
    //
    // Per-lane: `mul_add(s, ±d, ±acc)` chains negate exactly when both `d`
    // and `acc` flip sign together (round-to-nearest-even is sign-symmetric,
    // and IEEE-754 negation is exact). So each `sum_diff_dot_lanes[k]`'s
    // swap value is the bit-exact negation of its original. The reduction
    // `(sum_diff_dot_lanes[0]+...) + (sum_diff_dot_lanes[2]+...)` composes
    // through round-to-nearest-even sign symmetry, and the final step
    // `dt² = sum_diff_dot² / t_sum²` collapses the sign flip — so
    // `stable(x, y).to_bits() == stable(y, x).to_bits()` (pinned by the
    // `symmetric_under_argument_swap` proptest).
    //
    // ## Reduction order vs serial form
    //
    // The serial form was a left-fold; the parallel form is a chunked
    // pairwise reduction. Per-pair fp results may differ by 1–2 ULP at the
    // noise floor on inputs ≥ 4 elements, but pairwise reduction has a
    // strictly tighter error bound than left-fold (Higham, *Accuracy and
    // Stability of Numerical Algorithms*, §4.2). All envelope-based
    // property tests hold; bit-exact tests are argument-swap, self-pair,
    // and zero-pad invariance — all structurally preserved.
    const LANES: usize = 4;
    let mut diff_norm_sq_lanes = [0.0_f64; LANES];
    let mut sum_diff_dot_lanes = [0.0_f64; LANES];

    // Single zipped iterator. The prior `while let (Some(xc), Some(yc)) =
    // (x.next(), y.next())` form held two independent `ChunksExact` state
    // machines and a hidden divergence path LLVM couldn't prove dead under
    // the equal-length precondition (debug_assert_eq is release-elided).
    // The zipped form collapses to one iterator state — single induction
    // variable, single end-condition test per iter — which lets LLVM
    // surface the trip count as a known multiple-of-LANES.
    for (xc, yc) in xs.chunks_exact(LANES).zip(ys.chunks_exact(LANES)) {
        // Inner loop fully unrolled by LLVM (LANES is const; chunks_exact
        // structurally guarantees slice length == LANES, so xc[k] elides
        // the bounds check). Each lane's fma chain is a fresh dependency,
        // letting the OoO core schedule LANES fmas in flight per cycle.
        for k in 0..LANES {
            let xi = xc[k].to_f64();
            let yi = yc[k].to_f64();
            let d = xi - yi;
            let s = xi + yi;
            diff_norm_sq_lanes[k] = d.mul_add(d, diff_norm_sq_lanes[k]);
            sum_diff_dot_lanes[k] = s.mul_add(d, sum_diff_dot_lanes[k]);
        }
    }

    // Tail: remainder-index `k` routes to lane `k` (NOT lane 0). See the
    // "Lane assignment" note above. Bounded loop (`< LANES` iterations);
    // LLVM unrolls. Re-creating ChunksExact iterators just to call
    // `.remainder()` is a single slice arithmetic op (`&xs[len/LANES*LANES..]`),
    // not an iteration.
    let xs_tail = xs.chunks_exact(LANES).remainder();
    let ys_tail = ys.chunks_exact(LANES).remainder();
    for (k, (&xi_s, &yi_s)) in xs_tail.iter().zip(ys_tail.iter()).enumerate() {
        let xi = xi_s.to_f64();
        let yi = yi_s.to_f64();
        let d = xi - yi;
        let s = xi + yi;
        diff_norm_sq_lanes[k] = d.mul_add(d, diff_norm_sq_lanes[k]);
        sum_diff_dot_lanes[k] = s.mul_add(d, sum_diff_dot_lanes[k]);
    }

    // Pairwise reduction. Tighter error bound than serial left-fold;
    // bit-symmetric under argument swap (per-lane sign-flip composes through
    // round-to-nearest-even, see the "Bit-symmetry" note above).
    let diff_norm_sq = (diff_norm_sq_lanes[0] + diff_norm_sq_lanes[1])
        + (diff_norm_sq_lanes[2] + diff_norm_sq_lanes[3]);
    let sum_diff_dot = (sum_diff_dot_lanes[0] + sum_diff_dot_lanes[1])
        + (sum_diff_dot_lanes[2] + sum_diff_dot_lanes[3]);

    let x0 = x.time().to_f64();
    let y0 = y.time().to_f64();

    // (x₀ − y₀) via rationalization. (x₀ + y₀) ≥ 2 on valid upper-sheet
    // inputs (each tᵢ ≥ 1) — no near-zero division. Tampered input via
    // from_slice_unchecked: caller bears the result.
    let dt = sum_diff_dot / (x0 + y0);

    // Final cancellation-prone subtraction. `mul_add(-dt, diff_norm_sq)` is
    // one rounded op (vs. two for mul + sub) at the step the rationalization
    // exists to protect. `* 0.5` is exact (power of two).
    dt.mul_add(-dt, diff_norm_sq) * 0.5
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::point_at_radius;
    use crate::vec::LorentzVec;
    use proptest::prelude::*;

    // ===== Algebraic correctness, focused on stable's native regime =====

    #[test]
    fn self_pair_at_origin_is_zero() {
        let v = LorentzVec::<f64>::origin(8);
        let u = stable(v.view(), v.view());
        assert_eq!(u, 0.0);
    }

    // Critical: at r=30 the naive form would shred precision; stable must
    // recover u ≈ 0 within 1e-12. Load-bearing vs. Mishne 2023.
    #[test]
    fn radius_30_self_pair_recovers_zero() {
        let r = 30.0_f64;
        let mut dir = vec![0.0_f64; 16];
        dir[0] = 1.0;
        dir[3] = 0.5;
        dir[7] = -0.7;
        let v = point_at_radius(&dir, r);
        let u = stable(v.view(), v.view());
        assert!(u.abs() < 1e-12, "radius-30 self-pair u={u}");
        // For scale: t² ≈ |s|² ≈ 2.85e25; naive would be ulp-noisy on order 1e9.
    }

    // Hand-checked symmetric geodesic: x and y at the same radius `r` along
    // ±e₁. d(x, y) = 2r → u = cosh(2r) − 1. This is stable's native domain
    // (symmetric pair); the asymmetric origin-to-radius variant lives at
    // `super::naive::tests` since the dispatcher routes it to naive.
    #[test]
    fn matches_cosh_minus_one_at_known_symmetric_geodesic() {
        for r in [0.5_f64, 1.0, 5.0, 10.0, 15.0] {
            let mut sx = vec![0.0_f64; 8];
            sx[0] = r.sinh();
            let mut sy = vec![0.0_f64; 8];
            sy[0] = -r.sinh();
            let x = LorentzVec::<f64>::from_spatial(&sx);
            let y = LorentzVec::<f64>::from_spatial(&sy);
            let u = stable(x.view(), y.view());
            let expected = (2.0 * r).cosh() - 1.0;

            // Symmetric envelope: ε·cosh²(r) at the final cancellation step.
            // 8× safety for the chain of fma/divide/multiply.
            let abs_floor = 8.0 * f64::EPSILON * r.cosh().powi(2).max(1.0);
            let tol = (expected.abs() * 1e-12).max(abs_floor);
            assert!(
                (u - expected).abs() < tol,
                "r={r}: u={u} expected={expected} diff={} tol={tol}",
                (u - expected).abs(),
            );
        }
    }

    // Phase 1 spec: ⟨x,x⟩_L ≈ -1 (so u ≈ 0) at radius ≤ 30, eps 1e-12.
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn self_pair_zero_at_radius_le_30(
            radius in 0.0_f64..30.0,
            dir_seed in proptest::collection::vec(-1.0_f64..1.0, 2..32),
        ) {
            let norm: f64 = dir_seed.iter().map(|x| x * x).sum::<f64>().sqrt();
            prop_assume!(norm > 1e-3);
            let v = point_at_radius(&dir_seed, radius);
            let u = stable(v.view(), v.view());
            prop_assert!(
                u.abs() < 1e-12,
                "self-pair u must be ≈ 0 (got {u}); radius={radius} dim={}",
                dir_seed.len(),
            );
        }
    }

    // Cross-pair non-negativity at symmetric radius (r_x = r_y). Stable's
    // envelope tightens at symmetric pairs; allowing the full r ≤ 30 range
    // would surface stable's `ε·cosh²(r)` envelope at asymmetric configs
    // (which the dispatcher routes to naive instead).
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        #[test]
        fn cross_pair_non_negative_at_symmetric_radius_le_30(
            r in 0.0_f64..30.0,
            dir_x_seed in proptest::collection::vec(-1.0_f64..1.0, 2..32),
            dir_y_seed in proptest::collection::vec(-1.0_f64..1.0, 2..32),
        ) {
            let dim = dir_x_seed.len().min(dir_y_seed.len());
            let dx = &dir_x_seed[..dim];
            let dy = &dir_y_seed[..dim];
            let nx: f64 = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
            let ny: f64 = dy.iter().map(|x| x * x).sum::<f64>().sqrt();
            prop_assume!(nx > 1e-3 && ny > 1e-3);
            let x = point_at_radius(dx, r);
            let y = point_at_radius(dy, r);
            let u = stable(x.view(), y.view());
            prop_assert!(
                u >= -1e-12,
                "u must be ≥ 0 (got {u}); r={r}",
            );
        }
    }

    // Argument swap squares the same dt², so result is bit-equal (not approx).
    // Holds at all radii since the algebra is symmetric in (x, y) — proptest
    // covers both symmetric and asymmetric configurations to pin the
    // bit-equality property of the chain itself.
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn symmetric_under_argument_swap(
            r_x in 0.0_f64..30.0,
            r_y in 0.0_f64..30.0,
            dir_x_seed in proptest::collection::vec(-1.0_f64..1.0, 2..32),
            dir_y_seed in proptest::collection::vec(-1.0_f64..1.0, 2..32),
        ) {
            let dim = dir_x_seed.len().min(dir_y_seed.len());
            let dx = &dir_x_seed[..dim];
            let dy = &dir_y_seed[..dim];
            let nx: f64 = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
            let ny: f64 = dy.iter().map(|x| x * x).sum::<f64>().sqrt();
            prop_assume!(nx > 1e-3 && ny > 1e-3);
            let x = point_at_radius(dx, r_x);
            let y = point_at_radius(dy, r_y);
            let u_xy = stable(x.view(), y.view());
            let u_yx = stable(y.view(), x.view());
            prop_assert_eq!(u_xy.to_bits(), u_yx.to_bits());
        }
    }

    // u is invariant under spatial rotations (Lorentz isometries fixing the
    // time axis). The (e₀, e₁) plane suffices — any orthogonal transform
    // factors through 2-plane rotations. Symmetric configurations (r_x = r_y)
    // keep the test in stable's native regime.
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn invariant_under_spatial_rotation(
            r in 0.0_f64..30.0,
            dir_x_seed in proptest::collection::vec(-1.0_f64..1.0, 4..16),
            dir_y_seed in proptest::collection::vec(-1.0_f64..1.0, 4..16),
            theta in 0.0_f64..std::f64::consts::TAU,
        ) {
            let dim = dir_x_seed.len().min(dir_y_seed.len());
            let dx = &dir_x_seed[..dim];
            let dy = &dir_y_seed[..dim];
            let nx: f64 = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
            let ny: f64 = dy.iter().map(|x| x * x).sum::<f64>().sqrt();
            prop_assume!(nx > 1e-3 && ny > 1e-3);
            let x = point_at_radius(dx, r);
            let y = point_at_radius(dy, r);
            let u_pre = stable(x.view(), y.view());

            let rotate_in_e01 = |v: &LorentzVec<f64>| {
                let mut s = v.spatial().to_vec();
                let (c, st) = (theta.cos(), theta.sin());
                let new0 = c * s[0] - st * s[1];
                let new1 = st * s[0] + c * s[1];
                s[0] = new0;
                s[1] = new1;
                LorentzVec::<f64>::from_spatial(&s)
            };
            let x_rot = rotate_in_e01(&x);
            let y_rot = rotate_in_e01(&y);
            let u_post = stable(x_rot.view(), y_rot.view());

            let envelope = 32.0
                * f64::EPSILON
                * r.sinh().powi(2).max(1.0);
            prop_assert!(
                (u_pre - u_post).abs() < envelope,
                "u_pre={u_pre} u_post={u_post} diff={} envelope={envelope} θ={theta}",
                (u_pre - u_post).abs(),
            );
        }
    }

    // Triangle inequality in cosh form. Symmetric all-three-points-at-radius-r
    // configuration keeps stable in its native regime; the full triangle
    // inequality across mixed radii is covered by the d-form proptest in
    // `tests/property.rs::distance_exact_triangle_inequality` which uses the
    // dispatcher.
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(128))]

        #[test]
        fn triangle_inequality_cosh_form_symmetric(
            r in 0.0_f64..30.0,
            dir_x_seed in proptest::collection::vec(-1.0_f64..1.0, 4..12),
            dir_y_seed in proptest::collection::vec(-1.0_f64..1.0, 4..12),
            dir_z_seed in proptest::collection::vec(-1.0_f64..1.0, 4..12),
        ) {
            let dim = dir_x_seed
                .len()
                .min(dir_y_seed.len())
                .min(dir_z_seed.len());
            let dx = &dir_x_seed[..dim];
            let dy = &dir_y_seed[..dim];
            let dz = &dir_z_seed[..dim];
            let nx: f64 = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
            let ny: f64 = dy.iter().map(|x| x * x).sum::<f64>().sqrt();
            let nz: f64 = dz.iter().map(|x| x * x).sum::<f64>().sqrt();
            prop_assume!(nx > 1e-3 && ny > 1e-3 && nz > 1e-3);

            let x = point_at_radius(dx, r);
            let y = point_at_radius(dy, r);
            let z = point_at_radius(dz, r);

            let u_xy = stable(x.view(), y.view()).max(0.0);
            let u_yz = stable(y.view(), z.view()).max(0.0);
            let u_xz = stable(x.view(), z.view()).max(0.0);

            let lhs = 1.0 + u_xz;
            let rhs = (1.0 + u_xy) * (1.0 + u_yz)
                + (u_xy * (2.0 + u_xy)).sqrt() * (u_yz * (2.0 + u_yz)).sqrt();
            let slack = rhs.abs() * 1e-10 + 1e-10;
            prop_assert!(
                lhs <= rhs + slack,
                "triangle violation: lhs={lhs} rhs={rhs} slack={slack} \
                 (u_xy={u_xy} u_yz={u_yz} u_xz={u_xz})",
            );
        }
    }

    // f32 vs f64 storage on the same spatial inputs must agree within fp32
    // tolerance. Symmetric geometry keeps stable in its native regime.
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn storage_consistency_f32_vs_f64(
            spatial_x in proptest::collection::vec(-1e3_f32..1e3, 2..16),
            spatial_y in proptest::collection::vec(-1e3_f32..1e3, 2..16),
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let sx32 = &spatial_x[..dim];
            let sy32 = &spatial_y[..dim];
            let sx64: Vec<f64> = sx32.iter().map(|&v| v as f64).collect();
            let sy64: Vec<f64> = sy32.iter().map(|&v| v as f64).collect();

            let x32 = LorentzVec::<f32>::from_spatial(sx32);
            let y32 = LorentzVec::<f32>::from_spatial(sy32);
            let x64 = LorentzVec::<f64>::from_spatial(&sx64);
            let y64 = LorentzVec::<f64>::from_spatial(&sy64);

            let u32 = stable(x32.view(), y32.view());
            let u64 = stable(x64.view(), y64.view());

            let max_t_sq = x64.time().powi(2).max(y64.time().powi(2));
            let slack = 8.0 * (f32::EPSILON as f64) * max_t_sq.max(1.0);
            prop_assert!(
                (u32 - u64).abs() < slack,
                "u32={u32} u64={u64} diff={} slack={slack}",
                (u32 - u64).abs(),
            );
        }
    }
}
