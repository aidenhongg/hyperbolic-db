//! Geodesic distance on the upper hyperboloid sheet.
//!
//! Single closed-form distance: `d(x, y) = asinh(√(u(2 + u)))` where
//! `u = -⟨x,y⟩_L − 1`. Validated by Phase-2 mpmath ULP fixtures and the
//! Phase-1 inner-product property suite.
//!
//! # Why `asinh(√(u(2+u)))` and not `acosh(1 + u)`?
//!
//! Both are mathematically equal: `cosh(d) = 1 + u`, `sinh(d) = √(u(2+u))`,
//! so `d = acosh(1+u) = asinh(√(u(2+u)))`. But `acosh(1+u)` evaluates the
//! ill-conditioned `1 + u` for u → 0 (the `1 + tiny` cancellation we
//! built `inner::stable` to avoid in the first place); the asinh form's argument
//! `√(u(2+u)) ≈ √(2u)` stays well-conditioned all the way to 0. Same
//! design principle as the cancellation-free Lorentz inner product.
//!
//! # u clamping
//!
//! For valid on-manifold inputs `u ≥ 0` algebraically, but fp roundoff at
//! u → 0 (near-self-pairs) can yield tiny negatives — `inner/stable.rs`'s
//! `cross_pair_non_negative` test allows `u ≥ -1e-12`. We clamp via
//! `if u < 0.0 { 0.0 } else { u }` to avoid `√(negative) = NaN`.
//!
//! That form is deliberate: `u.max(0.0)` would silently swallow NaN by
//! IEEE-754 (`max(NaN, 0.0) = 0.0`), turning a NaN-bearing
//! `from_slice_unchecked` input into a spurious `d = 0` instead of
//! propagating NaN. The if-else preserves NaN (since `NaN < 0.0` is false,
//! the else branch returns u) — matching the GIGO contract that
//! `from_slice_unchecked` documents.

use crate::inner::neg_inner_minus_one;
use crate::scalar::LorentzScalar;
use crate::vec_ref::LorentzVecRef;

/// Geodesic distance on `H^n` (Lorentz model, K = 1).
///
/// Single closed form `asinh(√(u(2 + u)))`, `u = -⟨x,y⟩_L − 1`. Computed in
/// `f64` regardless of storage type. Returns `0.0` for self-pairs (and for
/// near-self-pairs whose `u` rounds to a tiny negative).
///
/// Takes [`LorentzVecRef<'_, S>`] to admit owned-vector callers (via
/// [`LorentzVec::view`](crate::LorentzVec::view)) and mmap callers (via
/// [`LorentzVecRef::from_slice_unchecked`]) on the same kernel surface
/// — see crate-level docs.
///
/// # Panics
/// Debug builds only (`debug_assert_on_manifold`):
/// - if `x` or `y` is off-manifold past the `1e-3` residual threshold;
/// - if `x.dim() != y.dim()` (via the inner product's debug_assert).
///
/// # Example
/// ```
/// use lorentz_vec::{distance_exact, LorentzVec};
///
/// let o = LorentzVec::<f64>::origin(4);
/// let mut s = vec![0.0_f64; 4];
/// s[0] = 5.0_f64.sinh();
/// let p = LorentzVec::<f64>::from_spatial(&s);
/// let d = distance_exact(o.view(), p.view());
/// assert!((d - 5.0).abs() < 1e-13);
/// ```
pub fn distance_exact<S: LorentzScalar>(x: LorentzVecRef<'_, S>, y: LorentzVecRef<'_, S>) -> f64 {
    x.debug_assert_on_manifold();
    y.debug_assert_on_manifold();
    let u = neg_inner_minus_one(x, y);
    // NaN-preserving clamp: see module docs.
    let u = if u < 0.0 { 0.0 } else { u };
    // u(2+u) = u² + 2u, evaluated as one fma to spend one rounding instead
    // of two (matters at small u where the chain's relative precision
    // matters most). 2.0 * u is exact (mul by power-of-two).
    let radicand = u.mul_add(u, 2.0 * u);
    radicand.sqrt().asinh()
}

/// Monotone-in-distance surrogate: returns `u = -⟨x,y⟩_L − 1` directly.
///
/// Skips the `asinh` and `sqrt` of [`distance_exact`]. Both are strictly
/// monotone on `[0, ∞)`, so KNN ranking by `distance_fast` is identical to
/// ranking by `distance_exact`. **Not** a distance — see `docs/spec.md` §7
/// for performance expectations and the contract.
///
/// May return tiny negatives at `u ≈ 0` (fp roundoff for near-self-pairs);
/// callers using this for ranking are not affected, but downstream code
/// expecting non-negativity should clamp.
///
/// # Panics
/// Debug builds only (`debug_assert_on_manifold`); same conditions as
/// [`distance_exact`].
pub fn distance_fast<S: LorentzScalar>(x: LorentzVecRef<'_, S>, y: LorentzVecRef<'_, S>) -> f64 {
    x.debug_assert_on_manifold();
    y.debug_assert_on_manifold();
    neg_inner_minus_one(x, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vec::LorentzVec;
    use proptest::prelude::*;

    // ===========================================================================
    // Helpers
    // ===========================================================================

    /// Apply a Lorentz boost of rapidity `α` along the `e₁` axis.
    ///
    /// Boosts are the canonical hyperbolic isometries — `⟨x, y⟩_L` (and so
    /// `u` and `d`) is exactly preserved, modulo fp roundoff in the boost
    /// coordinates themselves. Concretely:
    ///
    /// `(t, s_0, s_1, …, s_{n−1}) ↦ (cα·t + sα·s_0, sα·t + cα·s_0, s_1, …, s_{n−1})`
    ///
    /// Output is on-manifold by construction, so we use `from_slice_unchecked`
    /// to avoid re-projecting (which would inject extra roundoff and dilute
    /// the invariance test).
    fn boost_along_e1(v: &LorentzVec<f64>, alpha: f64) -> LorentzVec<f64> {
        let s = v.spatial();
        let (ca, sa) = (alpha.cosh(), alpha.sinh());
        let mut data = Vec::with_capacity(1 + s.len());
        data.push(ca.mul_add(v.time(), sa * s[0]));
        data.push(sa.mul_add(v.time(), ca * s[0]));
        data.extend_from_slice(&s[1..]);
        LorentzVec::<f64>::from_slice_unchecked(&data)
    }

    // ===========================================================================
    // Basic correctness
    // ===========================================================================

    #[test]
    fn self_pair_at_origin_is_zero_exactly() {
        let v = LorentzVec::<f64>::origin(8);
        assert_eq!(distance_exact(v.view(), v.view()), 0.0);
    }

    #[test]
    fn self_pair_at_high_radius_is_zero() {
        // r = 30 self-pair: u is computed to exactly 0 (diff_norm_sq = 0
        // bit-exactly, dt = 0/x0 = 0). Distance must be exactly 0, not
        // ULP-noise away.
        let mut s = vec![0.0_f64; 8];
        s[0] = 30.0_f64.sinh();
        let v = LorentzVec::<f64>::from_spatial(&s);
        assert_eq!(distance_exact(v.view(), v.view()), 0.0);
    }

    #[test]
    fn origin_to_radius_r_returns_r() {
        // Direct formula sanity. Hand-derived d from y = (cosh r, sinh r,
        // 0...): u = cosh(r) − 1, sinh(d) = √(u(2+u)) = sinh(r), d = r.
        //
        // Post-Phase-5.7 hybrid: origin-to-radius is the canonical asymmetric
        // case (`t_min = 1`, ratio = cosh(r) > 1.25 for r ≥ 0.7), so the
        // dispatcher routes naive. Naive's relative error in u is ~ε at
        // origin-to-radius (`t·cosh(r) − 0 − 1` has no catastrophic
        // cancellation when t = 1), and the asinh∘sqrt chain compresses the
        // resulting absolute err `~ε·cosh(r)` to a d-err of `~ε·cosh(r)/sinh(r)`
        // ≈ ε at large r. Tolerances tighten by 5–10 orders vs the pre-5.7
        // stable envelope.
        for (r, abs_tol) in [
            (0.001_f64, 1e-15),
            (0.1, 1e-14),
            (1.0, 1e-13),
            (5.0, 1e-13),
            (10.0, 1e-13),
            (20.0, 1e-13),
            (30.0, 1e-12),
        ] {
            let mut s = vec![0.0_f64; 8];
            s[0] = r.sinh();
            let y = LorentzVec::<f64>::from_spatial(&s);
            let x = LorentzVec::<f64>::origin(8);
            let d = distance_exact(x.view(), y.view());
            let err = (d - r).abs();
            assert!(err < abs_tol, "r={r}: d={d} err={err} tol={abs_tol}");
        }
    }

    #[test]
    fn distance_at_small_radius_is_close_to_radius() {
        // d → r as r → 0 (locally Euclidean limit). Tests small-u handling
        // in the asinh∘sqrt chain.
        for r in [1e-1_f64, 1e-3, 1e-6, 1e-9] {
            let mut s = vec![0.0_f64; 4];
            s[0] = r.sinh();
            let y = LorentzVec::<f64>::from_spatial(&s);
            let x = LorentzVec::<f64>::origin(4);
            let d = distance_exact(x.view(), y.view());
            // The chain stays well-conditioned at small u since asinh and
            // sqrt have no cancellation at 0.
            let rel = (d - r).abs() / r;
            assert!(rel < 1e-13, "r={r}: d={d} rel={rel}");
        }
    }

    // ===========================================================================
    // API contract
    // ===========================================================================

    #[test]
    fn distance_is_bit_symmetric() {
        // Inner product's dt² is bit-symmetric (dt = (sum_diff_dot)/(x0+y0),
        // the swap negates sum_diff_dot, dt² invariant). diff_norm_sq is
        // bit-symmetric in (xs, ys). So u, the radicand, sqrt, asinh chain
        // are all bit-symmetric. distance_exact must agree to bit, not just ULP.
        let x = LorentzVec::<f64>::from_spatial(&[1.0, 2.0, 3.0, -1.5]);
        let y = LorentzVec::<f64>::from_spatial(&[3.0, -1.0, 2.0, 0.5]);
        let d_xy = distance_exact(x.view(), y.view());
        let d_yx = distance_exact(y.view(), x.view());
        assert_eq!(d_xy.to_bits(), d_yx.to_bits());
    }

    #[test]
    fn distance_fast_returns_inner_product_directly() {
        // distance_fast must equal neg_inner_minus_one — bit-exact, not
        // approximate. Pins the "skips asinh + sqrt" guarantee.
        let x = LorentzVec::<f64>::from_spatial(&[1.0, 2.0, 3.0]);
        let y = LorentzVec::<f64>::from_spatial(&[3.0, -1.0, 2.0]);
        assert_eq!(
            distance_fast(x.view(), y.view()),
            neg_inner_minus_one(x.view(), y.view())
        );
    }

    // ===========================================================================
    // KNN ranking layer (HNSW / cover-tree pruning depends on these)
    // ===========================================================================

    #[test]
    fn distance_fast_monotone_with_distance_exact() {
        // Rank candidates by both surrogates; orderings must match.
        let q = LorentzVec::<f64>::origin(4);
        let pairs: Vec<(f64, f64)> = [0.05_f64, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0]
            .into_iter()
            .map(|r| {
                let mut s = vec![0.0_f64; 4];
                s[0] = r.sinh();
                let p = LorentzVec::<f64>::from_spatial(&s);
                (
                    distance_fast(q.view(), p.view()),
                    distance_exact(q.view(), p.view()),
                )
            })
            .collect();
        for i in 1..pairs.len() {
            assert!(pairs[i].0 > pairs[i - 1].0, "u not monotone: {pairs:?}");
            assert!(pairs[i].1 > pairs[i - 1].1, "d not monotone: {pairs:?}");
        }
        // Rank by u, then re-rank by d, must agree.
        let mut ranked_by_u: Vec<usize> = (0..pairs.len()).collect();
        ranked_by_u.sort_by(|&a, &b| pairs[a].0.partial_cmp(&pairs[b].0).unwrap());
        let mut ranked_by_d: Vec<usize> = (0..pairs.len()).collect();
        ranked_by_d.sort_by(|&a, &b| pairs[a].1.partial_cmp(&pairs[b].1).unwrap());
        assert_eq!(ranked_by_u, ranked_by_d);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        // distance_exact is mathematically `asinh(√(u(2+u)))` where u =
        // distance_fast. For an HNSW that prunes by distance_fast and
        // re-ranks the survivors by distance_exact, both calls must hit the
        // *same* u from the inner product — a `distance_fast` that, say,
        // started accidentally returning a different u (a refactor bug) would
        // silently corrupt the re-rank stage. Pinned bit-exact across random
        // inputs.
        #[test]
        fn distance_fast_composes_to_distance_exact_bit_exact(
            spatial_x in proptest::collection::vec(-100.0_f64..100.0, 2..16),
            spatial_y in proptest::collection::vec(-100.0_f64..100.0, 2..16),
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);

            let u = distance_fast(x.view(), y.view());
            // Mirror distance_exact's clamp + chain *exactly* — any drift
            // here is a bug in this test, not the impl.
            let u_clamped = if u < 0.0 { 0.0 } else { u };
            let d_via_fast = u_clamped
                .mul_add(u_clamped, 2.0 * u_clamped)
                .sqrt()
                .asinh();
            let d_direct = distance_exact(x.view(), y.view());

            prop_assert_eq!(
                d_direct.to_bits(),
                d_via_fast.to_bits(),
                "d_direct={} d_via_fast={}", d_direct, d_via_fast,
            );
        }
    }

    // ===========================================================================
    // Lorentz isometries — DB ingest/egress must commute with the metric
    // ===========================================================================
    //
    // Whitening, recentering, and basis-change preprocessing applied during
    // ingest are Lorentz isometries under the DB's invariance contract: the
    // metric must commute with them, otherwise KNN ranking degrades silently
    // when downstream code re-bases the coordinate system. The boost test is
    // the strongest of the three — it exercises mixing of the time component
    // with a spatial direction, which sign-flip / rotation tests cannot.

    #[test]
    fn distance_under_lorentz_boost_along_e1_is_invariant() {
        let x = LorentzVec::<f64>::from_spatial(&[0.5, 1.0, -0.3, 0.2]);
        let y = LorentzVec::<f64>::from_spatial(&[-1.5, 0.8, 0.0, -0.5]);
        let d_pre = distance_exact(x.view(), y.view());

        for alpha in [-2.0_f64, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0] {
            let x_b = boost_along_e1(&x, alpha);
            let y_b = boost_along_e1(&y, alpha);
            let d_post = distance_exact(x_b.view(), y_b.view());
            // Boost preserves ⟨x, y⟩_L exactly mathematically. In fp64 the
            // boost itself accumulates two fmas of rounding per coordinate;
            // envelope tracks max boosted t².
            let max_t_sq = x_b.time().powi(2).max(y_b.time().powi(2));
            let slack = 32.0 * f64::EPSILON * max_t_sq.max(1.0) + 1e-13;
            assert!(
                (d_post - d_pre).abs() < slack,
                "α={alpha}: d_pre={d_pre} d_post={d_post} slack={slack}",
            );
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        // Random rapidity, random pair. Bound rapidity to keep boosted points
        // inside the well-conditioned envelope (cosh(α)·t stays modest).
        #[test]
        fn distance_invariant_under_lorentz_boost(
            spatial_x in proptest::collection::vec(-1.5_f64..1.5, 2..8),
            spatial_y in proptest::collection::vec(-1.5_f64..1.5, 2..8),
            alpha in -1.5_f64..1.5,
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
            let d_pre = distance_exact(x.view(), y.view());

            let x_b = boost_along_e1(&x, alpha);
            let y_b = boost_along_e1(&y, alpha);
            let d_post = distance_exact(x_b.view(), y_b.view());

            let max_t_sq = x_b.time().powi(2).max(y_b.time().powi(2));
            let slack = 32.0 * f64::EPSILON * max_t_sq.max(1.0) + 1e-13;
            prop_assert!(
                (d_post - d_pre).abs() < slack,
                "α={} d_pre={} d_post={} slack={}", alpha, d_pre, d_post, slack,
            );
        }
    }

    #[test]
    fn distance_under_spatial_parity_is_bit_invariant() {
        // Spatial parity (negate every spatial component, leave time alone)
        // is a Lorentz isometry: -s_i and -s_i' have the same products as
        // s_i and s_i', so diff_norm_sq and sum_diff_dot in the inner
        // product's mul_add chain are *bit-identical* under simultaneous
        // sign flip — distance must be bit-equal, not merely close.
        let x = LorentzVec::<f64>::from_spatial(&[0.5, 1.0, -0.3, 0.2]);
        let y = LorentzVec::<f64>::from_spatial(&[-1.5, 0.8, 0.0, -0.5]);
        let d_orig = distance_exact(x.view(), y.view());

        let parity = |v: &LorentzVec<f64>| {
            let mut data = vec![v.time()];
            data.extend(v.spatial().iter().map(|&s| -s));
            LorentzVec::<f64>::from_slice_unchecked(&data)
        };
        let x_p = parity(&x);
        let y_p = parity(&y);
        let d_parity = distance_exact(x_p.view(), y_p.view());

        assert_eq!(d_orig.to_bits(), d_parity.to_bits());
    }

    // ===========================================================================
    // Geodesic structure — graph-traversal hops compose correctly
    // ===========================================================================
    //
    // HDB's traversal layer hops along geodesics. d(x, z) ≈ d(x, y) +
    // d(y, z) when y is on the x→z geodesic; multi-hop ranking and path
    // pruning rely on this composing tightly inside the index slack budget.

    #[test]
    fn geodesic_collinearity_distance_is_additive() {
        // Three points on the e₁-geodesic from origin: o, m=at(r/2), p=at(r).
        // d(o, p) must equal d(o, m) + d(m, p) modulo the asinh-chain
        // envelope. (Intentionally capped at r ≤ 10 — at r=30 the
        // origin-to-radius envelope already dominates and the additivity
        // signal drowns in the per-segment inner-product noise; that regime
        // is the fixture's domain.)
        for r in [0.1_f64, 1.0, 5.0, 10.0] {
            let dim = 4;
            let o = LorentzVec::<f64>::origin(dim);
            let mut s_m = vec![0.0_f64; dim];
            s_m[0] = (r / 2.0).sinh();
            let m = LorentzVec::<f64>::from_spatial(&s_m);
            let mut s_p = vec![0.0_f64; dim];
            s_p[0] = r.sinh();
            let p = LorentzVec::<f64>::from_spatial(&s_p);

            let d_om = distance_exact(o.view(), m.view());
            let d_mp = distance_exact(m.view(), p.view());
            let d_op = distance_exact(o.view(), p.view());
            let sum = d_om + d_mp;

            let abs_tol = match r {
                r if r <= 1.0 => 1e-13,
                r if r <= 5.0 => 1e-12,
                _ => 1e-8,
            };
            assert!(
                (d_op - sum).abs() < abs_tol,
                "r={r}: d_om={d_om} d_mp={d_mp} sum={sum} d_op={d_op}",
            );
        }
    }

    #[test]
    fn hyperbolic_law_of_cosines_at_equal_radius() {
        // For two points x, y both at radius r in the (e_0, e_1) plane,
        // separated by spatial angle φ:
        //     cosh(d) = cosh²(r) − sinh²(r)·cos(φ)
        //
        // Cross-check our `asinh(√(u(2+u)))` chain against this textbook
        // closed form at moderate r where both formulas are well-conditioned.
        // If they disagree, the algebra of the chain (or its rationalized
        // u) is wrong — independently of any Phase-1 inner-product check.
        use std::f64::consts::PI;
        for r in [0.5_f64, 1.0, 3.0, 5.0] {
            for phi in [PI, PI / 2.0, PI / 4.0, PI / 8.0, PI / 16.0] {
                let mut s_x = vec![0.0_f64; 4];
                s_x[0] = r.sinh();
                let x = LorentzVec::<f64>::from_spatial(&s_x);
                let mut s_y = vec![0.0_f64; 4];
                s_y[0] = r.sinh() * phi.cos();
                s_y[1] = r.sinh() * phi.sin();
                let y = LorentzVec::<f64>::from_spatial(&s_y);

                let d_actual = distance_exact(x.view(), y.view());
                let cosh_d = r.cosh().powi(2) - r.sinh().powi(2) * phi.cos();
                let d_expected = cosh_d.acosh();

                let abs_err = (d_actual - d_expected).abs();
                // Both sides bounded by ~ε·cosh²(r); chain compresses via
                // sinh(d) on the way out. Pad for libm asinh/acosh ULPs.
                assert!(
                    abs_err < 1e-12,
                    "r={r} φ={phi}: d_actual={d_actual} d_expected={d_expected}",
                );
            }
        }
    }

    // ===========================================================================
    // Storage layer — distance is dimension-agnostic
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        // Trailing zero spatial components must not affect distance: each
        // padded zero adds `(0)² + (0+0)·(0−0) = 0` per inner-product
        // iteration — the mul_add accumulator advances by exactly 0. Result
        // must be bit-equal across paddings.
        //
        // Load-bearing for tiered storage and shape-evolution: a customer
        // migrating from dim=8 embeddings to dim=128 (zero-padded for index
        // homogeneity) must see identical KNN ranking on overlapping data.
        #[test]
        fn distance_invariant_under_zero_padding(
            spatial_x in proptest::collection::vec(-100.0_f64..100.0, 2..8),
            spatial_y in proptest::collection::vec(-100.0_f64..100.0, 2..8),
            pad in 1usize..32,
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let sx = &spatial_x[..dim];
            let sy = &spatial_y[..dim];

            let x = LorentzVec::<f64>::from_spatial(sx);
            let y = LorentzVec::<f64>::from_spatial(sy);
            let d_unpadded = distance_exact(x.view(), y.view());

            let mut sx_p = sx.to_vec();
            sx_p.extend(std::iter::repeat(0.0).take(pad));
            let mut sy_p = sy.to_vec();
            sy_p.extend(std::iter::repeat(0.0).take(pad));
            let x_p = LorentzVec::<f64>::from_spatial(&sx_p);
            let y_p = LorentzVec::<f64>::from_spatial(&sy_p);
            let d_padded = distance_exact(x_p.view(), y_p.view());

            prop_assert_eq!(
                d_unpadded.to_bits(),
                d_padded.to_bits(),
                "d_unpadded={} d_padded={}", d_unpadded, d_padded,
            );
        }
    }

    // ===========================================================================
    // Boundary precision contract — pin the customer-facing SLA
    // ===========================================================================

    #[test]
    fn origin_to_radius_30_within_documented_envelope() {
        // r=30 origin-to-radius. Pre-Phase-5.7 this case routed through
        // stable's `cosh²(r)`-bounded chain and pinned a 5e-2 ceiling
        // (matching the mpmath fixture's ≈ 1.9e-2 abs). Post-5.7 the hybrid
        // dispatcher routes asymmetric pairs to naive, which has `~ε·cosh(r)`
        // absolute err in u → `~ε·cosh(r)/sinh(r) ≈ ε` d-err. Tolerance
        // tightens 10 orders to 1e-12, catching inner-product chain
        // regression before the 154-case fixture-driver test (which is
        // harder to bisect from).
        let r = 30.0_f64;
        let mut s = vec![0.0_f64; 8];
        s[0] = r.sinh();
        let y = LorentzVec::<f64>::from_spatial(&s);
        let x = LorentzVec::<f64>::origin(8);
        let d = distance_exact(x.view(), y.view());
        assert!(d.is_finite(), "d must be finite at r=30: d={d}");
        assert!(
            (d - r).abs() < 1e-12,
            "r=30 origin-to-radius envelope blown: d={d} err={}",
            (d - r).abs(),
        );
    }

    #[test]
    fn distance_at_documented_ceiling_r32_is_finite() {
        // The documented stable ceiling (per .plans/lorentz_vec.md) is r ≈ 32.
        // At that boundary the envelope is loose, but the result must remain
        // finite — Inf or NaN here would corrupt HNSW's distance cache and
        // force a costly index rebuild on a single rogue embedding.
        let r = 32.0_f64;
        let mut s = vec![0.0_f64; 8];
        s[0] = r.sinh();
        let y = LorentzVec::<f64>::from_spatial(&s);
        let x = LorentzVec::<f64>::origin(8);
        let d = distance_exact(x.view(), y.view());
        assert!(d.is_finite(), "d at r=32 must be finite: d={d}");
        assert!(d > 0.0, "d at r=32 must be positive: d={d}");
        // Self-pair at r=32 stays sane.
        assert_eq!(distance_exact(y.view(), y.view()), 0.0);
    }
}
