//! Exponential and logarithm maps on the upper hyperboloid sheet.
//!
//! The exp map ships a tangent vector at `x ∈ H^n` to the geodesic endpoint;
//! the log map is its inverse, returning the tangent at `x` whose exp lands
//! at the target. Both run in `f64` regardless of storage.
//!
//! # Formulas
//!
//! Let `d = ‖v‖_L = √⟨v,v⟩_L` (real-valued for spacelike tangents) and
//! `u = -⟨x,y⟩_L − 1` from [`crate::inner`].
//!
//! ```text
//! exp_x(v)  =  cosh(d) · x  +  (sinh(d)/d) · v          (limit d → 0: x)
//! log_x(y)  =  (d/sinh(d)) · (y − cosh(d) · x)          (limit d → 0: 0)
//! ```
//!
//! `log_map` derives `cosh(d) = 1 + u` and `sinh(d) = √(u(2+u))`
//! algebraically — no extra `cosh` / `sinh` libm calls, only `asinh` (one
//! per call). `exp_map` calls libm `cosh` and `sinh` on `d` directly.
//!
//! # Why no Taylor branch at small `d`
//!
//! Plan §"Exponential and log maps" locks "no Taylor series branches" for
//! the `f64`-compute MVP. The danger zone for naive `cosh / sinh` is
//! `d < ~1e-8`, where the `O(d²)` correction is sub-precision because both
//! coefficients are *multiplied by* coordinates and never *differenced* —
//! we never compute `cosh(d) − 1` or `sinh(d)/d − 1` here. Adding a Taylor
//! branch would buy nothing measurable and would tax the hot path with a
//! branch-prediction step.
//!
//! Re-evaluate when fp32-compute storage lands: the danger zone widens to
//! `d < ~1.5e-3` and Taylor branches become load-bearing
//! (see `.plans/lorentz_vec.md`).
//!
//! # The single required guard: `d == 0`
//!
//! Equality check, not a series fallback. `exp_x(0) = x`, `log_x(x) = 0`.
//! Avoids `sinh(0) / 0 = NaN` in [`exp_map`] and `0 / sinh(0) = NaN` in
//! [`log_map`].
//!
//! # `u` and `⟨v,v⟩_L` clamping (NaN-preserving)
//!
//! Same shape as [`crate::distance`]. `if x < 0.0 { 0.0 } else { x }`
//! preserves NaN (since `NaN < 0.0` is false, the else branch returns the
//! NaN), so a NaN-bearing `from_slice_unchecked` input propagates instead of
//! collapsing to a spurious zero. `x.max(0.0)` would swallow the NaN by
//! IEEE-754.
//!
//! # Tangent contract on `exp_map`
//!
//! Caller asserts `⟨x, v⟩_L = 0` (v is tangent at x). Violation is GIGO:
//! a timelike `v` (e.g. `v = α·x`) yields `⟨v,v⟩_L < 0`, the clamp turns
//! that into `0`, and `exp_map` silently returns `x.clone()`. Validation
//! belongs at the layer that knows what `v` was supposed to mean — same
//! principle as off-manifold inputs (see `docs/spec.md` §4).

use crate::inner::neg_inner_minus_one;
use crate::scalar::LorentzScalar;
use crate::vec::LorentzVec;
use crate::vec_ref::LorentzVecRef;

/// Shared prelude for [`log_map`] and [`crate::training::log_map_strict`].
///
/// Computes `u = -⟨x,y⟩_L − 1` via the hybrid [`neg_inner_minus_one`],
/// applies the NaN-preserving clamp, then derives `cosh(d) = 1 + u` and
/// `scale = d / sinh(d) = asinh(√(u(2+u))) / √(u(2+u))`.
///
/// Returns `Some((cosh_d, scale))` for non-self pairs; returns `None` when
/// `u == 0` (self-pair / inner-product-indistinguishable points), in which
/// case the caller should return a zero tangent of length `x.dim() + 1`.
///
/// # Why this is shared
///
/// Both default and strict log maps run this exact chain — the libm `asinh`
/// (~30–50 cycles, the chain's dominant transcendental) plus one `sqrt` and
/// one `div` plus the cancellation-free `inner::neg_inner_minus_one`. The
/// two routes diverge only on how `v[0]` is recovered in the per-element
/// loop. Sharing the prelude pre-positions for the parking-lot vendored-
/// `asinh` work (see `.plans/lorentz_vec.md` "Open TODOs"): when that lands,
/// it lands once.
///
/// `#[inline]` so the helper folds into each per-route caller — the libm
/// transcendentals stay schedulable against the caller's surrounding work,
/// and the `Option` is a register-resident `(bool, f64, f64)` that LLVM
/// reads off without a real branch in the non-self-pair path.
#[inline]
pub(crate) fn log_map_prelude<S: LorentzScalar>(
    x: LorentzVecRef<'_, S>,
    y: LorentzVecRef<'_, S>,
) -> Option<(f64, f64)> {
    // u = cosh(d) − 1, the cancellation-free quantity `distance_*` builds on.
    let u = neg_inner_minus_one(x, y);
    // NaN-preserving clamp: see module docs (`.max(0.0)` would swallow NaN).
    let u = if u < 0.0 { 0.0 } else { u };
    if u == 0.0 {
        return None;
    }
    let cosh_d = 1.0 + u;
    // sinh(d) = √(u(2+u)). Same `u(2+u)` evaluation as `distance_exact`:
    // one fma instead of two roundings, important at small u.
    let sinh_d = u.mul_add(u, 2.0 * u).sqrt();
    let d = sinh_d.asinh();
    let scale = d / sinh_d;
    Some((cosh_d, scale))
}

/// Exponential map at `x`: ships tangent vector `v` to the geodesic endpoint
/// `exp_x(v) ∈ H^n`.
///
/// `v` is the full ambient tangent vector with time component at index 0
/// and length `x.dim() + 1`. Caller asserts `⟨x, v⟩_L = 0`. Output is on
/// the upper sheet by construction.
///
/// Computed in `f64`; downcast to `S` on the way out.
///
/// # Panics
/// - if `v.len() != x.dim() + 1` — clear API misuse;
/// - debug builds only: if `x` is off-manifold past the spec §4 residual
///   threshold.
///
/// # Example
/// ```
/// use lorentz_vec::{exp_map, LorentzVec};
///
/// let o = LorentzVec::<f64>::origin(4);
/// // Tangent at the origin: v[0] = 0 strictly. Travel distance 1 along e₁.
/// let v = vec![0.0_f64, 1.0, 0.0, 0.0, 0.0];
/// let p = exp_map(o.view(), &v);
/// // Endpoint is (cosh 1, sinh 1, 0, 0, 0).
/// assert!((p.time() - 1.0_f64.cosh()).abs() < 1e-15);
/// assert!((p.spatial()[0] - 1.0_f64.sinh()).abs() < 1e-15);
/// ```
pub fn exp_map<S: LorentzScalar>(x: LorentzVecRef<'_, S>, v: &[f64]) -> LorentzVec<S> {
    x.debug_assert_on_manifold();
    let n = x.dim() + 1;
    assert!(
        v.len() == n,
        "exp_map::<{}>: v.len() {} != x.dim() + 1 = {}",
        S::NAME,
        v.len(),
        n,
    );

    // ‖v‖_L² = -v₀² + Σ vᵢ² for i ≥ 1. For tangents at x ∈ H^n this is
    // non-negative (spacelike); fp roundoff at the tangent boundary can
    // yield a tiny negative value. The if-else clamp preserves NaN — the
    // `.max(0.0)` form would silently swallow it (`max(NaN, 0.0) = 0.0`).
    //
    // 4-way lane-striped accumulator — same pattern as `inner/stable.rs`,
    // `inner/naive.rs`, `transport.rs`, `training/maps.rs`. Lifts the
    // single-accumulator FMA-latency bottleneck (~0.25 fma/cycle) to
    // ~1 fma/cycle on dim ≥ 16. Position-mod-LANES tail routing keeps
    // pairwise reduction strictly tighter than the prior left-fold.
    const LANES: usize = 4;
    let mut spatial_sq_lanes = [0.0_f64; LANES];
    let v_spatial = &v[1..];
    for vc in v_spatial.chunks_exact(LANES) {
        for k in 0..LANES {
            spatial_sq_lanes[k] = vc[k].mul_add(vc[k], spatial_sq_lanes[k]);
        }
    }
    let v_tail = v_spatial.chunks_exact(LANES).remainder();
    for (k, &vi) in v_tail.iter().enumerate() {
        spatial_sq_lanes[k] = vi.mul_add(vi, spatial_sq_lanes[k]);
    }
    let spatial_sq =
        (spatial_sq_lanes[0] + spatial_sq_lanes[1]) + (spatial_sq_lanes[2] + spatial_sq_lanes[3]);
    let v0 = v[0];
    // `v0.mul_add(-v0, spatial_sq)` = `spatial_sq − v₀²` in one rounded fma.
    let v_dot_v = v0.mul_add(-v0, spatial_sq);
    let v_dot_v = if v_dot_v < 0.0 { 0.0 } else { v_dot_v };
    let d = v_dot_v.sqrt();

    let cosh_d = d.cosh();
    // `d == 0` guard on the scalar, not the loop. libm gives `cosh(0) = 1`,
    // `sinh(0) = 0`; the bare ratio is `0/0 = NaN`. Substituting `0.0` here
    // makes the per-coord fma `1.0.mul_add(xi, 0.0 * vi) = xi + 0 = xi`
    // bit-exactly (1·a is exact, 0·b is 0 for finite b, a+0 is exact via
    // single-rounded fma) — same `x.clone()` semantics the prior early-
    // return delivered, without the alloc + memcpy on a cold path.
    let sinh_d_over_d = if d == 0.0 { 0.0 } else { d.sinh() / d };

    // One alloc, n stores. Single loop applies `cosh(d)·xᵢ + (sinh(d)/d)·vᵢ`
    // uniformly to time (i=0) and spatial (i≥1) — same formula at every
    // index. Per-coord: `cosh_d.mul_add(xi, sinh_d_over_d * vi)` is one
    // rounded fma + one mul (vs two muls + one add).
    let mut data: Vec<S> = Vec::with_capacity(n);
    for (&xi_s, &vi) in x.data().iter().zip(v.iter()) {
        let xi = xi_s.to_f64();
        data.push(S::from_f64(cosh_d.mul_add(xi, sinh_d_over_d * vi)));
    }

    LorentzVec::<S>::from_box(data.into_boxed_slice())
}

/// Logarithm map at `x`: returns the tangent `v` at `x` such that
/// `exp_x(v) = y`.
///
/// Returns a `Box<[f64]>` of length `x.dim() + 1` (full ambient tangent with
/// time component at index 0). `⟨x, v⟩_L = 0` mathematically; fp roundoff
/// gives a small residual bounded by `ε · cosh(r) · ‖v‖`.
///
/// Computed in `f64` regardless of storage. `cosh(d)` and `sinh(d)` are
/// derived algebraically from `u = -⟨x,y⟩_L − 1`; only `asinh` is libm.
///
/// Self-pair (`y` bit-equal to `x` so the inner product collapses to `u = 0`)
/// returns the zero vector exactly.
///
/// # Panics
/// Debug builds only:
/// - if `x` or `y` is off-manifold past the spec §4 residual threshold;
/// - if `x.dim() != y.dim()` (via the inner product's `debug_assert_eq`).
///
/// # Example
/// ```
/// use lorentz_vec::{exp_map, log_map, LorentzVec};
///
/// let o = LorentzVec::<f64>::origin(4);
/// let v = vec![0.0_f64, 0.5, -0.3, 0.0, 0.0];
/// let p = exp_map(o.view(), &v);
/// let v_recovered = log_map(o.view(), p.view());
/// for i in 0..v.len() {
///     assert!((v[i] - v_recovered[i]).abs() < 1e-13);
/// }
/// ```
pub fn log_map<S: LorentzScalar>(x: LorentzVecRef<'_, S>, y: LorentzVecRef<'_, S>) -> Box<[f64]> {
    x.debug_assert_on_manifold();
    y.debug_assert_on_manifold();

    let n = x.dim() + 1;

    let Some((cosh_d, scale)) = log_map_prelude(x, y) else {
        // Limit: log_x(x) = 0. Returning the zero vector at the boundary
        // costs us at most `‖y − x‖`-worth of error when the caller fed
        // bit-distinct but inner-product-indistinguishable points; that
        // error is bounded by the same fp envelope that drove `u` to `0`.
        return bytemuck::allocation::zeroed_slice_box::<f64>(n);
    };
    // Hoisted negation: matches `training::log_map_strict`'s
    // `neg_cosh_d` hoist — making the unary negate explicit keeps the
    // loop body trivially register-bound rather than relying on LLVM
    // to lift it.
    let neg_cosh_d = -cosh_d;

    // One alloc, n stores. Single loop applies `scale·(yᵢ − cosh(d)·xᵢ)`
    // uniformly to time (i=0) and spatial (i≥1) — same formula at every
    // index. Per-coord: `neg_cosh_d.mul_add(xi, yi)` is one rounded fma,
    // `* scale` is one mul. Two rounded ops per coord.
    //
    // `Vec::with_capacity(n)` sets `cap = n` exactly (per `RawVec::allocate_in`'s
    // source comment); n pushes give `len = n`; `into_boxed_slice` rebrands
    // the 24-byte Vec header as a 16-byte `Box<[f64]>` header without realloc.
    let mut result: Vec<f64> = Vec::with_capacity(n);
    for (&xi_s, &yi_s) in x.data().iter().zip(y.data().iter()) {
        let xi = xi_s.to_f64();
        let yi = yi_s.to_f64();
        result.push(scale * neg_cosh_d.mul_add(xi, yi));
    }

    result.into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{make_tangent_at, point_at_radius};
    use proptest::prelude::*;

    // ===========================================================================
    // exp_map: API contract
    // ===========================================================================

    #[test]
    #[should_panic(expected = "v.len()")]
    fn exp_map_panics_on_dim_mismatch() {
        let o = LorentzVec::<f64>::origin(4);
        let v = vec![0.0_f64; 4]; // need 5
        let _ = exp_map(o.view(), &v);
    }

    #[test]
    fn exp_map_accepts_minimum_shape() {
        // Boundary: x.dim() = 1, v.len() = 2.
        let x = LorentzVec::<f64>::from_spatial(&[0.5_f64]);
        let v = vec![0.0_f64; 2];
        let _ = exp_map(x.view(), &v);
    }

    // ===========================================================================
    // exp_map: closed-form correctness
    // ===========================================================================

    #[test]
    fn exp_at_origin_with_zero_v_returns_origin_bit_exact() {
        let o = LorentzVec::<f64>::origin(4);
        let v = vec![0.0_f64; 5];
        let p = exp_map(o.view(), &v);
        // d == 0 collapses the per-coord fma to `1.0·xi + 0.0·vi = xi` bit-exactly.
        assert_eq!(p.time().to_bits(), 1.0_f64.to_bits());
        for &s in p.spatial() {
            assert_eq!(s.to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn exp_at_random_x_with_zero_v_returns_x_bit_exact() {
        // d == 0 path — verify the fma collapse delivers verbatim x for an
        // arbitrary base point, not just the origin.
        let x = LorentzVec::<f64>::from_spatial(&[1.0_f64, -2.0, 0.5]);
        let v = vec![0.0_f64; 4];
        let p = exp_map(x.view(), &v);
        assert_eq!(p.time().to_bits(), x.time().to_bits());
        for (a, b) in p.spatial().iter().zip(x.spatial().iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn exp_along_e1_at_origin_lands_at_known_point() {
        // exp_o((0, r, 0, ..., 0)) = (cosh r, sinh r, 0, ..., 0).
        for r in [0.1_f64, 1.0, 5.0, 10.0] {
            let dim = 4;
            let o = LorentzVec::<f64>::origin(dim);
            let mut v = vec![0.0_f64; dim + 1];
            v[1] = r;
            let p = exp_map(o.view(), &v);

            // libm cosh/sinh have ≤ 1 ULP under round-to-nearest. Tolerances
            // scaled by cosh/sinh magnitude.
            let tol_t = 4.0 * f64::EPSILON * r.cosh();
            let tol_s = 4.0 * f64::EPSILON * r.sinh().max(1.0);
            assert!(
                (p.time() - r.cosh()).abs() < tol_t,
                "r={r}: t={} expected={} tol={tol_t}",
                p.time(),
                r.cosh(),
            );
            assert!(
                (p.spatial()[0] - r.sinh()).abs() < tol_s,
                "r={r}: s[0]={} expected={} tol={tol_s}",
                p.spatial()[0],
                r.sinh(),
            );
            for &s in &p.spatial()[1..] {
                assert_eq!(s, 0.0);
            }
        }
    }

    #[test]
    fn exp_negation_of_v_lands_at_geodesic_reflection() {
        // Geodesics through x along ±v are time-reverses: exp_x(-v) is the
        // reflection of exp_x(v) through x. At origin along e₁, this means
        // s[0] flips sign while t is preserved.
        let dim = 4;
        let o = LorentzVec::<f64>::origin(dim);
        let mut v = vec![0.0_f64; dim + 1];
        v[1] = 2.0;
        let mut v_neg = vec![0.0_f64; dim + 1];
        v_neg[1] = -2.0;
        let p = exp_map(o.view(), &v);
        let p_neg = exp_map(o.view(), &v_neg);
        assert_eq!(p.time().to_bits(), p_neg.time().to_bits());
        assert_eq!(p.spatial()[0], -p_neg.spatial()[0]);
    }

    // ===========================================================================
    // log_map: closed-form correctness
    // ===========================================================================

    #[test]
    fn log_self_pair_at_origin_returns_zero_exactly() {
        let o = LorentzVec::<f64>::origin(8);
        let v = log_map(o.view(), o.view());
        for x in v.iter() {
            assert_eq!(x.to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn log_self_pair_at_high_radius_returns_zero_exactly() {
        // r=30 self-pair: u = 0 bit-exactly through `inner::stable`'s
        // cancellation-free chain → `u == 0` early-return path fires.
        let mut s = vec![0.0_f64; 8];
        s[0] = 30.0_f64.sinh();
        let v = LorentzVec::<f64>::from_spatial(&s);
        let result = log_map(v.view(), v.view());
        for x in result.iter() {
            assert_eq!(x.to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn log_origin_to_radius_recovers_axis_tangent() {
        // y = (cosh r, sinh r, 0, ..., 0); log_o(y) = (0, r, 0, ..., 0)
        // by inverting `exp_along_e1_at_origin_lands_at_known_point`.
        //
        // Post-Phase-5.7 hybrid: origin-to-radius is the canonical asymmetric
        // case so `inner::neg_inner_minus_one` routes naive. Naive's
        // u absolute error at this geometry is `~ε·cosh(r)` (not stable's
        // `ε·cosh²(r)`), saving a `cosh(r)` factor. That propagates to
        // `cosh_d = 1 + u`'s err, then through the `y[0] − cosh_d`
        // cancellation, and finally through the `scale ≈ r/sinh(r)` scaling
        // — net `v[0]` and `v[1]` err ≈ `ε·r·cosh(r)/sinh(r) ≈ ε·r` at
        // large r. Tolerance is `32·ε·r` (5e12× tighter at r=30 vs the
        // pre-5.7 envelope `32·ε·r·cosh²(r)/sinh(r)`).
        for r in [0.1_f64, 1.0, 5.0, 10.0] {
            let dim = 4;
            let o = LorentzVec::<f64>::origin(dim);
            let mut s = vec![0.0_f64; dim];
            s[0] = r.sinh();
            let y = LorentzVec::<f64>::from_spatial(&s);

            let v = log_map(o.view(), y.view());
            let tol = 32.0 * f64::EPSILON * r.max(1.0);
            assert!(v[0].abs() < tol, "r={r}: v[0]={} tol={tol}", v[0]);
            assert!((v[1] - r).abs() < tol, "r={r}: v[1]={} tol={tol}", v[1],);
            // y_spatial[2..] = 0 and x_spatial[2..] = 0, so the chain
            // collapses to scale·(0 − cosh_d·0) = 0 bit-exactly.
            for &x in &v[2..] {
                assert_eq!(x, 0.0);
            }
        }
    }

    // ===========================================================================
    // Phase-3 mandate: log(exp(v)) ≈ v
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        // At the origin the tangent constraint is `v[0] = 0` strictly, so the
        // input `v` is exactly representable. Roundtrip recovery error is
        // therefore not contaminated by tangent-projection roundoff in the
        // input. Components capped so `d = ‖v_s‖ ≤ √(8·1²) ≈ 2.83`,
        // `cosh(d) ≤ 8.5` — comfortable envelope.
        #[test]
        fn log_exp_roundtrip_at_origin_recovers_v(
            v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = v_spatial.len();
            let o = LorentzVec::<f64>::origin(dim);
            let mut v = Vec::with_capacity(dim + 1);
            v.push(0.0);
            v.extend_from_slice(&v_spatial);

            let p = exp_map(o.view(), &v);
            let v_recov = log_map(o.view(), p.view());

            // Fixed tolerance: with d ≤ 3 the asinh∘sqrt chain stays well
            // under 1e-13. v[0] is bit-zero on input but recovery is the
            // log-side `scale·(p[0] − cosh_d)` cancellation; bound it by
            // the same envelope as v[i].
            for i in 0..v.len() {
                prop_assert!(
                    (v[i] - v_recov[i]).abs() < 1e-13,
                    "i={i}: v={} v_recov={} diff={}",
                    v[i], v_recov[i], (v[i] - v_recov[i]).abs(),
                );
            }
        }

        // Generic base point. Inputs scaled small enough that `r_x ≤ ~asinh(2)
        // ≈ 1.4` and `‖v‖ ≤ ~2`, so the chain stays in the comfortable
        // envelope (`cosh²(r) ≤ 5`). `v` is freshly tangentized at `x`, so
        // we expect `log(exp(v))` to recover it modulo fp roundoff.
        #[test]
        fn log_exp_roundtrip_at_random_x_recovers_v(
            x_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = x_spatial.len().min(v_spatial.len());
            let x = LorentzVec::<f64>::from_spatial(&x_spatial[..dim]);
            let v = make_tangent_at(&x, &v_spatial[..dim]);

            let y = exp_map(x.view(), &v);
            let v_recov = log_map(x.view(), y.view());

            // Tolerance scaled to base-point t (cosh(r_x)) and tangent norm.
            // The recovery cancellation is `t·v_0` vs `Σ x_i · v_recov_i` —
            // ε·t·‖v‖ shape.
            let v_norm: f64 = v.iter().map(|a| a * a).sum::<f64>().sqrt();
            let tol = 256.0 * f64::EPSILON * x.time() * v_norm.max(1.0) + 1e-14;
            for i in 0..v.len() {
                prop_assert!(
                    (v[i] - v_recov[i]).abs() < tol,
                    "i={i}: v={} v_recov={} tol={tol}",
                    v[i], v_recov[i],
                );
            }
        }
    }

    // ===========================================================================
    // Phase-3 mandate: exp(log(y)) ≈ y
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn exp_log_roundtrip_recovers_y(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);

            let v = log_map(x.view(), y.view());
            let y_recov = exp_map(x.view(), &v);

            let max_t = x.time().max(y.time());
            let tol = 64.0 * f64::EPSILON * max_t.max(1.0);
            prop_assert!(
                (y.time() - y_recov.time()).abs() < tol,
                "time: y={} y_recov={} tol={tol}",
                y.time(), y_recov.time(),
            );
            for (i, (a, b)) in y.spatial().iter().zip(y_recov.spatial()).enumerate() {
                prop_assert!(
                    (a - b).abs() < tol,
                    "spatial[{i}]: y={a} y_recov={b} tol={tol}",
                );
            }
        }
    }

    // ===========================================================================
    // Phase-3 mandate: ⟨x, log_x(y)⟩_L ≈ 0  (log lands in the tangent at x)
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        // The Lorentz inner product `⟨x, v⟩_L = -x_0·v_0 + Σ x_i·v_i` here
        // is computed in the *naive* form because the rationalization-friendly
        // pairing between `x` and `v` is not (1, v_normed_by_x); we just
        // bound the residual by the naive form's cancellation envelope:
        // `|⟨x, v⟩_L| ≲ ε · max(t, ‖x_s‖) · max(|v_0|, ‖v_s‖)`.
        #[test]
        fn log_lands_in_tangent_at_x(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
            let v = log_map(x.view(), y.view());

            let inner_naive: f64 = -x.time() * v[0]
                + x.spatial()
                    .iter()
                    .zip(v[1..].iter())
                    .map(|(&a, &b)| a * b)
                    .sum::<f64>();

            let v_norm_inf: f64 =
                v.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));
            let x_norm_inf: f64 = x
                .spatial()
                .iter()
                .fold(x.time().abs(), |acc, &a| acc.max(a.abs()));
            // Naive `Σ a·b` over (dim+1) pairs accumulates ~(dim+1)·ε·max·max.
            let tol = 64.0
                * f64::EPSILON
                * x_norm_inf
                * v_norm_inf
                * ((dim + 1) as f64);
            prop_assert!(
                inner_naive.abs() < tol + 1e-14,
                "⟨x, v⟩_L = {} (tol={tol}) for x_t={} ‖v‖_∞={v_norm_inf}",
                inner_naive, x.time(),
            );
        }
    }

    // ===========================================================================
    // Phase-3 mandate: ⟨exp_x(v), exp_x(v)⟩_L ≈ -1  (exp output is on-manifold)
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        // Cancellation-free residual `|y_0 − √(1 + Σ y_i²)| / |y_0| < 1e-12`
        // (spec §4 invariant), *not* `|⟨y,y⟩_L + 1|` which would suffer the
        // same cancellation `inner::stable` was built to avoid.
        #[test]
        fn exp_output_lands_on_manifold(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            v_spatial in proptest::collection::vec(-1.5_f64..1.5, 2..8),
        ) {
            let dim = spatial_x.len().min(v_spatial.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let v = make_tangent_at(&x, &v_spatial[..dim]);

            let y = exp_map(x.view(), &v);

            let sum_sq: f64 = y.spatial().iter().map(|&s| s * s).sum();
            let recomputed_t = (1.0 + sum_sq).sqrt();
            let residual = (y.time() - recomputed_t).abs() / y.time();
            prop_assert!(
                residual < 1e-12,
                "residual={residual} y.time={} recomputed_t={recomputed_t}",
                y.time(),
            );
        }

        // Same property at higher radius — spec §4 envelope holds across the
        // full stable range (r ≤ 30).
        #[test]
        fn exp_output_on_manifold_at_high_radius(
            r_x in 0.0_f64..20.0,
            dir_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = dir_x.len().min(v_spatial.len());
            let nx: f64 = dir_x[..dim].iter().map(|x| x * x).sum::<f64>().sqrt();
            prop_assume!(nx > 1e-3);
            let x = point_at_radius(&dir_x[..dim], r_x);
            let v = make_tangent_at(&x, &v_spatial[..dim]);

            let y = exp_map(x.view(), &v);

            let sum_sq: f64 = y.spatial().iter().map(|&s| s * s).sum();
            let recomputed_t = (1.0 + sum_sq).sqrt();
            let residual = (y.time() - recomputed_t).abs() / y.time().abs();
            // Wider tol than the low-radius case: the construction itself
            // has ε·cosh(r_x) roundoff in `make_tangent_at`'s division; the
            // exp formula then propagates that.
            prop_assert!(
                residual < 1e-10,
                "residual={residual} r_x={r_x} y.time={} recomputed_t={recomputed_t}",
                y.time(),
            );
        }
    }

    // ===========================================================================
    // d == 0 / u == 0 boundary stress
    // ===========================================================================

    #[test]
    fn exp_with_norm_squared_underflowing_v_returns_x() {
        // v[1] = 1e-200 ⇒ ‖v‖² = (1e-200)² = 1e-400 underflows to 0 in
        // fp64, so d = 0; the `sinh_d_over_d` guard substitutes 0.0 and the
        // per-coord fma collapses to `1.0·xi + 0.0·vi = xi`. Routes test
        // for the `d == 0` guard at the boundary where tiny-but-finite
        // spatial components produce a zero norm.
        let dim = 4;
        let o = LorentzVec::<f64>::origin(dim);
        let mut v = vec![0.0_f64; dim + 1];
        v[1] = 1e-200;
        let p = exp_map(o.view(), &v);
        assert_eq!(p.time().to_bits(), 1.0_f64.to_bits());
        for &s in p.spatial() {
            assert_eq!(s.to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn exp_with_small_but_nonzero_d_is_finite_and_close_to_x_plus_v() {
        // v[1] = 1e-8: ‖v‖² = 1e-16, well above subnormal underflow. d ≈
        // 1e-8, cosh(d) ≈ 1, sinh(d)/d ≈ 1. Result ≈ (1, 1e-8, 0, ..., 0).
        // Tests the small-d branch without engaging `d == 0`.
        let dim = 4;
        let o = LorentzVec::<f64>::origin(dim);
        let mut v = vec![0.0_f64; dim + 1];
        v[1] = 1e-8;
        let p = exp_map(o.view(), &v);
        assert!(p.time().is_finite());
        assert!(p.spatial().iter().all(|x| x.is_finite()));
        // cosh(1e-8) − 1 ≈ 5e-17, sub-precision in fp64 — t rounds to 1.0.
        assert_eq!(p.time().to_bits(), 1.0_f64.to_bits());
        // sinh(1e-8) ≈ 1e-8 to fp64; sinh/d ≈ 1.
        assert!((p.spatial()[0] - 1e-8).abs() < 1e-22);
    }

    #[test]
    fn log_with_y_close_to_x_returns_finite() {
        // y is x perturbed in spatial direction by 1e-6 — small but well
        // above the inner-product clamp threshold. log must return finite,
        // not blow up at the d → 0 limit.
        let x = LorentzVec::<f64>::from_spatial(&[0.5_f64, -0.3, 0.2]);
        let mut s_y = x.spatial().to_vec();
        s_y[0] += 1e-6;
        let y = LorentzVec::<f64>::from_spatial(&s_y);
        let v = log_map(x.view(), y.view());
        for &x in v.iter() {
            assert!(x.is_finite());
        }
        // Magnitude ≈ ε·1e-6 from the cancellation-free clamp's slack
        // is far below the sanity floor we use here.
        let v_norm: f64 = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(v_norm < 1e-4, "v_norm={v_norm}");
    }

    // ===========================================================================
    // f32 storage smoke test (cross-storage parity ships in tests/property.rs)
    // ===========================================================================

    #[test]
    fn exp_log_works_for_f32_storage() {
        // Type-level smoke: same surface compiles and runs end-to-end.
        let dim = 4;
        let o = LorentzVec::<f32>::origin(dim);
        let mut v = vec![0.0_f64; dim + 1];
        v[1] = 1.0;
        let p = exp_map(o.view(), &v);
        let v_recov = log_map(o.view(), p.view());
        // Expect ≈ v with f32 storage roundoff in the intermediate y.
        assert!((v[1] - v_recov[1]).abs() < 1e-6);
    }
}
