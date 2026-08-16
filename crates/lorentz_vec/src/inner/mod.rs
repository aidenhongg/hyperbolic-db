//! Hybrid Lorentz inner product, dispatched by pair geometry.
//!
//! `u = -⟨x,y⟩_L − 1` has two trade-off regimes that no single algebraic form
//! handles well:
//!
//! - **Symmetric clustered pairs at high radius** (the DB-cluster regime, two
//!   points at `r ≈ 30` with small geodesic separation). The naive form
//!   `t·t' − Σ xᵢyᵢ − 1` cancels two `cosh²(r)`-magnitude operands to
//!   produce an `O(1)` result, losing 14+ orders to ULP noise. The
//!   cancellation-free [`stable::stable`] form keeps relative precision here.
//! - **Asymmetric pairs** (one point near origin, one far). The
//!   cancellation-free chain's worst-case absolute error in `u` is
//!   `~ε · cosh²(r_max)`, while the [`naive::naive`] form only has `~ε ·
//!   cosh(r_max)`. The naive form wins by `cosh(r_max)×` here.
//!
//! Phase 5.7 of the implementation plan promotes the parking-lot entry
//! "`inner/` asymmetric envelope (option 1)" — branch-on-geometry hybrid
//! — to active code under the user's "precision and speed" prioritization.
//! The cancellation-free single-form decision in spec §"Lorentz inner
//! product" is relitigated for the asymmetric regime; `pub(crate)` boundary
//! keeps both forms inaccessible to external callers, and the dispatcher is
//! the only consumer compute APIs see.
//!
//! # Dispatch criterion (calibrated)
//!
//! ```text
//! asymmetric  =  min(t_x, t_y) < THRESHOLD_T  ||  max(t_x, t_y) > RATIO · min(t_x, t_y)
//! ```
//!
//! Bit-symmetric in `(x, y)` by min/max construction. Combined-OR keeps both
//! signals simultaneously sensitive: absolute-asymmetry (`t_min < THRESHOLD_T`)
//! catches `r=0 vs r=30` cases where `t_min = 1`; ratio-asymmetry
//! (`t_max > RATIO · t_min`) catches symmetric-but-off-axis pairs that
//! absolute thresholding alone might miss.
//!
//! Constants are pinned by the calibration script
//! `scripts/calibrate_inner_dispatch.py` and committed to
//! `crates/lorentz_vec/calibration/inner_dispatch.json`. Methodology:
//! sweep `(r_x, r_y)` on a 33×33 grid in `[0, 32]²` across three sampling
//! regimes (asymmetric / symmetric large-d / near-symmetric clustered),
//! compare stable and naive against mpmath 200-bit reference, find the
//! `(THRESHOLD_T, RATIO)` minimizing **worst-case propagated d-error** —
//! the customer-facing quantity, which weights the asinh∘sqrt amplification
//! at small d.
//!
//! Customer impact: worst d-err drops from `1.04e-2` (always-stable) and
//! `7.80e-4` (always-naive) to `5.75e-6` (dispatched). The DB index layer
//! sees ~3 orders of magnitude tighter rank stability at the calibrated
//! cutover.
//!
//! # Open follow-on for Phase 6 (`distance_batch`)
//!
//! Per-pair dispatch costs ~5–7 cycles (`min/max/cmp/cmp/or` plus the
//! `to_f64()` reads). On a 1M-candidate KNN scan that's wasted cycles on
//! a trivially hoistable computation: the *query's* `t_x` is constant
//! across the batch. Phase 6's batch API should dispatch **once per query**:
//!
//! ```text
//! let t_q = query.time().to_f64();
//! let t_lo = t_q / RATIO;
//! let t_hi = t_q * RATIO;
//! for cand in candidates {
//!     let t_c = cand.time().to_f64();
//!     if t_c < t_lo || t_c > t_hi {
//!         // → naive::naive(query, cand)
//!     } else {
//!         // → stable::stable(query, cand)
//!     }
//! }
//! ```
//!
//! Or, cleaner: pre-partition `candidates` by t-band so the inner loop is
//! monomorphic — eliminates per-pair branch entirely. Important for mixed-
//! regime workloads where the predictor would otherwise mispredict on
//! regime transitions.
//!
//! Don't pre-build the lifted form here — Phase 6 owns the batch API
//! shape and should design the partition scheme alongside the cache-tile
//! decision. This is a design note, not a TODO.

mod naive;
mod stable;

use crate::scalar::LorentzScalar;
use crate::vec_ref::LorentzVecRef;

/// Absolute-asymmetry threshold. Pairs where `min(t_x, t_y) < THRESHOLD_T`
/// route to [`naive::naive`].
///
/// Calibrated value `1.0` does not fire on valid on-manifold inputs (`t ≥ 1`
/// always); the kept structure provides a defensive route to naive for
/// off-manifold inputs (`from_slice_unchecked` callers smuggling `t < 1`).
/// Real-workload asymmetric pairs are caught by [`RATIO`] instead.
///
/// **Performance note**: in the production hot path this branch is dead
/// (predictor locks onto `false`), so the cost is one always-not-taken
/// comparison. Phase-8 attempted to drop the arm under full LTO (2026-05-10);
/// that ATTEMPT REGRESSED `inner_dispatch/{symmetric,asymmetric}/f64/128` by
/// 7–17% — full LTO's inliner heuristics treat the two-comparison branch
/// profile better than the one-comparison form. The arm is retained as the
/// faster *and* defensively-correct form.
///
/// See `crates/lorentz_vec/calibration/inner_dispatch.json` for derivation.
pub(crate) const THRESHOLD_T: f64 = 1.0;

/// Ratio-asymmetry threshold. Pairs where `max(t_x, t_y) > RATIO · min(t_x, t_y)`
/// route to [`naive::naive`].
///
/// Calibrated value `1.25` corresponds roughly to a 22% radius difference at
/// low r (`cosh(0.7)/cosh(0) ≈ 1.255`); near-symmetric clusters with smaller
/// radius offsets (e.g. Δr ≤ 0.1 at r ≈ 30) stay on stable.
///
/// See `crates/lorentz_vec/calibration/inner_dispatch.json` for derivation.
pub(crate) const RATIO: f64 = 1.25;

/// Cancellation-free `-⟨x,y⟩_L − 1`, dispatched by pair geometry.
///
/// Returns `u = cosh(d) − 1` in `f64` regardless of storage. Non-negative for
/// on-manifold inputs; downstream compute APIs use the NaN-preserving
/// `if u < 0.0 { 0.0 }` clamp convention (see `distance.rs` module docs).
///
/// # Panics
/// Debug builds only, if `x.dim() != y.dim()`. Release returns a nonsense
/// value (treats one input as truncated/padded).
// `#[inline]` so the compiler can const-fold the criterion when one regime is
// statically reachable from the call site (e.g., a hot loop the inliner has
// cloned per regime). The dispatch overhead at the call site is `to_f64 ×2 +
// min + max + cmp + cmp + or + cmp` ≈ 7 cycles — well under the 1% bound on
// the dim-≥-16 inner-product loop.
#[inline]
pub(crate) fn neg_inner_minus_one<S: LorentzScalar>(
    x: LorentzVecRef<'_, S>,
    y: LorentzVecRef<'_, S>,
) -> f64 {
    let t_x = x.time().to_f64();
    let t_y = y.time().to_f64();
    let t_min = t_x.min(t_y);
    let t_max = t_x.max(t_y);
    let asymmetric = t_min < THRESHOLD_T || t_max > RATIO * t_min;
    if asymmetric {
        naive::naive(x, y)
    } else {
        stable::stable(x, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::point_at_radius;
    use crate::vec::LorentzVec;

    // ===== Dispatch correctness =====

    /// Origin-to-radius pair is the canonical asymmetric case (`t_x = 1`,
    /// `t_y = cosh(r)`). At `r ≥ 0.7` the ratio criterion fires
    /// (`cosh(0.7) ≈ 1.255 > RATIO=1.25`); the dispatcher routes naive,
    /// so the result must match `naive::naive(x, y)` bit-exactly.
    #[test]
    fn dispatch_routes_asymmetric_origin_pair_to_naive() {
        let dim = 8;
        for r in [1.0_f64, 5.0, 10.0, 20.0, 30.0] {
            let o = LorentzVec::<f64>::origin(dim);
            let mut spatial = vec![0.0_f64; dim];
            spatial[0] = r.sinh();
            let y = LorentzVec::<f64>::from_spatial(&spatial);

            let dispatched = neg_inner_minus_one(o.view(), y.view());
            let direct_naive = naive::naive(o.view(), y.view());
            assert_eq!(
                dispatched.to_bits(),
                direct_naive.to_bits(),
                "r={r}: dispatched={dispatched} should match naive={direct_naive}",
            );
        }
    }

    /// Symmetric pair at the same radius routes stable (when the directions
    /// produce identical `t = cosh(r)`, which is the case for any
    /// `from_spatial`-built points at the same radius).
    #[test]
    fn dispatch_routes_symmetric_pair_to_stable() {
        let dim = 8;
        for r in [0.5_f64, 1.0, 5.0, 10.0, 20.0, 30.0] {
            let dir_a = [1.0_f64, 0.0, 0.0, 0.5, 0.0, -0.3, 0.7, 0.2];
            let dir_b = [0.0_f64, 1.0, 0.4, 0.0, -0.2, 0.0, 0.0, 0.6];
            let x = point_at_radius(&dir_a[..dim], r);
            let y = point_at_radius(&dir_b[..dim], r);

            // Both at the same radius → t_x = t_y = cosh(r) bit-exactly,
            // so RATIO check doesn't fire (1 ≤ 1.25), THRESHOLD_T doesn't
            // fire (cosh(r) ≥ 1 ≥ THRESHOLD_T at every r ≥ 0).
            let dispatched = neg_inner_minus_one(x.view(), y.view());
            let direct_stable = stable::stable(x.view(), y.view());
            assert_eq!(
                dispatched.to_bits(),
                direct_stable.to_bits(),
                "r={r}: dispatched={dispatched} should match stable={direct_stable}",
            );
        }
    }

    /// The dispatcher is bit-symmetric in `(x, y)` by min/max construction.
    /// Pinned across the full radius range with both symmetric and
    /// asymmetric configurations. (Stable and naive are each individually
    /// bit-symmetric per their own tests, but the dispatcher's choice could
    /// in principle differ if the criterion read `t_x` and `t_y` directly
    /// rather than min/max — this test prevents that regression.)
    #[test]
    fn dispatch_is_bit_symmetric_under_argument_swap() {
        let dim = 8;
        let configs = [
            (0.0_f64, 0.0),
            (0.0, 5.0),
            (1.0, 30.0),
            (10.0, 10.0),
            (10.0, 20.0),
            (15.0, 15.5), // near-symmetric, ratio ≈ 1
            (5.0, 7.0),   // moderately asymmetric, ratio ≈ 1.5
        ];
        for (r_x, r_y) in configs {
            let dir_a = [1.0_f64, 0.0, 0.5, -0.3, 0.0, 0.2, 0.7, -0.4];
            let dir_b = [0.4_f64, -0.2, 0.0, 0.6, 1.0, 0.0, -0.5, 0.3];
            let x = if r_x == 0.0 {
                LorentzVec::<f64>::origin(dim)
            } else {
                point_at_radius(&dir_a[..dim], r_x)
            };
            let y = if r_y == 0.0 {
                LorentzVec::<f64>::origin(dim)
            } else {
                point_at_radius(&dir_b[..dim], r_y)
            };
            let u_xy = neg_inner_minus_one(x.view(), y.view());
            let u_yx = neg_inner_minus_one(y.view(), x.view());
            assert_eq!(
                u_xy.to_bits(),
                u_yx.to_bits(),
                "r_x={r_x} r_y={r_y}: dispatcher not bit-symmetric u_xy={u_xy} u_yx={u_yx}",
            );
        }
    }

    /// Route-stability across the RATIO boundary: as one input's radius
    /// crosses the value at which `t_max/t_min` transitions through RATIO,
    /// the dispatcher's chosen route flips. The two routes give *different*
    /// numerical results (different chains), but the resulting d-err must
    /// stay close — no jitter that would break index-layer determinism for
    /// pairs hovering near the boundary.
    ///
    /// Setup: x at origin (`t_x = 1`); sweep `r_y` near the threshold
    /// `r_y* ≈ acosh(RATIO) ≈ 0.6931`. For `r_y < r_y*` we route stable;
    /// for `r_y > r_y*` we route naive. Pin that the dispatched u stays
    /// finite and the d-err relative to the asymmetric ground truth stays
    /// bounded near the boundary.
    #[test]
    fn dispatch_no_jitter_at_ratio_boundary() {
        let dim = 4;
        let o = LorentzVec::<f64>::origin(dim);
        let r_star = (RATIO).acosh(); // ≈ 0.6931 for RATIO = 1.25

        // Sample a tight cluster of radii straddling r_star.
        for &delta in &[-0.01_f64, -0.001, -0.0001, 0.0001, 0.001, 0.01] {
            let r_y = r_star + delta;
            let mut spatial = vec![0.0_f64; dim];
            spatial[0] = r_y.sinh();
            let y = LorentzVec::<f64>::from_spatial(&spatial);

            let u = neg_inner_minus_one(o.view(), y.view());
            assert!(u.is_finite(), "r_y={r_y} delta={delta}: u={u} not finite");

            // u should be close to cosh(r_y) − 1 (the ground truth at this
            // axis-aligned origin-to-radius geometry). Tight envelope (ε)
            // because both routes handle this geometry well at low r.
            let expected = r_y.cosh() - 1.0;
            let err = (u - expected).abs();
            assert!(
                err < 1e-13,
                "r_y={r_y} delta={delta}: u={u} expected={expected} err={err}",
            );
        }
    }

    // ===== Smoke check: dispatched result is non-negative for on-manifold inputs =====
    //
    // Cross-cuts both regimes and pins the union behavior the public API
    // relies on. (Per-regime non-negativity is tested in stable.rs::tests
    // and naive.rs::tests; this test pins that the dispatcher's choice
    // doesn't accidentally produce a negative u from either branch.)

    #[test]
    fn dispatched_u_is_non_negative_for_on_manifold_inputs() {
        let dim = 8;
        let configs = [
            (0.0_f64, 0.0),
            (0.0, 30.0),
            (5.0, 5.0),
            (10.0, 25.0),
            (30.0, 30.0),
        ];
        for (r_x, r_y) in configs {
            let dir_a = [1.0_f64, 0.0, 0.5, -0.3, 0.2, 0.0, 0.7, -0.4];
            let dir_b = [0.4_f64, -0.2, 0.6, 0.0, 1.0, 0.5, 0.0, 0.3];
            let x = if r_x == 0.0 {
                LorentzVec::<f64>::origin(dim)
            } else {
                point_at_radius(&dir_a[..dim], r_x)
            };
            let y = if r_y == 0.0 {
                LorentzVec::<f64>::origin(dim)
            } else {
                point_at_radius(&dir_b[..dim], r_y)
            };
            let u = neg_inner_minus_one(x.view(), y.view());
            assert!(
                u >= -1e-12,
                "r_x={r_x} r_y={r_y}: dispatched u={u} should be ≥ 0",
            );
        }
    }
}
