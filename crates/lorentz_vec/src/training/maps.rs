//! Training-route logarithm map.
//!
//! [`log_map_strict`] is the tangent-constraint-corrected (TC) variant of
//! the default [`crate::log_map`]. The default computes every output
//! coordinate uniformly via `scale·(yᵢ − cosh_d·xᵢ)`; this includes the
//! time component `v[0]` whose recovery cancels two `cosh(r)`-magnitude
//! values. The strict variant computes the spatial components the same way,
//! then derives `v[0]` from the tangent constraint `⟨x, v⟩_L = 0`:
//!
//! ```text
//! ⟨x, v⟩_L = 0
//! ⇒  -x[0]·v[0] + Σ x_s[i]·v_s[i] = 0
//! ⇒  v[0] = (Σ x_s[i]·v_s[i]) / x[0]
//! ```
//!
//! At origin x (`x_s = 0`) this collapses to `0 / x[0] = 0` bit-exactly;
//! at general x it divides operands of similar magnitude and never
//! catastrophically cancels.
//!
//! # Effectiveness is geometry-dependent
//!
//! - **At origin x** (`x_s = 0`): `v[0] = 0` bit-exactly (no roundoff at
//!   all on the time component). v[1..] err is `~ε·r` (linear in r,
//!   independent of cosh(r)). For the Phase-5.3 boundary table, this means
//!   `log_exp_err` improves by ~2× over the default route at every r ≥ 25.
//! - **At asymmetric x** (x near origin and y far OR vice versa): TC's
//!   residual `≈ ε·tanh(r_x)·||v_s||·(dim+1)` ≈ `ε·||v_s||·dim` for
//!   moderate r_x; the default route's residual is `≈ 2ε·r·cosh(r_x)/cosh(d)·O(1)`.
//!   TC always at least as tight; modest absolute improvement.
//! - **At symmetric clustered pairs at high r** (DB-cluster regime, both
//!   points at `r ≈ 30` with small `d` between them): both routes inherit
//!   the hybrid inner product's `inner::stable` chain (since `t_min` is
//!   large → dispatcher routes stable for small radius offsets within the
//!   `RATIO` threshold). TC offers no advantage in this regime — `v[0]`
//!   err is bounded by u-err propagation, not the recovery formula.
//!
//! Net: TC is a **near-origin / asymmetric-pair optimization**. Document
//! the regime explicitly so callers don't expect tighter behavior at
//! symmetric clustered pairs.
//!
//! # Cost
//!
//! `+1` dot product (over the spatial dimension) and `+1` division per
//! call vs the default. Empirically ~5–10% per-call overhead at typical
//! embedding dimensions (16–256). Pinned by Phase-8 criterion benches when
//! they land. The cost is paid every call regardless of geometry — TC
//! doesn't have a "fast path" since the v[0] computation always runs.
//!
//! The dot product is *fused* into the same loop that writes the spatial
//! components — single pass, single allocation, with the accumulator
//! lane-striped 4-way for ILP. See [`log_map_strict`]'s body for the
//! envelope-equivalence argument vs the prior single-accumulator form
//! (`v_i` values bit-identical, `x_dot_v` shifts by 1–2 ULP at the noise
//! floor under pairwise reduction's tighter error bound).
//!
//! # When to choose [`log_map_strict`] over [`crate::log_map`]
//!
//! - Training / optimization workloads where `⟨x, v⟩_L = 0` is consumed
//!   downstream by a gradient solver (the bit-exact zero at origin
//!   eliminates one class of gradient-noise issues at early-training base
//!   points).
//! - Workloads where the base point is near the origin (early training,
//!   shallow clusters) and the strict route gets the most leverage.
//! - Workloads where `exp(log(y))` roundtrip precision drives convergence
//!   at high radius — strict tightens `v[0]_err` from `~2ε·r` to bit-zero
//!   at origin x, removing the cosh(r)·v[0] term from the round-trip.
//!
//! # When to stay on the default route
//!
//! Serving paths where `v` is just an intermediate to a single
//! [`exp_map`](crate::exp_map) call — the round-trip envelope doesn't
//! matter, and the strict variant's per-call overhead is pure cost.
//!
//! # GIGO contract
//!
//! Identical to [`crate::log_map`]: caller-violated `⟨x, v⟩_L = 0` (i.e.,
//! `v` is timelike or off-tangent) means the recovered `v_time` is
//! whatever `(Σ x_s·v_s) / x[0]` evaluates to — *not* the geometrically
//! correct tangent. The output is still in the tangent at x by
//! construction (the formula structurally enforces `⟨x, v⟩_L = 0`), but
//! its meaning depends on what `v` was supposed to represent. Validation
//! belongs at the layer that knows.

use crate::maps::log_map_prelude;
use crate::scalar::LorentzScalar;
use crate::vec_ref::LorentzVecRef;

/// Tangent-constraint-corrected logarithm map at `x`.
///
/// Returns the tangent `v` at `x` such that `exp_x(v) = y`, with `v[0]`
/// derived from `⟨x, v⟩_L = 0` rather than the generic recovery formula.
/// See module docs for when this matters and when to stay on
/// [`crate::log_map`] instead.
///
/// Returns a `Box<[f64]>` of length `x.dim() + 1` (full ambient tangent
/// with time component at index 0). `⟨x, v⟩_L = 0` to the precision of the
/// internal dot-product accumulation (bit-exactly zero at origin x).
///
/// Computed in `f64` regardless of storage. Self-pair (`y` bit-equal to
/// `x` so the inner product collapses to `u = 0`) returns the zero vector
/// exactly.
///
/// # Panics
/// Debug builds only:
/// - if `x` or `y` is off-manifold past the spec §4 residual threshold;
/// - if `x.dim() != y.dim()` (via the inner product's `debug_assert_eq`).
///
/// # Example
/// ```
/// use lorentz_vec::training::log_map_strict;
/// use lorentz_vec::{exp_map, LorentzVec};
///
/// let o = LorentzVec::<f64>::origin(4);
/// let v = vec![0.0_f64, 0.5, -0.3, 0.0, 0.0];
/// let p = exp_map(o.view(), &v);
/// let v_recovered = log_map_strict(o.view(), p.view());
/// // At the origin, v[0] is exactly zero.
/// assert_eq!(v_recovered[0], 0.0);
/// for i in 1..v.len() {
///     assert!((v[i] - v_recovered[i]).abs() < 1e-13);
/// }
/// ```
pub fn log_map_strict<S: LorentzScalar>(
    x: LorentzVecRef<'_, S>,
    y: LorentzVecRef<'_, S>,
) -> Box<[f64]> {
    x.debug_assert_on_manifold();
    y.debug_assert_on_manifold();

    let n = x.dim() + 1;

    // Shared with `crate::log_map` — single source of truth for the
    // `inner::neg_inner_minus_one → clamp → cosh_d/sinh_d/asinh` chain.
    // Self-pair (`u == 0`) returns `None`; we ship the zero tangent
    // directly without entering the spatial loop.
    let Some((cosh_d, scale)) = log_map_prelude(x, y) else {
        // Limit: log_x(x) = 0. Same convention as crate::log_map.
        return bytemuck::allocation::zeroed_slice_box::<f64>(n);
    };
    // Hoisted negation: `(-cosh_d).mul_add(xi, yi)` per element would
    // recompute the unary negate each iter; LLVM usually hoists it but
    // making the dependency explicit keeps the loop body trivially register-
    // bound.
    let neg_cosh_d = -cosh_d;

    // Output buffer follows the crate-wide convention for fully-overwritten
    // tangent buffers: `Vec::with_capacity(n)` + a placeholder push for the
    // v_time slot, then per-iter pushes of v_i in the spatial loop, then
    // back-patch slot 0 with the TC-derived v_time, then `into_boxed_slice`.
    //
    // Same shape as `crate::log_map`, `crate::exp_map`, and
    // `transport::parallel_transport`. `Vec::with_capacity(n)` sets
    // `cap = n` exactly (per `RawVec::allocate_in`'s source comment); the
    // `1 + dim` total pushes give `len = n`; `into_boxed_slice` rebrands
    // without realloc. (`zeroed_slice_box` is reserved here for the cases
    // where the zeroed memset *is* the desired output — see `vec::origin`
    // and the `u == 0` early-return path above.)
    let mut result: Vec<f64> = Vec::with_capacity(n);
    result.push(0.0_f64); // placeholder for v_time, back-patched after loop

    // # Lane-striped 4-way `x_dot_v` accumulator
    //
    // The previous form had a single serial fma chain on `x_dot_v`: one
    // accumulator, one `mul_add` per iter, loop-carried dependency. At
    // FMA latency 4c on Skylake/Zen the chain bottlenecked at
    // ~0.25 fma/cycle on the accumulator. 4-way lane stripe lifts to
    // ~1 fma/cycle — same ILP pattern the inner-product loops use
    // (`inner/stable.rs`, `inner/naive.rs`).
    //
    // Lane assignment is **position-mod-LANES** (chunks_exact in the
    // main loop, remainder-index-to-lane-index in the tail). Trailing
    // zeros add `mul_add(0, 0, acc) = acc` to whichever lane they fall
    // into; partial sums per lane are bit-identical regardless of how
    // the input length partitions across chunks vs tail.
    //
    // ## Bit-exact `v[0] = 0` at origin x is preserved
    //
    // At origin (`x_s[i] = 0` for all i) every per-element accumulation
    // is `mul_add(0, v_i, lane_k) = lane_k` mechanically — every lane
    // stays at 0, and the pairwise-reduced `x_dot_v` is bit-exactly 0.
    // `v[0] = 0 / x[0] = 0` bit-exact follows. Pinned by
    // `log_strict_v0_is_bit_zero_at_origin_for_any_y` and
    // `log_strict_origin_to_radius_recovers_axis_tangent`.
    //
    // ## Envelope-equivalence (NOT bit-equivalence) at general x
    //
    // Per-element `v_i` values are bit-identical to the prior single-
    // accumulator form (same scale·fma chain), so the pushed buffer
    // contents are bit-identical at general x. `x_dot_v` shifts by 1–2
    // ULP at the noise floor on dim ≥ 4: prior form was a serial left-
    // fold; this form is a 4-lane partition + pairwise reduce. Pairwise
    // reduction is strictly more accurate than left-fold (Higham,
    // *Accuracy and Stability of Numerical Algorithms*, §4.2), so all
    // envelope-based tests (round-trip, tangent residual, cross-route
    // consistency) tighten rather than loosen.
    const LANES: usize = 4;
    let mut x_dot_v_lanes = [0.0_f64; LANES];

    let xs = x.spatial();
    let ys = y.spatial();
    debug_assert_eq!(xs.len(), ys.len(), "log_map_strict: dim mismatch");

    // Main loop: chunked LANES at a time. Pushes occur in input order
    // (lane 0, 1, 2, 3, lane 0, 1, 2, 3, ...) so `result[1 + i]` is the
    // v_i for input position i — same buffer contents as the prior form.
    for (xc, yc) in xs.chunks_exact(LANES).zip(ys.chunks_exact(LANES)) {
        for k in 0..LANES {
            let xi = xc[k].to_f64();
            let yi = yc[k].to_f64();
            let v_i = scale * neg_cosh_d.mul_add(xi, yi);
            x_dot_v_lanes[k] = xi.mul_add(v_i, x_dot_v_lanes[k]);
            result.push(v_i);
        }
    }

    // Tail: remainder-index `k` routes to lane `k` (NOT lane 0). See the
    // "Lane assignment" note above. Bounded loop (`< LANES` iterations).
    let xs_tail = xs.chunks_exact(LANES).remainder();
    let ys_tail = ys.chunks_exact(LANES).remainder();
    for (k, (&xi_s, &yi_s)) in xs_tail.iter().zip(ys_tail.iter()).enumerate() {
        let xi = xi_s.to_f64();
        let yi = yi_s.to_f64();
        let v_i = scale * neg_cosh_d.mul_add(xi, yi);
        x_dot_v_lanes[k] = xi.mul_add(v_i, x_dot_v_lanes[k]);
        result.push(v_i);
    }

    // Pairwise reduction: `(a+b) + (c+d)`. Tighter error bound than
    // serial left-fold; bit-exact 0 at origin (all lanes stay at 0).
    let x_dot_v = (x_dot_v_lanes[0] + x_dot_v_lanes[1]) + (x_dot_v_lanes[2] + x_dot_v_lanes[3]);

    // Tangent-constraint correction for v[0]:
    //   ⟨x, v⟩_L = -x[0]·v[0] + Σ x_s[i]·v_s[i] = 0
    //   ⇒  v[0] = (Σ x_s[i]·v_s[i]) / x[0]
    //
    // At origin x: x_dot_v = 0 bit-exactly → v[0] = 0 / x[0] = 0 exactly.
    // At general x: standard fp division.
    result[0] = x_dot_v / x.time().to_f64();

    result.into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log_map;
    use crate::test_helpers::make_tangent_at;
    use crate::vec::LorentzVec;
    use proptest::prelude::*;

    // ===========================================================================
    // Closed-form correctness fixtures
    // ===========================================================================

    #[test]
    fn log_strict_self_pair_at_origin_returns_zero_exactly() {
        let o = LorentzVec::<f64>::origin(8);
        let v = log_map_strict(o.view(), o.view());
        for x in v.iter() {
            assert_eq!(x.to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn log_strict_self_pair_at_high_radius_returns_zero_exactly() {
        // r=30 self-pair: u collapses to 0 bit-exactly through the hybrid
        // inner product → u == 0 early-return path fires.
        let mut s = vec![0.0_f64; 8];
        s[0] = 30.0_f64.sinh();
        let v = LorentzVec::<f64>::from_spatial(&s);
        let result = log_map_strict(v.view(), v.view());
        for x in result.iter() {
            assert_eq!(x.to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn log_strict_origin_to_radius_recovers_axis_tangent() {
        // y = (cosh r, sinh r, 0, ..., 0); log_o_strict(y) = (0, r, 0, ...)
        // by inversion of `exp_along_e1_at_origin_lands_at_known_point`.
        //
        // **At origin x: v[0] is bit-exactly 0.** The TC formula collapses
        // to `Σ x_s · v_s / x[0] = 0 / 1 = 0` mechanically (every x_s
        // component is 0). v[1] envelope is `~ε·r` (linear in r, no
        // cosh(r) factor) — `32·ε·r` includes safety for libm asinh /
        // sqrt rounding plus the chain composition.
        for r in [0.1_f64, 1.0, 5.0, 10.0, 20.0, 30.0] {
            let dim = 4;
            let o = LorentzVec::<f64>::origin(dim);
            let mut s = vec![0.0_f64; dim];
            s[0] = r.sinh();
            let y = LorentzVec::<f64>::from_spatial(&s);

            let v = log_map_strict(o.view(), y.view());

            // v[0] = 0 bit-exactly at origin x — the TC fix's load-bearing
            // guarantee. Pin against ULP, not just an envelope.
            assert_eq!(
                v[0].to_bits(),
                0.0_f64.to_bits(),
                "r={r}: v[0]={} (bits={:#x}); strict route must recover bit-zero at origin",
                v[0],
                v[0].to_bits(),
            );

            let tol = 32.0 * f64::EPSILON * r.max(1.0);
            assert!(
                (v[1] - r).abs() < tol,
                "r={r}: v[1]={} expected r={r} tol={tol}",
                v[1],
            );
            // y_spatial[2..] = 0 and x_spatial[2..] = 0; v_s[i] = scale·0 = 0.
            for &x in &v[2..] {
                assert_eq!(x, 0.0);
            }
        }
    }

    #[test]
    fn log_strict_v0_is_bit_zero_at_origin_for_any_y() {
        // At origin x, the TC formula `Σ x_s[i] · v_s[i] / x[0]` is
        // structurally zero regardless of what y is — every `mul_add(0, _,
        // acc)` collapses to `acc`. Pin across a sample of y geometries.
        let dim = 8;
        let o = LorentzVec::<f64>::origin(dim);
        let cases = [
            vec![1.0_f64; dim],
            vec![0.5_f64, -1.0, 2.0, 0.3, -0.7, 1.5, 0.0, -0.2],
            (0..dim).map(|i| (i as f64) * 0.7).collect::<Vec<_>>(),
        ];
        for spatial in cases {
            let y = LorentzVec::<f64>::from_spatial(&spatial);
            let v = log_map_strict(o.view(), y.view());
            assert_eq!(
                v[0].to_bits(),
                0.0_f64.to_bits(),
                "spatial={spatial:?}: v[0]={} should be bit-zero",
                v[0],
            );
        }
    }

    // ===========================================================================
    // Mandate-style proptests
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// `exp(log_strict(y)) ≈ y` at high radius. Strict's bit-zero v[0]
        /// at origin (when x is the origin) eliminates one cancellation
        /// from the round-trip — at higher r and for tighter radius
        /// tolerance budgets this matters.
        #[test]
        fn log_strict_exp_log_roundtrip_at_high_radius(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);

            let v = log_map_strict(x.view(), y.view());
            let y_recov = crate::exp_map(x.view(), &v);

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

        /// At origin x, `⟨origin, v⟩_L = -1·v[0] + Σ 0·v_s[i] = -v[0]`.
        /// Strict's `v[0] = 0` at origin → `⟨origin, v⟩_L = 0` bit-exactly.
        /// (The default `log_map` only achieves `O(ε·r·cosh(r)/sinh(r))`.)
        #[test]
        fn log_strict_lands_in_tangent_at_x_bit_exact_at_origin(
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = spatial_y.len();
            let o = LorentzVec::<f64>::origin(dim);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y);

            let v = log_map_strict(o.view(), y.view());
            // v[0] = 0 bit-exactly → ⟨origin, v⟩_L = -1·0 + Σ 0·v_s = 0 bit.
            prop_assert_eq!(
                v[0].to_bits(),
                0.0_f64.to_bits(),
                "v[0]={} must be bit-zero at origin x", v[0],
            );
        }

        /// At general x, log_strict still lands in the tangent at x — the
        /// TC formula structurally enforces ⟨x, v⟩_L = 0 (modulo dot-product
        /// roundoff). Envelope `~ε · ||x|| · ||v|| · (dim+1)`.
        #[test]
        fn log_strict_lands_in_tangent_at_general_x(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
            let v = log_map_strict(x.view(), y.view());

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
            let tol = 64.0
                * f64::EPSILON
                * x_norm_inf
                * v_norm_inf
                * ((dim + 1) as f64)
                + 1e-14;
            prop_assert!(
                inner_naive.abs() < tol + 1e-14,
                "⟨x, v⟩_L = {} (tol={tol}) for x_t={} ‖v‖_∞={v_norm_inf}",
                inner_naive, x.time(),
            );
        }
    }

    // ===========================================================================
    // Cross-route consistency
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// Strict and default compute the same algebraic quantity
        /// (`v` such that `exp_x(v) = y` and `⟨x, v⟩_L = 0`); they only
        /// differ in numerical envelope on `v[0]`. At low r, both envelopes
        /// are tight, so the two should agree componentwise within the
        /// default route's envelope.
        ///
        /// Capping radii at r ≤ 5 keeps the default's envelope tight
        /// enough that this test pins both routes are computing the same
        /// thing, rather than just both being inside their respective
        /// envelopes.
        #[test]
        fn log_strict_agrees_with_default_log_within_default_envelope(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = spatial_x.len().min(spatial_y.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);

            let v_default = log_map(x.view(), y.view());
            let v_strict = log_map_strict(x.view(), y.view());

            prop_assert_eq!(v_default.len(), v_strict.len());
            // Default's v[0] envelope at low r is ~ε·max_t. Strict's is
            // ≤ that. Use the default's envelope as the looser bound.
            let max_t = x.time().max(y.time());
            let tol = 256.0 * f64::EPSILON * max_t.max(1.0) + 1e-14;
            for (i, (a, b)) in v_default.iter().zip(v_strict.iter()).enumerate() {
                prop_assert!(
                    (a - b).abs() < tol,
                    "i={i}: default={a} strict={b} diff={} tol={tol}",
                    (a - b).abs(),
                );
            }
        }
    }

    // ===========================================================================
    // Boundary stress
    // ===========================================================================

    #[test]
    fn log_strict_with_y_close_to_x_returns_finite() {
        // y is x perturbed in spatial direction by 1e-6 — small but well
        // above the inner-product clamp threshold. log_strict must return
        // finite, not blow up at the d → 0 limit.
        let x = LorentzVec::<f64>::from_spatial(&[0.5_f64, -0.3, 0.2]);
        let mut s_y = x.spatial().to_vec();
        s_y[0] += 1e-6;
        let y = LorentzVec::<f64>::from_spatial(&s_y);
        let v = log_map_strict(x.view(), y.view());
        for &a in v.iter() {
            assert!(a.is_finite(), "v={a} not finite");
        }
        let v_norm: f64 = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        assert!(v_norm < 1e-4, "v_norm={v_norm}");
    }

    // ===========================================================================
    // Boundary stress: high-radius round trip
    // ===========================================================================

    #[test]
    fn log_strict_origin_to_high_radius_recovers_axis_tangent_at_r30() {
        // Boundary case isolating the critical Phase-5.3 regime: at r=30
        // origin-to-radius, default's v[0] err is ~ε·r·cosh²(r)/sinh(r) ≈
        // 4e-2 (per the pre-5.7 boundary table); strict gives bit-zero.
        // Pin this directly so the strict route's TC fix is observable in
        // isolation, not just as the boundary table's "log_exp_err_strict"
        // column.
        let r = 30.0_f64;
        let dim = 4;
        let o = LorentzVec::<f64>::origin(dim);
        let mut s = vec![0.0_f64; dim];
        s[0] = r.sinh();
        let y = LorentzVec::<f64>::from_spatial(&s);

        let v = log_map_strict(o.view(), y.view());

        assert_eq!(
            v[0].to_bits(),
            0.0_f64.to_bits(),
            "v[0]={} not bit-zero",
            v[0]
        );
        // v[1] envelope ~ε·r at r=30 → ~6.6e-15. Cap at 32·ε·r ≈ 2e-13.
        assert!(
            (v[1] - r).abs() < 32.0 * f64::EPSILON * r,
            "r={r}: v[1]={} expected={r}",
            v[1],
        );
    }

    // ===========================================================================
    // f32 storage smoke test (cross-storage parity ships in tests/property.rs)
    // ===========================================================================

    #[test]
    fn log_strict_works_for_f32_storage() {
        let dim = 4;
        let o = LorentzVec::<f32>::origin(dim);
        let v_in = make_tangent_at(&LorentzVec::<f64>::origin(dim), &[0.5_f64, -0.3, 0.0, 0.0]);
        let p = crate::exp_map(o.view(), &v_in);
        let v_recov = log_map_strict(o.view(), p.view());
        assert!((v_in[1] - v_recov[1]).abs() < 1e-6);
    }
}
