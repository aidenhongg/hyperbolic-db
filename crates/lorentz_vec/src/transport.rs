//! Parallel transport of a tangent vector along a geodesic on the upper
//! hyperboloid sheet.
//!
//! Ships `v ∈ T_xH^n` to the parallel-transported tangent at `y ∈ H^n`
//! along the geodesic from `x` to `y`. Computed in `f64` regardless of
//! storage; outputs `Box<[f64]>` per spec §5.
//!
//! # Closed form
//!
//! Plan §"Parallel transport":
//!
//! ```text
//! PT_{x→y}(v)  =  v  +  (⟨y − x, v⟩_L  /  (2 + u))  ·  (x + y)
//! ```
//!
//! where `u = -⟨x,y⟩_L − 1`. The `(y₀ − x₀)` component of `y − x` is computed
//! via the same rationalization as [`crate::inner`] (spatial difference times
//! spatial sum, divided by `(y₀ + x₀)`), so the time term `(y₀ − x₀)·v₀`
//! stays well-conditioned at large radius. Denominator `(2 + u) ≥ 2` always
//! (u ≥ 0) — no near-zero division.
//!
//! # Why `⟨y − x, v⟩_L` and not the textbook `⟨y, v⟩_L`
//!
//! Mathematically equal under the tangent assumption `⟨x, v⟩_L = 0` (since
//! `⟨y − x, v⟩_L = ⟨y, v⟩_L − ⟨x, v⟩_L`). The plan's form gates the
//! rationalization for `(y₀ − x₀)`: computing `⟨y, v⟩_L = -y₀·v₀ + Σ yᵢ·vᵢ`
//! directly is `O(cosh r · v_norm)` minus `O(sinh r · v_norm)` — same
//! cancellation pattern that `inner::stable` was built to dodge. The `y − x` form
//! brings the time term down to `(y₀ − x₀)·v₀`, well-conditioned.
//!
//! # Reprojection on entry
//!
//! Plan §"Parallel transport" mandates "Reproject every call. One normalize:
//! `x ← x / √(-⟨x,x⟩_L)`." We implement a numerically equivalent variant
//! that snaps the time component to its on-manifold value:
//!
//! ```text
//! x ← (√(1 + Σ xᵢ²),  x_s)
//! y ← (√(1 + Σ yᵢ²),  y_s)
//! ```
//!
//! The plan's literal formula is unstable at high radius — `-⟨x,x⟩_L = t² − |s|²`
//! suffers the same `cosh² − sinh²` cancellation that `inner::stable` was built
//! to avoid (at r=30 the difference is `O(1)` and the operands are
//! `O(10²⁵)`, all 25 digits cancel). The snap-time form preserves the
//! spatial part exactly, costs one `sqrt` per input, and gives a
//! bit-on-manifold result everywhere on the documented stable range.
//!
//! Bounds drift accumulation across iterated PT chains by ε regardless of
//! chain length. The compute path then never reads `x.time()` / `y.time()`,
//! making f32-vs-f64 storage parity *bit-exact* (the `tests/property.rs`
//! cross-storage proptest pins this directly).
//!
//! # GIGO contract
//!
//! Caller asserts `⟨x, v⟩_L = 0` (v is tangent at x). If violated, the result
//! is *some* vector on `T_yH^n` mathematically (the formula always lands in
//! the tangent at y; see proof below) but its meaning depends on what `v`
//! was supposed to represent. Validation belongs at the layer that knows —
//! same principle as off-manifold inputs (see `docs/spec.md` §4).
//!
//! # Why the result lands in `T_yH^n`
//!
//! `⟨y, PT(v)⟩_L = ⟨y, v⟩_L + (⟨y − x, v⟩_L / (2 + u)) · ⟨y, x + y⟩_L`.
//! `⟨y, x + y⟩_L = ⟨y, x⟩_L + ⟨y, y⟩_L = -(1 + u) + (-1) = -(2 + u)`,
//! so the second term is `-⟨y − x, v⟩_L = ⟨x, v⟩_L − ⟨y, v⟩_L`. Total
//! `= ⟨y, v⟩_L + ⟨x, v⟩_L − ⟨y, v⟩_L = ⟨x, v⟩_L`, which is `0` for tangent v.
//! Pinned by the `pt_lands_in_tangent_at_y` property test.

use crate::scalar::LorentzScalar;
use crate::vec_ref::LorentzVecRef;

/// Parallel transport of tangent `v ∈ T_xH^n` to `T_yH^n` along the geodesic
/// from `x` to `y`.
///
/// `v` is the full ambient tangent vector with time component at index 0
/// and length `x.dim() + 1`. Caller asserts `⟨x, v⟩_L = 0`. Output is in
/// the tangent at `y` by construction.
///
/// Computed in `f64`; outputs `Box<[f64]>` of length `x.dim() + 1` (per spec §5).
///
/// # Reprojection
///
/// `x` and `y` are implicitly reprojected on entry — the time components used
/// in the computation are recomputed as `√(1 + Σ sᵢ²)`. See module docs for
/// why this is the snap-time variant of the plan's `x ← x / √(-⟨x,x⟩_L)`.
///
/// # Panics
/// - if `v.len() != x.dim() + 1` — clear API misuse;
/// - debug builds only:
///   - if `x` or `y` is off-manifold past the spec §4 residual threshold;
///   - if `x.dim() != y.dim()`.
///
/// # Example
/// ```
/// use lorentz_vec::{exp_map, parallel_transport, LorentzVec};
///
/// let dim = 4;
/// let o = LorentzVec::<f64>::origin(dim);
/// // Step along e₁ to land at p = (cosh 1, sinh 1, 0, 0, 0).
/// let mut step = vec![0.0_f64; dim + 1];
/// step[1] = 1.0;
/// let p = exp_map(o.view(), &step);
///
/// // Tangent at o perpendicular to the step direction (e₂).
/// let mut v = vec![0.0_f64; dim + 1];
/// v[2] = 1.0;
/// let pt_v = parallel_transport(o.view(), p.view(), &v);
/// assert_eq!(pt_v.len(), dim + 1);
///
/// // Length preserved: ‖PT(v)‖_L² = ‖v‖_L² = 1.
/// let pt_norm_sq: f64 =
///     -pt_v[0] * pt_v[0] + pt_v[1..].iter().map(|a| a * a).sum::<f64>();
/// assert!((pt_norm_sq - 1.0).abs() < 1e-13);
/// ```
pub fn parallel_transport<S: LorentzScalar>(
    x: LorentzVecRef<'_, S>,
    y: LorentzVecRef<'_, S>,
    v: &[f64],
) -> Box<[f64]> {
    x.debug_assert_on_manifold();
    y.debug_assert_on_manifold();
    debug_assert_eq!(
        x.dim(),
        y.dim(),
        "parallel_transport: dim mismatch x.dim={} y.dim={}",
        x.dim(),
        y.dim(),
    );
    let n = x.dim() + 1;
    assert!(
        v.len() == n,
        "parallel_transport::<{}>: v.len() {} != x.dim() + 1 = {}",
        S::NAME,
        v.len(),
        n,
    );

    let xs = x.spatial();
    let ys = y.spatial();
    let v0 = v[0];

    // Output buffer is built via `Vec::with_capacity(n)` and filled exclusively
    // in pass 2 — pass 1 is a pure reduction with no side effects on `out`.
    // The earlier shape interleaved `out.push(s)` with the 5-accumulator fma
    // chain in pass 1 to skip a `vec![0.0; n]` memset, but the per-iter store
    // contended for the store port and serialized against the fma issue rate
    // (Skylake/Zen: 2 fma/cycle issue, 1 store/cycle); recomputing `s = yᵢ + xᵢ`
    // in pass 2 trades one extra add per coord for store-port relief in the
    // hot reduction. Bit-exact because fp64 addition is deterministic — the
    // pass-2 `s` is the same single-rounded f64 the prior code stored from
    // pass 1.
    //
    // Final `into_boxed_slice` is a no-op realloc: `Vec::with_capacity(n)`
    // sets `cap = n` exactly (the allocator's `allocate` uses the requested
    // size, per the `RawVec::allocate_in` source comment), and exactly `n`
    // pushes give `len = n`, so `cap == len` and `shrink_to_fit` is a no-op.
    // The 24-byte `Vec` header is just rebranded as a 16-byte `Box<[f64]>`
    // header on the way out.
    let mut out: Vec<f64> = Vec::with_capacity(n);

    // Single pass over (xs, ys, v[1..]) accumulating five reductions with
    // no side effects on `out`:
    //   x_spatial_sq = Σ xᵢ²              for x₀_proj = √(1 + Σ xᵢ²)
    //   y_spatial_sq = Σ yᵢ²              for y₀_proj = √(1 + Σ yᵢ²)
    //   diff_norm_sq = Σ (yᵢ − xᵢ)²       for u via cancellation-free form
    //   sum_diff_dot = Σ (yᵢ + xᵢ)(yᵢ − xᵢ)  for (y₀ − x₀) rationalization
    //   sum_diff_v   = Σ (yᵢ − xᵢ) · vᵢ₊₁    for spatial part of ⟨y − x, v⟩_L
    //
    // Each `mul_add` is one rounded fma (vs two rounded ops for mul + add) —
    // matches the rounding model `inner/stable.rs` and `distance.rs` are pinned
    // against. Two extra accumulators (the `*_spatial_sq` pair) vs. an
    // `inner::neg_inner_minus_one` call; the trade buys reproject-every-call
    // (we get x₀_proj / y₀_proj for free in the same pass) and sum_diff_v
    // sharing `(yᵢ − xᵢ)` with diff_norm_sq / sum_diff_dot.
    //
    // # Parallel-accumulator unroll (4-way, lane-striped)
    //
    // The five accumulators run as five independent serial fma chains in the
    // OoO core. With FMA latency 4c and a 5-stream natural ILP, the loop is
    // `min(5/4, 2) = 1.25 fma/c` — under the issue rate (2 fma/cycle on
    // Skylake/Zen) by a factor of ~1.6. 4-way lane-stripe per accumulator
    // raises in-flight FMAs from 5 to 20 (well above the `issue × latency =
    // 8` saturation point), pushing throughput to the issue limit.
    //
    // Lane assignment is **position-mod-LANES** (chunks_exact in the main
    // loop, remainder-index-to-lane-index in the tail) — same convention
    // as `inner/stable.rs`.
    //
    // Bit-exact PT properties (`pt_self_pair_*_returns_v`, `pt_with_zero_v`,
    // `pt_perpendicular_to_geodesic_is_unchanged`, the f32-vs-f64 storage
    // parity) are preserved structurally:
    //   - Self-pair (x = y): every `d = 0`, every `coeff·_` term zeros to
    //     0. The lane-stripe of `x_spatial_sq`/`y_spatial_sq` may shift the
    //     reduction by 1–2 ULP, but those values reach the output only via
    //     `coeff·t_sum` and `coeff·s` — both with `coeff = 0` — so they're
    //     erased before the back-patch.
    //   - Zero v: `sum_diff_v = 0` across all lanes mechanically.
    //   - Perpendicular: only one input position contributes a non-zero
    //     term to each accumulator; lane-stripe lands it in lane 0 just
    //     like the serial form.
    //   - f32-vs-f64 parity: snap-time uses spatial values only (which are
    //     f32 ⊂ f64 bit-equal), and lane assignment is dim-determined, so
    //     both storage tiers compute the identical lane partition. Pass 2's
    //     recomputed `s = yᵢ + xᵢ` is bit-equal across tiers for the same
    //     reason (f32 ⊂ f64 is exact under `to_f64`).
    const LANES: usize = 4;
    let mut x_spatial_sq = [0.0_f64; LANES];
    let mut y_spatial_sq = [0.0_f64; LANES];
    let mut diff_norm_sq = [0.0_f64; LANES];
    let mut sum_diff_dot = [0.0_f64; LANES];
    let mut sum_diff_v = [0.0_f64; LANES];

    let v_spatial = &v[1..];

    // Main loop: 3-way zipped chunks_exact over (xs, ys, v[1..]). All
    // three slices have identical length (== dim) by the assert above.
    for ((xc, yc), vc) in xs
        .chunks_exact(LANES)
        .zip(ys.chunks_exact(LANES))
        .zip(v_spatial.chunks_exact(LANES))
    {
        // Inner loop fully unrolled by LLVM (LANES is const; chunks_exact
        // structurally guarantees slice length == LANES).
        for k in 0..LANES {
            let xi = xc[k].to_f64();
            let yi = yc[k].to_f64();
            let vi = vc[k];
            let d = yi - xi;
            let s = yi + xi;
            x_spatial_sq[k] = xi.mul_add(xi, x_spatial_sq[k]);
            y_spatial_sq[k] = yi.mul_add(yi, y_spatial_sq[k]);
            diff_norm_sq[k] = d.mul_add(d, diff_norm_sq[k]);
            sum_diff_dot[k] = s.mul_add(d, sum_diff_dot[k]);
            sum_diff_v[k] = d.mul_add(vi, sum_diff_v[k]);
        }
    }

    // Tail: remainder-index `k` routes to lane `k` (NOT lane 0). Bounded
    // loop (`< LANES` iterations).
    let xs_tail = xs.chunks_exact(LANES).remainder();
    let ys_tail = ys.chunks_exact(LANES).remainder();
    let v_tail = v_spatial.chunks_exact(LANES).remainder();
    for (k, ((&xi_s, &yi_s), &vi)) in xs_tail
        .iter()
        .zip(ys_tail.iter())
        .zip(v_tail.iter())
        .enumerate()
    {
        let xi = xi_s.to_f64();
        let yi = yi_s.to_f64();
        let d = yi - xi;
        let s = yi + xi;
        x_spatial_sq[k] = xi.mul_add(xi, x_spatial_sq[k]);
        y_spatial_sq[k] = yi.mul_add(yi, y_spatial_sq[k]);
        diff_norm_sq[k] = d.mul_add(d, diff_norm_sq[k]);
        sum_diff_dot[k] = s.mul_add(d, sum_diff_dot[k]);
        sum_diff_v[k] = d.mul_add(vi, sum_diff_v[k]);
    }

    // Pairwise reduction per accumulator. Tighter error bound than serial
    // left-fold; bit-symmetric properties preserved per the comment block
    // above.
    let x_spatial_sq = (x_spatial_sq[0] + x_spatial_sq[1]) + (x_spatial_sq[2] + x_spatial_sq[3]);
    let y_spatial_sq = (y_spatial_sq[0] + y_spatial_sq[1]) + (y_spatial_sq[2] + y_spatial_sq[3]);
    let diff_norm_sq = (diff_norm_sq[0] + diff_norm_sq[1]) + (diff_norm_sq[2] + diff_norm_sq[3]);
    let sum_diff_dot = (sum_diff_dot[0] + sum_diff_dot[1]) + (sum_diff_dot[2] + sum_diff_dot[3]);
    let sum_diff_v = (sum_diff_v[0] + sum_diff_v[1]) + (sum_diff_v[2] + sum_diff_v[3]);

    // On-manifold time components — the snap-time reproject (see module docs).
    let x0 = (1.0_f64 + x_spatial_sq).sqrt();
    let y0 = (1.0_f64 + y_spatial_sq).sqrt();
    let t_sum = x0 + y0;

    // (y₀ − x₀) via rationalization — same template as `inner/stable.rs`.
    // (x₀ + y₀) ≥ 2 on valid inputs (each ≥ 1) — no near-zero division.
    let dt = sum_diff_dot / t_sum;

    // u = -⟨x,y⟩_L − 1 = (‖y_s − x_s‖² − (y₀ − x₀)²) / 2.
    //   `mul_add(-dt, diff_norm_sq)` is one rounded fma (vs two for mul + sub)
    //   at the cancellation-prone subtraction the rationalization exists to
    //   protect. `* 0.5` is exact (power of two). NaN-preserving clamp
    //   (see `distance.rs` module docstring); `.max(0.0)` swallows NaN.
    let u_unclamped = dt.mul_add(-dt, diff_norm_sq) * 0.5;
    let u = if u_unclamped < 0.0 { 0.0 } else { u_unclamped };

    // ⟨y − x, v⟩_L = -(y₀ − x₀)·v₀ + Σ (yᵢ − xᵢ)·vᵢ.
    //   `mul_add(-v0, sum_diff_v)` is one rounded fma (vs two for mul + add).
    let coupling = dt.mul_add(-v0, sum_diff_v);

    // (2 + u) ≥ 2 strictly. Result is the scalar coefficient on (x + y).
    let coeff = coupling / (2.0_f64 + u);

    // Pass 2: push the time slot then each spatial slot, in input order.
    // Time slot uses `coeff·t_sum + v₀` (snap-time reproject `t_sum = x₀ + y₀`).
    // Each spatial slot recomputes `s = yᵢ + xᵢ` and folds `coeff·s + vᵢ`.
    //
    // The recomputed `s` is bit-equal to the value pass 1 previously stored:
    // same operand order (`yi + xi`), same `to_f64` upcast path, and fp64
    // addition is deterministic. So `coeff.mul_add(s, vi)` here is bit-equal
    // to the prior `coeff.mul_add(stored_s, vi)` form. This costs one extra
    // add per coord in pass 2 but removes the per-iter `out.push(s)` store
    // from pass 1's 5-fma chain, freeing the store port for the hot reduction.
    out.push(coeff.mul_add(t_sum, v0));
    for ((&xi_s, &yi_s), &vi) in xs.iter().zip(ys.iter()).zip(v[1..].iter()) {
        let xi = xi_s.to_f64();
        let yi = yi_s.to_f64();
        let s = yi + xi;
        out.push(coeff.mul_add(s, vi));
    }

    // cap == len == n by construction, so this is a struct-rebrand, not a
    // realloc.
    out.into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{make_tangent_at, point_at_radius};
    use crate::vec::LorentzVec;
    use proptest::prelude::*;

    // ===========================================================================
    // Helpers
    // ===========================================================================

    /// Naive Lorentz inner product `-a₀b₀ + Σ aᵢbᵢ` for *test-only* use on
    /// tangent vectors (where the cancellation-free `inner::stable` chain doesn't
    /// directly apply — that chain is for points on the manifold). The
    /// envelope this leaks under is `ε · max(|a|·|b|) · (n+1)`, accepted in
    /// the residual checks below.
    fn lorentz_inner_naive(a: &[f64], b: &[f64]) -> f64 {
        debug_assert_eq!(a.len(), b.len());
        let mut acc = -a[0] * b[0];
        for (&ai, &bi) in a[1..].iter().zip(b[1..].iter()) {
            acc = ai.mul_add(bi, acc);
        }
        acc
    }

    // ===========================================================================
    // API contract
    // ===========================================================================

    #[test]
    #[should_panic(expected = "v.len()")]
    fn parallel_transport_panics_on_dim_mismatch() {
        let o = LorentzVec::<f64>::origin(4);
        let p = LorentzVec::<f64>::from_spatial(&[0.5_f64, 0.0, 0.0, 0.0]);
        let v = vec![0.0_f64; 4]; // need 5
        let _ = parallel_transport(o.view(), p.view(), &v);
    }

    #[test]
    fn parallel_transport_accepts_minimum_shape() {
        // Boundary: x.dim() = 1, v.len() = 2.
        let x = LorentzVec::<f64>::from_spatial(&[0.5_f64]);
        let y = LorentzVec::<f64>::from_spatial(&[0.7_f64]);
        let v = vec![0.0_f64; 2];
        let _ = parallel_transport(x.view(), y.view(), &v);
    }

    // ===========================================================================
    // Closed-form / identity cases — bit-exact where the algebra collapses
    // ===========================================================================

    #[test]
    fn pt_self_pair_at_origin_returns_v_bit_exact() {
        // x = y = origin. Every `(yᵢ − xᵢ)` is exactly 0; the per-element loop
        // accumulates 0 into diff_norm_sq, sum_diff_dot, sum_diff_v.
        // dt = 0/(2) = 0, u = 0, coupling = 0, coeff = 0.
        // Result = v[i] + 0·(...) = v[i] bit-exact via fma.
        let dim = 8;
        let o = LorentzVec::<f64>::origin(dim);
        let v: Vec<f64> = (0..dim + 1).map(|i| 0.5 + i as f64).collect();
        let pt_v = parallel_transport(o.view(), o.view(), &v);
        for (a, b) in pt_v.iter().zip(v.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn pt_self_pair_at_arbitrary_x_returns_v_bit_exact() {
        // Same as above but at a non-origin x. The reductions still collapse
        // to 0 because xs == ys, so the result is bit-exact v.
        let x = LorentzVec::<f64>::from_spatial(&[1.0_f64, -0.5, 2.0, 0.3]);
        let v = vec![0.1_f64, 0.2, -0.3, 0.4, -0.5];
        let pt_v = parallel_transport(x.view(), x.view(), &v);
        for (a, b) in pt_v.iter().zip(v.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn pt_with_zero_v_returns_zero_v_bit_exact() {
        // v = 0 → sum_diff_v = 0 (each `d.mul_add(0, 0) = 0`), v[0] = 0
        // → coupling = 0, coeff = 0. Output = 0·(...) + 0 = 0 bit-exact.
        let x = LorentzVec::<f64>::from_spatial(&[0.5_f64, 1.0]);
        let y = LorentzVec::<f64>::from_spatial(&[1.0_f64, 0.3]);
        let v = vec![0.0_f64; 3];
        let pt_v = parallel_transport(x.view(), y.view(), &v);
        for &a in pt_v.iter() {
            assert_eq!(a.to_bits(), 0.0_f64.to_bits());
        }
    }

    #[test]
    fn pt_o_to_axis_endpoint_along_e1_recovers_textbook_formula() {
        // Closed form: x = o, y = (cosh r, sinh r, 0, ..., 0), v = e₁.
        //   ⟨o, e₁⟩_L = -1·0 + 0·1 + ... = 0  → e₁ is tangent at o. ✓
        //   sum_diff_v = sinh(r)·1 = sinh r
        //   dt = (cosh r − 1) (via rationalization sinh²(r)/(1 + cosh r))
        //   coupling = -dt·0 + sinh r = sinh r
        //   u = cosh r − 1; (2 + u) = cosh r + 1
        //   coeff = sinh r / (cosh r + 1)
        //   out[0] = sinh(r)/(cosh r + 1) · (1 + cosh r) + 0 = sinh r
        //   out[1] = sinh(r)/(cosh r + 1) · sinh r + 1
        //          = sinh²(r)/(cosh r + 1) + 1
        //          = (cosh²(r) − 1)/(cosh r + 1) + 1 = cosh r
        //   out[i ≥ 2] = 0
        // → PT_{o→p}(e₁) = (sinh r, cosh r, 0, ..., 0).
        // Length preserved: -sinh²(r) + cosh²(r) = 1 = ‖e₁‖_L². ✓
        for r in [0.5_f64, 1.0, 3.0] {
            let dim = 4;
            let o = LorentzVec::<f64>::origin(dim);
            let mut s = vec![0.0_f64; dim];
            s[0] = r.sinh();
            let p = LorentzVec::<f64>::from_spatial(&s);

            let mut v = vec![0.0_f64; dim + 1];
            v[1] = 1.0;
            let pt_v = parallel_transport(o.view(), p.view(), &v);

            // libm cosh/sinh are ≤1 ULP under round-to-nearest; the chain
            // composes ≈4 fmas + 1 div, so 8·ε·(magnitude) covers the slack.
            let tol = 8.0 * f64::EPSILON * r.cosh();
            assert!(
                (pt_v[0] - r.sinh()).abs() < tol,
                "r={r}: pt_v[0]={} expected sinh r={} tol={tol}",
                pt_v[0],
                r.sinh(),
            );
            assert!(
                (pt_v[1] - r.cosh()).abs() < tol,
                "r={r}: pt_v[1]={} expected cosh r={} tol={tol}",
                pt_v[1],
                r.cosh(),
            );
            for &a in &pt_v[2..] {
                assert_eq!(a, 0.0);
            }
        }
    }

    #[test]
    fn pt_perpendicular_to_geodesic_is_unchanged() {
        // Closed form: x = o, y = (cosh r, sinh r, 0, ..., 0), v = e₂.
        // v is tangent at o (⟨o, e₂⟩_L = 0) and perpendicular to log_o(y)
        // (which lies along e₁). Parallel transport along the geodesic
        // preserves the perpendicular component verbatim.
        //   sum_diff_v = sinh(r)·v[1] = sinh(r)·0 = 0  (v[1] is e₁ slot, = 0)
        //   coupling = -dt·v[0] + 0 = 0
        //   coeff = 0, out = v bit-exact.
        for r in [0.5_f64, 1.0, 5.0, 10.0] {
            let dim = 4;
            let o = LorentzVec::<f64>::origin(dim);
            let mut s = vec![0.0_f64; dim];
            s[0] = r.sinh();
            let p = LorentzVec::<f64>::from_spatial(&s);

            let mut v = vec![0.0_f64; dim + 1];
            v[2] = 1.0;
            let pt_v = parallel_transport(o.view(), p.view(), &v);

            for (i, (a, b)) in pt_v.iter().zip(v.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "r={r} i={i}: pt_v={a} v={b}",);
            }
        }
    }

    // ===========================================================================
    // Phase-4 mandate: ⟨y, PT_{x→y}(v)⟩_L ≈ 0 (lands in tangent at endpoint)
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn pt_lands_in_tangent_at_y(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = spatial_x.len().min(spatial_y.len()).min(v_spatial.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
            let v = make_tangent_at(&x, &v_spatial[..dim]);

            let pt_v = parallel_transport(x.view(), y.view(), &v);

            // Naive ⟨y, PT(v)⟩_L = -y₀·PT[0] + Σ yᵢ·PT[i+1] over (dim+1)
            // pairs. Envelope: ε · max(|y_∞|) · max(|PT_∞|) · (dim+1).
            let y_full: Vec<f64> = std::iter::once(y.time())
                .chain(y.spatial().iter().copied())
                .collect();
            let inner = lorentz_inner_naive(&y_full, &pt_v);

            let y_norm_inf = y_full.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));
            let pt_norm_inf = pt_v.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));
            let tol = 64.0
                * f64::EPSILON
                * y_norm_inf
                * pt_norm_inf
                * ((dim + 1) as f64)
                + 1e-14;
            prop_assert!(
                inner.abs() < tol,
                "⟨y, PT(v)⟩_L = {} (tol={tol}) y_inf={y_norm_inf} pt_inf={pt_norm_inf}",
                inner,
            );
        }
    }

    // ===========================================================================
    // Phase-4 mandate: ⟨PT(u), PT(v)⟩_L ≈ ⟨u, v⟩_L (Lorentz inner preserved)
    // ===========================================================================

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn pt_preserves_lorentz_inner_product(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            u_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = [
                spatial_x.len(),
                spatial_y.len(),
                u_spatial.len(),
                v_spatial.len(),
            ]
            .iter()
            .copied()
            .min()
            .unwrap();
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
            let u = make_tangent_at(&x, &u_spatial[..dim]);
            let v = make_tangent_at(&x, &v_spatial[..dim]);

            let pt_u = parallel_transport(x.view(), y.view(), &u);
            let pt_v = parallel_transport(x.view(), y.view(), &v);

            let inner_pre = lorentz_inner_naive(&u, &v);
            let inner_post = lorentz_inner_naive(&pt_u, &pt_v);

            // PT preserves the inner product mathematically. Envelope:
            // PT introduces ε·max(|x|, |y|)·max(|v|) per coord; the inner
            // product over (dim+1) pairs amplifies to the bound below.
            let max_pt = pt_u.iter().chain(pt_v.iter()).fold(0.0_f64, |acc, &a| acc.max(a.abs()));
            let max_uv = u.iter().chain(v.iter()).fold(0.0_f64, |acc, &a| acc.max(a.abs()));
            let max_norm = max_pt.max(max_uv);
            let tol = 256.0 * f64::EPSILON * max_norm * max_norm * ((dim + 1) as f64)
                + 1e-14;
            prop_assert!(
                (inner_post - inner_pre).abs() < tol,
                "⟨u,v⟩_L pre={inner_pre} post={inner_post} diff={} tol={tol}",
                (inner_post - inner_pre).abs(),
            );
        }

        // Length preservation is the diagonal case ⟨v, v⟩_L. Pinned
        // separately because the failure mode (PT scales tangents) is
        // intuitive and the diagnostic is sharper than the bilinear form.
        #[test]
        fn pt_preserves_tangent_norm(
            spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
            v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        ) {
            let dim = spatial_x.len().min(spatial_y.len()).min(v_spatial.len());
            let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
            let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
            let v = make_tangent_at(&x, &v_spatial[..dim]);

            let pt_v = parallel_transport(x.view(), y.view(), &v);

            let norm_pre = lorentz_inner_naive(&v, &v);
            let norm_post = lorentz_inner_naive(&pt_v, &pt_v);

            let max_pt = pt_v.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));
            let max_v = v.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));
            let max_norm = max_pt.max(max_v);
            let tol = 256.0 * f64::EPSILON * max_norm * max_norm * ((dim + 1) as f64)
                + 1e-14;
            prop_assert!(
                (norm_post - norm_pre).abs() < tol,
                "‖v‖_L² pre={norm_pre} post={norm_post} diff={} tol={tol}",
                (norm_post - norm_pre).abs(),
            );
        }
    }

    // ===========================================================================
    // Boundary stress
    // ===========================================================================

    #[test]
    fn pt_with_y_close_to_x_returns_finite_close_to_v() {
        // y = x perturbed by 1e-6 in spatial — small but well above subnormal
        // / inner-product clamp territory. PT must return finite values close
        // to v (the d → 0 limit is identity).
        let x = LorentzVec::<f64>::from_spatial(&[0.5_f64, -0.3, 0.2]);
        let mut s_y = x.spatial().to_vec();
        s_y[0] += 1e-6;
        let y = LorentzVec::<f64>::from_spatial(&s_y);
        let v = make_tangent_at(&x, &[0.5_f64, 1.0, -0.5]);
        let pt_v = parallel_transport(x.view(), y.view(), &v);

        for &a in pt_v.iter() {
            assert!(a.is_finite(), "pt_v not finite: {a}");
        }
        // PT_{x→y}(v) ≈ v + O(d)·(...) where d ≈ 1e-6. Bound the deviation.
        for (i, (a, b)) in pt_v.iter().zip(v.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "i={i}: pt_v[{i}]={a} v[{i}]={b} diff={}",
                (a - b).abs(),
            );
        }
    }

    #[test]
    fn pt_at_high_radius_is_finite() {
        // x and y both at radius 10 along different directions. Result must
        // be finite. Stronger boundary checks (r > 20) belong in Phase 5
        // stress tests.
        let dim = 4;
        let x = point_at_radius(&[1.0, 0.0, 0.0, 0.0], 10.0);
        let y = point_at_radius(&[0.0, 1.0, 0.0, 0.0], 10.0);
        let v = make_tangent_at(&x, &[0.5_f64, 0.5, 0.5, 0.5]);
        let pt_v = parallel_transport(x.view(), y.view(), &v);
        for &a in pt_v.iter() {
            assert!(a.is_finite(), "pt_v at r=10 not finite: {a}");
        }
        // Length preserved within high-radius envelope.
        let pre = lorentz_inner_naive(&v, &v);
        let post = lorentz_inner_naive(&pt_v, &pt_v);
        let max_pt = pt_v.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));
        let tol = 256.0 * f64::EPSILON * max_pt * max_pt * ((dim + 1) as f64);
        assert!(
            (post - pre).abs() < tol,
            "norm pre={pre} post={post} diff={} tol={tol}",
            (post - pre).abs(),
        );
    }

    // ===========================================================================
    // f32 storage smoke (cross-storage parity ships in tests/property.rs)
    // ===========================================================================

    #[test]
    fn pt_works_for_f32_storage() {
        let dim = 4;
        let x = LorentzVec::<f32>::from_spatial(&[0.3_f32, 0.5, -0.2, 0.1]);
        let y = LorentzVec::<f32>::from_spatial(&[0.5_f32, 0.2, 0.7, -0.4]);
        let v = vec![0.0_f64, 1.0, 0.0, 0.0, 0.0]; // not strictly tangent at x
        let pt_v = parallel_transport(x.view(), y.view(), &v);
        assert_eq!(pt_v.len(), dim + 1);
        for &a in pt_v.iter() {
            assert!(a.is_finite());
        }
    }
}
