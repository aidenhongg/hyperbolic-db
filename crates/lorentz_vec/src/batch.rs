//! Batch geodesic distance — one query against many candidates.
//!
//! [`distance_batch(query, candidates)`](distance_batch) returns
//! `Box<[f64]>` of length `candidates.len()`, where
//! `result[i] = distance_exact(query, candidates[i])` bit-exactly. The
//! per-pair body is the same `inner::neg_inner_minus_one → NaN-preserving u
//! clamp → asinh(√(u(2+u)))` chain that [`crate::distance_exact`] runs; the
//! batch fn just lifts the loop into one allocation.
//!
//! # Why a separate API
//!
//! - **Allocation**: one `Box<[f64]>` of length N, vs N pushes onto an
//!   ad-hoc `Vec` at the call site. Matters at HNSW-style fan-outs where a
//!   query scans 1k–1M candidates per traversal step.
//! - **Spec-locked surface**: spec §7 includes `distance_batch` in the
//!   default re-exports; downstream HDB consumers compile against this name.
//! - **Pre-positioning for parking-lot optimizations** (none of which are
//!   v1):
//!   - **Per-query dispatch hoisting**: `query.time().to_f64()` is
//!     loop-invariant. The per-pair `inner::neg_inner_minus_one` dispatcher
//!     re-evaluates the criterion `min(t_q, t_c) < THRESHOLD_T || max > RATIO
//!     · min` per pair; in optimized builds LICM hoists `t_q` and CSE folds
//!     the criterion on candidate-band homogeneous workloads. Documented in
//!     `inner/mod.rs` under "Open follow-on for Phase 6".
//!   - **t-band partitioning**: pre-partition candidates by `t_c` so the
//!     inner loop is monomorphic per band — kills the per-pair branch
//!     entirely. Phase 8+ once bench evidence confirms the predictor cost
//!     on mixed-regime workloads.
//!   - **SIMD across candidates**: process K candidates in parallel against
//!     the same query via `pulp` / `wide`. Phase 9+; gated on Phase 8
//!     criterion benches confirming the gap. Composes cleanly with the
//!     existing 4-way lane stripe in `inner/stable.rs` and `inner/naive.rs`.
//!   - **Cache tile**: chunk candidates into L1-sized tiles (~64 vectors at
//!     128-dim). Phase 8+; same gate.
//!
//! v1 ships the API surface and storage parity proptest. Differentiation
//! across the four optimizations above lands when their respective
//! prerequisites land — `cargo test` and `cargo clippy` already cover the
//! correctness contract end-to-end (see `tests/property.rs::distance_batch_*`).
//!
//! # Bit-exact agreement with [`crate::distance_exact`]
//!
//! `distance_batch(q, &[c])[0]` is bit-equal to `distance_exact(q, c)` for
//! any pair. Pinned by `tests/property.rs::distance_batch_matches_per_pair_*`.
//! This is load-bearing for the index layer's correctness story: a single
//! candidate fed through `distance_batch` must give the same result as the
//! per-pair API, otherwise migrating a hand-loop to `distance_batch` could
//! perturb KNN ranking by a ULP and break index-layer determinism.
//!
//! # Empty input
//!
//! `distance_batch(q, &[])` returns an empty `Box<[f64]>`. The loop is a
//! no-op; `Vec::with_capacity(0).into_boxed_slice()` is a single
//! zero-length-slice allocation (matches the `bytemuck::allocation::zeroed_slice_box::<f64>(0)`
//! shape used elsewhere for zero-tangents).
//!
//! # Storage parity
//!
//! Per the Phase-6 convention applied at landing: ships a fp32-vs-fp64
//! cross-storage proptest in `tests/property.rs`. Envelope inherits from
//! `distance_exact_storage_consistency_f32_vs_f64` (componentwise
//! `√(inner_slack) + ε` per element), since the batch fn is per-pair
//! `distance_exact` with a single output box.

use crate::distance::distance_exact;
use crate::scalar::LorentzScalar;
use crate::vec_ref::LorentzVecRef;

/// Geodesic distances from `query` to each `candidate`.
///
/// Returns `Box<[f64]>` of length `candidates.len()`, where
/// `result[i] = distance_exact(query, candidates[i])` bit-exactly. Empty
/// `candidates` returns an empty `Box<[f64]>`.
///
/// Takes `&[LorentzVecRef<'_, S>]` so mmap-source and owned-vector callers
/// share one batch surface. Owned-vector callers build the slice via
/// `cands.iter().map(LorentzVec::view).collect()` (see the doctest); mmap
/// callers build refs directly over the flat `[S]` arena.
///
/// Computed in `f64` regardless of storage. See module docs for parking-lot
/// optimizations gated on Phase 8 benchmark evidence.
///
/// # Panics
/// Debug builds only:
/// - if `query` or any `candidates[i]` is off-manifold past the spec §4
///   residual threshold (via [`distance_exact`]'s `debug_assert_on_manifold`);
/// - if `query.dim() != candidates[i].dim()` for any `i` (via the inner
///   product's `debug_assert_eq`).
///
/// # Example
/// ```
/// use lorentz_vec::{distance_batch, distance_exact, LorentzVec};
///
/// let q = LorentzVec::<f64>::origin(4);
/// let cands_owned: Vec<_> = [0.1_f64, 1.0, 5.0]
///     .iter()
///     .map(|&r| {
///         let mut s = vec![0.0_f64; 4];
///         s[0] = r.sinh();
///         LorentzVec::<f64>::from_spatial(&s)
///     })
///     .collect();
/// let cands: Vec<_> = cands_owned.iter().map(LorentzVec::view).collect();
///
/// let ds = distance_batch(q.view(), &cands);
/// assert_eq!(ds.len(), cands.len());
/// for (i, &d) in ds.iter().enumerate() {
///     assert_eq!(d.to_bits(), distance_exact(q.view(), cands[i]).to_bits());
/// }
/// ```
pub fn distance_batch<S: LorentzScalar>(
    query: LorentzVecRef<'_, S>,
    candidates: &[LorentzVecRef<'_, S>],
) -> Box<[f64]> {
    let n = candidates.len();
    // `Vec::with_capacity(n)` sets `cap = n` exactly (per `RawVec::allocate_in`'s
    // source comment). Exactly `n` pushes give `len = n`; `into_boxed_slice`
    // rebrands the 24-byte `Vec` header as a 16-byte `Box<[f64]>` header
    // without realloc — same crate-wide convention used by `log_map`,
    // `parallel_transport`, and `log_map_strict`.
    let mut out: Vec<f64> = Vec::with_capacity(n);
    for &c in candidates {
        out.push(distance_exact(query, c));
    }
    out.into_boxed_slice()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::point_at_radius;
    use crate::vec::LorentzVec;

    // ===========================================================================
    // Output shape contract
    // ===========================================================================

    #[test]
    fn empty_candidates_returns_empty_box() {
        let q = LorentzVec::<f64>::origin(4);
        let ds = distance_batch::<f64>(q.view(), &[]);
        assert_eq!(ds.len(), 0);
        // `Box<[f64]>` of length 0 is a valid empty slice; iterating yields
        // nothing.
        assert!(ds.iter().next().is_none());
    }

    #[test]
    fn output_length_equals_candidates_length() {
        // Pin the shape contract across a span of N: tail loop + main loop
        // sum to N regardless of any future internal tile/chunk structure.
        let q = LorentzVec::<f64>::origin(4);
        let mut s = vec![0.0_f64; 4];
        s[0] = 1.0_f64.sinh();
        let c = LorentzVec::<f64>::from_spatial(&s);
        for n in [1_usize, 2, 7, 8, 9, 16, 32, 100] {
            let cands_owned: Vec<_> = std::iter::repeat_with(|| c.clone()).take(n).collect();
            let cands: Vec<_> = cands_owned.iter().map(LorentzVec::view).collect();
            let ds = distance_batch(q.view(), &cands);
            assert_eq!(ds.len(), n, "n={n}");
        }
    }

    // ===========================================================================
    // Bit-exact agreement with per-pair distance_exact
    // ===========================================================================
    //
    // Load-bearing: index-layer code that migrates a hand-loop calling
    // distance_exact to distance_batch must observe identical KNN ranking
    // (every distance bit-equal). A ULP shift here would propagate to
    // ordinal differences at the noise floor.

    #[test]
    fn matches_per_pair_distance_exact_bit_exact_at_origin_query() {
        let dim = 8;
        let q = LorentzVec::<f64>::origin(dim);
        // Mixed regime: origin candidate, cluster of high-r asymmetric, mid-r
        // symmetric — exercises both stable and naive routes through the
        // dispatcher.
        let cands_owned: Vec<_> = [
            (0.0, vec![1.0, 0.0, 0.5, -0.3, 0.0, 0.2, 0.7, -0.4]),
            (5.0, vec![0.4, -0.2, 0.0, 0.6, 1.0, 0.0, -0.5, 0.3]),
            (10.0, vec![1.0, 1.0, 0.5, 0.5, 0.0, 0.0, -0.5, -0.5]),
            (20.0, vec![0.0, 1.0, 0.0, -1.0, 0.5, 0.0, 0.5, 0.0]),
            (30.0, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]
        .iter()
        .map(|(r, dir)| {
            if *r == 0.0 {
                LorentzVec::<f64>::origin(dim)
            } else {
                point_at_radius(dir, *r)
            }
        })
        .collect();
        let cands: Vec<_> = cands_owned.iter().map(LorentzVec::view).collect();

        let ds_batch = distance_batch(q.view(), &cands);
        for (i, c) in cands.iter().enumerate() {
            let d_pair = distance_exact(q.view(), *c);
            assert_eq!(
                ds_batch[i].to_bits(),
                d_pair.to_bits(),
                "i={i}: batch={} per_pair={}",
                ds_batch[i],
                d_pair,
            );
        }
    }

    #[test]
    fn matches_per_pair_distance_exact_bit_exact_at_high_radius_query() {
        // Query at r=15 in one direction; candidates span the radius range.
        // Exercises the symmetric-pair → stable route as well as
        // asymmetric → naive at large t_q.
        let dim = 8;
        let q = point_at_radius(&[1.0, 0.0, 0.0, 0.5, 0.0, -0.3, 0.7, 0.2], 15.0);
        let cands_owned: Vec<_> = [
            (0.0, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            (1.0, vec![0.4, -0.2, 0.0, 0.6, 1.0, 0.0, -0.5, 0.3]),
            (15.0, vec![1.0, 0.0, 0.0, 0.5, 0.0, -0.3, 0.7, 0.2]), // self-pair
            (15.5, vec![1.0, 0.1, 0.0, 0.5, 0.0, -0.3, 0.7, 0.2]),
            (30.0, vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]
        .iter()
        .map(|(r, dir)| {
            if *r == 0.0 {
                LorentzVec::<f64>::origin(dim)
            } else {
                point_at_radius(dir, *r)
            }
        })
        .collect();
        let cands: Vec<_> = cands_owned.iter().map(LorentzVec::view).collect();

        let ds_batch = distance_batch(q.view(), &cands);
        for (i, c) in cands.iter().enumerate() {
            let d_pair = distance_exact(q.view(), *c);
            assert_eq!(
                ds_batch[i].to_bits(),
                d_pair.to_bits(),
                "i={i}: batch={} per_pair={}",
                ds_batch[i],
                d_pair,
            );
        }
    }

    // ===========================================================================
    // Self-pair handling
    // ===========================================================================

    #[test]
    fn self_pair_in_candidates_returns_zero() {
        // q in candidates → that index gives 0 exactly (the same self-pair
        // collapse `inner::neg_inner_minus_one` produces, propagated through
        // the asinh∘sqrt chain).
        let dim = 4;
        let q = LorentzVec::<f64>::origin(dim);
        let c1 = LorentzVec::<f64>::from_spatial(&[1.0, 0.0, 0.0, 0.0]);
        // q.view() ×3 plus c1.view() between them — no clones needed since
        // refs are Copy and borrow the original owned data.
        let cands = vec![q.view(), c1.view(), q.view()];
        let ds = distance_batch(q.view(), &cands);
        assert_eq!(ds[0], 0.0);
        assert!(ds[1] > 0.0);
        assert_eq!(ds[2], 0.0);
    }

    // ===========================================================================
    // Storage parity smoke (full proptest in `tests/property.rs`)
    // ===========================================================================

    #[test]
    fn batch_works_for_f32_storage() {
        let dim = 4;
        let q = LorentzVec::<f32>::from_spatial(&[0.5_f32, -0.3, 0.2, 0.0]);
        let c1 = LorentzVec::<f32>::from_spatial(&[0.6_f32, 0.1, -0.1, 0.5]);
        let c2 = LorentzVec::<f32>::from_spatial(&[1.0_f32, 0.0, 0.0, 0.0]);
        let ds = distance_batch(q.view(), &[c1.view(), c2.view()]);
        assert_eq!(ds.len(), 2);
        for &d in ds.iter() {
            assert!(d.is_finite());
            assert!(d > 0.0);
        }
        // Storage tier gives identical answer up to envelope (full proptest in
        // tests/property.rs::distance_batch_storage_consistency_f32_vs_f64).
        let _ = dim;
    }

    // ===========================================================================
    // Output is a fresh allocation (caller-owned)
    // ===========================================================================

    #[test]
    fn output_box_can_be_consumed() {
        // Smoke: `Box<[f64]>` can be `into_vec()` / sliced / iter'd — pins
        // that we return a real owned box, not a borrowed slice.
        let q = LorentzVec::<f64>::origin(4);
        let mut s = vec![0.0_f64; 4];
        s[0] = 1.0;
        let c = LorentzVec::<f64>::from_spatial(&s);
        let ds = distance_batch(q.view(), &[c.view()]);
        let v: Vec<f64> = ds.into_vec();
        assert_eq!(v.len(), 1);
    }
}
