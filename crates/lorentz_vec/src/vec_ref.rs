//! [`LorentzVecRef`] — borrowed view onto a Lorentz vector's flat layout.
//!
//! Phase 7's mmap-friendly counterpart to the owned [`LorentzVec`]
//! (`src/vec.rs`). Wraps `&'a [S]` where the slice is the flat
//! `[time, spatial_0, ..., spatial_{n-1}]` layout per spec §3. Same accessor
//! and on-manifold-residual contract as the owned wrapper, with no
//! allocation: `LorentzVecRef<'a, S>` is `Copy` (`&[S]` is a 16-byte fat
//! pointer) and threading it through compute kernels is a register move.
//!
//! # Why a wrapper and not bare `&[S]`
//!
//! Spec §3 reads in part: "Same metric operations via free functions on
//! `&[S]`." The wrapper is the public surface those free functions actually
//! consume. A bare `&[S]` parameter loses every type-level invariant the
//! wrapper carries: that the slice is non-empty (`dim ≥ 1`), that index 0
//! is the time component, that the layout matches the persistence repr.
//! Callers writing `distance_exact(query_slice, candidate_slice)` would be
//! one transposed argument away from a silent dim-mismatch; the wrapper
//! channels that invariant through one constructor and stays out of the
//! way at every call site.
//!
//! # Why this lands now (Phase 7)
//!
//! Three downstream paths converge on it:
//!
//! 1. **Mmap loading.** A `mmap`'d region of `[S]` rows
//!    (`(dim+1) × size_of::<S>()` bytes per row) becomes a `&[S]` via
//!    `bytemuck::cast_slice<u8, S>`. Wrapping each row in a
//!    `LorentzVecRef::from_slice_unchecked` is zero-copy — no `Box<[S]>`
//!    allocation, no memcpy. The full `mmap → distance` chain is pinned
//!    by `tests/property.rs::mmap_flow_*`.
//! 2. **Flat-arena collections.** Index/traversal-layer collections that
//!    store rows contiguously in a single `Vec<S>` (rather than as
//!    `Vec<LorentzVec<S>>` of independent `Box<[S]>`'s) get the same
//!    zero-copy treatment.
//! 3. **Ref-only compute API.** All public compute APIs
//!    ([`crate::distance_exact`], [`crate::exp_map`], etc.) take
//!    `LorentzVecRef<'_, S>` post-Phase-7. Owned-vector callers use
//!    [`LorentzVec::view`] to obtain a ref. This unifies the owned- and
//!    mmap-paths at the kernel boundary; kernels see one input shape.
//!
//! # No `Pod` impl on the wrapper itself
//!
//! `LorentzVecRef` carries a lifetime — it cannot be `Pod`. The wire
//! format is the *contents* `[S]`, which is already `Pod` via stdlib's
//! `f32`/`f64` impls (and the `LorentzScalar: bytemuck::Pod` bound,
//! spec §2). The Phase-6 `bytemuck_pod_roundtrip_*` suite pins this.

use core::fmt;

use crate::scalar::LorentzScalar;
use crate::vec::{on_manifold_time, LorentzVec};

/// Borrowed view onto a Lorentz vector's flat `[time, spatial...]` layout.
///
/// `Copy` and zero-allocation. Construct via [`LorentzVec::view`] (cheapest
/// path from an owned vector) or [`LorentzVecRef::from_slice_unchecked`]
/// (zero-copy path from a flat `&[S]`, e.g. mmap'd bytes cast through
/// `bytemuck::cast_slice`).
///
/// All public metric APIs ([`crate::distance_exact`], [`crate::exp_map`],
/// [`crate::log_map`], [`crate::parallel_transport`],
/// [`crate::distance_batch`], [`crate::training::log_map_strict`]) consume
/// `LorentzVecRef<'_, S>`. Owned-vector callers wrap with `.view()`;
/// mmap callers pass directly.
#[derive(Copy, Clone)]
pub struct LorentzVecRef<'a, S: LorentzScalar> {
    /// Same layout invariant as [`LorentzVec`]: `data[0]` is the time
    /// component, `data[1..]` is the spatial part. Length `≥ 2`.
    data: &'a [S],
}

impl<'a, S: LorentzScalar> LorentzVecRef<'a, S> {
    /// Construct a view over a raw `[time, spatial...]` slice with NO
    /// validation.
    ///
    /// Caller asserts the on-manifold contract — same GIGO bargain as
    /// [`LorentzVec::from_slice_unchecked`]. Does not check finiteness,
    /// sign of `t`, or manifold proximity.
    ///
    /// Zero-allocation, zero-copy. Wraps the slice directly. Lifetime is
    /// inherited from the slice; the view cannot outlive the buffer it
    /// references.
    ///
    /// For trusted-source construction: mmap'd bytes cast via
    /// `bytemuck::cast_slice<u8, S>`, flat arena rows, persistence-layer
    /// outputs that have already been validated upstream.
    ///
    /// # Panics
    /// If `data.len() < 2` — clear API misuse, can't be a Lorentz vector.
    #[inline]
    pub fn from_slice_unchecked(data: &'a [S]) -> Self {
        assert!(
            data.len() >= 2,
            "LorentzVecRef::<{}>::from_slice_unchecked: length {} < 2",
            S::NAME,
            data.len(),
        );
        Self { data }
    }

    /// Wrap a slice without the `len ≥ 2` runtime check. Crate-internal
    /// counterpart of [`LorentzVec::from_box`] — same shape: skip the check
    /// when the caller's invariant already proves it. Used by
    /// [`LorentzVec::view`], where the owned vector's `data.len() = dim() + 1
    /// ≥ 2` floor is structurally guaranteed and the panic predicate would
    /// otherwise survive into release codegen across the field-load
    /// indirection.
    #[inline]
    pub(crate) fn from_slice_trusted(data: &'a [S]) -> Self {
        debug_assert!(
            data.len() >= 2,
            "LorentzVecRef::<{}>::from_slice_trusted: length {} < 2",
            S::NAME,
            data.len(),
        );
        Self { data }
    }

    /// Returns the spatial dimension. The full backing slice has length
    /// `dim() + 1`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.data.len() - 1
    }

    /// Returns the time component `x₀`.
    #[inline]
    pub fn time(&self) -> S {
        self.data[0]
    }

    /// Returns the spatial part `x_s`. Length equals [`dim`](Self::dim).
    #[inline]
    pub fn spatial(&self) -> &'a [S] {
        &self.data[1..]
    }

    /// Full backing slice `[time, spatial_0, ..., spatial_{n-1}]`.
    ///
    /// Crate-internal escape hatch — compute kernels with uniform per-coord
    /// formulas (e.g. `exp_map`'s `cosh(d)·xᵢ + (sinh(d)/d)·vᵢ`) iterate the
    /// whole slice in one loop instead of branching on time-vs-spatial.
    /// Public callers see the time/spatial split via `time()` / `spatial()`.
    #[inline]
    pub(crate) fn data(&self) -> &'a [S] {
        self.data
    }

    /// Returns `true` iff every component is finite (not NaN, not Inf).
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|&s| s.is_finite())
    }

    /// Debug-only invariant: this view's backing data is "approximately on"
    /// the upper sheet.
    ///
    /// Predicate (spec §4): `|x₀ − √(1 + Σ xᵢ²)| / |x₀| < 1e-3` — the
    /// cancellation-free residual. Catches drift in
    /// [`from_slice_unchecked`](Self::from_slice_unchecked) callers during
    /// development. Release builds elide the check.
    ///
    /// Mirror of [`LorentzVec::debug_assert_on_manifold`]; the actual check
    /// is the canonical impl that owned vectors delegate to via
    /// [`LorentzVec::view`].
    #[track_caller]
    #[inline]
    pub(crate) fn debug_assert_on_manifold(&self) {
        if cfg!(debug_assertions) {
            let t = self.time().to_f64();
            let recomputed_t = on_manifold_time(self.spatial());
            let residual = (t - recomputed_t).abs() / t.abs();
            assert!(
                residual < 1e-3,
                "LorentzVecRef<{}>::debug_assert_on_manifold: off-manifold \
                 (residual {residual:e} ≥ 1e-3, t={t}, recomputed_t={recomputed_t})",
                S::NAME,
            );
        }
    }
}

impl<'a, S: LorentzScalar> From<&'a LorentzVec<S>> for LorentzVecRef<'a, S> {
    /// Idiomatic conversion path from an owned vector reference. Identical
    /// to [`LorentzVec::view`] in every observable way; provided so
    /// `LorentzVecRef::from(&owned)` works wherever a `From`-bounded
    /// generic accepts the conversion.
    #[inline]
    fn from(owned: &'a LorentzVec<S>) -> Self {
        owned.view()
    }
}

impl<S: LorentzScalar + fmt::Debug> fmt::Debug for LorentzVecRef<'_, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LorentzVecRef")
            .field("storage", &S::NAME)
            .field("dim", &self.dim())
            .field("time", &self.data[0])
            .field("spatial", &&self.data[1..])
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_slice_unchecked_accepts_minimum_length() {
        let raw = [1.0_f64, 0.0];
        let v = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
        assert_eq!(v.dim(), 1);
        assert_eq!(v.time(), 1.0);
        assert_eq!(v.spatial(), &[0.0]);
    }

    #[test]
    fn from_slice_unchecked_preserves_layout() {
        let raw = [5.0_f64, 1.0, 2.0, 3.0];
        let v = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
        assert_eq!(v.dim(), 3);
        assert_eq!(v.time(), 5.0);
        assert_eq!(v.spatial(), &[1.0, 2.0, 3.0]);
        // Full backing slice escape hatch matches input bit-exactly.
        assert_eq!(v.data(), &raw);
    }

    #[test]
    fn from_slice_unchecked_f32_layout() {
        let raw = [1.5_f32, 0.5, -0.25];
        let v = LorentzVecRef::<f32>::from_slice_unchecked(&raw);
        assert_eq!(v.dim(), 2);
        assert_eq!(v.time(), 1.5_f32);
        assert_eq!(v.spatial(), &[0.5, -0.25]);
    }

    #[test]
    #[should_panic(expected = "length 1 < 2")]
    fn from_slice_unchecked_panics_on_one_f64() {
        let raw = [1.0_f64];
        let _ = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
    }

    #[test]
    #[should_panic(expected = "length 0 < 2")]
    fn from_slice_unchecked_panics_on_empty_f32() {
        let raw: [f32; 0] = [];
        let _ = LorentzVecRef::<f32>::from_slice_unchecked(&raw);
    }

    #[test]
    fn from_slice_unchecked_accepts_off_manifold_input() {
        // Spec §4: GIGO at the constructor. Trust the bytes.
        let v = LorentzVecRef::<f64>::from_slice_unchecked(&[999.0, 0.0, 0.0]);
        assert_eq!(v.time(), 999.0);
    }

    #[test]
    fn from_slice_unchecked_accepts_nan_in_components() {
        let raw = [f64::NAN, 1.0, 2.0];
        let v = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
        assert!(v.time().is_nan());
        assert!(!v.is_finite());
    }

    #[test]
    fn is_finite_matches_native_predicates() {
        let ok = [1.0_f64, 2.0, 3.0];
        assert!(LorentzVecRef::<f64>::from_slice_unchecked(&ok).is_finite());
        let bad = [1.0_f64, f64::INFINITY, 3.0];
        assert!(!LorentzVecRef::<f64>::from_slice_unchecked(&bad).is_finite());
        let f32_bad = [1.0_f32, f32::NAN];
        assert!(!LorentzVecRef::<f32>::from_slice_unchecked(&f32_bad).is_finite());
    }

    #[test]
    fn ref_is_copy_and_cheap() {
        // Compile-time tripwire: `LorentzVecRef` must stay `Copy` (and thus
        // `Clone`). If a future field breaks this — e.g., adding owned
        // metadata — the kernel signatures (which take refs by value)
        // start triggering implicit moves and the type is no longer the
        // free-to-pass register-resident shape this phase contracted for.
        fn assert_copy<T: Copy>() {}
        fn assert_clone<T: Clone>() {}
        assert_copy::<LorentzVecRef<'_, f32>>();
        assert_copy::<LorentzVecRef<'_, f64>>();
        assert_clone::<LorentzVecRef<'_, f32>>();
        assert_clone::<LorentzVecRef<'_, f64>>();
        // Size: a fat pointer (`&[S]` = ptr + len). Pin against drift.
        assert_eq!(
            std::mem::size_of::<LorentzVecRef<'_, f64>>(),
            std::mem::size_of::<&[f64]>(),
        );
    }

    #[test]
    fn ref_is_send_and_sync() {
        // Auto-traits ride on `&[S]` since `S: Send + Sync`. Compile-time
        // tripwire mirrors the owned `LorentzVec` Send/Sync test.
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<LorentzVecRef<'_, f32>>();
        assert_sync::<LorentzVecRef<'_, f32>>();
        assert_send::<LorentzVecRef<'_, f64>>();
        assert_sync::<LorentzVecRef<'_, f64>>();
    }

    #[test]
    fn debug_does_not_panic() {
        let raw = [1.0_f64, 0.5, -0.3];
        let v = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
        let _ = format!("{v:?}");
    }

    // ===========================================================================
    // debug_assert_on_manifold (debug-build-only, gates compute APIs in §4)
    // ===========================================================================

    #[test]
    fn debug_assert_on_manifold_accepts_origin_layout() {
        // (1, 0, 0, ...) is on the manifold trivially.
        let raw = [1.0_f64, 0.0, 0.0, 0.0, 0.0];
        let v = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
        v.debug_assert_on_manifold();
    }

    #[test]
    fn debug_assert_on_manifold_accepts_high_radius_layout() {
        // r = 30, axis-aligned: t = cosh(r), s[0] = sinh(r), s[1..] = 0.
        let r = 30.0_f64;
        let raw = [r.cosh(), r.sinh(), 0.0, 0.0, 0.0];
        let v = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
        v.debug_assert_on_manifold();
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "off-manifold")]
    fn debug_assert_on_manifold_rejects_off_manifold_input() {
        // |s| = 0 implies t = 1; caller smuggled in t = 999.
        let raw = [999.0_f64, 0.0, 0.0];
        let v = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
        v.debug_assert_on_manifold();
    }
}
