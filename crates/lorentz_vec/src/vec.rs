//! [`LorentzVec`] — owned vector on the upper hyperboloid sheet.
//!
//! Storage layout `[time, spatial_0, ..., spatial_{n-1}]`, time at index 0
//! (matches `geoopt` and `HTorch`). Owned wrapper holds a `Box<[S]>`;
//! persistence reprs (mmap, serde) operate on the flat `[S]` slice.
//!
//! See `docs/spec.md` §3–§4 for design rationale: why `Box<[S]>`, why
//! panics-not-`Result`, why we reproject rather than reject off-manifold input.

use core::fmt;

use crate::scalar::LorentzScalar;

/// A vector on the upper hyperboloid sheet `H^n` (Lorentz model, K = 1).
///
/// Layout: `data[0] = x₀` (time), `data[1..] = x_s` (spatial). Length always
/// `1 + spatial_dim` and ≥ 2.
///
/// Owned. Borrowed views (`LorentzVecRef<'a, S>`) land in Phase 7 with the
/// mmap layout decision. All errors panic — no `Result`-returning constructors
/// in v1 (see `docs/spec.md` §4).
#[derive(Clone)]
pub struct LorentzVec<S: LorentzScalar> {
    data: Box<[S]>,
}

impl<S: LorentzScalar> LorentzVec<S> {
    /// The hyperboloid origin: `(1, 0, 0, ..., 0)`.
    ///
    /// # Panics
    /// If `spatial_dim == 0` — a 1-D Lorentz vector is degenerate.
    pub fn origin(spatial_dim: usize) -> Self {
        assert!(
            spatial_dim > 0,
            "LorentzVec::<{}>::origin: spatial_dim must be > 0",
            S::NAME,
        );
        // `Pod ⇒ Zeroable`: zeroed `Box<[S]>` direct from the allocator (no
        // Vec intermediate, no `into_boxed_slice` shrink). Zeroing rides
        // demand-zero pages.
        let mut data: Box<[S]> = bytemuck::allocation::zeroed_slice_box(spatial_dim + 1);
        data[0] = S::from_f64(1.0);
        Self { data }
    }

    /// Construct from a spatial part. Time component is
    /// `t = √(1 + Σ spatialᵢ²)` (computed in `f64`). Spatial part preserved
    /// as supplied (modulo storage-precision round-trip).
    ///
    /// # Panics
    /// - If `spatial.is_empty()`.
    /// - If any spatial component is non-finite.
    /// - If `1 + Σ spatialᵢ²` overflows to non-finite in `f64`.
    ///
    /// Does not validate that the input was *intended* to be on any particular
    /// manifold — GIGO at the metric layer (see `docs/spec.md` §4).
    pub fn from_spatial(spatial: &[S]) -> Self {
        assert!(
            !spatial.is_empty(),
            "LorentzVec::<{}>::from_spatial: spatial slice is empty",
            S::NAME,
        );
        let mut sum_sq = 0.0_f64;
        for (i, &s) in spatial.iter().enumerate() {
            assert!(
                s.is_finite(),
                "LorentzVec::<{}>::from_spatial: spatial[{i}] is non-finite ({})",
                S::NAME,
                s.to_f64(),
            );
            let sf = s.to_f64();
            sum_sq = sf.mul_add(sf, sum_sq);
        }
        let one_plus = 1.0_f64 + sum_sq;
        assert!(
            one_plus.is_finite(),
            "LorentzVec::<{}>::from_spatial: 1 + Σ spatialᵢ² = {one_plus} (sum_sq = {sum_sq}) overflowed to non-finite",
            S::NAME,
        );
        let t = one_plus.sqrt();
        let mut data: Vec<S> = Vec::with_capacity(spatial.len() + 1);
        data.push(S::from_f64(t));
        data.extend_from_slice(spatial);
        Self {
            data: data.into_boxed_slice(),
        }
    }

    /// Construct from a raw `[time, spatial...]` slice with NO validation.
    ///
    /// Caller asserts the on-manifold contract. Does not check finiteness,
    /// sign of `t`, or manifold proximity.
    ///
    /// For hot-path construction from trusted sources: `exp_map` output,
    /// in-memory projection results, mmap-loaded bytes from a validated
    /// persistence layer.
    ///
    /// # Panics
    /// If `data.len() < 2` — clear API misuse, can't be a Lorentz vector.
    pub fn from_slice_unchecked(data: &[S]) -> Self {
        assert!(
            data.len() >= 2,
            "LorentzVec::<{}>::from_slice_unchecked: length {} < 2",
            S::NAME,
            data.len(),
        );
        // `Box::<[T]>::from(&[T])` for `T: Copy`: one alloc + memcpy, no Vec
        // indirection.
        Self {
            data: Box::from(data),
        }
    }

    /// Take ownership of pre-built storage. Same on-manifold contract as
    /// [`from_slice_unchecked`](Self::from_slice_unchecked) — caller asserts
    /// the bytes are valid.
    ///
    /// Saves the alloc + memcpy that `from_slice_unchecked` would do when the
    /// caller already owns a correctly-shaped `Box<[S]>` (e.g.
    /// [`exp_map`](crate::exp_map) building its output via
    /// `Vec::with_capacity → into_boxed_slice`).
    ///
    /// # Panics
    /// Debug builds only, if `data.len() < 2`.
    #[inline]
    pub(crate) fn from_box(data: Box<[S]>) -> Self {
        debug_assert!(
            data.len() >= 2,
            "LorentzVec::<{}>::from_box: length {} < 2",
            S::NAME,
            data.len(),
        );
        Self { data }
    }

    /// Returns the spatial dimension. The full vector has length `dim() + 1`.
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
    pub fn spatial(&self) -> &[S] {
        &self.data[1..]
    }

    /// Borrow this owned vector as a [`LorentzVecRef`].
    ///
    /// Zero-allocation: builds a `&[S]` over the existing `Box<[S]>` storage
    /// and wraps it. The returned ref is `Copy` (16 bytes — fat pointer)
    /// and threadable through compute kernels for free. Lifetime tied to
    /// `self`; the ref cannot outlive the owned vector.
    ///
    /// # Why a method and not a `From` impl
    ///
    /// `From<&LorentzVec<S>> for LorentzVecRef<'a, S>` is also provided
    /// (see `vec_ref.rs`); the `view()` method is the load-bearing path
    /// callers should reach for first because it reads at the call site
    /// the way the lifetime flows: `distance_exact(x.view(), y.view())`
    /// is unambiguously a borrow, where `distance_exact((&x).into(),
    /// (&y).into())` is one type-inference round trip away from a confusing
    /// error message.
    ///
    /// Public compute APIs ([`crate::distance_exact`], [`crate::exp_map`],
    /// [`crate::log_map`], [`crate::parallel_transport`],
    /// [`crate::distance_batch`], [`crate::training::log_map_strict`]) take
    /// `LorentzVecRef<'_, S>` post-Phase-7. Owned-vector callers wrap with
    /// `.view()`; mmap-source callers feed `LorentzVecRef::from_slice_unchecked`
    /// directly.
    #[inline]
    pub fn view(&self) -> crate::vec_ref::LorentzVecRef<'_, S> {
        // The owned vector's invariant guarantees `data.len() = dim() + 1
        // ≥ 2`. `from_slice_trusted` skips the runtime check that
        // `from_slice_unchecked` carries — LLVM cannot fold that check
        // through the field-load indirection, so the public constructor's
        // `assert!` survived into release codegen with a cold `panic_fmt`
        // block per inlined `view()`. Same shape as [`Self::from_box`]:
        // a `pub(crate)` constructor that names the contract by skipping
        // the check.
        crate::vec_ref::LorentzVecRef::from_slice_trusted(&self.data)
    }

    /// Returns `true` iff every component is finite (not NaN, not Inf).
    pub fn is_finite(&self) -> bool {
        self.data.iter().all(|&s| s.is_finite())
    }
}

/// On the upper hyperboloid sheet, `t = √(1 + Σ sᵢ²)` for any finite spatial.
/// Computed in `f64` regardless of storage. The mul_add chain matches the
/// rounding semantics of `from_spatial`'s in-line accumulation, so the four
/// projection paths (constructor / re-projection / owned debug invariant /
/// borrowed debug invariant) agree bit-exactly on identical spatial input.
///
/// `pub(crate)` so [`crate::vec_ref::LorentzVecRef::debug_assert_on_manifold`]
/// can share this canonical residual computation; without sharing, the owned
/// and borrowed debug invariants could silently desynchronize under future
/// drift (same hand-duplication concern that motivated this helper at Phase 2
/// landing).
pub(crate) fn on_manifold_time<S: LorentzScalar>(spatial: &[S]) -> f64 {
    let mut sum_sq = 0.0_f64;
    for &s in spatial {
        let v = s.to_f64();
        sum_sq = v.mul_add(v, sum_sq);
    }
    (1.0_f64 + sum_sq).sqrt()
}

impl<S: LorentzScalar + fmt::Debug> fmt::Debug for LorentzVec<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LorentzVec")
            .field("storage", &S::NAME)
            .field("dim", &self.dim())
            .field("time", &self.data[0])
            .field("spatial", &&self.data[1..])
            .finish()
    }
}

/// In-place projection onto the upper hyperboloid sheet.
///
/// Sets `data[0] = √(1 + Σ data[1..]ᵢ²)` in `f64`. Spatial part untouched.
///
/// Non-finite spatial input → NaN output. Validation belongs at the DB-write
/// boundary, not here.
///
/// # Panics
/// If `data.len() < 2`.
pub fn project_unchecked<S: LorentzScalar>(data: &mut [S]) {
    assert!(
        data.len() >= 2,
        "project_unchecked::<{}>: length {} < 2",
        S::NAME,
        data.len(),
    );
    data[0] = S::from_f64(on_manifold_time(&data[1..]));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_is_on_manifold() {
        let v = LorentzVec::<f64>::origin(8);
        assert_eq!(v.dim(), 8);
        assert_eq!(v.time(), 1.0);
        assert!(v.spatial().iter().all(|&x| x == 0.0));
        assert!(v.is_finite());
    }

    #[test]
    fn origin_f32() {
        let v = LorentzVec::<f32>::origin(3);
        assert_eq!(v.dim(), 3);
        assert_eq!(v.time(), 1.0_f32);
        assert!(v.spatial().iter().all(|&x| x == 0.0));
    }

    #[test]
    #[should_panic(expected = "spatial_dim must be > 0")]
    fn origin_panics_on_zero_dim() {
        let _ = LorentzVec::<f64>::origin(0);
    }

    #[test]
    fn from_spatial_preserves_spatial_f64() {
        let s = vec![3.0_f64, 4.0, -2.0, 1.5];
        let v = LorentzVec::<f64>::from_spatial(&s);
        assert_eq!(v.dim(), 4);
        assert_eq!(v.spatial(), s.as_slice());
        // t = sqrt(1 + 9 + 16 + 4 + 2.25) = sqrt(32.25)
        assert!((v.time() - 32.25_f64.sqrt()).abs() < 1e-15);
    }

    #[test]
    fn from_spatial_f32_preserves_spatial() {
        let s = vec![3.0_f32, 4.0];
        let v = LorentzVec::<f32>::from_spatial(&s);
        assert_eq!(v.spatial(), s.as_slice());
        // t computed in f64 then downcast: sqrt(26) ≈ 5.0990195
        assert!((v.time() - 26.0_f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "spatial slice is empty")]
    fn from_spatial_panics_on_empty() {
        let _ = LorentzVec::<f64>::from_spatial(&[]);
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn from_spatial_panics_on_nan() {
        let _ = LorentzVec::<f64>::from_spatial(&[1.0, f64::NAN, 2.0]);
    }

    #[test]
    #[should_panic(expected = "non-finite")]
    fn from_spatial_panics_on_inf() {
        let _ = LorentzVec::<f64>::from_spatial(&[1.0, f64::INFINITY]);
    }

    #[test]
    #[should_panic(expected = "overflowed to non-finite")]
    fn from_spatial_panics_on_overflow() {
        // single component large enough that its square overflows f64
        let _ = LorentzVec::<f64>::from_spatial(&[1e200, 1e200]);
    }

    #[test]
    fn from_slice_unchecked_copies_bytes() {
        let raw = vec![5.0_f64, 1.0, 2.0, 3.0];
        let v = LorentzVec::<f64>::from_slice_unchecked(&raw);
        assert_eq!(v.dim(), 3);
        assert_eq!(v.time(), 5.0);
        assert_eq!(v.spatial(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic(expected = "length 1 < 2")]
    fn from_slice_unchecked_panics_on_short() {
        let _ = LorentzVec::<f64>::from_slice_unchecked(&[1.0]);
    }

    #[test]
    #[should_panic(expected = "length 0 < 2")]
    fn from_slice_unchecked_panics_on_empty() {
        let _ = LorentzVec::<f64>::from_slice_unchecked(&[]);
    }

    #[test]
    fn project_unchecked_sets_time_component() {
        let mut data = vec![999.0_f64, 3.0, 4.0]; // bogus time; spatial norm 5
        project_unchecked(&mut data);
        // t = sqrt(1 + 9 + 16) = sqrt(26)
        assert!((data[0] - 26.0_f64.sqrt()).abs() < 1e-15);
        assert_eq!(&data[1..], &[3.0, 4.0]);
    }

    #[test]
    fn project_unchecked_idempotent() {
        let mut data = vec![0.0_f64, 1.0, 2.0, 3.0, 4.0];
        project_unchecked(&mut data);
        let after_first = data.clone();
        project_unchecked(&mut data);
        assert_eq!(data, after_first);
    }

    #[test]
    fn project_unchecked_f32() {
        let mut data = vec![0.0_f32, 3.0, 4.0];
        project_unchecked(&mut data);
        assert!((data[0] - 26.0_f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "length 1 < 2")]
    fn project_unchecked_panics_on_short() {
        let mut data = vec![1.0_f64];
        project_unchecked(&mut data);
    }

    #[test]
    fn clone_is_deep() {
        let v = LorentzVec::<f64>::from_spatial(&[1.0, 2.0, 3.0]);
        let w = v.clone();
        assert_eq!(v.spatial(), w.spatial());
        assert_eq!(v.time(), w.time());
    }

    #[test]
    fn debug_does_not_panic() {
        let v = LorentzVec::<f64>::origin(4);
        let _ = format!("{v:?}");
    }

    // ===========================================================================
    // Spec §4 contract: `from_slice_unchecked` trusts the bytes
    // ===========================================================================
    //
    // Tests below verify the constructor accepts any payload of length ≥ 2 —
    // off-manifold, negative time, NaN, ±Inf — without complaint.

    #[test]
    fn from_slice_unchecked_accepts_negative_time() {
        // Spec §4: "Does NOT check sign of t". Negative time → lower sheet.
        let v = LorentzVec::<f64>::from_slice_unchecked(&[-5.0, 1.0, 2.0]);
        assert_eq!(v.time(), -5.0);
        assert_eq!(v.spatial(), &[1.0, 2.0]);
    }

    #[test]
    fn from_slice_unchecked_accepts_off_manifold_input() {
        // |s|² = 0 → on-manifold t would be 1; we accept t = 999. Caller
        // asserted the on-manifold contract by choosing this constructor.
        let v = LorentzVec::<f64>::from_slice_unchecked(&[999.0, 0.0, 0.0]);
        assert_eq!(v.time(), 999.0);
        assert_eq!(v.spatial(), &[0.0, 0.0]);
    }

    #[test]
    fn from_slice_unchecked_accepts_nan_in_time() {
        // Spec §4: "Does NOT check finiteness".
        let v = LorentzVec::<f64>::from_slice_unchecked(&[f64::NAN, 1.0, 2.0]);
        assert!(v.time().is_nan());
        assert_eq!(v.spatial(), &[1.0, 2.0]);
    }

    #[test]
    fn from_slice_unchecked_accepts_nan_in_spatial() {
        let v = LorentzVec::<f64>::from_slice_unchecked(&[1.0, f64::NAN, 2.0]);
        assert_eq!(v.time(), 1.0);
        assert!(v.spatial()[0].is_nan());
        assert_eq!(v.spatial()[1], 2.0);
    }

    #[test]
    fn from_slice_unchecked_accepts_infinity() {
        let v = LorentzVec::<f64>::from_slice_unchecked(&[f64::INFINITY, 1.0]);
        assert_eq!(v.time(), f64::INFINITY);
        let v = LorentzVec::<f64>::from_slice_unchecked(&[1.0, f64::NEG_INFINITY]);
        assert_eq!(v.spatial()[0], f64::NEG_INFINITY);
    }

    #[test]
    fn from_slice_unchecked_accepts_minimum_length() {
        // Boundary: len == 2 is the minimum (1 time + 1 spatial).
        let v = LorentzVec::<f64>::from_slice_unchecked(&[1.0, 0.0]);
        assert_eq!(v.dim(), 1);
        assert_eq!(v.time(), 1.0);
        assert_eq!(v.spatial(), &[0.0]);
    }

    // ===========================================================================
    // Spec §4 invariants for `from_spatial`
    // ===========================================================================

    #[test]
    fn from_spatial_time_is_at_least_one() {
        // Spec §4: `t = sqrt(1 + |s|²)` is structurally ≥ 1 for any finite
        // spatial. Spans the dynamic range — subnormal-edge to near-overflow.
        for s in [
            vec![0.0_f64],
            vec![1.0],
            vec![-1e6, 2.0],
            vec![1e-300, 1e-300],
            vec![1e150, 1e150],
        ] {
            let v = LorentzVec::<f64>::from_spatial(&s);
            assert!(v.time() >= 1.0, "t={} for s={s:?}", v.time());
        }
    }

    #[test]
    fn from_spatial_with_zero_spatial_matches_origin() {
        // All-zero spatial → t = sqrt(1) = 1, bit-identical to `origin()`.
        // Catches layout swaps or a wrong identity for `S::from_f64(0.0)`.
        for dim in [1, 2, 8, 64] {
            let v = LorentzVec::<f64>::from_spatial(&vec![0.0_f64; dim]);
            let o = LorentzVec::<f64>::origin(dim);
            assert_eq!(v.time().to_bits(), o.time().to_bits(), "dim={dim}");
            assert_eq!(v.spatial(), o.spatial(), "dim={dim}");
        }
    }

    #[test]
    fn from_spatial_accepts_single_spatial_element() {
        // Boundary: 1-D spatial is the minimum allowed by spec §4.
        let v = LorentzVec::<f64>::from_spatial(&[3.0]);
        assert_eq!(v.dim(), 1);
        assert_eq!(v.spatial(), &[3.0]);
        // t = sqrt(1 + 9) = sqrt(10), bit-exact in fp64.
        assert_eq!(v.time().to_bits(), 10.0_f64.sqrt().to_bits());
    }

    #[test]
    #[should_panic(expected = "spatial[2] is non-finite")]
    fn from_spatial_panic_message_pins_offending_index() {
        // Spec §4: panic messages must include the offending index — debugging
        // customer ingest data needs it pinned.
        let _ = LorentzVec::<f64>::from_spatial(&[1.0, 2.0, f64::NAN, 4.0]);
    }

    #[test]
    fn from_spatial_time_matches_on_manifold_time_bit_exact() {
        // `from_spatial` runs its own in-line `mul_add` accumulation
        // interleaved with the per-element `is_finite` panic; `on_manifold_time`
        // runs the same loop without the check. The latter's docstring
        // asserts bit-exact agreement across "constructor / re-projection /
        // debug invariant" paths, which is load-bearing per spec §4 —
        // `debug_assert_on_manifold` reuses `on_manifold_time` and would
        // false-positive against a constructor that drifted. Hand-duplication
        // of the loop currently maintains the invariant; this test pins it
        // so a future edit to either loop fails loudly here instead of
        // silently desynchronizing the three projection paths.
        for spatial in [
            vec![0.0_f64],
            vec![1.0, -2.0, 0.5, 1.5_f64],
            vec![10.0_f64.sinh(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![1e-10, 1e-10, 1e-10_f64],
            vec![3.0_f64.sinh(); 16],
            vec![1e150_f64, -1e150],
        ] {
            let lv_t = LorentzVec::<f64>::from_spatial(&spatial).time();
            let direct_t = on_manifold_time::<f64>(&spatial);
            assert_eq!(
                lv_t.to_bits(),
                direct_t.to_bits(),
                "from_spatial vs on_manifold_time bit-mismatch: spatial={spatial:?} \
                 lv_t={lv_t} direct_t={direct_t}",
            );
        }
    }

    // ===========================================================================
    // `project_unchecked`: spec — "NaN/Inf in produces NaN out"
    // ===========================================================================

    #[test]
    fn project_unchecked_propagates_nan_from_spatial() {
        // NaN in spatial → NaN in sum_sq → sqrt(1 + NaN) = NaN.
        let mut data = vec![999.0_f64, 1.0, f64::NAN, 3.0];
        project_unchecked(&mut data);
        assert!(data[0].is_nan());
        // Spatial untouched.
        assert_eq!(data[1], 1.0);
        assert!(data[2].is_nan());
        assert_eq!(data[3], 3.0);
    }

    #[test]
    fn project_unchecked_propagates_infinity_from_spatial() {
        // |Inf|² = Inf → 1 + Inf = Inf → sqrt(Inf) = Inf.
        let mut data = vec![0.0_f64, 1.0, f64::INFINITY, 3.0];
        project_unchecked(&mut data);
        assert_eq!(data[0], f64::INFINITY);
    }

    #[test]
    fn project_unchecked_handles_negative_spatial() {
        // Sign of spatial is irrelevant — only |s|² matters.
        let mut data = vec![0.0_f64, -3.0, 4.0, -2.0];
        project_unchecked(&mut data);
        // t = sqrt(1 + 9 + 16 + 4) = sqrt(30), bit-exact in fp64.
        assert_eq!(data[0].to_bits(), 30.0_f64.sqrt().to_bits());
        assert_eq!(&data[1..], &[-3.0, 4.0, -2.0]);
    }

    // ===========================================================================
    // `is_finite`: false cases (positive case lives in `origin_is_on_manifold`)
    // ===========================================================================
    //
    // `from_slice_unchecked` is the only path that can place NaN/Inf into a
    // `LorentzVec`; `is_finite` is the runtime surface for such payloads.

    #[test]
    fn is_finite_false_for_nan_in_time() {
        let v = LorentzVec::<f64>::from_slice_unchecked(&[f64::NAN, 1.0, 2.0]);
        assert!(!v.is_finite());
    }

    #[test]
    fn is_finite_false_for_nan_in_spatial() {
        let v = LorentzVec::<f64>::from_slice_unchecked(&[1.0, 2.0, f64::NAN]);
        assert!(!v.is_finite());
    }

    #[test]
    fn is_finite_false_for_infinity() {
        let v = LorentzVec::<f64>::from_slice_unchecked(&[f64::INFINITY, 1.0, 2.0]);
        assert!(!v.is_finite());
        let v = LorentzVec::<f64>::from_slice_unchecked(&[1.0, f64::NEG_INFINITY, 2.0]);
        assert!(!v.is_finite());
    }

    #[test]
    fn is_finite_works_for_f32_storage() {
        // Routes through `LorentzScalar::is_finite` — no f32 → f64 detour.
        let ok = LorentzVec::<f32>::from_slice_unchecked(&[1.0_f32, 2.0, 3.0]);
        assert!(ok.is_finite());
        let nan = LorentzVec::<f32>::from_slice_unchecked(&[1.0_f32, f32::NAN, 3.0]);
        assert!(!nan.is_finite());
        let inf = LorentzVec::<f32>::from_slice_unchecked(&[f32::INFINITY, 1.0, 2.0]);
        assert!(!inf.is_finite());
    }

    // ===========================================================================
    // Layout: auto-traits required by the DB layer above
    // ===========================================================================

    #[test]
    fn lorentz_vec_is_send_and_sync() {
        // Compile-time tripwire: LorentzVec must stay Send + Sync (Arc-shared
        // collections, cross-thread index/traversal). Auto-traits derive from
        // `Box<[S: Send + Sync]>` — fails if a future field breaks the bound.
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}
        assert_send::<LorentzVec<f32>>();
        assert_sync::<LorentzVec<f32>>();
        assert_send::<LorentzVec<f64>>();
        assert_sync::<LorentzVec<f64>>();
    }

    // ===========================================================================
    // debug_assert_on_manifold (spec §4 invariant for compute APIs)
    // ===========================================================================
    //
    // Behaviour is debug-build-only (cfg!(debug_assertions) gate inside the
    // helper). Tests assume `cargo test`'s default debug profile.

    #[test]
    fn debug_assert_on_manifold_accepts_origin() {
        LorentzVec::<f64>::origin(8)
            .view()
            .debug_assert_on_manifold();
    }

    #[test]
    fn debug_assert_on_manifold_accepts_from_spatial_at_high_radius() {
        // r = 30 is the documented stable ceiling. from_spatial computes
        // t in fp64; residual is sub-1e-15 by construction.
        let mut spatial = vec![0.0_f64; 8];
        spatial[0] = 30.0_f64.sinh();
        let v = LorentzVec::<f64>::from_spatial(&spatial);
        v.view().debug_assert_on_manifold();
    }

    #[test]
    fn debug_assert_on_manifold_accepts_from_spatial_f32() {
        let mut spatial = vec![0.0_f32; 8];
        spatial[0] = 5.0_f32.sinh();
        let v = LorentzVec::<f32>::from_spatial(&spatial);
        v.view().debug_assert_on_manifold();
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "off-manifold")]
    fn debug_assert_on_manifold_rejects_off_manifold_input() {
        // Time component grossly inconsistent with spatial: |s| = 0 implies
        // t = 1, but caller smuggled in t = 999 via from_slice_unchecked.
        let v = LorentzVec::<f64>::from_slice_unchecked(&[999.0, 0.0, 0.0]);
        v.view().debug_assert_on_manifold();
    }

    // ===========================================================================
    // Phase 7: `view()` — borrowed ref over owned storage
    // ===========================================================================

    #[test]
    fn view_round_trips_layout_bit_exact_f64() {
        // `view()` must expose the owned data through `LorentzVecRef` with no
        // observable change: time, spatial, dim, and the raw backing slice
        // must all match the owned vector bit-exactly. Pinning bit-equality
        // (not just `==`) catches a future regression where `view()` builds
        // its own buffer rather than borrowing.
        let v = LorentzVec::<f64>::from_spatial(&[3.0_f64, -1.0, 2.0, 0.5]);
        let r = v.view();
        assert_eq!(r.dim(), v.dim());
        assert_eq!(r.time().to_bits(), v.time().to_bits());
        assert_eq!(r.spatial().len(), v.spatial().len());
        for (i, (&a, &b)) in r.spatial().iter().zip(v.spatial()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "spatial[{i}]");
        }
        // The full backing slice must be the same memory: `view()` borrows,
        // doesn't copy. Compare pointer + length, not just contents.
        let r_ptr = r.data().as_ptr();
        let v_ptr = v.view().data().as_ptr();
        assert_eq!(r_ptr, v_ptr, "view() must borrow, not copy");
        assert_eq!(r.data().len(), v.view().data().len());
    }

    #[test]
    fn view_round_trips_layout_bit_exact_f32() {
        let v = LorentzVec::<f32>::from_spatial(&[3.0_f32, -1.0, 2.0]);
        let r = v.view();
        assert_eq!(r.dim(), v.dim());
        assert_eq!(r.time().to_bits(), v.time().to_bits());
        for (i, (&a, &b)) in r.spatial().iter().zip(v.spatial()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "spatial[{i}]");
        }
        assert_eq!(r.data().as_ptr(), v.view().data().as_ptr());
    }

    #[test]
    fn view_from_origin_matches_owned_accessors() {
        let v = LorentzVec::<f64>::origin(8);
        let r = v.view();
        assert_eq!(r.time(), 1.0_f64);
        assert!(r.spatial().iter().all(|&x| x == 0.0));
        assert!(r.is_finite());
    }

    #[test]
    fn view_via_from_trait_matches_method() {
        // `LorentzVecRef::from(&owned)` and `owned.view()` must be
        // observationally identical (both borrow the same storage).
        let v = LorentzVec::<f64>::from_spatial(&[1.0_f64, 2.0, 3.0]);
        let r_method = v.view();
        let r_from: crate::vec_ref::LorentzVecRef<'_, f64> = (&v).into();
        assert_eq!(r_method.data().as_ptr(), r_from.data().as_ptr());
        assert_eq!(r_method.data().len(), r_from.data().len());
    }

    #[test]
    fn dim_matches_spatial_length_across_constructors() {
        // Catches off-by-one in `dim() = data.len() - 1`, or a layout swap
        // that puts time at the end instead of index 0.
        for dim in [1, 2, 8, 128] {
            let v = LorentzVec::<f64>::origin(dim);
            assert_eq!(v.dim(), dim);
            assert_eq!(v.spatial().len(), dim);

            let v = LorentzVec::<f64>::from_spatial(&vec![0.5_f64; dim]);
            assert_eq!(v.dim(), dim);
            assert_eq!(v.spatial().len(), dim);

            let mut raw = vec![1.0_f64; dim + 1];
            raw[0] = 2.0;
            let v = LorentzVec::<f64>::from_slice_unchecked(&raw);
            assert_eq!(v.dim(), dim);
            assert_eq!(v.spatial().len(), dim);
        }
    }
}
