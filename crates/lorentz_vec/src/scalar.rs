//! The `LorentzScalar` storage trait. See `docs/spec.md` §2 for the design
//! rationale and what the trait deliberately does *not* include.

mod private {
    /// Sealed-trait marker. Downstream crates cannot implement
    /// [`LorentzScalar`](super::LorentzScalar) — adding a storage type is a
    /// deliberate Phase-9+ scope decision (see `docs/spec.md` §2 and
    /// `.plans/lorentz_vec.md` "Precision"), not a casual trait impl. A
    /// downstream impl would silently violate the cancellation-free
    /// invariants every metric op in this crate depends on.
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

/// A storage scalar for [`LorentzVec`](crate::LorentzVec).
///
/// All metric arithmetic in this crate runs in `f64` regardless of storage
/// type; conversions sit at the boundaries of compute kernels.
///
/// Sealed: blessed impls are [`f32`] and [`f64`]. Adding a third (fp16, bf16,
/// posit, MCF) requires revisiting the no-Taylor-branch decision in the
/// parent plan and is out of scope for v1; downstream crates cannot bypass
/// that conversation by adding their own impl.
pub trait LorentzScalar: bytemuck::Pod + Copy + Send + Sync + 'static + private::Sealed {
    /// Diagnostic name. Used in error/panic strings only.
    const NAME: &'static str;

    /// Upcast to [`f64`].
    ///
    /// Exact for [`f32`] (`f32 ⊂ f64`); identity for [`f64`].
    fn to_f64(self) -> f64;

    /// Downcast from [`f64`].
    ///
    /// IEEE-754 round-to-nearest-even (lossy) for [`f32`]; identity for [`f64`].
    fn from_f64(value: f64) -> Self;

    /// Returns `true` iff the scalar is finite (not NaN, not Inf).
    ///
    /// Native predicate — generic callers skip the `f32 → f64` upcast.
    fn is_finite(self) -> bool;
}

impl LorentzScalar for f32 {
    const NAME: &'static str = "f32";

    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        value as f32
    }

    #[inline]
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl LorentzScalar for f64 {
    const NAME: &'static str = "f64";

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }

    #[inline]
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f32_roundtrip_exact_for_representable_values() {
        for x in [
            0.0_f32,
            1.0,
            -1.0,
            1.5,
            -2.25,
            1e10,
            -1e-10,
            f32::MIN_POSITIVE,
            f32::MAX,
        ] {
            let upcast = LorentzScalar::to_f64(x);
            let down = <f32 as LorentzScalar>::from_f64(upcast);
            assert_eq!(down.to_bits(), x.to_bits(), "roundtrip failed at {x}");
        }
    }

    #[test]
    fn f64_to_f64_is_identity() {
        for x in [0.0, 1.0, -1.0, std::f64::consts::PI, 1e300, -1e-300] {
            assert_eq!(<f64 as LorentzScalar>::to_f64(x).to_bits(), x.to_bits());
            assert_eq!(<f64 as LorentzScalar>::from_f64(x).to_bits(), x.to_bits());
        }
    }

    #[test]
    fn f32_from_f64_rounds() {
        let x = 1.0_f64 + (1.0_f64 / (1u64 << 30) as f64);
        let down: f32 = LorentzScalar::from_f64(x);
        assert!((down - 1.0).abs() < 1e-6);
    }

    #[test]
    fn name_diagnostics() {
        assert_eq!(<f32 as LorentzScalar>::NAME, "f32");
        assert_eq!(<f64 as LorentzScalar>::NAME, "f64");
    }

    #[test]
    fn is_finite_matches_native_predicate() {
        assert!(<f32 as LorentzScalar>::is_finite(1.0));
        assert!(<f32 as LorentzScalar>::is_finite(0.0));
        assert!(<f32 as LorentzScalar>::is_finite(-1e30));
        assert!(!<f32 as LorentzScalar>::is_finite(f32::NAN));
        assert!(!<f32 as LorentzScalar>::is_finite(f32::INFINITY));
        assert!(!<f32 as LorentzScalar>::is_finite(f32::NEG_INFINITY));

        assert!(<f64 as LorentzScalar>::is_finite(1.0));
        assert!(<f64 as LorentzScalar>::is_finite(0.0));
        assert!(<f64 as LorentzScalar>::is_finite(-1e300));
        assert!(!<f64 as LorentzScalar>::is_finite(f64::NAN));
        assert!(!<f64 as LorentzScalar>::is_finite(f64::INFINITY));
        assert!(!<f64 as LorentzScalar>::is_finite(f64::NEG_INFINITY));
    }
}
