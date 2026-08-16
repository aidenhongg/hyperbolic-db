//! Test-only helpers shared across `vec` / `inner` / `maps` test modules.
//!
//! Compiled only under `cfg(test)`. Items are `pub(crate)` so unit-test
//! modules can `use crate::test_helpers::*;`. Integration tests in
//! `tests/property.rs` are a separate compilation unit and cannot reach
//! into here — they keep their own copies (currently `point_at_radius_f64`).

use crate::vec::LorentzVec;

/// Build a Lorentz point at geodesic radius `r` from the origin along
/// `direction`. Spatial Euclidean norm `= sinh(r)`, so the constructed
/// point has `t = cosh(r)`.
///
/// # Panics
/// If `direction`'s Euclidean norm is zero.
pub(crate) fn point_at_radius(direction: &[f64], radius: f64) -> LorentzVec<f64> {
    let norm: f64 = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(norm > 0.0, "direction must be non-zero");
    let scale = radius.sinh() / norm;
    let spatial: Vec<f64> = direction.iter().map(|x| x * scale).collect();
    LorentzVec::<f64>::from_spatial(&spatial)
}

/// Build a tangent vector at `x` from a free spatial seed by setting
/// `v₀ = (Σ xᵢ vᵢ) / x₀`. This forces `⟨x, v⟩_L = 0` to fp64 precision.
pub(crate) fn make_tangent_at(x: &LorentzVec<f64>, v_spatial: &[f64]) -> Vec<f64> {
    let xs = x.spatial();
    let x0 = x.time();
    let inner: f64 = xs.iter().zip(v_spatial.iter()).map(|(&a, &b)| a * b).sum();
    let v0 = inner / x0;
    let mut v = Vec::with_capacity(v_spatial.len() + 1);
    v.push(v0);
    v.extend_from_slice(v_spatial);
    v
}
