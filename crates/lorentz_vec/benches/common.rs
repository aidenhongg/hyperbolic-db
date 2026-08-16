//! Phase-8 bench helpers. Compiled once per bench target via
//! `#[path = "common.rs"] mod common;` because criterion bench files are
//! independent compilation units and cannot reach the `#[cfg(test)]`-gated
//! helpers in `src/test_helpers.rs`.
//!
//! Mirrors `tests/stress.rs`'s file-local helpers (`Xorshift64Star`,
//! `point_at_radius`, `make_tangent_at`, `random_dir`) but parametrized over
//! `S: LorentzScalar` so each bench runs both `f32` and `f64` storage tiers
//! against the same direction seeds. Reproducibility — every bench seeds its
//! RNG deterministically; the same `cargo bench` run gives the same inputs
//! every time, so any criterion regression report points at code, not noise.

#![allow(dead_code)]

use lorentz_vec::{LorentzScalar, LorentzVec};

/// xorshift64* — small, fast, deterministic. Same generator as
/// `tests/stress.rs` so bench inputs come from a well-known distribution
/// rather than `rand`'s defaults (no `rand` dev-dep).
pub struct Xorshift64Star {
    state: u64,
}

impl Xorshift64Star {
    pub fn new(seed: u64) -> Self {
        // Disallow `seed == 0` — xorshift64*'s `state ^= state >> 12` fixed
        // point is zero, so a zero seed produces a constant stream.
        let state = if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        };
        Self { state }
    }

    /// Next 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform `[0.0, 1.0)` f64.
    pub fn next_f64(&mut self) -> f64 {
        // Top 53 bits → f64 mantissa.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    /// Free spatial direction in `[-1.0, 1.0)^dim`. Guaranteed non-zero (the
    /// zero-direction draw is replaced with `e₁`).
    pub fn random_dir(&mut self, dim: usize) -> Vec<f64> {
        let mut v: Vec<f64> = (0..dim).map(|_| self.next_f64() * 2.0 - 1.0).collect();
        let norm_sq: f64 = v.iter().map(|x| x * x).sum::<f64>();
        if norm_sq < 1e-24 {
            v[0] = 1.0;
        }
        v
    }
}

/// Build a Lorentz point at geodesic radius `r` from the origin along
/// `direction`. Spatial Euclidean norm `= sinh(r)`, so the constructed point
/// has `t = cosh(r)`. Generic over storage so f32 and f64 benches share one
/// helper.
///
/// # Panics
/// If `direction`'s Euclidean norm is zero.
pub fn point_at_radius<S: LorentzScalar>(direction: &[f64], radius: f64) -> LorentzVec<S> {
    let norm: f64 = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(norm > 0.0, "direction must be non-zero");
    let scale = radius.sinh() / norm;
    let spatial: Vec<S> = direction.iter().map(|x| S::from_f64(x * scale)).collect();
    LorentzVec::<S>::from_spatial(&spatial)
}

/// Build a tangent vector at `x` from a free spatial seed by setting
/// `v₀ = (Σ xᵢ vᵢ) / x₀`. Forces `⟨x, v⟩_L = 0` to fp64 precision regardless
/// of storage. Output length is `v_spatial.len() + 1`.
pub fn make_tangent_at<S: LorentzScalar>(x: &LorentzVec<S>, v_spatial: &[f64]) -> Vec<f64> {
    let xs = x.spatial();
    let x0 = x.time().to_f64();
    let inner: f64 = xs
        .iter()
        .zip(v_spatial.iter())
        .map(|(&a, &b)| a.to_f64() * b)
        .sum();
    let v0 = inner / x0;
    let mut v = Vec::with_capacity(v_spatial.len() + 1);
    v.push(v0);
    v.extend_from_slice(v_spatial);
    v
}

/// Build a symmetric pair of on-manifold points at roughly the same radius,
/// in different directions. Used by benches that exercise the dispatcher's
/// stable (symmetric) route.
pub fn symmetric_pair<S: LorentzScalar>(
    rng: &mut Xorshift64Star,
    dim: usize,
    radius: f64,
) -> (LorentzVec<S>, LorentzVec<S>) {
    let dir_a = rng.random_dir(dim);
    let dir_b = rng.random_dir(dim);
    (
        point_at_radius(&dir_a, radius),
        point_at_radius(&dir_b, radius),
    )
}

/// Build an asymmetric pair — one point near the origin, one at the given
/// radius. Used by benches that exercise the dispatcher's naive
/// (asymmetric) route.
pub fn asymmetric_pair<S: LorentzScalar>(
    rng: &mut Xorshift64Star,
    dim: usize,
    radius_far: f64,
) -> (LorentzVec<S>, LorentzVec<S>) {
    let near = LorentzVec::<S>::origin(dim);
    let dir = rng.random_dir(dim);
    let far = point_at_radius(&dir, radius_far);
    (near, far)
}
