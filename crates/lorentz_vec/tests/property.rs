//! Phase 1 integration property tests for `lorentz_vec`.
//!
//! Tests in this file are restricted to the public API. Tests that exercise
//! `pub(crate)` internals (notably the cancellation-free inner product) live
//! alongside their source in `src/inner/{mod,stable,naive}.rs`'s `#[cfg(test)] mod tests`.
//!
//! See `.plans/lorentz_vec.md` Phase 1 for the spec these tests cover.

use lorentz_vec::{
    distance_batch, distance_exact, distance_fast, exp_map, log_map, parallel_transport,
    project_unchecked, LorentzScalar, LorentzVec, LorentzVecRef,
};
use proptest::prelude::*;
use serde::Deserialize;
use std::path::Path;

/// A point on the upper sheet at geodesic radius `r` from the origin along
/// `direction`. Spatial Euclidean norm = `sinh(r)`, so `t = cosh(r)`.
fn point_at_radius_f64(direction: &[f64], radius: f64) -> LorentzVec<f64> {
    let norm: f64 = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    // Precondition: caller guarantees a non-zero direction. Proptest callers
    // gate via `prop_assume!`; future callers must ensure the same.
    assert!(norm > 0.0);
    let scale = radius.sinh() / norm;
    let spatial: Vec<f64> = direction.iter().map(|x| x * scale).collect();
    LorentzVec::<f64>::from_spatial(&spatial)
}

// ---------- Public-API panic contracts ----------

#[test]
#[should_panic(expected = "spatial slice is empty")]
fn from_spatial_panics_on_empty() {
    let _ = LorentzVec::<f64>::from_spatial(&[]);
}

#[test]
#[should_panic(expected = "non-finite")]
fn from_spatial_panics_on_nan_f64() {
    let _ = LorentzVec::<f64>::from_spatial(&[1.0, f64::NAN]);
}

#[test]
#[should_panic(expected = "non-finite")]
fn from_spatial_panics_on_nan_f32() {
    let _ = LorentzVec::<f32>::from_spatial(&[1.0, f32::NAN]);
}

#[test]
#[should_panic(expected = "non-finite")]
fn from_spatial_panics_on_inf_f64() {
    let _ = LorentzVec::<f64>::from_spatial(&[f64::INFINITY]);
}

#[test]
#[should_panic(expected = "spatial_dim must be > 0")]
fn origin_panics_on_zero_dim() {
    let _ = LorentzVec::<f64>::origin(0);
}

#[test]
#[should_panic(expected = "length 0 < 2")]
fn from_slice_unchecked_panics_on_empty() {
    let _ = LorentzVec::<f64>::from_slice_unchecked(&[]);
}

#[test]
#[should_panic(expected = "length 1 < 2")]
fn from_slice_unchecked_panics_on_one() {
    let _ = LorentzVec::<f64>::from_slice_unchecked(&[1.0]);
}

// ---------- Public-API panic: exp_map dim mismatch ----------

#[test]
#[should_panic(expected = "v.len()")]
fn exp_map_panics_on_dim_mismatch_f64() {
    let o = LorentzVec::<f64>::origin(4);
    // x.dim() + 1 = 5; pass 4 to force the assert.
    let v = vec![0.0_f64; 4];
    let _ = exp_map(o.view(), &v);
}

#[test]
#[should_panic(expected = "v.len()")]
fn exp_map_panics_on_dim_mismatch_f32() {
    let o = LorentzVec::<f32>::origin(3);
    // tangent vectors are always Vec<f64> per spec §5; spec says length n+1.
    let v = vec![0.0_f64; 5];
    let _ = exp_map(o.view(), &v);
}

// ---------- Public-API panic: parallel_transport dim mismatch ----------

#[test]
#[should_panic(expected = "v.len()")]
fn parallel_transport_panics_on_dim_mismatch_f64() {
    let x = LorentzVec::<f64>::from_spatial(&[0.5_f64, 0.0, 0.0, 0.0]);
    let y = LorentzVec::<f64>::from_spatial(&[0.0_f64, 0.5, 0.0, 0.0]);
    let v = vec![0.0_f64; 4]; // need 5
    let _ = parallel_transport(x.view(), y.view(), &v);
}

#[test]
#[should_panic(expected = "v.len()")]
fn parallel_transport_panics_on_dim_mismatch_f32() {
    let x = LorentzVec::<f32>::from_spatial(&[0.5_f32, 0.0, 0.0]);
    let y = LorentzVec::<f32>::from_spatial(&[0.0_f32, 0.5, 0.0]);
    let v = vec![0.0_f64; 3]; // need 4
    let _ = parallel_transport(x.view(), y.view(), &v);
}

// ---------- Accessor invariants ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn from_spatial_preserves_spatial_part_f64(
        spatial in proptest::collection::vec(-1e6_f64..1e6, 1..32)
    ) {
        let v = LorentzVec::<f64>::from_spatial(&spatial);
        prop_assert_eq!(v.dim(), spatial.len());
        prop_assert_eq!(v.spatial(), spatial.as_slice());
        // t = sqrt(1 + |s|²) ≥ 1 strictly (given finite spatial)
        prop_assert!(v.time() >= 1.0);
        prop_assert!(v.is_finite());
    }

    #[test]
    fn from_spatial_preserves_spatial_part_f32(
        spatial in proptest::collection::vec(-1e3_f32..1e3, 1..16)
    ) {
        let v = LorentzVec::<f32>::from_spatial(&spatial);
        prop_assert_eq!(v.dim(), spatial.len());
        prop_assert_eq!(v.spatial(), spatial.as_slice());
        prop_assert!(v.time() >= 1.0_f32);
        prop_assert!(v.is_finite());
    }
}

#[test]
fn origin_invariants_across_storages() {
    let v64 = LorentzVec::<f64>::origin(7);
    assert_eq!(v64.dim(), 7);
    assert_eq!(v64.time(), 1.0);
    assert!(v64.spatial().iter().all(|&x| x == 0.0));

    let v32 = LorentzVec::<f32>::origin(7);
    assert_eq!(v32.dim(), 7);
    assert_eq!(v32.time(), 1.0_f32);
    assert!(v32.spatial().iter().all(|&x| x == 0.0));
}

// ---------- project_unchecked round-trip / idempotence ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn project_unchecked_idempotent_f64(
        spatial in proptest::collection::vec(-1e9_f64..1e9, 1..32),
        garbage_t in -1e6_f64..1e6,
    ) {
        let mut data = Vec::with_capacity(spatial.len() + 1);
        data.push(garbage_t);
        data.extend_from_slice(&spatial);

        project_unchecked(&mut data);
        let after_first = data.clone();
        project_unchecked(&mut data);
        // Bit-exact idempotence: spatial unchanged → time recomputes identically.
        prop_assert_eq!(data, after_first);
    }

    /// After `project_unchecked` the constructed `LorentzVec` round-trips
    /// through `from_slice_unchecked` and yields the same components.
    #[test]
    fn project_then_construct_round_trip(
        spatial in proptest::collection::vec(-1e6_f64..1e6, 1..32),
    ) {
        let mut data = Vec::with_capacity(spatial.len() + 1);
        data.push(0.0);
        data.extend_from_slice(&spatial);
        project_unchecked(&mut data);

        let v = LorentzVec::<f64>::from_slice_unchecked(&data);
        prop_assert_eq!(v.time(), data[0]);
        prop_assert_eq!(v.spatial(), &data[1..]);
    }

    /// `from_spatial(s).time() == project_unchecked(...).time()` — the two
    /// projection paths agree bit-exactly when the spatial is identical.
    #[test]
    fn from_spatial_matches_project_unchecked(
        spatial in proptest::collection::vec(-1e6_f64..1e6, 1..32),
    ) {
        let v = LorentzVec::<f64>::from_spatial(&spatial);

        let mut raw = Vec::with_capacity(spatial.len() + 1);
        raw.push(0.0);
        raw.extend_from_slice(&spatial);
        project_unchecked(&mut raw);

        prop_assert_eq!(v.time().to_bits(), raw[0].to_bits());
        prop_assert_eq!(v.spatial(), &raw[1..]);
    }
}

// ---------- Spec Phase 1 mandate: residual at radius ≤ 30 ----------
//
// Computed via the public projection API: after projection, the manifold
// residual `|t² − |s|² − 1| / t²` is small. (The stronger "u ≈ 0" check
// using the cancellation-free inner product is in `src/inner/stable.rs`'s tests.)

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn manifold_residual_small_after_projection(
        radius in 0.0_f64..30.0,
        direction in proptest::collection::vec(-1.0_f64..1.0, 2..32),
    ) {
        let norm: f64 = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
        prop_assume!(norm > 1e-3);
        let v = point_at_radius_f64(&direction, radius);

        // The naive form `t² − Σsᵢ² − 1` suffers cancellation at high radius;
        // we instead check the rationalized residual `t − √(1 + Σsᵢ²)` which
        // is the same predicate the spec §4 debug invariant uses.
        let sum_sq: f64 = v.spatial().iter().map(|&s| s * s).sum();
        let recomputed_t = (1.0 + sum_sq).sqrt();
        let residual = (v.time() - recomputed_t).abs() / v.time();
        prop_assert!(
            residual < 1e-12,
            "residual={residual} radius={radius} t={} recomputed_t={recomputed_t}",
            v.time(),
        );
    }
}

// ---------- f32 storage: round-trip preserves spatial within fp32 tolerance ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn f32_storage_preserves_spatial(
        spatial in proptest::collection::vec(-1e3_f32..1e3, 1..16)
    ) {
        let v = LorentzVec::<f32>::from_spatial(&spatial);
        // Spatial part stored verbatim (no projection along spatial direction).
        for (a, b) in v.spatial().iter().zip(spatial.iter()) {
            prop_assert_eq!(a.to_bits(), b.to_bits());
        }
        // Time has fp64-computed value downcast to fp32; re-upcast and
        // recompare against the f64 reference.
        let t64_ref = (1.0_f64 + spatial.iter().map(|&s| (s as f64) * (s as f64)).sum::<f64>()).sqrt();
        let t32_actual_as_f64: f64 = LorentzScalar::to_f64(v.time());
        // f32 has ~7 decimal digits; relative error within ~1e-6 of the f64 reference.
        let rel = (t32_actual_as_f64 - t64_ref).abs() / t64_ref.max(1.0);
        prop_assert!(rel < 1e-6, "rel={rel} t32={t32_actual_as_f64} t64ref={t64_ref}");
    }
}

// ===========================================================================
// Phase 2: distance ULP fixture driver (reads tests/data/reference_distances.json)
// ===========================================================================
//
// Fixture is generated by `scripts/gen_reference.py` at 200-bit mpmath
// precision; per-case (abs_tol, rel_tol) encode the cancellation-free form's
// expected fp64 envelope (see the script's docstrings for derivations).
//
// This is the load-bearing Phase-2 test against the spec mandate "ULP test
// against the committed reference fixtures". Pins the formula's correctness
// across the full radius range (0 to 32) and across multiple geometries
// (self, origin-to-radius, symmetric, asymmetric, small-distance).

#[derive(Deserialize)]
struct Fixture {
    format_version: u32,
    mpmath_precision_bits: u32,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    category: String,
    dim: usize,
    x: Vec<f64>,
    y: Vec<f64>,
    d_reference: f64,
    abs_tol: f64,
    rel_tol: f64,
}

fn load_fixture() -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join("reference_distances.json");
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {}: {e}", path.display()));
    let fixture: Fixture = serde_json::from_slice(&bytes)
        .unwrap_or_else(|e| panic!("failed to parse fixture {}: {e}", path.display()));
    assert_eq!(fixture.format_version, 1, "unknown fixture format version");
    assert_eq!(
        fixture.mpmath_precision_bits, 200,
        "unexpected mpmath precision"
    );
    assert!(!fixture.cases.is_empty(), "fixture has no cases");
    fixture
}

#[test]
fn distance_exact_matches_mpmath_reference_fixture() {
    let fixture = load_fixture();
    let mut failures: Vec<String> = Vec::new();
    let mut categories_seen = std::collections::BTreeSet::new();

    for case in &fixture.cases {
        categories_seen.insert(case.category.clone());

        // Sanity: input shape matches dim.
        assert_eq!(
            case.x.len(),
            case.dim + 1,
            "fixture {}: x.len() != dim + 1",
            case.name,
        );
        assert_eq!(
            case.y.len(),
            case.dim + 1,
            "fixture {}: y.len() != dim + 1",
            case.name,
        );

        // Inputs come from a trusted persistence layer (the script). Use
        // `from_slice_unchecked` to avoid re-projecting and corrupting the
        // exact reference geometry.
        let x = LorentzVec::<f64>::from_slice_unchecked(&case.x);
        let y = LorentzVec::<f64>::from_slice_unchecked(&case.y);

        let d = distance_exact(x.view(), y.view());
        let err = (d - case.d_reference).abs();
        let tol = case.abs_tol + case.rel_tol * case.d_reference.abs();

        // Explicit `is_finite && err <= tol` so NaN (which would silently
        // pass `>` in the negated form) is caught as a failure.
        let pass = err.is_finite() && err <= tol;
        if !pass {
            failures.push(format!(
                "[{}] case={} d_actual={d} d_ref={} err={err:e} tol={tol:e} \
                 (abs_tol={:e} rel_tol={:e})",
                case.category, case.name, case.d_reference, case.abs_tol, case.rel_tol,
            ));
        }
    }

    // Defense in depth: pin the categories the fixture should cover so a
    // future schema change is forced to confront the test.
    let expected: std::collections::BTreeSet<String> = [
        "self_pair",
        "origin_to_radius",
        "symmetric_near_pair",
        "symmetric_far_pair",
        "asymmetric_pair",
        "small_distance",
        "identity_check",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    assert_eq!(
        categories_seen, expected,
        "fixture category coverage drift: got {categories_seen:?}, expected {expected:?}",
    );

    assert!(
        failures.is_empty(),
        "{} of {} fixture cases failed:\n  {}",
        failures.len(),
        fixture.cases.len(),
        failures.join("\n  "),
    );
}

#[test]
fn distance_fast_consistent_with_distance_exact_on_fixture() {
    // distance_fast = u, distance_exact = asinh(√(u(2+u))). The latter is
    // strictly monotone in (clamped) u. Pin: per-case sign of d_ref equals
    // sign of (u_actual ≥ 0). This catches a distance_fast that bypasses the
    // inner product or returns a stale value.
    let fixture = load_fixture();
    let mut failures: Vec<String> = Vec::new();

    for case in &fixture.cases {
        let x = LorentzVec::<f64>::from_slice_unchecked(&case.x);
        let y = LorentzVec::<f64>::from_slice_unchecked(&case.y);
        let u = distance_fast(x.view(), y.view());

        // For valid on-manifold inputs u ≥ 0; tiny-negative is allowed by
        // the cancellation-free form's roundoff model (`-1e-12` slack from
        // inner/stable.rs's cross_pair_non_negative test). `u >= -1e-12` rejects
        // NaN (NaN comparisons return false), so a NaN-bearing u is caught
        // as a failure rather than slipping through.
        let pass_nonneg = u >= -1e-12;
        // For non-self-pair fixtures (d_ref > 0), u must be > 0 too.
        let needs_positive =
            case.d_reference > case.abs_tol + case.rel_tol * case.d_reference.abs();
        let pass_positive = !needs_positive || u > 0.0;

        if !pass_nonneg {
            failures.push(format!(
                "[{}] case={}: distance_fast u={u} unexpectedly negative",
                case.category, case.name,
            ));
        } else if !pass_positive {
            failures.push(format!(
                "[{}] case={}: d_ref={} but distance_fast u={u} not positive",
                case.category, case.name, case.d_reference,
            ));
        }
    }

    assert!(
        failures.is_empty(),
        "{} of {} fixture cases failed:\n  {}",
        failures.len(),
        fixture.cases.len(),
        failures.join("\n  "),
    );
}

// ===========================================================================
// Phase 2: distance property tests (public API)
// ===========================================================================

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    /// Inner product is bit-symmetric in (x, y); the asinh∘sqrt chain is
    /// pure functional on u; therefore distance_exact must be bit-symmetric.
    #[test]
    fn distance_exact_symmetric_bit_exact(
        spatial_x in proptest::collection::vec(-1e3_f64..1e3, 2..16),
        spatial_y in proptest::collection::vec(-1e3_f64..1e3, 2..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let d_xy = distance_exact(x.view(), y.view());
        let d_yx = distance_exact(y.view(), x.view());
        prop_assert_eq!(d_xy.to_bits(), d_yx.to_bits());
    }

    /// d(x, x) ≈ 0 for arbitrary on-manifold x. (Strict equality holds for
    /// `from_spatial`-constructed pairs since the inner product collapses to
    /// 0 exactly for bit-equal arguments.)
    #[test]
    fn distance_exact_self_is_zero(
        spatial in proptest::collection::vec(-1e3_f64..1e3, 1..16),
    ) {
        let v = LorentzVec::<f64>::from_spatial(&spatial);
        prop_assert_eq!(distance_exact(v.view(), v.view()), 0.0);
    }

    /// Non-negativity. Spec §4: distance is the geodesic length on H^n,
    /// always ≥ 0.
    #[test]
    fn distance_exact_non_negative(
        spatial_x in proptest::collection::vec(-1e3_f64..1e3, 2..16),
        spatial_y in proptest::collection::vec(-1e3_f64..1e3, 2..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let d = distance_exact(x.view(), y.view());
        prop_assert!(d >= 0.0, "distance must be ≥ 0, got d={d}");
        prop_assert!(d.is_finite(), "distance must be finite for valid inputs, got d={d}");
    }

    /// Pairwise ordering by distance_fast equals pairwise ordering by
    /// distance_exact. Sanity that the "monotone surrogate" contract holds.
    /// The strict version (Phase 5 ordinal-stability stress test) widens
    /// this across batch-KNN and FMA-contraction adversarial inputs.
    #[test]
    fn distance_fast_pairwise_ordering_matches_distance_exact(
        spatial_q in proptest::collection::vec(-100.0_f64..100.0, 2..16),
        spatial_a in proptest::collection::vec(-100.0_f64..100.0, 2..16),
        spatial_b in proptest::collection::vec(-100.0_f64..100.0, 2..16),
    ) {
        let dim = spatial_q.len().min(spatial_a.len()).min(spatial_b.len());
        let q = LorentzVec::<f64>::from_spatial(&spatial_q[..dim]);
        let a = LorentzVec::<f64>::from_spatial(&spatial_a[..dim]);
        let b = LorentzVec::<f64>::from_spatial(&spatial_b[..dim]);
        let u_qa = distance_fast(q.view(), a.view());
        let u_qb = distance_fast(q.view(), b.view());
        let d_qa = distance_exact(q.view(), a.view());
        let d_qb = distance_exact(q.view(), b.view());
        // partial_cmp on f64 may return None only on NaN; inputs come from
        // from_spatial which rejects NaN, so cmps are total here.
        let cmp_u = u_qa.partial_cmp(&u_qb).expect("u not NaN");
        let cmp_d = d_qa.partial_cmp(&d_qb).expect("d not NaN");
        prop_assert_eq!(
            cmp_u, cmp_d,
            "ordering mismatch: u_qa={} u_qb={} d_qa={} d_qb={}",
            u_qa, u_qb, d_qa, d_qb,
        );
    }
}

// Triangle inequality on the geodesic distance directly: `d(x,z) ≤ d(x,y)
// + d(y,z) + ε`. The cosh-form variant lives in `inner/stable.rs`'s tests; this
// covers the d-form composition, which is the form HNSW/cover-tree pruning
// uses literally.
proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]

    #[test]
    fn distance_exact_triangle_inequality(
        spatial_x in proptest::collection::vec(-100.0_f64..100.0, 2..12),
        spatial_y in proptest::collection::vec(-100.0_f64..100.0, 2..12),
        spatial_z in proptest::collection::vec(-100.0_f64..100.0, 2..12),
    ) {
        let dim = spatial_x.len().min(spatial_y.len()).min(spatial_z.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let z = LorentzVec::<f64>::from_spatial(&spatial_z[..dim]);

        let d_xy = distance_exact(x.view(), y.view());
        let d_yz = distance_exact(y.view(), z.view());
        let d_xz = distance_exact(x.view(), z.view());
        // Slack: the chain accumulates roundoff in u (per inner-product
        // envelope) and in asinh; HNSW slack budget will absorb on top.
        let rhs = d_xy + d_yz;
        let slack = rhs.abs() * 1e-10 + 1e-10;
        prop_assert!(
            d_xz <= rhs + slack,
            "triangle violation: d_xz={d_xz} d_xy={d_xy} d_yz={d_yz} sum={rhs} slack={slack}",
        );
    }
}

// ---------- f32 vs f64 cross-storage parity for distance_* (Phase-6 convention at landing) ----------
//
// Per `.plans/lorentz_vec.md` Phase-6: every compute API ships its
// fp32-vs-fp64 cross-storage proptest *with the API*, not later. These pin
// that distance_exact and distance_fast deliver consistent values across
// storage tiers — load-bearing for the "downcast on persist" path.

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn distance_exact_storage_consistency_f32_vs_f64(
        spatial_x in proptest::collection::vec(-1e3_f32..1e3, 2..16),
        spatial_y in proptest::collection::vec(-1e3_f32..1e3, 2..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let sx32 = &spatial_x[..dim];
        let sy32 = &spatial_y[..dim];
        // f32 → f64 is exact; spatial parts are bit-identical across storages.
        let sx64: Vec<f64> = sx32.iter().map(|&v| v as f64).collect();
        let sy64: Vec<f64> = sy32.iter().map(|&v| v as f64).collect();

        let x32 = LorentzVec::<f32>::from_spatial(sx32);
        let y32 = LorentzVec::<f32>::from_spatial(sy32);
        let x64 = LorentzVec::<f64>::from_spatial(&sx64);
        let y64 = LorentzVec::<f64>::from_spatial(&sy64);

        let d32 = distance_exact(x32.view(), y32.view());
        let d64 = distance_exact(x64.view(), y64.view());

        // f32 storage's t-roundoff propagates into u via the inner-product
        // envelope (~ε_fp32·max(t²)). The asinh∘sqrt chain has
        // dd/du = 1/sinh(d), so an absolute Δu becomes Δu/sinh(d) in d-units;
        // at d → 0 this collapses to √(Δu/2) (sqrt-amplification). We bound
        // the worst case (sqrt-amp at small d).
        let max_t_sq = x64.time().powi(2).max(y64.time().powi(2));
        let inner_slack = 16.0 * (f32::EPSILON as f64) * max_t_sq.max(1.0);
        let slack = inner_slack.sqrt() + 16.0 * f64::EPSILON;
        prop_assert!(
            (d32 - d64).abs() < slack,
            "d32={d32} d64={d64} diff={} slack={slack}",
            (d32 - d64).abs(),
        );
    }

    #[test]
    fn distance_fast_storage_consistency_f32_vs_f64(
        spatial_x in proptest::collection::vec(-1e3_f32..1e3, 2..16),
        spatial_y in proptest::collection::vec(-1e3_f32..1e3, 2..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let sx32 = &spatial_x[..dim];
        let sy32 = &spatial_y[..dim];
        let sx64: Vec<f64> = sx32.iter().map(|&v| v as f64).collect();
        let sy64: Vec<f64> = sy32.iter().map(|&v| v as f64).collect();

        let x32 = LorentzVec::<f32>::from_spatial(sx32);
        let y32 = LorentzVec::<f32>::from_spatial(sy32);
        let x64 = LorentzVec::<f64>::from_spatial(&sx64);
        let y64 = LorentzVec::<f64>::from_spatial(&sy64);

        let u32 = distance_fast(x32.view(), y32.view());
        let u64 = distance_fast(x64.view(), y64.view());

        // Direct inner-product envelope (no chain through asinh∘sqrt). Same
        // shape as `inner/stable.rs::storage_consistency_f32_vs_f64`.
        let max_t_sq = x64.time().powi(2).max(y64.time().powi(2));
        let slack = 16.0 * (f32::EPSILON as f64) * max_t_sq.max(1.0);
        prop_assert!(
            (u32 - u64).abs() < slack,
            "u32={u32} u64={u64} diff={} slack={slack}",
            (u32 - u64).abs(),
        );
    }
}

// ===========================================================================
// Phase 3: exp_map / log_map property tests (public API)
// ===========================================================================
//
// `src/maps.rs`'s `mod tests` has the meaty per-mandate suite. Tests below
// re-cover the four mandated invariants at the integration-test boundary
// (these would catch a Phase-3 API rename, a mistaken `pub` → `pub(crate)`,
// or a lib.rs re-export typo) and ship the Phase-6 fp32-vs-fp64 cross-storage
// parity for both new APIs at landing time, per the convention.

/// Build a tangent at `x` from a free spatial seed by setting
/// `v_0 = (Σ x_i v_i) / x_0`, enforcing `⟨x, v⟩_L = 0` to fp64 precision.
fn make_tangent_at_f64(x: &LorentzVec<f64>, v_spatial: &[f64]) -> Vec<f64> {
    let xs = x.spatial();
    let x0 = x.time();
    let inner: f64 = xs.iter().zip(v_spatial.iter()).map(|(&a, &b)| a * b).sum();
    let v0 = inner / x0;
    let mut v = Vec::with_capacity(v_spatial.len() + 1);
    v.push(v0);
    v.extend_from_slice(v_spatial);
    v
}

#[test]
fn exp_log_self_pair_is_zero_at_origin() {
    // log(x, x) = 0 exactly at origin (u collapses to 0 bit-exactly through
    // the cancellation-free inner product → early-return path fires).
    let o = LorentzVec::<f64>::origin(8);
    let v = log_map(o.view(), o.view());
    assert_eq!(v.len(), 9);
    for &x in v.iter() {
        assert_eq!(x.to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn exp_with_zero_v_returns_x() {
    // d == 0 branch: exp_x(0) = x componentwise (verbatim clone).
    let x = LorentzVec::<f64>::from_spatial(&[1.0_f64, -0.5, 2.0]);
    let v = vec![0.0_f64; 4];
    let p = exp_map(x.view(), &v);
    assert_eq!(p.time().to_bits(), x.time().to_bits());
    for (a, b) in p.spatial().iter().zip(x.spatial()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// log(exp(v)) ≈ v at the origin. Tangent at origin has v[0] = 0
    /// strictly so the input is exactly representable; the recovery error
    /// is purely from the asinh∘sqrt chain in `log_map`.
    #[test]
    fn log_exp_roundtrip_at_origin(
        v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = v_spatial.len();
        let o = LorentzVec::<f64>::origin(dim);
        let mut v = Vec::with_capacity(dim + 1);
        v.push(0.0);
        v.extend_from_slice(&v_spatial);

        let p = exp_map(o.view(), &v);
        let v_recov = log_map(o.view(), p.view());

        // d ≤ √dim·1 ≤ ~2.83; chain stays well-conditioned.
        for i in 0..v.len() {
            prop_assert!(
                (v[i] - v_recov[i]).abs() < 1e-13,
                "i={i}: v={} v_recov={} diff={}",
                v[i], v_recov[i], (v[i] - v_recov[i]).abs(),
            );
        }
    }

    /// exp(log(y)) ≈ y for arbitrary on-manifold y.
    #[test]
    fn exp_log_roundtrip(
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

    /// `⟨x, log_x(y)⟩_L ≈ 0` — log lands in the tangent at x. Naive Lorentz
    /// inner product, residual bounded by the chain's `ε · max(t) · ‖v‖_∞`
    /// envelope.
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

        let v_norm_inf: f64 = v.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));
        let x_norm_inf: f64 = x
            .spatial()
            .iter()
            .fold(x.time().abs(), |acc, &a| acc.max(a.abs()));
        let tol =
            64.0 * f64::EPSILON * x_norm_inf * v_norm_inf * ((dim + 1) as f64) + 1e-14;
        prop_assert!(
            inner_naive.abs() < tol,
            "⟨x, v⟩_L = {} (tol={tol})", inner_naive,
        );
    }

    /// `⟨exp_x(v), exp_x(v)⟩_L ≈ -1` — exp output is on-manifold. Use the
    /// cancellation-free residual `|t − √(1+|s|²)|/|t|` (spec §4) — the
    /// naive `|⟨y,y⟩_L + 1|` would suffer the same cancellation
    /// `inner::stable` is built to avoid.
    #[test]
    fn exp_output_lands_on_manifold(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        v_spatial in proptest::collection::vec(-1.5_f64..1.5, 2..8),
    ) {
        let dim = spatial_x.len().min(v_spatial.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let v = make_tangent_at_f64(&x, &v_spatial[..dim]);

        let y = exp_map(x.view(), &v);

        let sum_sq: f64 = y.spatial().iter().map(|&s| s * s).sum();
        let recomputed_t = (1.0 + sum_sq).sqrt();
        let residual = (y.time() - recomputed_t).abs() / y.time().abs();
        prop_assert!(
            residual < 1e-12,
            "residual={residual} y.time={} recomputed_t={recomputed_t}",
            y.time(),
        );
    }
}

// ---------- f32 vs f64 cross-storage parity for exp_map / log_map (Phase-6 convention at landing) ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `exp_map<f32>` and `exp_map<f64>` on identical inputs (modulo storage
    /// roundoff in the time component of `x`) produce componentwise-close
    /// outputs. Spatial parts of `x` are bit-identical (f32 → f64 is exact);
    /// only `x.time()` differs across storages, with relative error
    /// `~ε_f32` in `t`. That propagates through `cosh(d)·t` to a worst-case
    /// `~ε_f32 · cosh(d) · t` in the output's components, plus a final
    /// downcast to f32 at persist.
    #[test]
    fn exp_map_storage_consistency_f32_vs_f64(
        spatial_x in proptest::collection::vec(-1.0_f32..1.0, 2..8),
        v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(v_spatial.len());
        let sx32 = &spatial_x[..dim];
        let sx64: Vec<f64> = sx32.iter().map(|&a| a as f64).collect();

        let x32 = LorentzVec::<f32>::from_spatial(sx32);
        let x64 = LorentzVec::<f64>::from_spatial(&sx64);

        // Build the tangent against the f64 `x` (its t is already f64);
        // pass the same `v` to both sides — exp_map's `v` parameter is f64
        // regardless of storage, so this is the identical-input contract.
        let v = make_tangent_at_f64(&x64, &v_spatial[..dim]);

        let y32 = exp_map(x32.view(), &v);
        let y64 = exp_map(x64.view(), &v);

        // Envelope: `ε_f32 · max(cosh d, 1) · max(t)` propagating through
        // exp's chain, plus the final f32 storage downcast on `y32`.
        let v_dot_v: f64 = -v[0] * v[0] + v[1..].iter().map(|a| a * a).sum::<f64>();
        let v_dot_v = v_dot_v.max(0.0);
        let d = v_dot_v.sqrt();
        let max_t = x64.time();
        let slack = 32.0 * (f32::EPSILON as f64) * d.cosh() * max_t.max(1.0);

        let dt = (y32.time() as f64 - y64.time()).abs();
        prop_assert!(
            dt < slack,
            "time: y32={} y64={} diff={dt} slack={slack}",
            y32.time(), y64.time(),
        );
        for (i, (&a, &b)) in y32.spatial().iter().zip(y64.spatial()).enumerate() {
            let diff = (a as f64 - b).abs();
            prop_assert!(
                diff < slack,
                "spatial[{i}]: y32={a} y64={b} diff={diff} slack={slack}",
            );
        }
    }

    /// `log_map<f32>` and `log_map<f64>` on the same spatial parts produce
    /// componentwise-close `Box<[f64]>` outputs. f32's t-component roundoff
    /// in both `x` and `y` propagates through the inner product (envelope
    /// `~ε_f32 · max(t²)`) and the asinh∘sqrt chain.
    #[test]
    fn log_map_storage_consistency_f32_vs_f64(
        spatial_x in proptest::collection::vec(-1.0_f32..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f32..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let sx32 = &spatial_x[..dim];
        let sy32 = &spatial_y[..dim];
        let sx64: Vec<f64> = sx32.iter().map(|&a| a as f64).collect();
        let sy64: Vec<f64> = sy32.iter().map(|&a| a as f64).collect();

        let x32 = LorentzVec::<f32>::from_spatial(sx32);
        let y32 = LorentzVec::<f32>::from_spatial(sy32);
        let x64 = LorentzVec::<f64>::from_spatial(&sx64);
        let y64 = LorentzVec::<f64>::from_spatial(&sy64);

        let v32 = log_map(x32.view(), y32.view());
        let v64 = log_map(x64.view(), y64.view());

        prop_assert_eq!(v32.len(), v64.len());

        // Envelope: inner-product slack `ε_f32 · max(t²)` propagates through
        // `d = asinh(√(u(2+u)))` (sqrt-amplified at small d) and the final
        // `(d/sinh d) · (y − cosh_d · x)` scaling.
        let max_t = x64.time().max(y64.time());
        let inner_slack = 32.0 * (f32::EPSILON as f64) * max_t.powi(2).max(1.0);
        let slack = inner_slack.sqrt() + 32.0 * (f32::EPSILON as f64) * max_t;
        for (i, (&a, &b)) in v32.iter().zip(v64.iter()).enumerate() {
            let diff = (a - b).abs();
            prop_assert!(
                diff < slack,
                "v[{i}]: v32={a} v64={b} diff={diff} slack={slack}",
            );
        }
    }
}

// ===========================================================================
// Phase 4: parallel_transport property tests (public API)
// ===========================================================================
//
// `src/transport.rs::tests` has the per-mandate suite (closed-form fixtures,
// bit-exact identity cases, boundary stress). The tests below re-cover the
// two mandated invariants at the integration boundary and ship the Phase-6
// cross-storage parity at landing time.

#[test]
fn pt_self_pair_is_identity_bit_exact_f64() {
    // Reduction loop sees `yᵢ − xᵢ = 0` for every i → coupling = 0,
    // coeff = 0. Output = v + 0 · (x + y) = v bit-exact via fma.
    let x = LorentzVec::<f64>::from_spatial(&[0.5_f64, -1.0, 2.0, 0.3]);
    let v: Vec<f64> = vec![0.7, 1.5, -0.2, 0.4, 0.1];
    let pt_v = parallel_transport(x.view(), x.view(), &v);
    for (a, b) in pt_v.iter().zip(v.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn pt_zero_v_returns_zero_v_bit_exact_f64() {
    let x = LorentzVec::<f64>::from_spatial(&[0.5_f64, 1.0]);
    let y = LorentzVec::<f64>::from_spatial(&[1.0_f64, -0.3]);
    let v = vec![0.0_f64; 3];
    let pt_v = parallel_transport(x.view(), y.view(), &v);
    for &a in pt_v.iter() {
        assert_eq!(a.to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn pt_zero_v_returns_zero_v_bit_exact_f32_storage() {
    let x = LorentzVec::<f32>::from_spatial(&[0.5_f32, 1.0]);
    let y = LorentzVec::<f32>::from_spatial(&[1.0_f32, -0.3]);
    let v = vec![0.0_f64; 3];
    let pt_v = parallel_transport(x.view(), y.view(), &v);
    for &a in pt_v.iter() {
        assert_eq!(a.to_bits(), 0.0_f64.to_bits());
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `⟨y, PT_{x→y}(v)⟩_L ≈ 0` — PT lands in the tangent at `y`. Naive
    /// Lorentz inner product on the (n+1)-component tangent; envelope
    /// `ε · max(|y|) · max(|PT(v)|) · (n+1)`.
    #[test]
    fn pt_lands_in_tangent_at_y(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len()).min(v_spatial.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let v = make_tangent_at_f64(&x, &v_spatial[..dim]);

        let pt_v = parallel_transport(x.view(), y.view(), &v);

        // Naive Lorentz ⟨y, PT(v)⟩_L on full ambient (dim+1).
        let inner = -y.time() * pt_v[0]
            + y.spatial()
                .iter()
                .zip(pt_v[1..].iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>();

        let y_norm_inf = y
            .spatial()
            .iter()
            .fold(y.time().abs(), |acc, &a| acc.max(a.abs()));
        let pt_inf = pt_v.iter().fold(0.0_f64, |acc, &a| acc.max(a.abs()));
        let tol = 64.0 * f64::EPSILON * y_norm_inf * pt_inf * ((dim + 1) as f64)
            + 1e-14;
        prop_assert!(
            inner.abs() < tol,
            "⟨y, PT(v)⟩_L = {} (tol={tol})", inner,
        );
    }

    /// `⟨PT(u), PT(v)⟩_L ≈ ⟨u, v⟩_L` — PT preserves the Lorentz inner
    /// product on the tangent space. Diagonal case (length preservation)
    /// covered separately in `src/transport.rs::tests` for sharper diagnostics.
    #[test]
    fn pt_preserves_lorentz_inner_product(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        u_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x
            .len()
            .min(spatial_y.len())
            .min(u_spatial.len())
            .min(v_spatial.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let u = make_tangent_at_f64(&x, &u_spatial[..dim]);
        let v = make_tangent_at_f64(&x, &v_spatial[..dim]);

        let pt_u = parallel_transport(x.view(), y.view(), &u);
        let pt_v = parallel_transport(x.view(), y.view(), &v);

        // Naive Lorentz inner: -a₀b₀ + Σ aᵢbᵢ.
        let inner_pre = -u[0] * v[0]
            + u[1..].iter().zip(v[1..].iter()).map(|(&a, &b)| a * b).sum::<f64>();
        let inner_post = -pt_u[0] * pt_v[0]
            + pt_u[1..]
                .iter()
                .zip(pt_v[1..].iter())
                .map(|(&a, &b)| a * b)
                .sum::<f64>();

        let max_pt = pt_u
            .iter()
            .chain(pt_v.iter())
            .fold(0.0_f64, |acc, &a| acc.max(a.abs()));
        let max_uv = u
            .iter()
            .chain(v.iter())
            .fold(0.0_f64, |acc, &a| acc.max(a.abs()));
        let max_norm = max_pt.max(max_uv);
        let tol = 256.0 * f64::EPSILON * max_norm * max_norm * ((dim + 1) as f64)
            + 1e-14;
        prop_assert!(
            (inner_post - inner_pre).abs() < tol,
            "⟨u,v⟩_L pre={inner_pre} post={inner_post} diff={} tol={tol}",
            (inner_post - inner_pre).abs(),
        );
    }
}

// ---------- f32 vs f64 cross-storage parity for parallel_transport (Phase-6 convention at landing) ----------
//
// **Bit-exact** parity: parallel_transport's reproject-every-call recomputes
// `t = √(1 + |s|²)` from scratch, never reading `x.time()` / `y.time()`.
// Since f32 → f64 is exact (fp32 ⊂ fp64), the spatial parts are bit-identical
// across storages, so every f64 intermediate in the compute is bit-identical
// — including the `Box<[f64]>` output.
//
// (Contrast: exp_map and log_map propagate `x.time()` through the chain, so
// their cross-storage parity is bounded by an `ε_f32 · cosh d · max_t` envelope.)

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn parallel_transport_storage_consistency_f32_vs_f64_bit_exact(
        spatial_x in proptest::collection::vec(-1.0_f32..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f32..1.0, 2..8),
        v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len()).min(v_spatial.len());
        let sx32 = &spatial_x[..dim];
        let sy32 = &spatial_y[..dim];
        let sx64: Vec<f64> = sx32.iter().map(|&a| a as f64).collect();
        let sy64: Vec<f64> = sy32.iter().map(|&a| a as f64).collect();

        let x32 = LorentzVec::<f32>::from_spatial(sx32);
        let y32 = LorentzVec::<f32>::from_spatial(sy32);
        let x64 = LorentzVec::<f64>::from_spatial(&sx64);
        let y64 = LorentzVec::<f64>::from_spatial(&sy64);

        // Same `v` for both — PT's `v` parameter is `&[f64]` regardless of
        // storage, so this is the identical-input contract.
        let v: Vec<f64> = std::iter::once(0.0).chain(v_spatial[..dim].iter().copied()).collect();

        let pt_v_32 = parallel_transport(x32.view(), y32.view(), &v);
        let pt_v_64 = parallel_transport(x64.view(), y64.view(), &v);

        prop_assert_eq!(pt_v_32.len(), pt_v_64.len());
        for (i, (&a, &b)) in pt_v_32.iter().zip(pt_v_64.iter()).enumerate() {
            prop_assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "i={}: f32-storage pt_v={} f64-storage pt_v={}", i, a, b,
            );
        }
    }
}

// ===========================================================================
// Contract-derived invariants (blackbox-testing pass)
// ===========================================================================
//
// Tests below were designed from the public contract in `docs/spec.md` and
// `.plans/lorentz_vec.md` — without reading `src/maps.rs` or `src/transport.rs`.
// They exercise mathematical invariants that compose multiple public APIs
// (log_map, parallel_transport, distance_exact) and pin shape / determinism
// guarantees the per-phase tests assume but don't always state explicitly.

// ---------- log_map: contract-derived invariants ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `‖log_x(y)‖_L ≈ d(x, y)` — the Riemannian-geometry identity that
    /// makes log_map's `d/sinh(d)` factor load-bearing. Catches sign or
    /// scale errors in the final scaling that `log(exp(v)) ≈ v` can mask
    /// via cancellation in the round-trip.
    #[test]
    fn log_norm_equals_distance(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);

        let v = log_map(x.view(), y.view());
        let d_ref = distance_exact(x.view(), y.view());

        // ⟨v, v⟩_L = -v₀² + Σ vᵢ²; for tangent vectors this is ≥ 0. NaN-safe
        // clamp matches the convention from distance.rs's u clamp.
        let v_norm_sq: f64 = -v[0] * v[0] + v[1..].iter().map(|a| a * a).sum::<f64>();
        let v_norm_sq = if v_norm_sq < 0.0 { 0.0 } else { v_norm_sq };
        let d_via_log = v_norm_sq.sqrt();

        // Loose envelope: absolute error in `||v||` is ~ε·d after sqrt-amp;
        // a 1e-10 floor + 1e-10·d_ref catches real bugs without false-
        // positives on close pairs where sqrt-amplification dominates.
        let tol = 1e-10 + 1e-10 * d_ref;
        prop_assert!(
            (d_via_log - d_ref).abs() < tol,
            "d_via_log={d_via_log} d_ref={d_ref} diff={} tol={tol}",
            (d_via_log - d_ref).abs(),
        );
    }

    /// `log_y(x) ≈ -PT_{x→y}(log_x(y))` — the geodesic-velocity inversion
    /// that links log_map and parallel_transport. A sign error in either
    /// map's `(y − x)` rationalization breaks this; the y-tangent test (PT)
    /// and x-tangent test (log) in isolation can't distinguish which map
    /// carries the bug.
    #[test]
    fn log_y_x_equals_neg_pt_of_log_x_y(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);

        let log_xy = log_map(x.view(), y.view());
        let log_yx = log_map(y.view(), x.view());
        let pt_log_xy = parallel_transport(x.view(), y.view(), &log_xy);

        let max_t = x.time().max(y.time());
        let max_v: f64 = log_xy
            .iter()
            .chain(log_yx.iter())
            .fold(0.0_f64, |acc, &a| acc.max(a.abs()));
        // Three operations chained: log + log + PT. Each ~ε·max_t·max_v·(n+1).
        let tol = 128.0 * f64::EPSILON * max_t * max_v * ((dim + 1) as f64) + 1e-12;
        for (i, (&a, &b)) in log_yx.iter().zip(pt_log_xy.iter()).enumerate() {
            // Expect a ≈ -b.
            let diff = (a + b).abs();
            prop_assert!(
                diff < tol,
                "i={i}: log_yx[i]={a} -pt(log_xy)[i]={} diff={diff} tol={tol}",
                -b,
            );
        }
    }

    /// `log_map(x, y).len() == x.dim() + 1` for f64 storage. Pins the
    /// documented output shape against future refactors of internal buffer
    /// construction.
    #[test]
    fn log_output_length_equals_x_dim_plus_one_f64(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 1..16),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 1..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let v = log_map(x.view(), y.view());
        prop_assert_eq!(v.len(), x.dim() + 1);
    }

    /// Same shape pin for f32 storage.
    #[test]
    fn log_output_length_equals_x_dim_plus_one_f32(
        spatial_x in proptest::collection::vec(-1.0_f32..1.0, 1..16),
        spatial_y in proptest::collection::vec(-1.0_f32..1.0, 1..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f32>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f32>::from_spatial(&spatial_y[..dim]);
        let v = log_map(x.view(), y.view());
        prop_assert_eq!(v.len(), x.dim() + 1);
    }

    /// Two consecutive `log_map` calls on identical inputs produce bit-equal
    /// `Box<[f64]>` outputs. Catches accidental TLS, RNG, or stale-state
    /// bugs that wouldn't surface in single-call correctness tests.
    #[test]
    fn log_is_deterministic_bit_exact(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let a = log_map(x.view(), y.view());
        let b = log_map(x.view(), y.view());
        prop_assert_eq!(a.len(), b.len());
        for (i, (&av, &bv)) in a.iter().zip(b.iter()).enumerate() {
            prop_assert_eq!(
                av.to_bits(),
                bv.to_bits(),
                "i={}: a={} b={} (bits differ)",
                i,
                av,
                bv,
            );
        }
    }
}

// ---------- parallel_transport: contract-derived invariants ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `PT(α·u + β·v) ≈ α·PT(u) + β·PT(v)` — PT is a linear map on tangent
    /// vectors. Catches asymmetric handling of v's components that the
    /// inner-product preservation test (a quadratic form) could miss when
    /// u and v happen to align symmetrically with x or y.
    #[test]
    fn pt_linear_in_v(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        u_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        alpha in -2.0_f64..2.0,
        beta in -2.0_f64..2.0,
    ) {
        let dim = spatial_x
            .len()
            .min(spatial_y.len())
            .min(u_spatial.len())
            .min(v_spatial.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let u = make_tangent_at_f64(&x, &u_spatial[..dim]);
        let v = make_tangent_at_f64(&x, &v_spatial[..dim]);

        // αu + βv is also tangent at x by linearity of T_x H^n.
        let w: Vec<f64> = u
            .iter()
            .zip(v.iter())
            .map(|(&a, &b)| alpha * a + beta * b)
            .collect();

        let pt_w = parallel_transport(x.view(), y.view(), &w);
        let pt_u = parallel_transport(x.view(), y.view(), &u);
        let pt_v = parallel_transport(x.view(), y.view(), &v);

        let max_norm: f64 = pt_u
            .iter()
            .chain(pt_v.iter())
            .chain(pt_w.iter())
            .fold(0.0_f64, |acc, &a| acc.max(a.abs()));
        let max_coef = alpha.abs().max(beta.abs()).max(1.0);
        let tol = 256.0 * f64::EPSILON * max_coef * max_norm * ((dim + 1) as f64) + 1e-12;
        for (i, (&pt_w_i, (&pt_u_i, &pt_v_i))) in
            pt_w.iter().zip(pt_u.iter().zip(pt_v.iter())).enumerate()
        {
            let rhs = alpha * pt_u_i + beta * pt_v_i;
            let diff = (pt_w_i - rhs).abs();
            prop_assert!(
                diff < tol,
                "i={i}: pt(αu+βv)[i]={pt_w_i} α·pt(u)[i]+β·pt(v)[i]={rhs} diff={diff} tol={tol}",
            );
        }
    }

    /// `PT_{y→x}(PT_{x→y}(v)) ≈ v` — PT along a geodesic is invertible by
    /// PT in the reverse direction. A sign error in (y − x) rationalization
    /// would survive `pt_lands_in_tangent_at_y` (which only checks the
    /// forward direction's tangent residual) but fail this round-trip.
    #[test]
    fn pt_round_trip_x_to_y_to_x_recovers_v(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len()).min(v_spatial.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let v = make_tangent_at_f64(&x, &v_spatial[..dim]);

        let pt_xy = parallel_transport(x.view(), y.view(), &v);
        let pt_yx = parallel_transport(y.view(), x.view(), &pt_xy);

        let max_norm: f64 = v
            .iter()
            .chain(pt_xy.iter())
            .chain(pt_yx.iter())
            .fold(0.0_f64, |acc, &a| acc.max(a.abs()));
        let max_t = x.time().max(y.time());
        // Two PT applications chained; each contributes ~ε·max_t·max_v·(n+1).
        let tol = 256.0 * f64::EPSILON * max_t * max_norm * ((dim + 1) as f64) + 1e-12;
        for (i, (&a, &b)) in v.iter().zip(pt_yx.iter()).enumerate() {
            let diff = (a - b).abs();
            prop_assert!(
                diff < tol,
                "i={i}: v[i]={a} pt_yx[i]={b} diff={diff} tol={tol}",
            );
        }
    }

    /// `parallel_transport(x, y, v).len() == x.dim() + 1` for f64 storage.
    #[test]
    fn pt_output_length_equals_x_dim_plus_one_f64(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 1..16),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 1..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let v = vec![0.0_f64; dim + 1];
        let pt_v = parallel_transport(x.view(), y.view(), &v);
        prop_assert_eq!(pt_v.len(), x.dim() + 1);
    }

    /// Same shape pin for f32 storage.
    #[test]
    fn pt_output_length_equals_x_dim_plus_one_f32(
        spatial_x in proptest::collection::vec(-1.0_f32..1.0, 1..16),
        spatial_y in proptest::collection::vec(-1.0_f32..1.0, 1..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f32>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f32>::from_spatial(&spatial_y[..dim]);
        let v = vec![0.0_f64; dim + 1];
        let pt_v = parallel_transport(x.view(), y.view(), &v);
        prop_assert_eq!(pt_v.len(), x.dim() + 1);
    }

    /// Two consecutive `parallel_transport` calls on identical inputs
    /// produce bit-equal `Box<[f64]>` outputs.
    #[test]
    fn pt_is_deterministic_bit_exact(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        v_spatial in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len()).min(v_spatial.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let v = make_tangent_at_f64(&x, &v_spatial[..dim]);

        let a = parallel_transport(x.view(), y.view(), &v);
        let b = parallel_transport(x.view(), y.view(), &v);
        prop_assert_eq!(a.len(), b.len());
        for (i, (&av, &bv)) in a.iter().zip(b.iter()).enumerate() {
            prop_assert_eq!(
                av.to_bits(),
                bv.to_bits(),
                "i={}: a={} b={} (bits differ)",
                i,
                av,
                bv,
            );
        }
    }
}

// ===========================================================================
// Phase 5.7: training::log_map_strict — public-API tests
// ===========================================================================
//
// `src/training/maps.rs::tests` has the per-fixture and proptest suite at the
// crate-internal boundary. The tests below re-cover the load-bearing
// invariants at the integration boundary (so a refactor breaking the
// `lorentz_vec::training` re-export surfaces here) and ship the Phase-6
// cross-storage parity at landing time per the convention.

use lorentz_vec::training::log_map_strict;

#[test]
fn log_strict_self_pair_at_origin_returns_zero_exactly() {
    let o = LorentzVec::<f64>::origin(8);
    let v = log_map_strict(o.view(), o.view());
    for &x in v.iter() {
        assert_eq!(x.to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn log_strict_v0_is_bit_zero_at_origin() {
    let dim = 8;
    let o = LorentzVec::<f64>::origin(dim);
    let mut s = vec![0.0_f64; dim];
    s[0] = 5.0_f64.sinh();
    let y = LorentzVec::<f64>::from_spatial(&s);
    let v = log_map_strict(o.view(), y.view());
    assert_eq!(
        v[0].to_bits(),
        0.0_f64.to_bits(),
        "v[0]={} should be bit-zero at origin x",
        v[0],
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `exp(log_strict(y)) ≈ y` — the load-bearing roundtrip the strict
    /// route exists to tighten. At low r both routes meet the same envelope;
    /// strict's TC fix shines at high r where default's `cosh(r)·v[0]_err`
    /// dominates the round-trip and strict zeros it out at origin.
    #[test]
    fn log_strict_exp_log_roundtrip(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);

        let v = log_map_strict(x.view(), y.view());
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

    /// Output shape pin for f64 storage.
    #[test]
    fn log_strict_output_length_equals_x_dim_plus_one_f64(
        spatial_x in proptest::collection::vec(-1.0_f64..1.0, 1..16),
        spatial_y in proptest::collection::vec(-1.0_f64..1.0, 1..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);
        let v = log_map_strict(x.view(), y.view());
        prop_assert_eq!(v.len(), x.dim() + 1);
    }

    /// Output shape pin for f32 storage.
    #[test]
    fn log_strict_output_length_equals_x_dim_plus_one_f32(
        spatial_x in proptest::collection::vec(-1.0_f32..1.0, 1..16),
        spatial_y in proptest::collection::vec(-1.0_f32..1.0, 1..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f32>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f32>::from_spatial(&spatial_y[..dim]);
        let v = log_map_strict(x.view(), y.view());
        prop_assert_eq!(v.len(), x.dim() + 1);
    }
}

// ---------- f32 vs f64 cross-storage parity for log_map_strict (Phase-6 convention at landing) ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `log_map_strict<f32>` and `log_map_strict<f64>` on the same spatial
    /// parts produce componentwise-close `Box<[f64]>` outputs. Same envelope
    /// shape as the default `log_map`'s parity test (the f32 t-roundoff
    /// propagates through the same chain), tightened at v[0] when x is
    /// near origin (TC fix collapses to bit-zero).
    #[test]
    fn log_map_strict_storage_consistency_f32_vs_f64(
        spatial_x in proptest::collection::vec(-1.0_f32..1.0, 2..8),
        spatial_y in proptest::collection::vec(-1.0_f32..1.0, 2..8),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let sx32 = &spatial_x[..dim];
        let sy32 = &spatial_y[..dim];
        let sx64: Vec<f64> = sx32.iter().map(|&a| a as f64).collect();
        let sy64: Vec<f64> = sy32.iter().map(|&a| a as f64).collect();

        let x32 = LorentzVec::<f32>::from_spatial(sx32);
        let y32 = LorentzVec::<f32>::from_spatial(sy32);
        let x64 = LorentzVec::<f64>::from_spatial(&sx64);
        let y64 = LorentzVec::<f64>::from_spatial(&sy64);

        let v32 = log_map_strict(x32.view(), y32.view());
        let v64 = log_map_strict(x64.view(), y64.view());

        prop_assert_eq!(v32.len(), v64.len());

        // Envelope: inner-product slack `ε_f32 · max(t²)` propagates through
        // `d = asinh(√(u(2+u)))` (sqrt-amplified at small d) and the final
        // `(d/sinh d) · (y − cosh_d · x)` scaling for spatial slots; v[0]
        // additionally inherits the dot-product accumulation slack
        // `~ε_f32 · max(|x_s|) · max(|v_s|) · dim`.
        let max_t = x64.time().max(y64.time());
        let inner_slack = 32.0 * (f32::EPSILON as f64) * max_t.powi(2).max(1.0);
        let slack = inner_slack.sqrt() + 32.0 * (f32::EPSILON as f64) * max_t;
        for (i, (&a, &b)) in v32.iter().zip(v64.iter()).enumerate() {
            let diff = (a - b).abs();
            prop_assert!(
                diff < slack,
                "v[{i}]: v32={a} v64={b} diff={diff} slack={slack}",
            );
        }
    }
}

// ===========================================================================
// Phase 6: distance_batch property tests (public API)
// ===========================================================================
//
// `src/batch.rs::tests` has the unit-level shape contracts and bit-exact
// agreement checks at fixed pairs. Tests below re-cover the integration
// boundary across random inputs and ship the Phase-6 fp32-vs-fp64
// cross-storage parity at landing time.

#[test]
fn distance_batch_empty_candidates_returns_empty_box_f64() {
    let q = LorentzVec::<f64>::origin(4);
    let ds = distance_batch::<f64>(q.view(), &[]);
    assert_eq!(ds.len(), 0);
}

#[test]
fn distance_batch_empty_candidates_returns_empty_box_f32() {
    let q = LorentzVec::<f32>::origin(4);
    let ds = distance_batch::<f32>(q.view(), &[]);
    assert_eq!(ds.len(), 0);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `distance_batch` is per-pair `distance_exact` lifted into one
    /// allocation — every result element must be bit-equal to the per-pair
    /// API. Load-bearing: index-layer code that migrates a hand-loop
    /// calling `distance_exact` to `distance_batch` must observe identical
    /// KNN ranking. A ULP shift here would propagate to ordinal differences
    /// at the noise floor.
    #[test]
    fn distance_batch_matches_per_pair_distance_exact_bit_exact_f64(
        spatial_q in proptest::collection::vec(-100.0_f64..100.0, 2..16),
        spatials_c in proptest::collection::vec(
            proptest::collection::vec(-100.0_f64..100.0, 2..16),
            0..16,
        ),
    ) {
        // Common dim: query's len ∩ each candidate's len.
        let dim = spatials_c.iter().fold(spatial_q.len(), |acc, s| acc.min(s.len()));
        prop_assume!(dim >= 2);

        let q = LorentzVec::<f64>::from_spatial(&spatial_q[..dim]);
        let cands_owned: Vec<_> = spatials_c
            .iter()
            .map(|s| LorentzVec::<f64>::from_spatial(&s[..dim]))
            .collect();
        let cands: Vec<_> = cands_owned.iter().map(LorentzVec::view).collect();

        let ds = distance_batch(q.view(), &cands);
        prop_assert_eq!(ds.len(), cands.len());
        for (i, c) in cands.iter().enumerate() {
            let d_pair = distance_exact(q.view(), *c);
            prop_assert_eq!(
                ds[i].to_bits(),
                d_pair.to_bits(),
                "i={}: batch={} per_pair={}",
                i, ds[i], d_pair,
            );
        }
    }
}

// ---------- f32 vs f64 cross-storage parity for distance_batch (Phase-6 convention at landing) ----------
//
// The batch fn delegates per-pair to `distance_exact`, so the envelope
// inherits directly from `distance_exact_storage_consistency_f32_vs_f64`'s
// shape: per-element `√(inner_slack) + ε`. Phrased per-element here so a
// future divergence (e.g., a SIMD-across-candidates path that changes the
// per-element rounding chain) gets caught at this granularity.

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn distance_batch_storage_consistency_f32_vs_f64(
        spatial_q in proptest::collection::vec(-1e3_f32..1e3, 2..16),
        spatials_c in proptest::collection::vec(
            proptest::collection::vec(-1e3_f32..1e3, 2..16),
            0..16,
        ),
    ) {
        let dim = spatials_c.iter().fold(spatial_q.len(), |acc, s| acc.min(s.len()));
        prop_assume!(dim >= 2);

        let sq32 = &spatial_q[..dim];
        let sq64: Vec<f64> = sq32.iter().map(|&v| v as f64).collect();
        let cs32: Vec<&[f32]> = spatials_c.iter().map(|s| &s[..dim]).collect();
        let cs64: Vec<Vec<f64>> = cs32
            .iter()
            .map(|s| s.iter().map(|&v| v as f64).collect())
            .collect();

        let q32 = LorentzVec::<f32>::from_spatial(sq32);
        let q64 = LorentzVec::<f64>::from_spatial(&sq64);
        let cands32_owned: Vec<_> = cs32.iter().map(|s| LorentzVec::<f32>::from_spatial(s)).collect();
        let cands64_owned: Vec<_> = cs64.iter().map(|s| LorentzVec::<f64>::from_spatial(s)).collect();
        let cands32: Vec<_> = cands32_owned.iter().map(LorentzVec::view).collect();
        let cands64: Vec<_> = cands64_owned.iter().map(LorentzVec::view).collect();

        let ds32 = distance_batch(q32.view(), &cands32);
        let ds64 = distance_batch(q64.view(), &cands64);

        prop_assert_eq!(ds32.len(), ds64.len());

        for (i, (&d32, &d64)) in ds32.iter().zip(ds64.iter()).enumerate() {
            // Per-element envelope: matches `distance_exact_storage_consistency_f32_vs_f64`.
            // `f32` storage's t-roundoff propagates into u via the inner-product
            // envelope (`~ε_fp32·max(t²)`). The asinh∘sqrt chain has
            // `dd/du = 1/sinh(d)`, so an absolute Δu becomes Δu/sinh(d) in
            // d-units; at d → 0 this collapses to `√(Δu/2)`.
            let max_t_sq = q64.time().powi(2).max(cands64[i].time().powi(2));
            let inner_slack = 16.0 * (f32::EPSILON as f64) * max_t_sq.max(1.0);
            let slack = inner_slack.sqrt() + 16.0 * f64::EPSILON;
            prop_assert!(
                (d32 - d64).abs() < slack,
                "i={}: d32={} d64={} diff={} slack={}",
                i, d32, d64, (d32 - d64).abs(), slack,
            );
        }
    }
}

// ===========================================================================
// Phase 6: bytemuck::Pod round-trip (storage type → bytes → storage)
// ===========================================================================
//
// Per `.plans/lorentz_vec.md` Phase 6: "Verify `bytemuck::Pod` round-trip on
// the storage type (storage f32/f64 → bytes → storage round-trips bit-exact)."
//
// Pins:
//   1. The Pod bound on `LorentzScalar` (spec §2) — load-bearing for the
//      `#[repr(C)]` storage struct that lands in Phase 7.
//   2. Bit-exact byte round-trip preserves the full f32/f64 bit pattern,
//      including non-canonical NaN payloads. Some platforms canonicalize NaN
//      through float arithmetic, but `bytemuck::cast_slice` is a pure memcpy
//      and must preserve bits.
//   3. Slice-to-slice cast round-trips through a `LorentzVec` constructor
//      via the documented persistence path — closes the loop on the Phase-7
//      mmap-friendly story before that phase's actual layout work lands.
//
// Storage scalars are f32 / f64 from stdlib; bytemuck's existing impls
// satisfy Pod. The tests assert *behavior* rather than impl correctness —
// a future regression in our trait bound or in bytemuck's impl surface
// fails these.

#[test]
fn bytemuck_pod_roundtrip_f32_storage_preserves_bits() {
    // Span the dynamic range: signed zero, denormal-edge, near-overflow.
    let original: [f32; 9] = [
        0.0_f32,
        -0.0,
        1.0,
        -1.5,
        f32::MIN_POSITIVE,
        f32::MAX,
        1e-30,
        -std::f32::consts::PI,
        f32::EPSILON,
    ];
    let bytes: &[u8] = bytemuck::cast_slice::<f32, u8>(&original);
    assert_eq!(bytes.len(), original.len() * std::mem::size_of::<f32>());
    let recovered: &[f32] = bytemuck::cast_slice::<u8, f32>(bytes);
    for (i, (&a, &b)) in original.iter().zip(recovered.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "i={i}: a={a} b={b}");
    }
}

#[test]
fn bytemuck_pod_roundtrip_f64_storage_preserves_bits() {
    let original: [f64; 9] = [
        0.0_f64,
        -0.0,
        1.0,
        -1.5,
        f64::MIN_POSITIVE,
        f64::MAX,
        1e-300,
        -std::f64::consts::PI,
        f64::EPSILON,
    ];
    let bytes: &[u8] = bytemuck::cast_slice::<f64, u8>(&original);
    assert_eq!(bytes.len(), original.len() * std::mem::size_of::<f64>());
    let recovered: &[f64] = bytemuck::cast_slice::<u8, f64>(bytes);
    for (i, (&a, &b)) in original.iter().zip(recovered.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "i={i}: a={a} b={b}");
    }
}

#[test]
fn bytemuck_pod_roundtrip_preserves_nan_payload_f32() {
    // Custom NaN with non-canonical payload. Pure memcpy through bytemuck
    // must preserve the bit pattern verbatim — distinguishes the Pod
    // round-trip from a float-arithmetic round-trip (which may canonicalize
    // NaN on some platforms).
    let nan_payload = f32::from_bits(0x7FC0_DEAD);
    assert!(nan_payload.is_nan());
    let original = [1.0_f32, nan_payload, -2.0, f32::NAN];
    let bytes: &[u8] = bytemuck::cast_slice::<f32, u8>(&original);
    let recovered: &[f32] = bytemuck::cast_slice::<u8, f32>(bytes);
    assert_eq!(recovered[0].to_bits(), 1.0_f32.to_bits());
    assert_eq!(recovered[1].to_bits(), nan_payload.to_bits());
    assert_eq!(recovered[2].to_bits(), (-2.0_f32).to_bits());
    assert_eq!(recovered[3].to_bits(), f32::NAN.to_bits());
}

#[test]
fn bytemuck_pod_roundtrip_preserves_nan_payload_f64() {
    let nan_payload = f64::from_bits(0x7FF8_0000_DEAD_BEEF);
    assert!(nan_payload.is_nan());
    let original = [1.0_f64, nan_payload, -2.0, f64::NAN];
    let bytes: &[u8] = bytemuck::cast_slice::<f64, u8>(&original);
    let recovered: &[f64] = bytemuck::cast_slice::<u8, f64>(bytes);
    assert_eq!(recovered[0].to_bits(), 1.0_f64.to_bits());
    assert_eq!(recovered[1].to_bits(), nan_payload.to_bits());
    assert_eq!(recovered[2].to_bits(), (-2.0_f64).to_bits());
    assert_eq!(recovered[3].to_bits(), f64::NAN.to_bits());
}

#[test]
fn bytemuck_pod_roundtrip_through_lorentzvec_constructor_f32() {
    // Full round-trip via the documented persistence path:
    //   LorentzVec → flat [time, spatial...] → cast_slice<f32, u8> → bytes
    //   → cast_slice<u8, f32> → from_slice_unchecked → LorentzVec.
    //
    // Spec §3 fixes `data[0] = time` and `data[1..]` = spatial. This is
    // the wire format Phase 7's mmap layout will adopt; pinning the
    // round-trip now closes the loop early.
    let original = LorentzVec::<f32>::from_spatial(&[3.0_f32, 4.0, -2.0, 0.5]);

    // Build the flat slice the way persistence would.
    let mut flat: Vec<f32> = Vec::with_capacity(original.dim() + 1);
    flat.push(original.time());
    flat.extend_from_slice(original.spatial());

    let bytes: &[u8] = bytemuck::cast_slice::<f32, u8>(&flat);
    assert_eq!(bytes.len(), flat.len() * 4);
    let back: &[f32] = bytemuck::cast_slice::<u8, f32>(bytes);

    let recovered = LorentzVec::<f32>::from_slice_unchecked(back);
    assert_eq!(recovered.dim(), original.dim());
    assert_eq!(recovered.time().to_bits(), original.time().to_bits());
    for (i, (&a, &b)) in recovered
        .spatial()
        .iter()
        .zip(original.spatial())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "spatial[{i}]");
    }
}

#[test]
fn bytemuck_pod_roundtrip_through_lorentzvec_constructor_f64() {
    let original = LorentzVec::<f64>::from_spatial(&[3.0_f64, 4.0, -2.0, 0.5]);

    let mut flat: Vec<f64> = Vec::with_capacity(original.dim() + 1);
    flat.push(original.time());
    flat.extend_from_slice(original.spatial());

    let bytes: &[u8] = bytemuck::cast_slice::<f64, u8>(&flat);
    assert_eq!(bytes.len(), flat.len() * 8);
    let back: &[f64] = bytemuck::cast_slice::<u8, f64>(bytes);

    let recovered = LorentzVec::<f64>::from_slice_unchecked(back);
    assert_eq!(recovered.dim(), original.dim());
    assert_eq!(recovered.time().to_bits(), original.time().to_bits());
    for (i, (&a, &b)) in recovered
        .spatial()
        .iter()
        .zip(original.spatial())
        .enumerate()
    {
        assert_eq!(a.to_bits(), b.to_bits(), "spatial[{i}]");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Random-input round-trip: any finite f32 spatial part survives the
    /// `cast_slice → cast_slice → from_slice_unchecked` path bit-exactly.
    #[test]
    fn bytemuck_pod_roundtrip_lorentzvec_random_f32(
        spatial in proptest::collection::vec(-1e6_f32..1e6, 2..32),
    ) {
        let original = LorentzVec::<f32>::from_spatial(&spatial);
        let mut flat: Vec<f32> = Vec::with_capacity(original.dim() + 1);
        flat.push(original.time());
        flat.extend_from_slice(original.spatial());

        let bytes: &[u8] = bytemuck::cast_slice::<f32, u8>(&flat);
        let back: &[f32] = bytemuck::cast_slice::<u8, f32>(bytes);
        let recovered = LorentzVec::<f32>::from_slice_unchecked(back);

        prop_assert_eq!(recovered.dim(), original.dim());
        prop_assert_eq!(recovered.time().to_bits(), original.time().to_bits());
        for (i, (&a, &b)) in recovered.spatial().iter().zip(original.spatial()).enumerate() {
            prop_assert_eq!(a.to_bits(), b.to_bits(), "spatial[{}]", i);
        }
    }

    #[test]
    fn bytemuck_pod_roundtrip_lorentzvec_random_f64(
        spatial in proptest::collection::vec(-1e10_f64..1e10, 2..32),
    ) {
        let original = LorentzVec::<f64>::from_spatial(&spatial);
        let mut flat: Vec<f64> = Vec::with_capacity(original.dim() + 1);
        flat.push(original.time());
        flat.extend_from_slice(original.spatial());

        let bytes: &[u8] = bytemuck::cast_slice::<f64, u8>(&flat);
        let back: &[f64] = bytemuck::cast_slice::<u8, f64>(bytes);
        let recovered = LorentzVec::<f64>::from_slice_unchecked(back);

        prop_assert_eq!(recovered.dim(), original.dim());
        prop_assert_eq!(recovered.time().to_bits(), original.time().to_bits());
        for (i, (&a, &b)) in recovered.spatial().iter().zip(original.spatial()).enumerate() {
            prop_assert_eq!(a.to_bits(), b.to_bits(), "spatial[{}]", i);
        }
    }
}

// ===========================================================================
// Phase 6 CI tripwire: every public compute fn must ship a fp32-vs-fp64
// storage parity proptest in this file
// ===========================================================================
//
// Promotes the "cross-storage convention applied at landing" rule (see
// Phase 6 in `.plans/lorentz_vec.md`) to a CI-enforced check: a future
// `pub use crate::foo::new_compute` that lacks
// `new_compute_storage_consistency_f32_vs_f64` (or `_bit_exact` variant)
// fails the build at test time.
//
// Mechanism: discover compute fns by parsing `pub use` lines from `lib.rs`
// and `training/mod.rs`; for each, search this file's source for the
// expected proptest name. A static skip-list filters non-compute
// re-exports (types and helpers) by name.
//
// Robust to the obvious failure mode (forgetting to add the proptest), and
// surfaces a clear error message when it fails. Brittle to multi-line
// `pub use { … };` blocks — an explicit self-test
// (`parse_pub_use_names_handles_codebase_styles`) keeps the parser honest.

/// Names appearing in `pub use` re-exports that are NOT public compute fns
/// and therefore do not require fp32-vs-fp64 storage parity proptests.
///
/// Adding a new non-compute re-export (e.g. a new accessor type) means
/// adding it here so the tripwire doesn't false-positive. Adding a new
/// public compute fn means NOT adding it here — instead, ship the parity
/// proptest.
const NON_COMPUTE_REEXPORTS: &[&str] = &[
    "LorentzScalar",
    "LorentzVec",
    "LorentzVecRef",
    "project_unchecked",
];

/// Parse `pub use crate::foo::xxx;` and `pub use crate::foo::{a, b};` lines
/// from a Rust source string, returning the named symbols. Skips
/// `pub mod`-style declarations.
///
/// Crude line-scanner — handles the codebase's current re-export style.
/// Multi-line `pub use { … };` blocks would need a real parser, but the
/// current crate doesn't use them and the convention test asserts the
/// parser found something to keep this honest.
fn parse_pub_use_names(src: &str) -> Vec<String> {
    let mut names = Vec::new();
    for raw in src.lines() {
        let line = raw.trim();
        if let Some(rest) = line.strip_prefix("pub use ") {
            let rest = rest.trim_end_matches(';').trim();
            if let Some(brace_open) = rest.find('{') {
                if let Some(brace_close) = rest.rfind('}') {
                    let inside = &rest[brace_open + 1..brace_close];
                    for name in inside.split(',') {
                        // Drop `as bar` rename suffixes if present (none today).
                        // `split_whitespace` already skips leading whitespace,
                        // so an explicit `trim()` is redundant.
                        let name = name.split_whitespace().next().unwrap_or("");
                        if !name.is_empty() {
                            names.push(name.to_string());
                        }
                    }
                }
            } else {
                // Single-name re-export: take the last `::`-separated segment.
                if let Some(last) = rest.rsplit("::").next() {
                    let last = last.split_whitespace().next().unwrap_or("");
                    if !last.is_empty() {
                        names.push(last.to_string());
                    }
                }
            }
        }
    }
    names
}

#[test]
fn parse_pub_use_names_handles_codebase_styles() {
    // Self-test for the line scanner — pinning representative shapes avoids
    // the meta-test silently failing on a parser regression.
    let sample = r#"
        // doc line
        pub use crate::distance::{distance_exact, distance_fast};
        pub use crate::transport::parallel_transport;
        pub use maps::log_map_strict;
        pub mod training;
        // pub use commented::out;
    "#;
    let names = parse_pub_use_names(sample);
    assert!(names.contains(&"distance_exact".to_string()));
    assert!(names.contains(&"distance_fast".to_string()));
    assert!(names.contains(&"parallel_transport".to_string()));
    assert!(names.contains(&"log_map_strict".to_string()));
    // `pub mod` is not `pub use`.
    assert!(!names.contains(&"training".to_string()));
    // A leading `// ` makes `strip_prefix("pub use ")` fail.
    assert!(!names.contains(&"out".to_string()));
}

#[test]
fn each_public_compute_fn_has_storage_parity_proptest() {
    let lib_rs = include_str!("../src/lib.rs");
    let training_mod_rs = include_str!("../src/training/mod.rs");
    let property_rs = include_str!("./property.rs");

    let mut compute_fns: Vec<String> = Vec::new();
    for src in [lib_rs, training_mod_rs] {
        for name in parse_pub_use_names(src) {
            if NON_COMPUTE_REEXPORTS.contains(&name.as_str()) {
                continue;
            }
            if !compute_fns.contains(&name) {
                compute_fns.push(name);
            }
        }
    }

    // Sanity: parser actually found something. If this fails, either the
    // re-export style changed or the parser is broken — either way, the
    // tripwire is silently inert until fixed.
    assert!(
        !compute_fns.is_empty(),
        "tripwire parser found no compute fns; re-export style changed or parser broken",
    );

    // Belt-and-suspenders: every compute fn we discover ships its parity
    // test. The `_bit_exact` variant is accepted (parallel_transport uses it
    // since its reproject-every-call path is bit-exact across storages — a
    // strictly tighter contract than the envelope-based parity).
    for fn_name in &compute_fns {
        let needle_envelope = format!("fn {fn_name}_storage_consistency_f32_vs_f64(");
        let needle_bitexact = format!("fn {fn_name}_storage_consistency_f32_vs_f64_bit_exact(");
        let found =
            property_rs.contains(&needle_envelope) || property_rs.contains(&needle_bitexact);
        assert!(
            found,
            "Public compute fn `{fn_name}` lacks fp32-vs-fp64 storage parity proptest in \
             `tests/property.rs`. Expected `{fn_name}_storage_consistency_f32_vs_f64` \
             (or `_bit_exact` variant). \
             See `.plans/lorentz_vec.md` Phase 6 'cross-storage convention applied at landing'.",
        );
    }
}

// ===========================================================================
// Phase 7: LorentzVecRef public surface — panic contracts + mmap simulation
// ===========================================================================
//
// Pins the borrowed-view path that public compute APIs consume post-Phase-7.
// `tests/property.rs::bytemuck_pod_roundtrip_*` already pinned Phase-6's
// owned-side persistence loop; this section closes the loop on the
// **zero-copy** path through `LorentzVecRef::from_slice_unchecked` —
// the actual production mmap-loader path. (Owned `from_slice_unchecked`
// allocates + memcpys; ref `from_slice_unchecked` doesn't.)

// ---------- Public-API panic contracts on LorentzVecRef ----------

#[test]
#[should_panic(expected = "length 0 < 2")]
fn ref_from_slice_unchecked_panics_on_empty_f64() {
    let raw: [f64; 0] = [];
    let _ = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
}

#[test]
#[should_panic(expected = "length 1 < 2")]
fn ref_from_slice_unchecked_panics_on_one_f64() {
    let raw = [1.0_f64];
    let _ = LorentzVecRef::<f64>::from_slice_unchecked(&raw);
}

#[test]
#[should_panic(expected = "length 1 < 2")]
fn ref_from_slice_unchecked_panics_on_one_f32() {
    let raw = [1.0_f32];
    let _ = LorentzVecRef::<f32>::from_slice_unchecked(&raw);
}

// ---------- view() round-trip preserves layout (and DOES NOT allocate) ----------

#[test]
fn view_preserves_layout_at_public_boundary() {
    // The owned-side test in `vec.rs::tests::view_round_trips_layout_bit_exact`
    // pins `view()` against the crate-internal data() escape hatch. Here we
    // re-pin the same property at the public-API boundary — `view()` exposes
    // exactly what the compute kernels consume: time + spatial.
    let v = LorentzVec::<f64>::from_spatial(&[3.0_f64, 4.0, -1.5, 0.5]);
    let r = v.view();
    assert_eq!(r.dim(), v.dim());
    assert_eq!(r.time().to_bits(), v.time().to_bits());
    assert_eq!(r.spatial().len(), v.spatial().len());
    for (i, (&a, &b)) in r.spatial().iter().zip(v.spatial()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "spatial[{i}]");
    }
}

// ---------- distance_exact agrees: owned via view() == ref via from_slice_unchecked ----------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// `distance_exact` must produce the same f64 value whether the inputs
    /// come through `LorentzVec::view()` (owned-side path) or
    /// `LorentzVecRef::from_slice_unchecked` (mmap-side path) over the same
    /// flat layout. Bit-exact: both routes feed the same `&[S]` to the same
    /// kernel.
    ///
    /// Load-bearing: index-layer code that reads from mmap and code that
    /// builds in-memory `LorentzVec` instances must observe identical KNN
    /// ranking.
    #[test]
    fn distance_exact_agrees_owned_view_vs_ref_constructor_f64(
        spatial_x in proptest::collection::vec(-100.0_f64..100.0, 2..16),
        spatial_y in proptest::collection::vec(-100.0_f64..100.0, 2..16),
    ) {
        let dim = spatial_x.len().min(spatial_y.len());
        let x = LorentzVec::<f64>::from_spatial(&spatial_x[..dim]);
        let y = LorentzVec::<f64>::from_spatial(&spatial_y[..dim]);

        // Owned-path: take `view()` of the owned vectors.
        let d_via_view = distance_exact(x.view(), y.view());

        // Mmap-path: build flat `[time, spatial...]` slices and wrap directly.
        // Same `&[S]` content as the owned path, but no `Box<[S]>` indirection.
        let mut flat_x: Vec<f64> = Vec::with_capacity(dim + 1);
        flat_x.push(x.time());
        flat_x.extend_from_slice(x.spatial());
        let mut flat_y: Vec<f64> = Vec::with_capacity(dim + 1);
        flat_y.push(y.time());
        flat_y.extend_from_slice(y.spatial());
        let xr = LorentzVecRef::<f64>::from_slice_unchecked(&flat_x);
        let yr = LorentzVecRef::<f64>::from_slice_unchecked(&flat_y);
        let d_via_ref = distance_exact(xr, yr);

        prop_assert_eq!(
            d_via_view.to_bits(),
            d_via_ref.to_bits(),
            "owned-view path d={} vs ref-constructor path d={}",
            d_via_view, d_via_ref,
        );
    }
}

// ---------- Full mmap flow: bytes → cast_slice → ref → distance_exact ----------

#[test]
fn mmap_flow_bytes_to_distance_exact_f32() {
    // Simulate the production mmap loader: a `&[u8]` buffer (mmap-mapped)
    // gets cast to `&[f32]` via `bytemuck::cast_slice`, then sliced into
    // (dim+1)-sized rows, then wrapped as `LorentzVecRef::<f32>` and fed
    // straight into `distance_exact`. Pins the Phase-7 zero-copy contract:
    // no `Box<[f32]>` is allocated on the hot path.
    let dim = 8;
    let row_n = dim + 1;
    let q_owned = LorentzVec::<f32>::from_spatial(&[0.5_f32, -0.3, 0.2, 0.0, 1.0, 0.0, -0.5, 0.3]);
    let c_owned = LorentzVec::<f32>::from_spatial(&[0.6_f32, 0.1, -0.1, 0.5, -0.4, 0.7, 0.0, -0.2]);

    // Build a flat `[q_row, c_row]` arena — what mmap'd bytes would hold.
    let mut arena: Vec<f32> = Vec::with_capacity(2 * row_n);
    arena.push(q_owned.time());
    arena.extend_from_slice(q_owned.spatial());
    arena.push(c_owned.time());
    arena.extend_from_slice(c_owned.spatial());

    // Cast to bytes (the form mmap returns) and back — round-trips through
    // the `bytemuck::Pod` boundary that Phase 6 pinned. Bit-exact.
    let bytes: &[u8] = bytemuck::cast_slice::<f32, u8>(&arena);
    let flat: &[f32] = bytemuck::cast_slice::<u8, f32>(bytes);
    assert_eq!(flat.len(), 2 * row_n);

    // Slice the arena into rows; each row is a `LorentzVecRef` over a
    // distinct (dim+1)-element subslice. Zero-copy.
    let q_ref = LorentzVecRef::<f32>::from_slice_unchecked(&flat[0..row_n]);
    let c_ref = LorentzVecRef::<f32>::from_slice_unchecked(&flat[row_n..2 * row_n]);

    // Compute via the ref-only API. Result must be bit-equal to the
    // owned-vector path.
    let d_via_ref = distance_exact(q_ref, c_ref);
    let d_via_owned = distance_exact(q_owned.view(), c_owned.view());
    assert_eq!(
        d_via_ref.to_bits(),
        d_via_owned.to_bits(),
        "mmap path d={d_via_ref} vs owned path d={d_via_owned}",
    );
    assert!(d_via_ref.is_finite() && d_via_ref > 0.0);
}

#[test]
fn mmap_flow_bytes_to_distance_exact_f64() {
    let dim = 8;
    let row_n = dim + 1;
    let q_owned = LorentzVec::<f64>::from_spatial(&[0.5_f64, -0.3, 0.2, 0.0, 1.0, 0.0, -0.5, 0.3]);
    let c_owned = LorentzVec::<f64>::from_spatial(&[0.6_f64, 0.1, -0.1, 0.5, -0.4, 0.7, 0.0, -0.2]);

    let mut arena: Vec<f64> = Vec::with_capacity(2 * row_n);
    arena.push(q_owned.time());
    arena.extend_from_slice(q_owned.spatial());
    arena.push(c_owned.time());
    arena.extend_from_slice(c_owned.spatial());

    let bytes: &[u8] = bytemuck::cast_slice::<f64, u8>(&arena);
    let flat: &[f64] = bytemuck::cast_slice::<u8, f64>(bytes);
    assert_eq!(flat.len(), 2 * row_n);

    let q_ref = LorentzVecRef::<f64>::from_slice_unchecked(&flat[0..row_n]);
    let c_ref = LorentzVecRef::<f64>::from_slice_unchecked(&flat[row_n..2 * row_n]);

    let d_via_ref = distance_exact(q_ref, c_ref);
    let d_via_owned = distance_exact(q_owned.view(), c_owned.view());
    assert_eq!(d_via_ref.to_bits(), d_via_owned.to_bits());
    assert!(d_via_ref.is_finite() && d_via_ref > 0.0);
}

// ---------- Full mmap flow: distance_batch over an arena of refs ----------

#[test]
fn mmap_flow_distance_batch_over_arena_f32() {
    // Production-shaped flow: query is a `LorentzVec` (e.g. just-constructed
    // for this query), candidates are an arena of mmap'd rows. The batch
    // API consumes both via the ref-only surface.
    let dim = 4;
    let row_n = dim + 1;
    let n_cands = 5;

    // Build the candidate arena.
    let mut arena: Vec<f32> = Vec::with_capacity(n_cands * row_n);
    let mut owned_check: Vec<LorentzVec<f32>> = Vec::with_capacity(n_cands);
    for i in 0..n_cands {
        let s: Vec<f32> = (0..dim).map(|j| 0.1 * ((i + j) as f32) - 0.2).collect();
        let v = LorentzVec::<f32>::from_spatial(&s);
        arena.push(v.time());
        arena.extend_from_slice(v.spatial());
        owned_check.push(v);
    }

    // Cast bytes round-trip (pure memcpy through the Pod boundary).
    let bytes: &[u8] = bytemuck::cast_slice::<f32, u8>(&arena);
    let flat: &[f32] = bytemuck::cast_slice::<u8, f32>(bytes);

    // Slice into refs without allocating `Box<[f32]>` per row.
    let cand_refs: Vec<LorentzVecRef<f32>> = (0..n_cands)
        .map(|i| LorentzVecRef::<f32>::from_slice_unchecked(&flat[i * row_n..(i + 1) * row_n]))
        .collect();

    let q = LorentzVec::<f32>::origin(dim);
    let ds = distance_batch(q.view(), &cand_refs);
    assert_eq!(ds.len(), n_cands);

    // Bit-exact agreement with the owned-path batch (via owned-views).
    let owned_views: Vec<_> = owned_check.iter().map(LorentzVec::view).collect();
    let ds_owned = distance_batch(q.view(), &owned_views);
    for i in 0..n_cands {
        assert_eq!(
            ds[i].to_bits(),
            ds_owned[i].to_bits(),
            "i={i}: mmap-path d={} vs owned-path d={}",
            ds[i],
            ds_owned[i],
        );
    }
}

// ---------- Ref bit-equality across owned-clone construction paths ----------

#[test]
fn ref_view_is_observable_borrow_not_copy() {
    // `view()` must borrow the owned storage; mutating the owned (via
    // re-construction at the same heap location is hard to test, but at
    // least: the ref's `data().as_ptr()` must equal the owned's, so any
    // future change that smuggles a `Vec`-backed buffer through `view()`
    // gets caught here at the public boundary too — not just `vec.rs`.
    let v = LorentzVec::<f64>::from_spatial(&[1.0_f64, 2.0, 3.0]);
    let r = v.view();
    let v_ptr = bytemuck::cast_slice::<f64, u8>(r.spatial()).as_ptr();
    let owned_ptr = bytemuck::cast_slice::<f64, u8>(v.spatial()).as_ptr();
    assert_eq!(
        v_ptr, owned_ptr,
        "view() must borrow, not copy, the spatial slice"
    );
}

// ---------- Ref-constructor and view() yield the same compute results ----------

#[test]
fn ref_from_slice_and_view_compute_identically_across_apis() {
    // Build via both paths (owned → view, and direct from a flat arena
    // built independently) and verify every public compute fn produces
    // the same f64 result. Belt-and-suspenders: the per-fn proptests pin
    // the algebra; this test pins the API-routing surface itself.
    let dim = 4;
    let q_owned = LorentzVec::<f64>::from_spatial(&[0.5_f64, -0.3, 0.2, 0.0]);
    let p_owned = LorentzVec::<f64>::from_spatial(&[0.6_f64, 0.1, -0.1, 0.5]);

    // Mmap path: build flat slices.
    let mut q_flat: Vec<f64> = Vec::with_capacity(dim + 1);
    q_flat.push(q_owned.time());
    q_flat.extend_from_slice(q_owned.spatial());
    let mut p_flat: Vec<f64> = Vec::with_capacity(dim + 1);
    p_flat.push(p_owned.time());
    p_flat.extend_from_slice(p_owned.spatial());
    let q_ref_mmap = LorentzVecRef::<f64>::from_slice_unchecked(&q_flat);
    let p_ref_mmap = LorentzVecRef::<f64>::from_slice_unchecked(&p_flat);

    // Owned path: take views.
    let q_ref_owned = q_owned.view();
    let p_ref_owned = p_owned.view();

    // distance_exact / distance_fast — bit-equal across the two routes.
    assert_eq!(
        distance_exact(q_ref_mmap, p_ref_mmap).to_bits(),
        distance_exact(q_ref_owned, p_ref_owned).to_bits(),
    );
    assert_eq!(
        distance_fast(q_ref_mmap, p_ref_mmap).to_bits(),
        distance_fast(q_ref_owned, p_ref_owned).to_bits(),
    );

    // log_map and exp_map — agree componentwise bit-exactly across paths.
    let log_mmap = log_map(q_ref_mmap, p_ref_mmap);
    let log_owned = log_map(q_ref_owned, p_ref_owned);
    for (a, b) in log_mmap.iter().zip(log_owned.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    let v = vec![0.0_f64, 0.5, -0.3, 0.0, 0.0];
    let exp_mmap = exp_map(q_ref_mmap, &v);
    let exp_owned = exp_map(q_ref_owned, &v);
    assert_eq!(exp_mmap.time().to_bits(), exp_owned.time().to_bits());
    for (&a, &b) in exp_mmap.spatial().iter().zip(exp_owned.spatial()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }

    // parallel_transport — bit-equal across paths.
    let pt_mmap = parallel_transport(q_ref_mmap, p_ref_mmap, &v);
    let pt_owned = parallel_transport(q_ref_owned, p_ref_owned, &v);
    for (a, b) in pt_mmap.iter().zip(pt_owned.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
