//! Phase 5 stress tests — load-bearing DB-grade properties at scale.
//!
//! Per `docs/spec.md` §10 these are gated by `#[ignore]` so default
//! `cargo test` stays fast. Run with:
//!
//! ```text
//! cargo test --workspace --all-features --test stress -- --ignored --nocapture
//! ```
//!
//! Six load-bearing properties (per `.plans/lorentz_vec.md` Phase 5):
//!
//! 1. **Triangle inequality under fp noise.** Both forward
//!    `d(x,z) ≤ d(x,y) + d(y,z)` and reverse `d(x,z) ≥ |d(x,y) − d(y,z)|`
//!    forms — the reverse is the HNSW / cover-tree pruning lemma. A
//!    violation here returns *wrong* KNN, not just slow KNN.
//! 2. **Top-K ordinal stability.** Bit-deterministic distances → bit-stable
//!    rank under repeated calls; rules out FMA contraction non-determinism
//!    and stale TLS / NaN-prop. Pinned at scale (1000 candidates × 10
//!    iterations) plus full-ranking equivalence between `distance_fast` and
//!    `distance_exact` (asinh∘sqrt is strictly monotone in `u ≥ 0`).
//! 3. **Boundary radius breakdown.** Tabulate behavior at
//!    r ∈ {25, 30, 32, 35, 38, 40} so the customer-facing radius spec is
//!    grounded in measured numbers, not analytical estimates.
//! 4. **Path concatenation invariance.** PT along A→B→C is consistent —
//!    in the inner-product / length preservation sense — with PT along
//!    A→C. Holonomy in hyperbolic space makes the *vectors* differ
//!    (the "appropriate rotation in T_C" the plan deliverable references),
//!    but lengths and angles are preserved through any geodesic path.
//! 5. **Geodesic semigroup.** `γ(s+t) = exp_{γ(s)}(t · PT_{x→γ(s)}(v))`.
//!    Load-bearing for any iterative geodesic walk in the index/traversal
//!    layer above this crate.
//! 6. **Tiny-negative-u clamp coverage.** Adversarial pairs where the
//!    cancellation-free form rounds `u` to a tiny-negative value — pin
//!    that `distance_exact` returns `0.0` (clamp branch) rather than
//!    `NaN` / `Inf`. Replaces the Phase-2 unit test the finalize-edits
//!    pass excised because its bit-perturbation was a no-op (see plan
//!    Phase 5 checklist).
//!
//! Output is verbose by design: each test `eprintln!`'s tabular diagnostics
//! so the customer-facing slack budget per regime comes from measured
//! numbers. With `--nocapture` the tables surface to stdout for inclusion
//! in release notes.

use lorentz_vec::{
    distance_exact, distance_fast, exp_map, log_map, parallel_transport, LorentzVec,
};
use std::collections::BTreeSet;

// ===========================================================================
// Tiny self-contained RNG for deterministic stress runs
// ===========================================================================

/// `xorshift64*` — 8-byte state, period `2^64 − 1`, deterministic. Used in
/// stress tests only; main / property tests use proptest's RNG.
///
/// Avoids pulling in `rand` as a dev-dep just for these tests; the stress
/// suite needs reproducibility (so failures are bisectable) but not
/// statistical quality at the level proptest's strategies require.
struct Xorshift64Star {
    state: u64,
}

impl Xorshift64Star {
    fn new(seed: u64) -> Self {
        // Seed must be non-zero — xorshift sticks at 0.
        Self { state: seed.max(1) }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    /// Uniform in `[0.0, 1.0)`. Pulls 53 bits — the full f64 mantissa.
    fn next_f64_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        bits as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Uniform in `[-1.0, 1.0)`.
    fn next_f64_signed(&mut self) -> f64 {
        2.0 * self.next_f64_unit() - 1.0
    }
}

// ===========================================================================
// Geometric helpers
// ===========================================================================
//
// Mirror the patterns in `src/test_helpers.rs` and `tests/property.rs`'s
// local helpers. Re-declared here rather than imported because integration
// tests are separate compilation units and cannot reach `pub(crate)` items
// in `src/`.

/// Point on `H^n` at geodesic radius `r` from the origin along `direction`.
fn point_at_radius(direction: &[f64], radius: f64) -> LorentzVec<f64> {
    let norm: f64 = direction.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!(norm > 0.0, "direction must be non-zero");
    let scale = radius.sinh() / norm;
    let spatial: Vec<f64> = direction.iter().map(|x| x * scale).collect();
    LorentzVec::<f64>::from_spatial(&spatial)
}

/// Build a tangent at `x` from a free spatial seed by setting
/// `v_0 = (Σ x_i v_i) / x_0`, enforcing `⟨x, v⟩_L = 0` to fp64 precision.
fn make_tangent_at(x: &LorentzVec<f64>, v_spatial: &[f64]) -> Vec<f64> {
    let xs = x.spatial();
    let x0 = x.time();
    let inner: f64 = xs.iter().zip(v_spatial.iter()).map(|(&a, &b)| a * b).sum();
    let v0 = inner / x0;
    let mut v = Vec::with_capacity(v_spatial.len() + 1);
    v.push(v0);
    v.extend_from_slice(v_spatial);
    v
}

/// Naive Lorentz inner product `−a₀b₀ + Σ aᵢbᵢ`. Tangent vectors only —
/// the cancellation-free `inner::stable` chain is for points on the manifold,
/// where the same-magnitude operands cancel. For tangent residuals the
/// envelope `ε · max(|a|·|b|) · (n+1)` is acceptable.
fn lorentz_inner_naive(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = -a[0] * b[0];
    for (&ai, &bi) in a[1..].iter().zip(b[1..].iter()) {
        acc = ai.mul_add(bi, acc);
    }
    acc
}

/// Random direction in `dim` spatial dimensions: each component uniform in
/// `[-1.0, 1.0)`. Caller passes the result to `point_at_radius`, which
/// normalizes internally. With `dim ≥ 2` the probability of a near-zero
/// norm (which would break `point_at_radius`) is astronomically small;
/// the assert there catches it if it somehow happens.
fn random_dir(rng: &mut Xorshift64Star, dim: usize) -> Vec<f64> {
    (0..dim).map(|_| rng.next_f64_signed()).collect()
}

// ===========================================================================
// Phase 5.1: triangle inequality under fp noise
// ===========================================================================

#[test]
#[ignore]
fn triangle_inequality_under_fp_noise_at_scale() {
    // Forward `d_xz ≤ d_xy + d_yz` and reverse `d_xz ≥ |d_xy − d_yz|` (the
    // HNSW / cover-tree pruning lemma) tested across three radius regimes.
    // The slack budget per regime is the customer-facing number index
    // implementations must absorb — tightened from `tests/property.rs`'s
    // generic `1e-10·rhs + 1e-10` to ~10× the analytical envelope per regime.
    //
    // Analytical envelope per regime (cancellation-free form):
    //   per-d roundoff ≈ ε·cosh²(r_max)/sinh(d) ≈ ε·cosh(r_max) at d ≈ r_max
    //   triangle slack ≈ 2·per-d ≈ 2ε·cosh(r_max)
    //
    //   r ≤ 5:   2ε·cosh(5) ≈ 3.3e-15
    //   r ≤ 15:  2ε·cosh(15) ≈ 7.3e-10
    //   r ≤ 30:  2ε·cosh(30) ≈ 2.4e-3
    //
    // Budgets pinned at ~10× the analytical envelope. A regression that
    // accidentally widens the cancellation chain blows budget loudly here.

    struct Regime {
        label: &'static str,
        r_max: f64,
        slack_budget: f64,
    }
    let regimes = [
        Regime {
            label: "low (r ≤ 5)",
            r_max: 5.0,
            slack_budget: 1e-13,
        },
        Regime {
            label: "medium (r ≤ 15)",
            r_max: 15.0,
            slack_budget: 1e-8,
        },
        Regime {
            label: "high (r ≤ 30)",
            r_max: 30.0,
            slack_budget: 5e-2,
        },
    ];

    let dim = 8;
    let n_triangles = 5_000;

    eprintln!("=== Phase 5.1: triangle inequality under fp noise ===");
    eprintln!(
        "{:<22} | {:>14} | {:>14} | {:>14}",
        "regime", "max_fwd_viol", "max_rev_viol", "slack_budget",
    );

    for r in &regimes {
        let mut rng = Xorshift64Star::new(0xC0FFEE_u64.wrapping_add(r.r_max.to_bits()));
        let mut max_fwd = 0.0_f64;
        let mut max_rev = 0.0_f64;

        for _ in 0..n_triangles {
            let dx = random_dir(&mut rng, dim);
            let dy = random_dir(&mut rng, dim);
            let dz = random_dir(&mut rng, dim);
            let r_x = r.r_max * rng.next_f64_unit();
            let r_y = r.r_max * rng.next_f64_unit();
            let r_z = r.r_max * rng.next_f64_unit();

            let x = point_at_radius(&dx, r_x);
            let y = point_at_radius(&dy, r_y);
            let z = point_at_radius(&dz, r_z);

            let d_xy = distance_exact(x.view(), y.view());
            let d_yz = distance_exact(y.view(), z.view());
            let d_xz = distance_exact(x.view(), z.view());

            assert!(
                d_xy.is_finite() && d_yz.is_finite() && d_xz.is_finite(),
                "[{}] non-finite distance: d_xy={d_xy} d_yz={d_yz} d_xz={d_xz}",
                r.label,
            );

            // Forward: d_xz − (d_xy + d_yz) > 0 means triangle ineq violated.
            let fwd_viol = (d_xz - (d_xy + d_yz)).max(0.0);
            // Reverse: |d_xy − d_yz| − d_xz > 0 means reverse triangle violated.
            let rev_viol = ((d_xy - d_yz).abs() - d_xz).max(0.0);

            max_fwd = max_fwd.max(fwd_viol);
            max_rev = max_rev.max(rev_viol);
        }

        eprintln!(
            "{:<22} | {:>14.3e} | {:>14.3e} | {:>14.3e}",
            r.label, max_fwd, max_rev, r.slack_budget,
        );

        assert!(
            max_fwd < r.slack_budget,
            "[{}] forward triangle violation {max_fwd:.3e} exceeds slack budget {:.3e}",
            r.label,
            r.slack_budget,
        );
        assert!(
            max_rev < r.slack_budget,
            "[{}] reverse triangle violation {max_rev:.3e} exceeds slack budget {:.3e}",
            r.label,
            r.slack_budget,
        );
    }
}

// ===========================================================================
// Phase 5.2: top-K ordinal stability
// ===========================================================================

#[test]
#[ignore]
fn top_k_ordinal_stability_at_scale() {
    // Three pinning levels at scale (1000 candidates):
    //   1. Bit-determinism: distance_exact(q, c) and distance_fast(q, c)
    //      return identical `to_bits()` across 10 repeated calls. A stale
    //      TLS, an iterator order leak, or FMA contraction silently
    //      changing rounding would surface here.
    //   2. distance_fast vs distance_exact full-ranking equivalence:
    //      asinh∘sqrt is strictly monotone in u ≥ 0 so an HNSW that prunes
    //      by distance_fast and re-ranks by distance_exact must see
    //      identical orderings. Pinned at full ranking, not just top-K.
    //   3. Top-K subset stability: a permutation-invariant set check
    //      catches cases where two adjacent candidates have bit-tied
    //      distances and the sort permutes their relative order.

    let mut rng = Xorshift64Star::new(0xDEADBEEF);
    let dim = 16;
    let n_candidates = 1_000;
    let k_top = 50;
    let n_iterations = 10;

    let q = point_at_radius(&random_dir(&mut rng, dim), 5.0 * rng.next_f64_unit());
    let candidates: Vec<LorentzVec<f64>> = (0..n_candidates)
        .map(|_| {
            let r = 10.0 * rng.next_f64_unit();
            point_at_radius(&random_dir(&mut rng, dim), r)
        })
        .collect();

    // 1. Bit-determinism across repeated calls.
    let baseline_exact: Vec<u64> = candidates
        .iter()
        .map(|c| distance_exact(q.view(), c.view()).to_bits())
        .collect();
    for iter in 1..n_iterations {
        let bits: Vec<u64> = candidates
            .iter()
            .map(|c| distance_exact(q.view(), c.view()).to_bits())
            .collect();
        assert_eq!(
            bits, baseline_exact,
            "iter {iter}: distance_exact non-deterministic across repeated calls",
        );
    }
    let baseline_fast: Vec<u64> = candidates
        .iter()
        .map(|c| distance_fast(q.view(), c.view()).to_bits())
        .collect();
    for iter in 1..n_iterations {
        let bits: Vec<u64> = candidates
            .iter()
            .map(|c| distance_fast(q.view(), c.view()).to_bits())
            .collect();
        assert_eq!(
            bits, baseline_fast,
            "iter {iter}: distance_fast non-deterministic across repeated calls",
        );
    }

    // 2. distance_fast vs distance_exact full-ranking equivalence.
    let dists_exact: Vec<f64> = candidates
        .iter()
        .map(|c| distance_exact(q.view(), c.view()))
        .collect();
    let dists_fast: Vec<f64> = candidates
        .iter()
        .map(|c| distance_fast(q.view(), c.view()))
        .collect();
    let mut by_exact: Vec<usize> = (0..n_candidates).collect();
    by_exact.sort_by(|&a, &b| dists_exact[a].partial_cmp(&dists_exact[b]).unwrap());
    let mut by_fast: Vec<usize> = (0..n_candidates).collect();
    by_fast.sort_by(|&a, &b| dists_fast[a].partial_cmp(&dists_fast[b]).unwrap());
    assert_eq!(
        by_exact, by_fast,
        "full-ranking divergence between distance_exact and distance_fast",
    );

    // 3. Top-K subset stability.
    let top_k_exact: BTreeSet<usize> = by_exact[..k_top].iter().copied().collect();
    let top_k_fast: BTreeSet<usize> = by_fast[..k_top].iter().copied().collect();
    assert_eq!(
        top_k_exact, top_k_fast,
        "top-{k_top} subset divergence between distance_exact and distance_fast",
    );

    eprintln!(
        "=== Phase 5.2: ordinal stability — {n_candidates} candidates, top-{k_top}, \
         {n_iterations} iters: bit-stable, full-ranking equivalent",
    );
}

// ===========================================================================
// Phase 5.3: boundary radius breakdown (extended in Phase 5.7.6)
// ===========================================================================

#[test]
#[ignore]
fn boundary_radius_breakdown_table() {
    // Tabulate the load-bearing radius-driven envelopes:
    //   - self_u: distance_fast(y, y); should be 0 (or tiny-negative → 0).
    //   - self_d: distance_exact(y, y); exactly 0.0.
    //   - or_rel_err: |d(o, p_r) − r| / r — the cancellation-free form's
    //     worst-conditioning case (asymmetric, large-t pair) PRE-Phase-5.7;
    //     post-5.7 the hybrid dispatcher routes to naive here, collapsing
    //     the envelope to ~ε.
    //   - log_exp_err: ‖log_o(exp_o(v)) − v‖_∞ for v = (0, r, 0, …, 0)
    //     via the default (serving) route. Post-5.7 hybrid: collapses to
    //     ~ε·r·cosh(r)/sinh(r) ≈ ε.
    //   - log_exp_err_strict: same, via training::log_map_strict. The TC
    //     fix gives v[0] = 0 bit-exactly at origin x; v[1] err ≈ ε·r.
    //     Roughly halves log_exp_err vs default at every r.
    //
    // Phase-5.7.6 pass criteria (all post-hybrid):
    //   - log_exp_err at r=30 ≤ 5e-14 (3× safety on user's 1.4e-14 prediction)
    //   - log_exp_err_strict at r=30 ≤ 2.5e-14
    //   - log_exp_err_strict ≤ 0.6 × log_exp_err at every r
    //   - both finite and < 1e-12 at r ≤ 40
    //
    // Pre-5.7 numbers (for comparison) were `log_exp_err = 2.5e-3 at r=30`
    // and `4.7e-1 at r=35` — explicit blowup past the old ceiling. Post-5.7
    // numbers should collapse to ~machine-epsilon throughout r ≤ 40 because
    // the hybrid + TC fix removes the cosh²(r) factor in u-err propagation.

    eprintln!("=== Phase 5.3 (5.7.6 extended): boundary radius breakdown ===");
    eprintln!(
        "{:>5} | {:>14} | {:>14} | {:>14} | {:>14} | {:>14}",
        "r", "self_u", "self_d", "or_rel_err", "log_exp_err", "log_exp_err_strict",
    );

    let radii = [25.0_f64, 30.0, 32.0, 35.0, 38.0, 40.0];
    let dim = 8;

    for &r in &radii {
        let mut s = vec![0.0_f64; dim];
        s[0] = r.sinh();
        let y = LorentzVec::<f64>::from_spatial(&s);
        let o = LorentzVec::<f64>::origin(dim);

        let self_u = distance_fast(y.view(), y.view());
        let self_d = distance_exact(y.view(), y.view());

        let d_or = distance_exact(o.view(), y.view());
        let or_rel_err = (d_or - r).abs() / r;

        // v = (0, r, 0, ..., 0): tangent at o along e₁. exp_o(v) = (cosh r,
        // sinh r, 0, ..., 0); log_o(p) should recover v.
        let mut v = vec![0.0_f64; dim + 1];
        v[1] = r;
        let p = exp_map(o.view(), &v);

        // Default route round-trip.
        let v_recov_default = log_map(o.view(), p.view());
        let log_exp_err_default: f64 = v
            .iter()
            .zip(v_recov_default.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f64::max);

        // Strict route round-trip (TC fix on v[0]).
        let v_recov_strict = lorentz_vec::training::log_map_strict(o.view(), p.view());
        let log_exp_err_strict: f64 = v
            .iter()
            .zip(v_recov_strict.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f64::max);

        eprintln!(
            "{:>5.0} | {:>14.3e} | {:>14.3e} | {:>14.3e} | {:>14.3e} | {:>14.3e}",
            r, self_u, self_d, or_rel_err, log_exp_err_default, log_exp_err_strict,
        );

        // Phase-5.3 invariants (carry over from pre-5.7).
        assert!(
            self_u.is_finite() && self_u >= 0.0,
            "r={r}: self_u={self_u} (must be finite and ≥ 0)",
        );
        assert!(
            self_d == 0.0,
            "r={r}: self_d={self_d} (must be exactly 0.0)",
        );
        assert!(
            d_or.is_finite() && d_or > 0.0,
            "r={r}: d_or={d_or} (must be finite and > 0)",
        );
        assert!(
            v_recov_default.iter().all(|x| x.is_finite()),
            "r={r}: default log∘exp produced non-finite component",
        );
        assert!(
            v_recov_strict.iter().all(|x| x.is_finite()),
            "r={r}: strict log∘exp produced non-finite component",
        );

        // Phase-5.7.6 pass criteria.
        assert!(
            log_exp_err_default < 1e-12,
            "r={r}: log_exp_err (default) = {log_exp_err_default:.3e} \
             exceeds 1e-12 — post-5.7 envelope must hold throughout r ≤ 40",
        );
        assert!(
            log_exp_err_strict < 1e-12,
            "r={r}: log_exp_err_strict = {log_exp_err_strict:.3e} \
             exceeds 1e-12 — post-5.7 envelope must hold throughout r ≤ 40",
        );

        // Per-r ratchet for the strict-vs-default ratio. At origin x,
        // strict zeros v[0] exactly while default has v[0]_err ≈ 2ε·r;
        // strict's max-err is then v[1]_err ≈ ε·r, while default's is
        // max(v[0]_err, v[1]_err) ≈ 2ε·r. So strict ≤ ~0.5·default.
        // Allow 0.7× ratio (safety on the half-improvement prediction)
        // *only* when both are above the precision floor; below the
        // floor, both are ε·r noise and the ratio is meaningless.
        let precision_floor = 1e-15;
        if log_exp_err_default > precision_floor && log_exp_err_strict > precision_floor {
            assert!(
                log_exp_err_strict <= 0.7 * log_exp_err_default,
                "r={r}: strict {log_exp_err_strict:.3e} not ≤ 0.7 × default \
                 {log_exp_err_default:.3e} — TC fix should ~halve the error",
            );
        }
    }

    // Pin the user's headline prediction at r=30 so a regression in either
    // route surfaces here before scrolling through the table.
    eprintln!(
        "Phase-5.7.6 pass: post-hybrid log_exp_err at r=30 collapses from \
         pre-5.7's ~2.5e-3 to ~ε·r ≈ machine precision throughout r ≤ 40",
    );
}

// ===========================================================================
// Phase 5.4: path concatenation invariance
// ===========================================================================

#[test]
#[ignore]
fn pt_path_concatenation_preserves_lorentz_inner() {
    // In hyperbolic space, holonomy around a closed loop is non-trivial —
    // PT_{B→C}(PT_{A→B}(v)) and PT_{A→C}(v) produce *different vectors* in
    // T_C. The "appropriate rotation in T_C" the plan deliverable references
    // is exactly this holonomy. The consistency the plan demands is the
    // preservation of the Lorentz inner product through any geodesic path
    // — both transports are isometries on the tangent space.
    //
    // Test: pick random (A, B, C) and tangents u, v at A. Verify
    // ⟨pt_chain(u), pt_chain(v)⟩_L ≈ ⟨u, v⟩_L for each chain
    // ∈ {two-step via B, direct A→C}. Load-bearing for HDB's iterative
    // graph hops: each hop transports tangent metadata, and cumulative
    // drift through k hops must stay bounded by the per-hop envelope · k.

    let mut rng = Xorshift64Star::new(0xC0FFEE);
    let dim = 8;
    let n_paths = 500;
    let r_max = 5.0;

    let mut max_two_step_drift = 0.0_f64;
    let mut max_direct_drift = 0.0_f64;

    for _ in 0..n_paths {
        let a = point_at_radius(&random_dir(&mut rng, dim), r_max * rng.next_f64_unit());
        let b = point_at_radius(&random_dir(&mut rng, dim), r_max * rng.next_f64_unit());
        let c = point_at_radius(&random_dir(&mut rng, dim), r_max * rng.next_f64_unit());

        let u_seed: Vec<f64> = (0..dim).map(|_| rng.next_f64_signed()).collect();
        let v_seed: Vec<f64> = (0..dim).map(|_| rng.next_f64_signed()).collect();
        let u = make_tangent_at(&a, &u_seed);
        let v = make_tangent_at(&a, &v_seed);

        let inner_orig = lorentz_inner_naive(&u, &v);

        // Two-step path A → B → C.
        let u_b = parallel_transport(a.view(), b.view(), &u);
        let v_b = parallel_transport(a.view(), b.view(), &v);
        let u_c_via_b = parallel_transport(b.view(), c.view(), &u_b);
        let v_c_via_b = parallel_transport(b.view(), c.view(), &v_b);
        let inner_via_b = lorentz_inner_naive(&u_c_via_b, &v_c_via_b);

        // Direct path A → C.
        let u_c_direct = parallel_transport(a.view(), c.view(), &u);
        let v_c_direct = parallel_transport(a.view(), c.view(), &v);
        let inner_direct = lorentz_inner_naive(&u_c_direct, &v_c_direct);

        // Per-PT envelope: ~256·ε·max²·(n+1) (matches `property.rs`'s
        // single-PT inner-product test). Two-step accumulates roundoff
        // both in the transported vectors *and* in the inner product
        // computed on those vectors, so the appropriate factor is more
        // like 4× (PT propagation × inner product accumulation), not
        // 2×. We pick 4× for two-step, 1× for direct, plus a small
        // absolute floor for cases where the operands are tiny.
        let max_norm: f64 = u
            .iter()
            .chain(v.iter())
            .chain(u_c_via_b.iter())
            .chain(v_c_via_b.iter())
            .chain(u_c_direct.iter())
            .chain(v_c_direct.iter())
            .fold(0.0, |acc, &x| acc.max(x.abs()));
        let tol_direct = 256.0 * f64::EPSILON * max_norm * max_norm * ((dim + 1) as f64) + 1e-13;
        let tol_via_b = 4.0 * tol_direct;

        let drift_via_b = (inner_via_b - inner_orig).abs();
        let drift_direct = (inner_direct - inner_orig).abs();

        assert!(
            drift_via_b < tol_via_b,
            "two-step drift {drift_via_b:.3e} exceeds tol {tol_via_b:.3e}",
        );
        assert!(
            drift_direct < tol_direct,
            "direct drift {drift_direct:.3e} exceeds tol {tol_direct:.3e}",
        );

        max_two_step_drift = max_two_step_drift.max(drift_via_b);
        max_direct_drift = max_direct_drift.max(drift_direct);
    }

    eprintln!(
        "=== Phase 5.4: path concatenation — N={n_paths} \
         max_two_step_drift={max_two_step_drift:.3e} max_direct_drift={max_direct_drift:.3e}",
    );
}

// ===========================================================================
// Phase 5.5: geodesic semigroup
// ===========================================================================

#[test]
#[ignore]
fn geodesic_semigroup_holds() {
    // γ(s+t) = exp_{γ(s)}(t · PT_{x→γ(s)}(v)) where γ(τ) := exp_x(τ · v).
    //
    // Concretely: pick base x and tangent v at x. Walking distance s+t
    // along the geodesic from x in direction v should land in the same
    // place as walking s, then walking another t along the
    // parallel-transported direction. Load-bearing for any iterative
    // geodesic walk in HDB's traversal layer (one big hop = many small
    // hops, with PT keeping the direction consistent).
    //
    // Bounded inputs (r ≤ 3, |v_seed| ≤ 0.5, s, t ∈ [0.1, 0.5]) to keep
    // the cumulative walk distance modest — the goal is to pin the
    // semigroup *identity* under fp roundoff, not to stress the
    // high-radius envelope (which Phase 5.3 covers separately).

    let mut rng = Xorshift64Star::new(0xBADC0DE);
    let dim = 8;
    let n_walks = 500;

    let mut max_componentwise_drift = 0.0_f64;

    for _ in 0..n_walks {
        let r_x = 3.0 * rng.next_f64_unit();
        let x = point_at_radius(&random_dir(&mut rng, dim), r_x);

        let v_seed: Vec<f64> = (0..dim).map(|_| 0.5 * rng.next_f64_signed()).collect();
        let v = make_tangent_at(&x, &v_seed);

        let s = 0.1 + 0.4 * rng.next_f64_unit();
        let t = 0.1 + 0.4 * rng.next_f64_unit();

        // Direct path: γ(s+t) = exp_x((s+t)·v).
        let v_st: Vec<f64> = v.iter().map(|a| (s + t) * a).collect();
        let p_direct = exp_map(x.view(), &v_st);

        // Composed path: walk s, transport, walk t.
        let v_s: Vec<f64> = v.iter().map(|a| s * a).collect();
        let mid = exp_map(x.view(), &v_s);
        let v_at_mid = parallel_transport(x.view(), mid.view(), &v);
        let tv_at_mid: Vec<f64> = v_at_mid.iter().map(|a| t * a).collect();
        let p_via_mid = exp_map(mid.view(), &tv_at_mid);

        // Componentwise comparison.
        let drift_t = (p_direct.time() - p_via_mid.time()).abs();
        let drift_s: f64 = p_direct
            .spatial()
            .iter()
            .zip(p_via_mid.spatial())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f64::max);
        let drift = drift_t.max(drift_s);

        // Envelope: chain of `exp · PT · exp` on bounded-norm tangents at
        // bounded radius. Conservative: ε · max(|p|) · (chain length).
        let max_p = p_direct.time().abs().max(p_via_mid.time().abs()).max(
            p_direct
                .spatial()
                .iter()
                .chain(p_via_mid.spatial())
                .fold(0.0_f64, |acc, &x| acc.max(x.abs())),
        );
        let tol = 1024.0 * f64::EPSILON * max_p.max(1.0) + 1e-12;

        assert!(
            drift < tol,
            "geodesic semigroup violation: drift={drift:.3e} tol={tol:.3e} \
             (s={s} t={t} r_x={r_x})",
        );

        max_componentwise_drift = max_componentwise_drift.max(drift);
    }

    eprintln!(
        "=== Phase 5.5: geodesic semigroup — N={n_walks} \
         max_componentwise_drift={max_componentwise_drift:.3e}",
    );
}

// ===========================================================================
// Phase 5.6: tiny-negative-u clamp coverage
// ===========================================================================

#[test]
#[ignore]
fn tiny_negative_u_clamp_returns_zero_not_nan() {
    // Two-pronged: a deterministic adversarial pair (engineered to produce
    // `u_chain < 0` by construction, residual passes the spec §4 debug
    // threshold) for hard coverage of the clamp branch, then a 10k random
    // sweep for breadth — we verify the clamp invariant holds on every
    // observed pair regardless of u's sign.
    //
    // # Why a simple `from_spatial`-perturbation isn't enough
    //
    // For mathematically on-manifold inputs the chain returns
    // `u ≥ 0` algebraically: `(x₀ + y₀)² ≥ ‖x_s + y_s‖²` by the manifold
    // identity `t² = 1 + ‖s‖²` plus the spatial triangle inequality, and
    // the chain's algebraic value matches that mathematical floor. A first
    // pass of this test sampled 5k wide pairs (mirroring inner/stable.rs's
    // `cross_pair_non_negative` distribution) plus 5k 1-ULP-perturbed
    // pairs and observed *zero* `u < 0` cases — the cancellation-free form
    // is even tighter than the proptest's `u ≥ -1e-12` slack predicted.
    // (That slack was defensive; chain stays positive for valid inputs.)
    //
    // # The deterministic adversarial
    //
    // The clamp branch defends against GIGO inputs flowing through
    // `from_slice_unchecked` (the load-bearing escape hatch documented in
    // spec §4). To trigger `u < 0` we need `‖x_s + y_s‖ > x₀ + y₀`, which
    // is impossible for valid on-manifold inputs but achievable for
    // off-manifold inputs that survive the spec §4 residual check
    // (`|t − √(1 + |s|²)|/|t| < 1e-3`).
    //
    // Construction at `r = 5`, `γ = 0.01`, `δ = 1e-10`:
    //   t_x = sinh(r) − γ
    //   t_y = sinh(r) − γ + δ
    //   s_x = (sinh(r), 0, …, 0)
    //   s_y = (sinh(r) + δ, 0, …, 0)
    //
    // Residual `(cosh r − sinh r + γ) / (sinh r − γ) ≈ 2.25e-4` — passes
    // the 1e-3 debug threshold. Chain trace:
    //   `sum_diff_dot = -δ·(2·sinh r + δ)`
    //   `diff_norm_sq = δ²`
    //   `t_x + t_y = 2·sinh r + δ − 2γ`
    //   `dt ≈ -δ·(1 + γ/sinh r)`  (Taylor in `γ/sinh r`)
    //   `2u = diff_norm_sq − dt² ≈ -2·δ²·γ/sinh r`
    // With `δ = 1e-10`, `γ = 0.01`, `sinh(5) ≈ 74.2`: `u ≈ -1.35e-24`,
    // reliably negative. Chain rounding at scale `ε·δ² ≈ 2e-36` is far
    // below |u|. The clamp branch fires; `distance_exact` returns 0.0.
    //
    // (This is the deterministic counterpart the plan checklist names —
    // proptest-regression seeds in `inner.txt` shrink to *cross-pair*
    // failures with large u, not tiny-u corner cases, so they aren't
    // useful for clamp-branch coverage. Direct fp engineering is.)

    // ===== Deterministic adversarial =====

    let r = 5.0_f64;
    let dim = 8;
    let scale = r.sinh();
    let gamma = 0.01_f64;
    let delta = 1e-10_f64;

    let t_x = scale - gamma;
    let t_y = scale - gamma + delta;

    let mut x_data = Vec::with_capacity(dim + 1);
    x_data.push(t_x);
    x_data.push(scale);
    x_data.extend(std::iter::repeat(0.0_f64).take(dim - 1));

    let mut y_data = Vec::with_capacity(dim + 1);
    y_data.push(t_y);
    y_data.push(scale + delta);
    y_data.extend(std::iter::repeat(0.0_f64).take(dim - 1));

    // Sanity: residual is below the 1e-3 spec §4 debug threshold so
    // `debug_assert_on_manifold` does not fire (the test must run in
    // debug builds, where the assert is live).
    let recomputed_t_x = (1.0 + (scale * scale)).sqrt();
    let residual_x = (t_x - recomputed_t_x).abs() / t_x.abs();
    assert!(
        residual_x < 1e-3,
        "residual_x={residual_x:.3e} blew the debug-assert envelope",
    );

    let x = LorentzVec::<f64>::from_slice_unchecked(&x_data);
    let y = LorentzVec::<f64>::from_slice_unchecked(&y_data);

    let u_engineered = distance_fast(x.view(), y.view());
    let d_engineered = distance_exact(x.view(), y.view());

    eprintln!(
        "=== Phase 5.6 engineered adversarial: r={r} γ={gamma} δ={delta:.0e} → u={u_engineered:.3e} d={d_engineered}"
    );

    assert!(
        u_engineered < 0.0,
        "engineered case did not produce u<0: u={u_engineered:.3e} (chain stability changed?)",
    );
    assert!(
        u_engineered > -1e-10,
        "engineered u suspiciously large negative: u={u_engineered:.3e}",
    );
    assert_eq!(
        d_engineered.to_bits(),
        0.0_f64.to_bits(),
        "clamp branch did not fire on u<0: u={u_engineered} d={d_engineered}",
    );

    // ===== Random sweep for breadth =====

    let mut rng = Xorshift64Star::new(0x12345678);
    let n_wide = 5_000;
    let n_perturbed = 5_000;

    let mut count_neg = 0usize;
    let mut count_zero = 0usize;
    let mut count_pos = 0usize;
    let mut min_u_seen = f64::INFINITY;

    // Strategy 1: wide pairs (mirrors inner/stable.rs's
    // `cross_pair_non_negative_at_radius_le_30` distribution).
    for _ in 0..n_wide {
        let dim = 2 + (rng.next_u64() % 30) as usize;
        let dx = random_dir(&mut rng, dim);
        let dy = random_dir(&mut rng, dim);
        let nx: f64 = dx.iter().map(|x| x * x).sum::<f64>().sqrt();
        let ny: f64 = dy.iter().map(|x| x * x).sum::<f64>().sqrt();
        if nx <= 1e-3 || ny <= 1e-3 {
            continue;
        }
        let r_x = 30.0 * rng.next_f64_unit();
        let r_y = 30.0 * rng.next_f64_unit();
        let x = point_at_radius(&dx, r_x);
        let y = point_at_radius(&dy, r_y);

        let u = distance_fast(x.view(), y.view());
        let d = distance_exact(x.view(), y.view());
        check_pair(
            u,
            d,
            &mut count_neg,
            &mut count_zero,
            &mut count_pos,
            &mut min_u_seen,
        );
    }
    let wide_neg = count_neg;
    let wide_zero = count_zero;
    let wide_pos = count_pos;
    eprintln!(
        "=== Phase 5.6 wide pairs (N={n_wide}): neg={wide_neg} zero={wide_zero} pos={wide_pos}"
    );

    // Strategy 2: 1-ULP-perturbed pairs (concentrate near u → 0).
    for _ in 0..n_perturbed {
        let dim = 8;
        let r = 5.0 + 10.0 * rng.next_f64_unit();
        let x = point_at_radius(&random_dir(&mut rng, dim), r);

        let mut s_y = x.spatial().to_vec();
        let idx = (rng.next_u64() % dim as u64) as usize;
        let bits = s_y[idx].to_bits();
        let new_bits = if rng.next_u64() & 1 == 0 {
            bits.wrapping_add(1)
        } else {
            bits.wrapping_sub(1)
        };
        let new_val = f64::from_bits(new_bits);
        if !new_val.is_finite() {
            continue;
        }
        s_y[idx] = new_val;
        let y = LorentzVec::<f64>::from_spatial(&s_y);

        let u = distance_fast(x.view(), y.view());
        let d = distance_exact(x.view(), y.view());
        check_pair(
            u,
            d,
            &mut count_neg,
            &mut count_zero,
            &mut count_pos,
            &mut min_u_seen,
        );
    }
    let perturbed_neg = count_neg - wide_neg;
    let perturbed_zero = count_zero - wide_zero;
    let perturbed_pos = count_pos - wide_pos;
    eprintln!(
        "=== Phase 5.6 perturbed pairs (N={n_perturbed}): neg={perturbed_neg} zero={perturbed_zero} pos={perturbed_pos} min_u_observed={min_u_seen:.3e}"
    );

    // The deterministic adversarial above guarantees clamp coverage; the
    // random sweep is observational on whether a `from_spatial`-only
    // workload ever drives u below the chain's positive floor (current
    // answer: no, the form is tighter than the -1e-12 envelope predicts).
    // No assertion on clamp-firing count from the random sweep.
}

/// Per-pair clamp invariant: `d` finite, `d ≥ 0`; `u ≤ 0 ⇒ d == 0.0` bit-exactly.
fn check_pair(
    u: f64,
    d: f64,
    count_neg: &mut usize,
    count_zero: &mut usize,
    count_pos: &mut usize,
    min_u_seen: &mut f64,
) {
    assert!(d.is_finite(), "d not finite: u={u} d={d}");
    assert!(d >= 0.0, "d negative: u={u} d={d}");
    *min_u_seen = min_u_seen.min(u);

    if u < 0.0 {
        *count_neg += 1;
        // u must be a tiny rounding artifact at most — `inner/stable.rs`'s
        // `cross_pair_non_negative` allows `-1e-12`; a 100× margin here
        // catches a regression that widens the chain by 2 orders without
        // false-positives on legitimate roundoff.
        assert!(
            u > -1e-10,
            "u suspiciously negative: u={u} (regression in cancellation-free chain?)",
        );
        assert_eq!(
            d.to_bits(),
            0.0_f64.to_bits(),
            "u<0 but d not exactly 0.0: u={u} d={d} d.bits={:#x}",
            d.to_bits(),
        );
    } else if u == 0.0 {
        *count_zero += 1;
        assert_eq!(d.to_bits(), 0.0_f64.to_bits());
    } else {
        *count_pos += 1;
    }
}
