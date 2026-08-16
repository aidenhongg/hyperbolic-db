#!/usr/bin/env python3
"""Generate the Phase-2 reference distance fixture for `lorentz_vec`.

Computes geodesic distance on the upper hyperboloid sheet (`H^n`, K = 1) at
mpmath 200-bit precision, then rounds to fp64 for comparison against the
Rust `distance_exact` impl. Writes
`crates/lorentz_vec/tests/data/reference_distances.json`.

This script is the *gating* sub-task of Phase 2 (per `.plans/lorentz_vec.md`):
the schema is decided here so the tests reflect the design, not the
implementation. Re-run only if the schema changes or new categories are added.

# Schema

```json
{
  "format_version": 1,
  "description": "...",
  "mpmath_precision_bits": 200,
  "tolerance_model": "abs_tol + rel_tol * |d_reference|",
  "cases": [
    {
      "name": "self_pair_r1_dim8",
      "category": "self_pair",
      "dim": 8,
      "x": [<f64 components, JSON numbers, length dim+1>],
      "y": [<same shape>],
      "d_reference": <f64 number>,
      "abs_tol": <f64 number>,
      "rel_tol": <f64 number>
    },
    ...
  ]
}
```

f64 values are emitted via `repr(float)` — Python's shortest round-trip
representation, which `serde_json::Number::as_f64` parses back exactly.
"""

import json
import sys
from pathlib import Path

try:
    from mpmath import mp, mpf, sqrt, sinh, cosh, asinh, sin, cos, asin
except ImportError:
    sys.stderr.write("error: mpmath required (`pip install mpmath`)\n")
    sys.exit(1)


# 200 bits >> fp64's 53-bit significand. Naive Lorentz inner product at this
# precision has cancellation error well below 1 ULP of the rounded fp64 result.
mp.prec = 200

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = REPO_ROOT / "crates" / "lorentz_vec" / "tests" / "data" / "reference_distances.json"

# fp64 machine epsilon (2^-52). Used in the per-category envelope estimates.
EPS_F64 = 2.220446049250313e-16


# -------- mpmath helpers --------


def lorentz_dot_naive(x, y):
    """Naive `-x₀y₀ + Σ xᵢyᵢ`. Banned in the Rust crate; fine at 200-bit."""
    assert len(x) == len(y)
    return -x[0] * y[0] + sum(x[i] * y[i] for i in range(1, len(x)))


def distance(x, y):
    """`asinh(√(u(2+u)))`, `u = -⟨x,y⟩_L − 1`. Same closed form the Rust impl
    uses, so reference values are not biased toward an alternative algorithm."""
    u = -lorentz_dot_naive(x, y) - mpf(1)
    if u < 0:
        # Should not happen at 200-bit for valid on-manifold inputs.
        u = mpf(0)
    return asinh(sqrt(u * (2 + u)))


def origin(dim):
    return [mpf(1)] + [mpf(0)] * dim


def at_radius(direction, radius):
    """Hyperboloid point at geodesic radius `radius` from origin along
    `direction`. Spatial Euclidean norm = sinh(radius), so t = cosh(radius)."""
    norm = sqrt(sum(c * c for c in direction))
    assert norm > 0, "direction must be non-zero"
    scale = sinh(mpf(radius)) / norm
    spatial = [c * scale for c in direction]
    return [cosh(mpf(radius))] + spatial


# -------- tolerance envelopes --------
#
# Per-category models for the cancellation-free form's expected error at fp64
# vs the mpmath-correctly-rounded reference. Derivations: spec §4 and the
# `inner.rs::neg_inner_minus_one` docstring. The script encodes the *design's*
# expected precision; a Rust regression that exceeds these signals a real bug.


def envelope_self_pair():
    """x = y bit-exact → diff_norm_sq = 0 exactly, dt = 0 exactly → u = 0
    exactly → d = 0 to fp64 precision."""
    return (1e-15, 0.0)


def envelope_origin_to_radius(radius):
    """Origin-to-radius pair. Worst case for the rationalized form: both
    `‖Δs‖²` and `dt²` end up at O(t²) and the final subtraction loses ε·t²
    absolute precision in u, propagating through `dd/du = 1/sinh(d)`."""
    r = mpf(radius)
    if r == 0:
        return (1e-15, 0.0)
    cosh_r = cosh(r)
    sinh_r = sinh(r)
    delta_u = 16 * EPS_F64 * float(cosh_r * cosh_r)
    sinh_d = float(sinh_r)
    if sinh_d < 1e-12:
        return (1e-13, 0.0)
    abs_tol = delta_u / sinh_d + 4 * EPS_F64 * float(r)
    return (max(abs_tol, 1e-15), 0.0)


def envelope_symmetric_near_pair():
    """Both endpoints at same radius, small angular separation. The
    cancellation-free form's intermediates are O(|δ|²) (not O(t²)) — relative
    precision in u holds and d inherits it."""
    return (1e-13, 1e-13)


def envelope_symmetric_far_pair(radius):
    """Both at same radius, large angular separation (~orthogonal). Both
    intermediates are O(t²); the final cancellation loses ε·t² absolute in u.
    Distance is ≈ 2r for orthogonal endpoints."""
    r = mpf(radius)
    cosh_r = cosh(r)
    delta_u = 16 * EPS_F64 * float(cosh_r * cosh_r)
    sinh_d = float(sinh(2 * r))
    if sinh_d < 1e-12:
        return (1e-13, 0.0)
    abs_tol = delta_u / sinh_d + 4 * EPS_F64 * float(2 * r)
    return (max(abs_tol, 1e-15), 0.0)


def envelope_asymmetric(_r_low, r_high):
    """One near origin, one far. Same envelope as origin-to-radius keyed on
    r_high (the bigger t² dominates the inner-product envelope)."""
    return envelope_origin_to_radius(r_high)


def envelope_small_distance(d_target, radius):
    """Pairs designed to produce a *small* d. The asinh∘sqrt chain has
    `dd/du = 1/sinh(d)`, so a fixed Δu becomes `Δu / sinh(d) ≈ Δu / d` in
    d-units — *amplified* at small d. The bound loosens as d shrinks."""
    r = mpf(radius)
    d = mpf(d_target)
    if r == 0:
        # Origin-to-tiny-radius: t² ≈ 1, so Δu ≈ 16·EPS in absolute, then
        # propagated through sinh(d) ≈ d.
        delta_u = 16 * EPS_F64
        sinh_d = float(sinh(d))
        if sinh_d < EPS_F64:
            return (1e-15, 1e-13)
        return (max(delta_u / sinh_d, 1e-15), 1e-13)
    cosh_r = cosh(r)
    delta_u = 16 * EPS_F64 * float(cosh_r * cosh_r)
    sinh_d = float(sinh(d))
    abs_tol = delta_u / sinh_d
    return (max(abs_tol, 1e-15), 1e-13)


# -------- case constructors --------


CASES = []


def emit(name, category, x_mp, y_mp, abs_tol, rel_tol):
    d_mp = distance(x_mp, y_mp)
    CASES.append({
        "name": name,
        "category": category,
        "dim": len(x_mp) - 1,
        "x": [float(c) for c in x_mp],
        "y": [float(c) for c in y_mp],
        "d_reference": float(d_mp),
        "abs_tol": float(abs_tol),
        "rel_tol": float(rel_tol),
    })


def emit_self_pairs(radii, dims):
    for radius in radii:
        for dim in dims:
            # Non-axis-aligned direction so the spatial part exercises every
            # component, not just spatial[0].
            direction = [mpf(i + 1) for i in range(dim)]
            x = at_radius(direction, radius)
            abs_tol, rel_tol = envelope_self_pair()
            emit(f"self_pair_r{radius}_dim{dim}", "self_pair",
                 x, x, abs_tol, rel_tol)


def emit_origin_to_radius(radii, dims):
    for radius in radii:
        for dim in dims:
            direction = [mpf(1)] + [mpf(0)] * (dim - 1)
            o = origin(dim)
            y = at_radius(direction, radius)
            abs_tol, rel_tol = envelope_origin_to_radius(radius)
            emit(f"origin_to_r{radius}_dim{dim}", "origin_to_radius",
                 o, y, abs_tol, rel_tol)


def emit_symmetric_near(radii, dims):
    """Both endpoints at radius r, separated by 1e-3 radians in (e₀, e₁)."""
    theta = mpf("1e-3")
    for radius in radii:
        for dim in dims:
            d_x = [mpf(1)] + [mpf(0)] * (dim - 1)
            d_y = [cos(theta), sin(theta)] + [mpf(0)] * (dim - 2)
            x = at_radius(d_x, radius)
            y = at_radius(d_y, radius)
            abs_tol, rel_tol = envelope_symmetric_near_pair()
            emit(f"sym_near_r{radius}_dim{dim}", "symmetric_near_pair",
                 x, y, abs_tol, rel_tol)


def emit_symmetric_far(radii, dims):
    """Both at radius r, ~orthogonal directions in spatial. d ≈ 2r."""
    for radius in radii:
        for dim in dims:
            d_x = [mpf(1)] + [mpf(0)] * (dim - 1)
            d_y = [mpf(0), mpf(1)] + [mpf(0)] * (dim - 2)
            x = at_radius(d_x, radius)
            y = at_radius(d_y, radius)
            abs_tol, rel_tol = envelope_symmetric_far_pair(radius)
            emit(f"sym_far_r{radius}_dim{dim}", "symmetric_far_pair",
                 x, y, abs_tol, rel_tol)


def emit_asymmetric(pairs, dims):
    """One endpoint near origin (r_low), one far (r_high). Worst-conditioning
    regime for the cancellation-free form."""
    for r_low, r_high in pairs:
        for dim in dims:
            d_axis = [mpf(1)] + [mpf(0)] * (dim - 1)
            x = origin(dim) if r_low == 0 else at_radius(d_axis, r_low)
            y = at_radius(d_axis, r_high)
            abs_tol, rel_tol = envelope_asymmetric(r_low, r_high)
            emit(f"asym_r{r_low}_to_r{r_high}_dim{dim}", "asymmetric_pair",
                 x, y, abs_tol, rel_tol)


def emit_small_distance(d_targets, radii, dims):
    """Pairs designed to produce d ≈ {1e-2, 1e-4, 1e-6}. Tests small-u handling
    in `asinh(√(u(2+u)))`; the formula stays well-conditioned all the way to 0
    (unlike `acosh(1+u)`)."""
    for d_target in d_targets:
        d_mp = mpf(d_target)
        for radius in radii:
            r_mp = mpf(radius)
            for dim in dims:
                if r_mp == 0:
                    # x at origin, y at radius d_target along e₁.
                    direction = [mpf(1)] + [mpf(0)] * (dim - 1)
                    x = origin(dim)
                    y = at_radius(direction, d_mp)
                else:
                    # Hyperbolic law of cosines for two points at the same
                    # radius r, angular separation φ:
                    #   cosh(d) = cosh²(r) − sinh²(r)·cos(φ)
                    #   ⇒ sinh²(d/2) = sinh²(r)·sin²(φ/2)
                    # Solve for φ given target d.
                    phi = 2 * asin(sinh(d_mp / 2) / sinh(r_mp))
                    d_x = [mpf(1)] + [mpf(0)] * (dim - 1)
                    d_y = [cos(phi), sin(phi)] + [mpf(0)] * (dim - 2)
                    x = at_radius(d_x, r_mp)
                    y = at_radius(d_y, r_mp)
                abs_tol, rel_tol = envelope_small_distance(d_target, radius)
                emit(
                    f"smalld_d{float(d_mp):.0e}_r{radius}_dim{dim}",
                    "small_distance", x, y, abs_tol, rel_tol,
                )


def emit_identity(radii, dim):
    """Hand-checkable: origin-to-axis with t = cosh(r), s_0 = sinh(r), all else
    0. d = r exactly. Sanity that the *reference* is in the right ballpark
    (independent of any envelope analysis)."""
    for radius in radii:
        d_axis = [mpf(1)] + [mpf(0)] * (dim - 1)
        x = at_radius(d_axis, radius)
        o = origin(dim)
        emit(f"identity_r{radius}_dim{dim}", "identity_check",
             o, x, 1e-14, 1e-14)


def main():
    radii_main = [0.1, 1.0, 5.0, 10.0, 20.0, 30.0, 32.0]
    dims_main = [2, 8, 32, 128]

    emit_self_pairs(radii_main, dims_main)
    emit_origin_to_radius(
        [0.001, 0.01, 0.1, 1.0, 5.0, 10.0, 20.0, 30.0, 32.0],
        dims_main,
    )
    emit_symmetric_near([1.0, 5.0, 10.0, 20.0, 30.0], [2, 8, 32])
    emit_symmetric_far([1.0, 5.0, 10.0, 20.0, 30.0], [2, 8, 32])
    emit_asymmetric(
        [(0.0, 5.0), (0.0, 10.0), (0.0, 20.0), (0.0, 30.0),
         (0.5, 10.0), (1.0, 20.0), (2.0, 30.0)],
        [2, 8, 32],
    )
    emit_small_distance(
        ["1e-2", "1e-4", "1e-6"],
        [0.0, 1.0, 5.0, 10.0],
        [2, 8, 32],
    )
    emit_identity([0.5, 1.0, 2.0], 4)

    output = {
        "format_version": 1,
        "description": (
            "Reference geodesic distances on the upper hyperboloid sheet H^n "
            "(K=1), generated by scripts/gen_reference.py at 200-bit mpmath "
            "precision. Categories: self_pair, origin_to_radius, "
            "symmetric_near_pair, symmetric_far_pair, asymmetric_pair, "
            "small_distance, identity_check. Per-case (abs_tol, rel_tol) "
            "encode the cancellation-free form's expected envelope at fp64; "
            "see scripts/gen_reference.py docstrings for derivations."
        ),
        "mpmath_precision_bits": mp.prec,
        "tolerance_model": "abs_tol + rel_tol * |d_reference|",
        "cases": CASES,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(f"wrote {len(CASES)} cases to {OUTPUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
