#!/usr/bin/env python3
"""Calibrate the (THRESHOLD_T, RATIO) constants for the Phase-5.7 inner-product
dispatcher.

The Lorentz inner product `u = -⟨x,y⟩_L − 1` has two trade-off regimes:

- **Stable form** (`(‖x_s − y_s‖² − (x₀ − y₀)²) / 2` via rationalization) — best
  for symmetric clustered pairs (the DB-cluster regime: two points at high
  radius with small geodesic separation) where the naive form's `cosh² − sinh²`
  cancels catastrophically.
- **Naive form** (`x₀y₀ − x_s·y_s − 1`) — best for asymmetric pairs (one near
  origin, one far) where stable's `t_max²` envelope dominates the result and
  naive's `t_max·1` envelope wins by a `cosh(r_max)` factor.

Phase 5.7.0 finds dispatch criterion constants `(THRESHOLD_T, RATIO)` that pick
the better form per pair. The dispatch is `asymmetric = min(t_x, t_y) <
THRESHOLD_T || max(t_x, t_y) / min(t_x, t_y) > RATIO`. We minimize the
worst-case **propagated d-error** (the customer-facing quantity) over all
sampled configurations.

# Sampling regimes

Three regimes are sampled to cover the cases the dispatcher must distinguish:

1. **Asymmetric** — `(r_x, r_y)` from the 33×33 grid with random independent
   directions. Stable's `cosh²(r_max)` envelope dominates here when one
   coordinate is near origin; naive wins by `cosh(r_max)`.
2. **Symmetric large-d** — `r_x = r_y` with random independent directions
   (≈ orthogonal). u is `O(cosh²(r))`; both forms hit the ε·u floor and
   neither is decisive.
3. **Symmetric small-d** (DB-cluster regime) — `r_x = r_y` with parallel
   directions perturbed by a tiny angular offset. u is `O(cosh²(r) · φ²)`
   for small φ; naive cancels catastrophically here while stable retains
   relative precision. **This is the load-bearing case** for the
   single-form decision the plan §"Lorentz inner product" originally locked.

# Metric: propagated d-error

The customer sees `d = asinh(√(u(2+u)))`, so we compare Rust's chain
applied to `u_stable` / `u_naive` against mpmath's chain applied to `u_ref`.
At small u the chain has `dd/du = 1/sinh(d) ≈ 1/√(2u)` (sqrt-amplification);
at large u, `dd/du ≈ 1/u`. d-error captures the actual customer-visible cost
of the choice between regimes.

# Why worst-case and not average

DB workloads care about tail precision (per Phase 5.1's "violation here
returns *wrong* KNN, not slow KNN" framing). Average-case optimization would
let a single high-error configuration silently degrade KNN ranking on a
subset of embeddings. Worst-case caps the precision floor.
"""

import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

try:
    from mpmath import mp, mpf, sqrt, sinh, cosh, asinh, sin, cos
except ImportError:
    sys.stderr.write("error: mpmath required (`pip install mpmath`)\n")
    sys.exit(1)


mp.prec = 200

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = REPO_ROOT / "crates" / "lorentz_vec" / "calibration" / "inner_dispatch.json"

# Calibration parameters. See module docstring for rationale.
GRID_SIZE = 33  # 33×33 grid → step ~1.0 in radius
R_MIN = 0.0
R_MAX = 32.0
DIRECTIONS_PER_CELL = 8
DIM = 16
SEED = 0xC0FFEEBADBEEF

# Small angular perturbations for the symmetric-small-d regime. Each value
# corresponds to a different geodesic separation magnitude (φ in the spec
# §"hyperbolic law of cosines": cosh(d) = 1 + 2 sinh²(r) sin²(φ/2)).
# Chosen to cover d ≈ 1e-3 / 1e-1 / 1e+0 at moderate r and the corresponding
# u-magnitude regimes naive struggles with.
PERTURBATION_PHIS = [1e-6, 1e-4, 1e-2, 1e-1]


# Search space for (THRESHOLD_T, RATIO).
#
# THRESHOLD_T ≥ 1.0 (since t ≥ 1 always); upper bound caps at cosh(20) ≈ 2.4e8
# beyond which every pair routes naive.
#
# RATIO ≥ 1.05 — bit-tight RATIO (1.0 / 1.001) only "works" because the
# calibration's symmetric clustered samples use exactly equal radii (and
# therefore bit-equal t = cosh(r)), which won't hold in real workloads where
# clustered points have slightly different spatial norms. The 1.05 floor
# forces the optimizer to pick a generalizable threshold; the calibration
# also samples near-symmetric pairs with non-equal radii to surface where
# this matters.
THRESHOLD_T_CANDIDATES = [
    1.0,  # Disables the threshold-T check (only RATIO fires)
    1.0001,
    1.001,
    1.005,
    1.01,
    1.05,
    1.1,
    1.5,
    2.0,
    5.0,
    10.0,
    100.0,
    1e4,
]
RATIO_CANDIDATES = [
    1.05,
    1.1,
    1.25,
    1.5,
    2.0,
    4.0,
    10.0,
    100.0,
    1e4,
    1e8,
    float("inf"),
]


# ---------------------------------------------------------------------------
# xorshift64* — same generator as `tests/stress.rs`, lifted to Python so the
# Rust crate's stress tests and this calibration use bit-identical sequences
# under the same seed.
# ---------------------------------------------------------------------------


class Xorshift64Star:
    MASK64 = (1 << 64) - 1
    SCRAMBLE = 0x2545F4914F6CDD1D

    def __init__(self, seed: int) -> None:
        self.state = seed if seed != 0 else 1

    def next_u64(self) -> int:
        x = self.state
        x ^= (x >> 12) & self.MASK64
        x &= self.MASK64
        x ^= (x << 25) & self.MASK64
        x ^= (x >> 27) & self.MASK64
        self.state = x
        return (x * self.SCRAMBLE) & self.MASK64

    def next_f64_unit(self) -> float:
        bits = self.next_u64() >> 11
        return bits / float(1 << 53)

    def next_f64_signed(self) -> float:
        return 2.0 * self.next_f64_unit() - 1.0


def random_dir(rng: Xorshift64Star, dim: int) -> List[float]:
    return [rng.next_f64_signed() for _ in range(dim)]


# ---------------------------------------------------------------------------
# Geometric helpers — mpmath at 200-bit
# ---------------------------------------------------------------------------


def normalize_mp(direction: List[float]) -> List[mpf]:
    """Unit-length direction in mpmath."""
    norm = sqrt(sum(mpf(c) * mpf(c) for c in direction))
    if norm == 0:
        raise ValueError("direction must be non-zero")
    return [mpf(c) / norm for c in direction]


def at_radius_mp(direction_mp: List[mpf], radius: mpf) -> List[mpf]:
    """Build an on-manifold point at geodesic radius `radius` along
    `direction_mp` (mpmath, must be unit-length). Spatial = sinh(r)·d̂."""
    sinh_r = sinh(radius)
    spatial = [c * sinh_r for c in direction_mp]
    return [cosh(radius)] + spatial


def origin_mp(dim: int) -> List[mpf]:
    return [mpf(1)] + [mpf(0)] * dim


def reference_u(x_mp: List[mpf], y_mp: List[mpf]) -> mpf:
    """200-bit reference `u = -⟨x,y⟩_L − 1`. Naive form is exact at this
    precision (cancellation error ~2^-200 is well below fp64 ULP)."""
    assert len(x_mp) == len(y_mp)
    inner = -x_mp[0] * y_mp[0] + sum(x_mp[i] * y_mp[i] for i in range(1, len(x_mp)))
    return -inner - mpf(1)


def reference_d(u_ref: mpf) -> mpf:
    """200-bit reference geodesic distance. Same formula as Rust's
    `distance_exact`. Returns 0 for u_ref ≤ 0 (within mpmath precision)."""
    if u_ref <= 0:
        return mpf(0)
    return asinh(sqrt(u_ref * (2 + u_ref)))


# ---------------------------------------------------------------------------
# fp64 implementations — mimic Rust source line-for-line
# ---------------------------------------------------------------------------


def stable_u_fp64(x: List[float], y: List[float]) -> float:
    """fp64 stable chain — mirror of `src/inner.rs::neg_inner_minus_one`.

    Python's `float` is fp64. `math.fma` (Python ≥ 3.13) gives the hardware
    fma; falls back to two-rounding if unavailable, which is *worse* than
    the Rust hardware fma but pessimizes both stable and naive equally —
    the relative ranking that drives the dispatch decision is unchanged.
    """
    assert len(x) == len(y)
    fma = getattr(math, "fma", lambda a, b, c: a * b + c)
    diff_norm_sq = 0.0
    sum_diff_dot = 0.0
    for i in range(1, len(x)):
        d = x[i] - y[i]
        s = x[i] + y[i]
        diff_norm_sq = fma(d, d, diff_norm_sq)
        sum_diff_dot = fma(s, d, sum_diff_dot)
    x0 = x[0]
    y0 = y[0]
    dt = sum_diff_dot / (x0 + y0)
    return fma(-dt, dt, diff_norm_sq) * 0.5


def naive_u_fp64(x: List[float], y: List[float]) -> float:
    """fp64 naive form — `t·t' − Σxᵢyᵢ − 1`."""
    assert len(x) == len(y)
    fma = getattr(math, "fma", lambda a, b, c: a * b + c)
    dot_spatial = 0.0
    for i in range(1, len(x)):
        dot_spatial = fma(x[i], y[i], dot_spatial)
    return fma(x[0], y[0], -dot_spatial) - 1.0


def fp64_d(u_fp: float) -> float:
    """fp64 distance via the same chain as Rust's `distance_exact`."""
    if u_fp < 0.0:
        u_fp = 0.0
    return math.asinh(math.sqrt(u_fp * (2.0 + u_fp)))


# ---------------------------------------------------------------------------
# Sample collection
# ---------------------------------------------------------------------------


class Sample:
    """One calibration sample: `(t_x, t_y, err_stable_d, err_naive_d, label)`.
    `label` carries the regime for diagnostics."""

    __slots__ = ("t_x", "t_y", "err_stable_d", "err_naive_d", "label")

    def __init__(
        self,
        t_x: float,
        t_y: float,
        err_stable_d: float,
        err_naive_d: float,
        label: str,
    ) -> None:
        self.t_x = t_x
        self.t_y = t_y
        self.err_stable_d = err_stable_d
        self.err_naive_d = err_naive_d
        self.label = label


def collect_sample(
    x_mp: List[mpf],
    y_mp: List[mpf],
    label: str,
) -> Sample:
    """Compute (stable_u, naive_u, ref_u), propagate to d, and bundle as a
    `Sample`. Caller is responsible for choosing the geometry."""
    u_ref = reference_u(x_mp, y_mp)
    d_ref = reference_d(u_ref)

    x_fp = [float(c) for c in x_mp]
    y_fp = [float(c) for c in y_mp]

    u_stable = stable_u_fp64(x_fp, y_fp)
    u_naive = naive_u_fp64(x_fp, y_fp)

    d_stable = fp64_d(u_stable)
    d_naive = fp64_d(u_naive)

    err_stable = abs(d_stable - float(d_ref))
    err_naive = abs(d_naive - float(d_ref))

    return Sample(x_fp[0], y_fp[0], err_stable, err_naive, label)


def collect_grid_samples(rng: Xorshift64Star) -> List[Sample]:
    """Three sampling regimes (see module docstring)."""
    radii = [R_MIN + (R_MAX - R_MIN) * i / (GRID_SIZE - 1) for i in range(GRID_SIZE)]
    samples: List[Sample] = []

    print(
        f"Sweep: {GRID_SIZE}×{GRID_SIZE} grid × {DIRECTIONS_PER_CELL} dirs × dim={DIM}, "
        f"perturbations={len(PERTURBATION_PHIS)} (mpmath {mp.prec}-bit)",
        file=sys.stderr,
    )

    for i, r_x in enumerate(radii):
        r_x_mp = mpf(r_x)
        for j, r_y in enumerate(radii):
            r_y_mp = mpf(r_y)

            for _ in range(DIRECTIONS_PER_CELL):
                # Regime 1+2: random independent directions per side.
                # Symmetric (i==j) → large-d via random orthogonality.
                # Asymmetric (i!=j) → covers the asymmetric regime.
                dx = random_dir(rng, DIM)
                dy = random_dir(rng, DIM)
                if sum(c * c for c in dx) < 1e-30 or sum(c * c for c in dy) < 1e-30:
                    continue
                d_x = normalize_mp(dx)
                d_y = normalize_mp(dy)
                x_mp = origin_mp(DIM) if r_x == 0.0 else at_radius_mp(d_x, r_x_mp)
                y_mp = origin_mp(DIM) if r_y == 0.0 else at_radius_mp(d_y, r_y_mp)
                samples.append(collect_sample(x_mp, y_mp, "indep"))

            # Regime 3: near-symmetric clustered. Two sub-cases:
            #   3a. Same radius, parallel directions perturbed by tiny φ
            #       (the "ideal" DB-cluster case where stable wins big).
            #   3b. Slightly different radii (Δr ∈ {1e-3, 1e-2, 1e-1}) with
            #       parallel-ish directions — realistic clustered pairs
            #       where t_x ≠ t_y bit-exactly even though geometry is
            #       nearly symmetric. This forces the dispatcher's RATIO
            #       criterion to catch real workloads, not just bit-exact-t.
            # Both sub-cases only when r_x > 0 (origin is degenerate) and
            # r_x = r_y (the cell's radii match, so we're on the diagonal).
            if i == j and r_x > 0.0:
                # Pick one shared direction, perturb the second.
                dx = random_dir(rng, DIM)
                dy = random_dir(rng, DIM)
                if sum(c * c for c in dx) < 1e-30 or sum(c * c for c in dy) < 1e-30:
                    continue
                d_x = normalize_mp(dx)
                # Build d_perp orthogonal to d_x in the same dim, via
                # Gram-Schmidt against d_x.
                d_y_seed = normalize_mp(dy)
                inner = sum(d_x[k] * d_y_seed[k] for k in range(DIM))
                d_perp = [d_y_seed[k] - inner * d_x[k] for k in range(DIM)]
                perp_norm = sqrt(sum(c * c for c in d_perp))
                if perp_norm < mpf("1e-12"):
                    continue
                d_perp = [c / perp_norm for c in d_perp]

                # 3a: equal radii, angular perturbation.
                for phi in PERTURBATION_PHIS:
                    phi_mp = mpf(phi)
                    cos_phi = cos(phi_mp)
                    sin_phi = sin(phi_mp)
                    d_y = [
                        cos_phi * d_x[k] + sin_phi * d_perp[k] for k in range(DIM)
                    ]
                    x_mp = at_radius_mp(d_x, r_x_mp)
                    y_mp = at_radius_mp(d_y, r_x_mp)
                    samples.append(collect_sample(x_mp, y_mp, f"sym_phi_{phi}"))

                # 3b: slightly different radii, angular perturbation.
                # Only at moderate r so the radius-delta case stays well
                # below R_MAX. Skip if r_x + delta exceeds R_MAX.
                for delta_r in (1e-3, 1e-2, 1e-1):
                    if r_x + delta_r > R_MAX:
                        continue
                    r_y_mp_perturbed = mpf(r_x) + mpf(delta_r)
                    # Use the smallest angular perturbation to combine with
                    # the radius offset — that's the "real-world clustered"
                    # case where directions are nearly parallel.
                    phi_mp = mpf(PERTURBATION_PHIS[0])
                    cos_phi = cos(phi_mp)
                    sin_phi = sin(phi_mp)
                    d_y = [
                        cos_phi * d_x[k] + sin_phi * d_perp[k] for k in range(DIM)
                    ]
                    x_mp = at_radius_mp(d_x, r_x_mp)
                    y_mp = at_radius_mp(d_y, r_y_mp_perturbed)
                    samples.append(collect_sample(x_mp, y_mp, f"near_sym_dr_{delta_r}"))

        if (i + 1) % 4 == 0 or i == GRID_SIZE - 1:
            print(f"  row {i + 1}/{GRID_SIZE} done ({len(samples)} samples)", file=sys.stderr)

    return samples


# ---------------------------------------------------------------------------
# Dispatch optimization
# ---------------------------------------------------------------------------


def dispatched_err(sample: Sample, threshold_t: float, ratio: float) -> float:
    """Mirror of the Rust dispatcher. Returns the propagated d-err under
    `(threshold_t, ratio)`."""
    t_min = min(sample.t_x, sample.t_y)
    t_max = max(sample.t_x, sample.t_y)
    asymmetric = (t_min < threshold_t) or (t_max > ratio * t_min)
    return sample.err_naive_d if asymmetric else sample.err_stable_d


def find_best_constants(
    samples: List[Sample],
) -> Tuple[float, float, float]:
    """Search the (THRESHOLD_T, RATIO) candidate grid for the pair minimizing
    the worst-case dispatched d-err. Returns (best_t, best_r, best_worst_err).
    """
    best_t = THRESHOLD_T_CANDIDATES[0]
    best_r = RATIO_CANDIDATES[0]
    best_worst = float("inf")

    for threshold_t in THRESHOLD_T_CANDIDATES:
        for ratio in RATIO_CANDIDATES:
            worst = 0.0
            for sample in samples:
                worst = max(worst, dispatched_err(sample, threshold_t, ratio))
            if worst < best_worst:
                best_worst = worst
                best_t = threshold_t
                best_r = ratio

    return best_t, best_r, best_worst


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> None:
    rng = Xorshift64Star(SEED)
    samples = collect_grid_samples(rng)

    best_t, best_r, best_worst = find_best_constants(samples)

    # Sanity comparisons.
    worst_all_stable = max(s.err_stable_d for s in samples)
    worst_all_naive = max(s.err_naive_d for s in samples)

    # Per-regime worst d-err under the best constants.
    by_label: dict = {}
    for s in samples:
        d = dispatched_err(s, best_t, best_r)
        by_label.setdefault(s.label, 0.0)
        by_label[s.label] = max(by_label[s.label], d)

    print(file=sys.stderr)
    print(
        f"Best constants: THRESHOLD_T = {best_t:.6g}, RATIO = {best_r:.6g}",
        file=sys.stderr,
    )
    print(
        f"  worst dispatched d-err: {best_worst:.6e}\n"
        f"  worst all-stable d-err: {worst_all_stable:.6e}\n"
        f"  worst all-naive  d-err: {worst_all_naive:.6e}",
        file=sys.stderr,
    )
    print("  per-regime worst dispatched d-err:", file=sys.stderr)
    for label, err in sorted(by_label.items()):
        print(f"    {label:<14}  {err:.6e}", file=sys.stderr)

    # Build a per-(r_x, r_y) summary grid for posterity (worst over directions
    # and over regimes — the indep + sym_phi rows for each cell).
    radii = [R_MIN + (R_MAX - R_MIN) * i / (GRID_SIZE - 1) for i in range(GRID_SIZE)]

    # Group samples back into a grid keyed on (t_x, t_y) ≈ (cosh(r_x), cosh(r_y)).
    # Build expected (i, j) by closest-cosh-match. Tolerant lookup avoids
    # rounding mismatches.
    expected_t = [math.cosh(r) for r in radii]
    err_stable_grid = [[0.0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    err_naive_grid = [[0.0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    err_dispatched_grid = [[0.0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]

    def find_idx(t: float) -> int:
        # Best-match by closest cosh; the t values were generated from radii
        # via cosh, so this is exact within fp64 ULP.
        best_i = 0
        best_diff = abs(expected_t[0] - t)
        for k in range(1, GRID_SIZE):
            diff = abs(expected_t[k] - t)
            if diff < best_diff:
                best_diff = diff
                best_i = k
        return best_i

    for s in samples:
        i = find_idx(s.t_x)
        j = find_idx(s.t_y)
        err_stable_grid[i][j] = max(err_stable_grid[i][j], s.err_stable_d)
        err_naive_grid[i][j] = max(err_naive_grid[i][j], s.err_naive_d)
        err_dispatched_grid[i][j] = max(
            err_dispatched_grid[i][j],
            dispatched_err(s, best_t, best_r),
        )

    output = {
        "format_version": 2,
        "description": (
            "Calibration constants for the Phase-5.7 inner-product dispatcher in "
            "lorentz_vec. THRESHOLD_T and RATIO drive the asymmetric/symmetric "
            "regime decision. Generated by scripts/calibrate_inner_dispatch.py "
            f"at mpmath {mp.prec}-bit precision; metric is propagated d-error "
            "across three sampling regimes (asymmetric/symmetric-large-d/symmetric-"
            "small-d). See the script's docstring for methodology."
        ),
        "mpmath_precision_bits": mp.prec,
        "grid_size": GRID_SIZE,
        "r_min": R_MIN,
        "r_max": R_MAX,
        "directions_per_cell": DIRECTIONS_PER_CELL,
        "perturbation_phis": PERTURBATION_PHIS,
        "dim": DIM,
        "seed": SEED,
        "threshold_t": best_t,
        "ratio": best_r,
        "worst_dispatched_d_err": best_worst,
        "worst_all_stable_d_err": worst_all_stable,
        "worst_all_naive_d_err": worst_all_naive,
        "per_regime_worst_dispatched_d_err": by_label,
        "n_samples": len(samples),
        "radii": radii,
        "err_stable_d_grid": err_stable_grid,
        "err_naive_d_grid": err_naive_grid,
        "err_dispatched_d_grid": err_dispatched_grid,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(output, f, indent=2)
        f.write("\n")
    print(
        f"wrote calibration to {OUTPUT.relative_to(REPO_ROOT)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
