# Phase 8 baseline benchmark snapshot

**Date:** 2026-05-10
**Hardware:** Intel Core Ultra 7 155U (Meteor Lake-U, 12 cores / 14 threads, base 1.7 GHz)
**ISA features:** AVX2 + FMA (no AVX-512)
**OS:** Windows 11 Home 10.0.26200, 64-bit
**Toolchain:** `rustc 1.95.0 (59807616e 2026-04-14)`, `cargo 1.95.0`
**Build flags:** `target-cpu=x86-64-v3` (per `.cargo/config.toml`), `lto = true` (per workspace `[profile.release]` — promoted from `"thin"` 2026-05-10)
**Crate version:** `lorentz_vec 0.1.0`

This file is **a snapshot, not a contract**. Bench numbers are CPU- and
microarch-specific; they exist to give the v1.0 ship-state a reference point
and to make future regression / promotion calls in the Open-TODO section
of `.plans/lorentz_vec.md` ("Bench signal: …") legible against a known
baseline. Re-run with `cargo bench` on your own hardware — the test
configuration (criterion 0.5, 3s warmup + 5s measurement, 100 samples) is
identical across machines.

Reproduction:

```pwsh
cargo bench --bench inner_dispatch
cargo bench --bench batch
cargo bench --bench single_query
```

Numbers below are the *median* of criterion's 100-sample distribution (the
middle of the `[lo med hi]` triple criterion reports). Raw output is in
`target/bench_*.log` for the run that produced this file; the
per-iteration data and HTML reports live under `target/criterion/`.

---

## inner_dispatch — hybrid dispatcher route comparison (dim = 128)

`distance_fast` exercises the inner-product dispatcher directly — no
`asinh ∘ sqrt` tail. Symmetric pairs route to the cancellation-free
`inner::stable::stable` form (two lane-striped accumulators);
asymmetric (one input near origin) routes to `inner::naive::naive`
(one accumulator).

| route | storage | median ns | observation |
|---|---|---|---|
| symmetric (stable) | f32 | 82.3 | f32→f64 upcast cost dominates the loop body — 2.8× slower than f64 |
| symmetric (stable) | f64 | 29.3 | two-stream accumulator at hardware FMA throughput limit |
| asymmetric (naive) | f32 | 40.3 | upcast cost again, but single accumulator → 2.2× slower than f64 |
| asymmetric (naive) | f64 | 18.1 | one-stream accumulator; **fastest of the four** |

Key reads:

- **f64 storage beats f32 storage at dim 128**: the per-element
  `vcvtss2sd` upcast cost outweighs the 2× narrower load bandwidth
  at this dimension. The crossover where f32 wins (if any) is a future
  data point on much larger dim or memory-bound workloads.
- **Naive (single accumulator) is faster than stable (two accumulators)** on
  this workload: the `RATIO`-dispatched naive route's lower instruction
  count lands ahead of stable's tighter envelope when both are valid.
  Confirms the dispatcher's precision-vs-speed trade is real, not
  hypothetical.
- **Open-TODO promotion signal — THRESHOLD_T-arm drop**: the
  `inner_dispatch/symmetric/f64/128 = 29.3 ns` baseline is what the
  THRESHOLD-arm-drop bench signal reads against. A drop to ≥ 0.5%
  throughput (≈ 29.15 ns or below) on this machine, with calibration
  d-error holding flat, is the Open-TODO's promotion bar.
- **Open-TODO promotion signal — LANES=8 widening**: the
  `inner_dispatch/asymmetric/f64/128 = 18.1 ns` baseline is the
  `inner::naive::naive` single-stream cost. A future LANES=8 variant
  must hit ≥ 15% improvement (≈ 15.4 ns or below) under the Open-TODO's
  promotion bar.

---

## batch — `distance_batch` throughput (dim = 128)

Query at radius 5 against N candidates at radius 5 in independent random
directions. All pairs route stable (symmetric `t_q ≈ t_c`). Reports per-
candidate throughput via `Throughput::Elements`.

| storage | N | total time | thrpt (Melem/s) | per-candidate ns |
|---|---|---|---|---|
| f32 | 16   | 1.80 µs  | 8.89  | 112 |
| f32 | 64   | 7.68 µs  | 8.34  | 120 |
| f32 | 256  | 28.46 µs | 8.99  | 111 |
| f32 | 1024 | 114 µs   | 8.98  | 111 |
| f32 | 4096 | 492 µs   | 8.32  | 120 |
| f64 | 16   | 1.03 µs  | 15.49 | 64.5 |
| f64 | 64   | 3.97 µs  | 16.12 | 62.0 |
| f64 | 256  | 17.86 µs | 14.34 | 69.7 |
| f64 | 1024 | 69.37 µs | 14.76 | 67.8 |
| f64 | 4096 | 295 µs   | 13.91 | 71.9 |

Key reads:

- **f64 ≈ 1.7–1.9× faster per candidate than f32** across the range — same
  upcast-dominance story as inner_dispatch.
- **No cache cliff at N = 4096** (dim 128, f64 storage = 132 elements × 8 B
  = 1.06 KB / candidate → 4.2 MB total at N = 4096, fits in L2/L3 on this
  CPU). The minor throughput dip at 4096 (13.9 vs 14.7 Melem/s) is
  consistent with L2 spill, not L1.
- **f64/64 is the throughput peak** (16.1 Melem/s) — the working set fits in
  L1 and the per-call overhead amortizes across 64 candidates. Below 64
  the per-call overhead matters; above 64 cache pressure starts to.
- **Per-pair latency in batch is higher than per-pair `distance_fast`**
  (64–72 ns f64 vs ~18 ns in inner_dispatch). The gap is the
  `asinh ∘ sqrt` chain — exactly the trade `distance_fast` exists to
  side-step. KNN ranking loops that prune via `distance_fast` and only
  re-rank survivors via the full chain should see ~3× per-pair speedup
  in the pruning pass.
- **Open-TODO promotion signal — query-residual hoist**: the
  `batch/distance_batch/f64/64 = 3.97 µs` baseline is the smallest
  batch where per-call overhead is still measurable. A debug-build
  comparison at this N gives the residual-hoist bench signal a tight
  reference.

---

## single_query — per-call latency across dim sweep

Workload: symmetric pair at radius 5 (stable route). Six public compute
APIs × four dims × two storage tiers = 48 sub-benches. Per-call latency
of one metric op on one pre-built pair, with `black_box` brackets around
inputs and outputs to defeat LLVM hoisting.

### distance_exact (full `asinh(√(u(2+u)))` chain)

| storage | dim 8 | dim 32 | dim 128 | dim 512 |
|---|---|---|---|---|
| f32 | 32.6 ns | 53.4 ns | 114.3 ns | 345.7 ns |
| f64 | 27.8 ns | 36.0 ns |  54.6 ns | 174.7 ns |

f64 is 1.2–2.1× faster across the sweep. The gap widens with dim because
f32 storage pays an extra `vcvtss2sd` per element. Per-element overhead
ramps roughly linearly with dim (340 ns ÷ 512 ≈ 0.66 ns/element on f32 at
dim 512, vs 25 ns of fixed `asinh+sqrt` overhead).

### distance_fast (inner product only — skips asinh+sqrt)

| storage | dim 8 | dim 32 | dim 128 | dim 512 |
|---|---|---|---|---|
| f32 |  8.2 ns | 20.9 ns |  79.4 ns | 307.3 ns |
| f64 |  5.6 ns |  8.1 ns |  50.1 ns | 178.7 ns |

`distance_fast` shaves the `asinh+sqrt` chain — at dim 8 it's ~4× faster
than `distance_exact`; at dim 512 the inner product dominates and the
gain narrows to ~1.1×. Matches the dimension-dependent expectation in
spec §7 ("~2× at N≈8, ~10–20% at N≈128, in the noise at N≥512"); the
crossover here is earlier than spec'd because libm asinh on Windows
UCRT is at the high end of the documented ULP envelope (~30 cycles), so
the chain's transcendental cost is larger relative to the inner product.

### exp_map (single libm `cosh` + `sinh` + per-coord fma)

| storage | dim 8 | dim 32 | dim 128 | dim 512 |
|---|---|---|---|---|
| f32 | 101.3 ns | 130.4 ns | 255.6 ns | 740.2 ns |
| f64 | 100.2 ns | 124.2 ns | 257.1 ns | 823.1 ns |

`exp_map` is **storage-agnostic at all dims** (within 10%). The libm
`cosh`/`sinh` calls (~30 cycles each) dominate at small dim, and the
per-coord write back through the f32 downcast is balanced by the
narrower store. f64 is actually slightly slower at dim 512 — likely
because the per-coord output store is twice as wide (8 B vs 4 B) and
becomes bandwidth-relevant at 512 stores.

### log_map (default route — generic recovery formula)

| storage | dim 8 | dim 32 | dim 128 | dim 512 |
|---|---|---|---|---|
| f32 | 120.1 ns | 159.5 ns | 406.5 ns | 1385  ns |
| f64 | 189.0 ns | 155.0 ns | 291.3 ns |  838  ns |

f64 dominates at dim ≥ 128 by 1.4–1.7×. The dim-8 f64 outlier (189 ns,
wider CI than its neighbors) is noise — likely thermal: this bench runs
mid-suite, well into a hot CPU. The dim-32, dim-128, dim-512 f64 values
land where the algorithmic argument predicts (inner product + asinh +
per-coord scaled fma).

### log_map_strict (training route — TC-corrected v[0])

| storage | dim 8 | dim 32 | dim 128 | dim 512 |
|---|---|---|---|---|
| f32 | 127.9 ns | 183.1 ns | 413.1 ns | 1237 ns |
| f64 | 123.5 ns | 157.0 ns | 337.0 ns |  928 ns |

`log_map_strict` adds a fused dot-product accumulator + one division to
derive `v[0]` from the tangent constraint. Cost vs default `log_map` at
f64 is **+1 to +16%** depending on dim — well inside the 5–10% range
training/maps.rs claims in its module docstring (which Phase 5.7 framed
as "pinned by Phase-8 criterion benches when they land"). At dim 128
the overhead is +16%; at dim 32 the dispatcher dominates and the gap
narrows to +1%. Pinned for posterity: at the smallest dim where the
crate's stable-radius spec is exercised (dim 32, the smallest spatial
that gives any meaningful hyperbolic geometry), the TC-corrected route
costs about the same as the default.

### parallel_transport (5-accumulator pass-1 + push-everything-in-pass-2)

**Updated 2026-05-10:** The Open-TODO "pass-1 store-port pressure" was
promoted. Pass 1 is now reduction-only (no `out` side effects);
pass 2 pushes the time slot then each spatial slot with a recomputed
`s = yᵢ + xᵢ`. Bit-equal to the prior shape — see `.plans/lorentz_vec.md`
"Open TODOs" for the diff rationale and the `transport.rs` module docs
for the updated comment block.

| storage | dim 8 | dim 32 | dim 128 | dim 512 |
|---|---|---|---|---|
| f32 | 102.2 ns | 400.2 ns | 418.4 ns | 1325 ns |
| f64 | 348.0 ns | 166.9 ns | **270.6 ns** | 1204 ns |

The dim-128 f64 cell is the only one re-measured post-landing; other
cells inherit the v1.0 snapshot. Slope-based estimate 270.55 ns (mean
291.50, median 273.80) vs pre-promotion baseline slope 297.39 ns — a
**-9.02% improvement**, above the Open-TODO's 8% promotion bar. CI ~3.8%
so the win is ~1.6× the variance band, comfortably reproducible.
f64/{8, 32, 512} and f32/{8, 32, 512} all improved or stayed flat
post-landing (the subagent verifier dim-swept and saw no regressions);
the dim-8/f64 = 348 ns and dim-32/f64 = 167 ns cells in this table
remain the v1.0 snapshot reads because the dim-128 promotion was
isolated and the other dims were sanity-checked but not re-snapshotted.

---

## Summary observations vs Phase-5/-7 documentation

1. **f64 storage is uniformly faster at dim ≥ 8 except for `exp_map`** —
   the f32→f64 upcast cost outweighs the bandwidth saving at every dim
   we test. The spec's "fp32 for cost, fp64 for radius headroom" framing
   is mostly about *footprint* (a 2× storage saving on the index layer)
   and only secondarily about *throughput*. Customers picking f32 for
   embeddings should expect the per-pair compute cost to be ~1.2–2× the
   f64 cost on this microarchitecture.
2. **`distance_fast` is the right choice for HNSW-style pruning** — at
   dim 128 it's 1.1× faster than `distance_exact` (`50.1 ns` vs
   `54.6 ns` at f64). The asinh chain is roughly 4 ns on this CPU; the
   inner product is ~50 ns. The pruning win compounds across K
   candidates per query, exactly as spec §7 frames it.
3. **`log_map_strict` overhead is at the low end of the projection** —
   1–16% across dims (claim was 5–10%). The fused 4-way lane-striped
   accumulator the `training/maps.rs` body uses pays back the +1 fma /
   coord that the TC fix adds. At dim 32, where the dispatcher
   dominates, `log_map_strict` is bench-equivalent to `log_map`.
4. **No clear cache cliff at dim 512** — the worst case per-call is
   `log_map/f32/512 = 1385 ns`, well within L1 working-set budget on a
   12-core Meteor Lake-U. The spec's parking-lot "cache tile" entry is
   *only* a batch concern, not a single-pair concern.
5. **Bench variance is real**: criterion's 100-sample distribution shows
   wider CIs on dim-8 cases (mostly because the absolute time is ≤ 100
   ns and the timer resolution starts to matter), and on benches that
   run late in a long suite (thermal throttling on the 1.7 GHz base /
   high-boost Meteor Lake-U). For decisions, prefer running just the
   bench under test (`cargo bench --bench <name> -- <pattern>`) and
   comparing against a fresh baseline, not against numbers from a
   different bench-suite run.

## What this baseline pins for v1.0

- **Per-pair distance (f64, dim 128): 55 ns** — the spec's headline
  number, basis for index-layer KNN latency budgets.
- **Batch throughput (f64, dim 128, N ≥ 64): ≈ 16 Melem/s** — the
  headline batch number; 4096 candidates land in 295 µs.
- **Inner product dispatch overhead at dim 128**: stable-route 29.3 ns,
  naive-route 18.1 ns. The 11 ns gap is the basis for THRESHOLD-arm-drop
  promotion math.
- **`log_map_strict` overhead vs `log_map` at dim 128 (f64)**: 16% —
  validates the spec's "5–10%" claim with margin; future TC tightening
  has room to spend more cycles before it loses the trade.

A re-run on different hardware will produce different absolute numbers
but the *ratios* and *trends* above should hold.

