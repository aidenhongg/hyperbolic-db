# lorentz_vec — design specification

**Status:** LOCKED for v1
**Plan:** [`.plans/lorentz_vec.md`](../../../.plans/lorentz_vec.md)
**Scope:** trait surface, vector representation, validation policy, serde story, ancillary policies (crate layout, MSRV, naming, unsafe, testing baseline).

This is the design lock for v1. Decisions here are final; deferred items are listed in §12.

---

## 1. Crate layout

- `crates/lorentz_vec/` in the HDB-V1 workspace.
- Standalone, separately publishable crate. Not coupled to the index/traversal layer above it.
- Edition 2021. MSRV 1.75. License: MIT OR Apache-2.0 (Rust ecosystem default).
- `#![deny(missing_docs)]`, `#![forbid(unsafe_code)]` at crate root, with the single allowed exception in §9.
- Mandatory deps: `bytemuck = { version = "1", features = ["extern_crate_alloc"] }` (Pod plus `bytemuck::allocation::zeroed_slice_box` for `LorentzVec::origin`). No other runtime deps in v1.
- Optional deps: `serde = { version = "1", features = ["derive"], optional = true }` behind feature `serde`, off by default.
- Dev deps: per-phase (see §10). `proptest` (Phase 1); `serde` + `serde_json` (Phase 2 fixture driver); `criterion` only when Phase 8 lands.

## 2. The `LorentzScalar` trait

```rust
mod private {
    /// Sealed-trait marker. Downstream crates cannot implement
    /// `LorentzScalar` — adding a storage type is a deliberate Phase-9+
    /// scope decision, not a casual trait impl.
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

pub trait LorentzScalar:
    bytemuck::Pod + Copy + Send + Sync + 'static + private::Sealed
{
    /// Diagnostic name. Used in error messages and panic strings.
    const NAME: &'static str;

    /// Upcast to f64. For f32, this is exact. For f64, identity.
    fn to_f64(self) -> f64;

    /// Downcast from f64. For f32, round-to-even; may lose precision.
    /// For f64, identity.
    fn from_f64(value: f64) -> Self;

    /// Native finiteness predicate. Generic callers iterating over `&[S]`
    /// (e.g. `LorentzVec::is_finite`) avoid the f32 → f64 upcast.
    fn is_finite(self) -> bool;
}

impl LorentzScalar for f32 {
    const NAME: &'static str = "f32";
    #[inline] fn to_f64(self) -> f64 { self as f64 }
    #[inline] fn from_f64(value: f64) -> Self { value as f32 }
    #[inline] fn is_finite(self) -> bool { f32::is_finite(self) }
}

impl LorentzScalar for f64 {
    const NAME: &'static str = "f64";
    #[inline] fn to_f64(self) -> f64 { self }
    #[inline] fn from_f64(value: f64) -> Self { value }
    #[inline] fn is_finite(self) -> bool { f64::is_finite(self) }
}
```

**Rationale.**

- `bytemuck::Pod` is required from day 1, not deferred to Phase 7. Pod is a constraint on layout, not an extension; both `f32` and `f64` already satisfy it. Adding it later forces a breaking trait-bound change. Costs nothing now.
- `Copy + Send + Sync + 'static` are baseline expectations for storage scalars; without them the type cannot live in `Vec`/`Box`/`Arc`-shared structures or cross thread boundaries.
- `private::Sealed` enforces the "no third impls in v1" decision at the type level. A downstream `impl LorentzScalar for fp16` would silently violate the cancellation-free invariants every metric op depends on; sealing makes that impossible without modifying this crate.
- `to_f64` / `from_f64` are the conversion contract. f32 → f64 is exact (fp32 ⊂ fp64 exactly). f64 → f32 follows IEEE 754 round-to-even. Documented as a contract, not a feature flag.
- `is_finite` is a native predicate, not a comparison. It exists so `LorentzVec::is_finite` can iterate `&[S]` without paying the f32 → f64 upcast per element.
- `NAME` is a `const &'static str` for diagnostics. Not used for dispatch.

**What the trait deliberately does NOT include:**

- No `EPSILON` associated constant. The plan forbids epsilon-based validation; exposing one invites misuse.
- No comparison operators. Lorentz vectors do not compare; their distance does.
- No arithmetic. Storage scalars do no math; compute happens in fp64 always.
- No `Default`. Zero is not a valid Lorentz vector component, and providing one invites bugs.
- No `Display` / `Debug`. The host crate's `LorentzVec` Debug impl handles formatting at the right granularity.

**No third impls in v1.** No fp16, no bf16, no posit, no MCF. Each requires revisiting the no-Taylor-branch decision (plan §"Precision"), which is a Phase-9+ scope conversation. The `Sealed` bound makes this a hard constraint, not a convention.

## 3. Vector representation

Internal storage: `Box<[S]>`.

```rust
pub struct LorentzVec<S: LorentzScalar> {
    /// Layout: [time, spatial_0, spatial_1, ..., spatial_{n-1}].
    /// Length = 1 + spatial_dim. Always ≥ 2.
    data: Box<[S]>,
}
```

**Why `Box<[S]>` and not alternatives:**

- `Vec<S>` carries a `usize` of capacity. A LorentzVec never grows; capacity tracking is dead weight. 24 bytes vs 16 bytes per vector matters at 100M-vector scale (≈800 MB savings on a 100M-vector collection).
- `Arc<[S]>` is shared ownership. Lorentz vectors are owned by their collection; sharing is a higher-layer concern.
- `[S; N]` (const-generic) is rejected by the plan. Multi-tenant DB serves arbitrary embedding dimensions from one binary.
- Raw pointer + len has all costs of `Box<[S]>` plus manual lifetimes. Use only if profiling shows allocator overhead matters; not in v1.

**Layout convention.** `data[0]` is the time component (`x₀`); `data[1..]` is the spatial part (`x_s`). This ordering is fixed and load-bearing — it matches geoopt and HTorch and avoids per-call slicing logic in the inner-product hot path.

**Borrowed view (Phase 7, landed).** `LorentzVecRef<'a, S>` wraps `&'a [S]` — `Copy`, zero-allocation, 16 bytes (fat pointer). Constructed via `LorentzVec::view(&self) -> LorentzVecRef<'_, S>` (owned-side path, zero-copy borrow over the existing `Box<[S]>`) or `LorentzVecRef::from_slice_unchecked(&'a [S]) -> Self` (mmap-side path, same panic-on-`len < 2` contract as the owned `LorentzVec::from_slice_unchecked`). Same accessor surface as the owned wrapper: `dim`, `time`, `spatial`, `is_finite`, plus the crate-internal `data` and `debug_assert_on_manifold`.

**Public compute APIs are ref-only post-Phase-7.** `distance_exact`, `distance_fast`, `exp_map`, `log_map`, `parallel_transport`, `distance_batch`, and `training::log_map_strict` consume `LorentzVecRef<'_, S>` (and `&[LorentzVecRef<'_, S>]` for `distance_batch`'s candidates). Owned-vector callers route through `.view()`; mmap callers route through `LorentzVecRef::from_slice_unchecked` directly. The two paths feed the same kernel, so behavior is bit-equal across them — see `tests/property.rs::distance_exact_agrees_owned_view_vs_ref_constructor_f64` for the proptest pin and `tests/property.rs::mmap_flow_*` for the end-to-end mmap simulation. The owned `LorentzVec::debug_assert_on_manifold` and `LorentzVec::data` were removed at Phase 7 — the canonical implementations live on `LorentzVecRef`, and the owned-side accessor surface is `time`, `spatial`, `dim`, `is_finite`, `view`.

**Why ref-only.** A unified surface lets the index/traversal layer above this crate consume mmap'd byte arenas, flat `Vec<S>` arenas, and per-row owned `LorentzVec<S>` instances through one kernel signature, without per-call buffer indirection. Cost: `.view()` at owned-side callsites — eight characters that read at the call site exactly the way the lifetime flows.

**Pod constraint.** Neither `LorentzVec<S>` (owns a `Box`) nor `LorentzVecRef<'a, S>` (carries a lifetime) is `Pod`. Both are wrappers around storage that *is* `Pod`: the persistence repr is `&[S]`, which inherits Pod from `S`. Confusion-tax is real but unavoidable: the wrappers and the persistence layout are different types by design. The flat-slice wire format is exactly the layout `bytemuck::cast_slice` consumes — Phase-6's `bytemuck_pod_roundtrip_*` and Phase-7's `mmap_flow_*` together pin the persistence loop.

**No `PartialEq`, `Eq`, or `Hash` on `LorentzVec` in v1.** Both have a wrong-by-default semantic for floats: `PartialEq` makes `NaN ≠ NaN` and `+0.0 == −0.0` (so dedup misses NaN-containing rows and conflates signed zeros), and `Hash` cannot ride on `PartialEq` for floats at all. The right tool for DB-side dedup is a free function `bytewise_eq(a, b) -> bool` over `bytemuck::cast_slice::<S, u8>` — bit-exact, NaN-safe, distinguishes ±0 — paired with a byte-wise hasher. Out of scope for the MVP; revisit when a real consumer (dedup, replica-consistency cache key) asks for it.

## 4. Constructor and validation policy

Three constructors. **All errors panic — no `Result` types in v1.** Fail-loud is the MVP-stage philosophy.

```rust
impl<S: LorentzScalar> LorentzVec<S> {
    /// The hyperboloid origin: (1, 0, 0, ..., 0).
    /// PANICS if spatial_dim == 0.
    pub fn origin(spatial_dim: usize) -> Self;

    /// Construct from a spatial part. The time component is computed as
    /// t = sqrt(1 + Σ spatial_i²) so the result lands exactly on the
    /// upper hyperboloid sheet in fp64 precision.
    ///
    /// PANICS:
    /// - if spatial.is_empty() (need at least 1+1 dimensions)
    /// - if any spatial component is NaN or infinite
    /// - if 1 + Σ spatial_i² overflows to infinity in fp64
    ///
    /// Does NOT validate that the input is "close to" any prior-claimed
    /// Lorentz vector. We trust the caller's spatial part as-is and
    /// produce the on-manifold point with that spatial component.
    /// Garbage in, on-manifold-but-meaningless garbage out.
    pub fn from_spatial(spatial: &[S]) -> Self;

    /// Construct from a raw [time, spatial...] slice without ANY validation.
    /// PANICS only if data.len() < 2 (clear API misuse).
    /// Does NOT check finiteness, sign of t, or manifold proximity.
    /// Caller asserts the on-manifold contract.
    ///
    /// Used for hot-path construction from trusted sources: output of
    /// exp_map, in-memory projection results, mmap-loaded bytes from a
    /// previously-validated persistence layer.
    pub fn from_slice_unchecked(data: &[S]) -> Self;
}

/// In-place projection onto the upper hyperboloid sheet.
/// After return: data[0] = sqrt(1 + Σ data[1..]_i²) in fp64 precision.
/// PANICS if data.len() < 2.
/// Assumes finite spatial input. NaN/Inf in produces NaN out.
/// Use for batch reprojection of mmap-loaded vectors when drift is suspected.
pub fn project_unchecked<S: LorentzScalar>(data: &mut [S]);
```

**Validation policy: panic for clearly-broken, reproject everything else.**

The MVP contract with the layer above (the DB write path) is: **you give us spatial parts, we give you on-manifold vectors.** We do not validate that your input was "supposed to be" on-manifold. If your training pipeline produced drifted embeddings, we project them onto the manifold along the spatial direction and proceed. If your pipeline produced complete garbage, we project that garbage and proceed; downstream distances and KNN will reflect the garbage.

This is GIGO at the metric layer. Validation belongs at the DB-write boundary, where the layer that knows the schema and customer can decide policy. lorentz_vec is a metric primitive, not a validation layer.

**What we do panic on:**

| Condition | Where | Why |
|---|---|---|
| `spatial.is_empty()` in `from_spatial` | API misuse | A 1-dim Lorentz vector is degenerate; no useful operations on it |
| Non-finite spatial component | Data error | Reprojection of NaN gives NaN, silently corrupting downstream — fail loud |
| Spatial-norm overflow (`1 + Σsᵢ² == Inf`) | Data error | Output would have Inf time component; not a Lorentz vector |
| `data.len() < 2` in `from_slice_unchecked` | API misuse | Same as `spatial.is_empty()` |
| `spatial_dim == 0` in `origin` | API misuse | Same |

**What we do NOT panic on (and do not validate):**

- Off-manifold input. We just reproject. No residual check, no tolerance.
- Caller-supplied time components in `from_slice_unchecked`. Trust the bytes.
- Sign of computed components. The `sqrt(1 + |s|²) > 0` guarantee is structural.

**Why panic and not `Result`.** MVP-stage fail-loud. The DB layer above lorentz_vec is the validation boundary; if user data reaches lorentz_vec with NaN, the upstream layer has a bug that should fail loud, not get pushed further down via `Result`. In multi-tenant deployments, `catch_unwind` at the request boundary contains tenant-A panics from affecting tenant-B queries.

Panic messages include the offending value (`"LorentzVec::from_spatial: spatial[3] is NaN"`) so debugging is direct. Hand-rolled, no `thiserror` (no error types exist in v1).

**Debug-build invariant.** Public methods that consume a `LorentzVec` on the compute path (`distance_*`, `exp_map`, `log_map`, `parallel_transport`) `debug_assert!` that the cancellation-free residual

```
|x₀ − sqrt(1 + Σ xᵢ²)| / x₀  <  1e-3
```

on entry. This catches user code that bypassed projection via `from_slice_unchecked` and accumulated drift past tolerance. In release builds the assertion is removed; in debug builds the cost is one sqrt + one division per call, which is negligible during development.

**Why this predicate and not `|⟨x,x⟩_L + 1|`.** The naive form has cancellation error of order `ulp(x₀²)` — at radius 30 in fp64 that is ≈ 3 × 10⁹, larger than any threshold that would catch real bugs. The cancellation-free form has 14 orders of magnitude headroom between legitimate fp drift (~10⁻¹⁶) and nonsense (≥ 10⁻¹). Same plan §"Lorentz inner product" principle applied to the debug invariant.

**No `Default` impl on `LorentzVec`.** The hyperboloid origin is meaningful, but no default *dimension* is meaningful. `Default = origin(0)` violates the dim ≥ 1 invariant; `Default = origin(N)` for any specific N is arbitrary. Use `LorentzVec::origin(dim)` explicitly.

## 5. Tangent vectors

For Phase 0 v1: tangent vectors are returned as `Box<[f64]>` (in: `&[f64]`).
No newtype.

```rust
pub fn log_map<S: LorentzScalar>(x: &LorentzVec<S>, y: &LorentzVec<S>) -> Box<[f64]>;
pub fn exp_map<S: LorentzScalar>(x: &LorentzVec<S>, v: &[f64]) -> LorentzVec<S>;
pub fn parallel_transport<S: LorentzScalar>(
    x: &LorentzVec<S>,
    y: &LorentzVec<S>,
    v: &[f64],
) -> Box<[f64]>;
```

**Why `Box<[f64]>` and not `Vec<f64>`.**

`log_map` and `parallel_transport` build the result once and never grow it — the tangent vector's length is structurally tied to `x.dim() + 1`. `Vec<f64>` carries an 8-byte capacity field that no caller ever uses; `Box<[f64]>` drops it (16-byte struct vs 24-byte, one fewer return register on SysV ABI) and signals at the type level that the buffer is single-shot. Internal construction is unchanged (`Vec::with_capacity(n)` + `n` pushes); the trailing `.into_boxed_slice()` is a no-op realloc since `cap == len == n` by construction.

Callers consume the tangent through the slice surface (iteration, indexing, deref-coercion to `&[f64]` when feeding back into `exp_map` / `parallel_transport`), which `Box<[f64]>` provides via `Deref<Target = [f64]>` without ceremony.

**Why not a `TangentVec<S>` newtype.**

The plan ships compute in fp64 always; tangent vectors only exist as fp64. A `TangentVec<S>` parameterized by storage does not reflect reality. A `TangentVec` (no S) wrapping `Box<[f64]>` adds clarity but does not enforce the property that matters: that `v` is a tangent at a specific base point `x`. The type system can express "is a tangent vector type" but not "is a tangent at *this* x." So the newtype catches almost no real bugs while taxing every callsite with wrap/unwrap noise.

**Revisit when:** if confusion bugs in the index/traversal layer reveal a pattern the type system *could* catch (e.g., users mistaking a Lorentz spatial part for a tangent), introduce `TangentVec(Box<[f64]>)` with an optional `base_point` field for debug-build invariant checks.

## 6. Serde

Behind feature flag `serde`, off by default.

```toml
[dependencies]
bytemuck = { version = "1", features = ["extern_crate_alloc"] }
serde = { version = "1", features = ["derive"], optional = true }

[features]
default = []
serde = ["dep:serde"]
```

The serde repr is the flat `[S]` slice (same shape as the eventual mmap layout). Round-trips through JSON, MessagePack, postcard, bincode without format-specific code.

**Deserialization does NOT validate.** `from_slice_unchecked` semantics. A debug-build `debug_assert!` on the manifold residual fires in debug builds; release builds trust the bytes.

**Why no validation on deserialize.** Bulk persistence paths (snapshot restore, replication catch-up, RPC ingestion) cannot afford `from_components`-level validation per vector. The DB write path is responsible for validating user data before persistence; the read path trusts. A `from_slice_strict` deserializer wrapper is parked for v2 if customer demand emerges.

**Format selection deferred.** No bincode/postcard/rmp commitment in v1. Phase-7's mmap-layout decision pins the *layout* — flat `[S]` slice, no header struct — but the serde feature itself is parking-lot until a customer ships persistence. The on-disk shape is fully specified by §3's layout convention plus the `bytemuck::Pod` round-trip from §10; a future serde format wraps that layout, it does not change it.

## 7. Naming and module layout

```
crates/lorentz_vec/
├── Cargo.toml
├── benches/                     ← criterion benches                  [Phase 8]
│   ├── common.rs                ← shared bench helpers (Xorshift, point_at_radius, ...)
│   ├── single_query.rs          ← per-call latency × {dim} × {f32, f64}
│   ├── batch.rs                 ← distance_batch throughput × {N} × {f32, f64}
│   └── inner_dispatch.rs        ← stable vs naive routing × {f32, f64}
├── calibration/                 ← committed dispatcher calibration  [Phase 5.7]
│   └── inner_dispatch.json      ← (THRESHOLD_T, RATIO) constants + sweep data
├── docs/
│   └── spec.md                  ← this document
├── proptest-regressions/        ← checked-in proptest seed corpus
├── src/
│   ├── lib.rs                   ← re-exports, crate-level docs
│   ├── scalar.rs                ← LorentzScalar trait + impls
│   ├── vec.rs                   ← LorentzVec (owned), constructors, project_unchecked
│   ├── vec_ref.rs               ← LorentzVecRef (borrowed view)     [Phase 7]
│   ├── inner/                   ← hybrid -⟨x,y⟩_L − 1 dispatcher    [Phase 5.7]
│   │   ├── mod.rs               ← dispatcher (pub(crate)) + dispatch tests
│   │   ├── stable.rs            ← cancellation-free chain (pub(crate))
│   │   └── naive.rs             ← production-grade naive (pub(crate))
│   ├── training/                ← training-route module             [Phase 5.7]
│   │   ├── mod.rs               ← re-exports + log_map_strict
│   │   └── maps.rs              ← log_map_strict (TC-corrected)
│   ├── distance.rs              ← distance_exact, distance_fast      [Phase 2]
│   ├── maps.rs                  ← exp_map, log_map                   [Phase 3]
│   ├── transport.rs             ← parallel_transport                 [Phase 4]
│   └── batch.rs                 ← distance_batch                     [Phase 6]
└── tests/
    ├── property.rs              ← public-API property tests, Phases 1–7
    ├── stress.rs                ← Phase 5 stress tests (#[ignore]-gated) [Phase 5]
    └── data/                    ← mpmath-generated reference vectors    [Phase 2.0]
```

`#[cfg(test)] mod tests` blocks live alongside their source for `pub(crate)` coverage (notably `inner/stable.rs`'s cancellation-free product). `tests/property.rs` is restricted to the public API.

**Public re-exports (lib.rs):**

```rust
// Crate root (default / serving route).
pub use crate::scalar::LorentzScalar;
pub use crate::vec::{LorentzVec, project_unchecked};
pub use crate::vec_ref::LorentzVecRef;                  // [Phase 7]
pub use crate::distance::{distance_exact, distance_fast};
pub use crate::maps::{exp_map, log_map};
pub use crate::transport::parallel_transport;
pub use crate::batch::distance_batch;

// Training-route module (Phase 5.7).
pub mod training;
// `training` re-exports the shared surface (distance_*, exp_map,
// parallel_transport, distance_batch) plus `log_map_strict` — the
// tangent-constraint-corrected log_map variant.
```

There is no `LorentzError` type in v1. All error conditions panic.

**Locked names (do not bikeshed in implementation):**

- Types: `LorentzVec`, `LorentzVecRef` (Phase 7), `LorentzScalar`
- Functions (default route): `distance_exact`, `distance_fast`, `exp_map`, `log_map`, `parallel_transport`, `distance_batch`, `project_unchecked`
- Functions (training route): `training::log_map_strict` (Phase 5.7)
- Constructors: `origin`, `from_spatial`, `from_slice_unchecked` (on both `LorentzVec` and `LorentzVecRef` — same panic-on-`len < 2` contract on the ref)
- Owned ↔ borrowed bridge: `LorentzVec::view` (Phase 7) and `From<&LorentzVec<S>> for LorentzVecRef<'_, S>`
- Crate-internal primitives behind the inner-product dispatcher (`pub(crate)`, no public surface): `inner::stable`, `inner::naive`

**`distance_fast` semantics (locked).** Returns the monotone surrogate `u = -⟨x,y⟩_L − 1` directly (skips the asinh and the sqrt). Documented as "monotone in geodesic distance; do *not* use for absolute distance comparison." The full geodesic distance is `asinh(sqrt(u(2+u)))`; `u` orders identically to `d`. Validate the equivalence in Phase 5's ordinal-stability stress test before declaring v1 stable. If the name proves misleading in practice, rename pre-1.0; not a 1.0 commitment.

**Performance expectation (set realistically).** `distance_fast` saves the asinh + sqrt — together roughly 30–50 cycles of transcendental work — on top of the inner product's ~2N cycles. The speedup is therefore **dimension-dependent**, not a flat multiplier:

- N ≈ 8 (small graphs): ~2× per pair — the transcendentals dominate.
- N ≈ 128 (typical embeddings): ~10–20% — the inner product dominates.
- N ≥ 512 (high-dim): in the noise.

The win compounds in batch-KNN inner loops where `distance_fast` runs ~K times per query, but at typical embedding dimensions it is not a silver bullet.

## 8. Hot-path discipline

Constraints on implementation, not API:

- **Inner product is private; dispatch is private.** The hybrid `-⟨x,y⟩_L − 1` lives in `inner/mod.rs` as `pub(crate) fn neg_inner_minus_one(...)`. The two underlying forms — cancellation-free `inner::stable::stable` and production-grade `inner::naive::naive` — are also `pub(crate)` and inaccessible to external callers. The dispatcher is the only consumer compute APIs see; direct external use of either form is forbidden by the visibility boundary.
  - **Phase 5.7 relitigation.** Phase 5.3's boundary breakdown table showed `log_exp_err` was ~1000× looser than `or_rel_err` at every radius (r=32: 2.9e-3 vs 2.8e-6). Root cause: stable's asymmetric envelope `ε·cosh²(r)` dominates u-error at one-near-origin pairs, propagating through `log_map`'s `y[0] − cosh_d·x[0]` cancellation. The cancellation-free single-form decision was relitigated for the asymmetric regime under "precision and speed" prioritization. The dispatch criterion `min(t_x, t_y) < THRESHOLD_T || max(t_x, t_y) > RATIO · min(t_x, t_y)` is calibrated against mpmath 200-bit reference (`crates/lorentz_vec/calibration/inner_dispatch.json`) and pinned as `pub(crate) const` in `inner/mod.rs`. Customer-facing impact: worst dispatched d-error 5.75e-6 vs 1.04e-2 always-stable, 7.8e-4 always-naive — three orders of magnitude tighter at the cutover.
- **Compute precision is fp64, always.** Every public function with mixed-storage inputs upcasts via `to_f64` before any arithmetic. There is no "fast path" for f64 storage that skips the upcast — `to_f64` on f64 is identity, so there is nothing to skip.
- **No allocations in inner-product or distance.** Inner-product result is a scalar; distance result is a scalar. Zero allocs on the per-pair hot path. Allocations in `exp_map` / `log_map` / `parallel_transport` / `log_map_strict` are unavoidable (return values) and tracked.
- **Buffer allocation pattern.** When a compute API must return an owned buffer (`Box<[f64]>` or `LorentzVec<S>`), pick the alloc primitive by *write coverage*:
  - **Fully overwritten buffer** (every slot computed in a loop, then written): use `Vec::with_capacity(n)` + per-iter `push`, then `into_boxed_slice` (no-op realloc since `cap == len == n`). The writes ARE the initialization; a prior memset is pure waste. Sites: `vec::from_spatial`, `maps::exp_map`, `maps::log_map` main path, `transport::parallel_transport` main path, `training::log_map_strict` main path.
  - **Partially written / all-zero buffer** (some slots stay zero, OR the all-zero state IS the desired output): use `bytemuck::allocation::zeroed_slice_box` so the zero-init rides demand-zero pages and we don't manually loop-write zeros. Sites: `vec::origin` (sets only `data[0]`, spatial slots stay zero), the `u == 0` early-return paths in `maps::log_map` / `training::log_map_strict` (output is the zero tangent).

  The rule is by write-coverage, not by output type. Both forms produce `Box<[f64]>` / `Box<[S]>`; the choice is which path leaves no dead stores. Departing without explicit reason creates the worst-of-both: paying both a memset AND per-element writes.
- **Free functions, not methods, for binary ops.** `distance_exact(x, y)` not `x.distance(y)`. The metric is symmetric and external; making it a method privileges one argument arbitrarily and clutters method-completion lists. Constructors and predicates (`is_finite`, `dim`, `time`, `spatial`, `view`) are methods.
- **Ref-only kernel signatures (Phase 7).** Every public compute API takes `LorentzVecRef<'_, S>` (or `&[LorentzVecRef<'_, S>]` for `distance_batch`). The owned-side path goes through `.view()`; the mmap-side path goes through `LorentzVecRef::from_slice_unchecked`. The kernels themselves never see an owned `LorentzVec<S>`. This makes the owned/mmap split orthogonal to the kernel implementation: a future SIMD-across-candidates batch path lands in the kernel without touching the storage representation, and a future flat-arena batch fn (parking-lot) wraps the same kernel without a second implementation.
- **`#[inline]` discipline.** `#[inline]` on trait methods, scalar accessors, and crate-internal dispatch helpers (specifically `inner::neg_inner_minus_one`, so the compiler can const-fold the dispatch criterion when one regime is statically reachable from the call site). Do *not* mark public distance/exp/log/PT `#[inline]` — let LLVM decide; they may be too large to benefit and inlining can pessimize callers.

## 9. Unsafe code policy

`#![forbid(unsafe_code)]` at crate root.

Allowed exceptions, each with `#[allow(unsafe_code)]` and a one-line justification comment:

- Custom `bytemuck::Pod` impls or derives on new storage-related types we add for zero-copy mmap layouts — cannot be expressed without unsafe.

**Phase-7 update: the allowance is parking-lot in v1.** The mmap layout chosen at Phase 7 is the flat `[S]` slice (no header, no `#[repr(C)]` wrapper struct). Stdlib's existing `Pod` impls for `f32` / `f64` cover that layout end-to-end via `bytemuck::cast_slice<u8, S>`, and `LorentzVecRef<'a, S>` wraps the resulting `&'a [S]` in safe code (it carries a lifetime, so it cannot be `Pod` itself, but it never needs to be — the *contents* are the persistent form). No `unsafe` is consumed. The exception remains in the policy because a future header-bearing layout (Phase-8+ versioning, multi-tenant arena tag, etc.) would need it, but no such struct exists in v1.

That is the entire list. No other unsafe in v1. SIMD intrinsics, manual aliasing, raw pointers — all parked for Phase-9+ profiling-driven decisions.

## 10. Testing baseline

Per-phase tests are detailed in the parent plan (`.plans/lorentz_vec.md`). Phase 0 binds the harness and conventions:

- `cargo test` is the only test harness in v1. No nextest, no separate integration runner.
- Property tests use `proptest`.
- Reference fixtures (Phase 2) are committed JSON files in `tests/data/`, generated offline by `scripts/gen_reference.py` using `mpmath` at 200-bit precision. The fixture driver in `tests/property.rs` parses them with `serde_json`.
- Dev-dep policy: add per-phase as the test surface requires. Currently:
  - `proptest` — Phase 1.
  - `serde` (with `derive`) + `serde_json` — Phase 2 (fixture driver).
  - `criterion` — Phase 8 (benches). Landed. Configured with `default-features = false, features = ["cargo_bench_support"]` so the bench dep doesn't pull in plot rendering / rayon — every consumer downstream of the workspace inherits the minimum surface.
- Stress tests (Phase 5) live in `tests/stress.rs` and are gated by `#[ignore]` so default `cargo test` stays fast. `cargo test -- --ignored` runs them.
- Persistent benches (Phase 8) live in `benches/` as normal cargo bench targets (`single_query`, `batch`, `inner_dispatch`); shared bench helpers live at `benches/common.rs` and are imported via `#[path = "common.rs"] mod common;`. `autobenches = false` keeps cargo from auto-discovering `common.rs` as its own bench. Run with `cargo bench`, filter with `cargo bench -- <pattern>`, or pick a target with `cargo bench --bench <name>`. Criterion writes HTML reports to `target/criterion/`.
- CI: every phase ships green on `cargo test`, `cargo clippy --all-targets --all-features -- -D warnings`, `cargo fmt --check`. Reproducibility against committed mpmath fixtures is part of the test suite from Phase 2 onward.

## 11. Versioning

- Pre-1.0 versions (`0.1.x`, `0.2.x`, ...) per phase milestone. SemVer applies.
- 1.0 is published when all of:
  1. Phases 0–8 complete and committed.
  2. fp32-storage / fp64-storage round-trip property tests pass at radius ≤ 30.
  3. Phase-5 boundary radius is documented as a customer-facing spec (e.g., "stable to radius 32 with fp64 compute; degrades beyond").
  4. At least one downstream HDB-V1 consumer (the index layer) uses lorentz_vec on real data and ships green.
- Breaking changes between 0.x and 1.0 are expected and welcome. Do not tax v1 with cosmetic-rename hesitation.

## 12. Open questions parked beyond v1

Cross-listed from `.plans/lorentz_vec.md` for design-doc completeness; do not relitigate without new information.

- fp64-storage premium tier (radius > 32 customers).
- fp16 / bf16 storage cheap tier — requires Taylor-branch reconsideration (danger zone widens to `d < ~1.5e-3` for >10% rel. err. on naive `cosh(d) − 1`).
- SLEEF integration for batched transcendentals.
- Hardcoded asinh polynomial for cross-CPU bit-reproducibility.
- `distance_fast` rename if the name proves misleading.
- Reproject cadence > every-call, if PT profiling shows reproject is hot.
- Batch tile size — runtime cache profiling, not compile-time.
- `TangentVec<...>` newtype — only if a confusion-bug pattern emerges.
- ~~`LorentzVecRef<'a, S>` borrowed view — Phase 7 alongside mmap.~~ **Resolved by Phase 7.** Lives at `src/vec_ref.rs`; `LorentzVec::view()` is the owned-side bridge; `LorentzVecRef::from_slice_unchecked` is the mmap-side bridge. All public compute APIs are ref-only.
- `from_slice_strict` validating deserializer.
- Curvature parameterization (hardcoded `K = 1` per plan).
- MCF<f64> for ultra-deep hierarchies (> 32 radius even with fp64 compute).

---

## Pushback log

Design questions where I considered alternatives and the answer mattered. Recorded so a future maintainer (or me) does not relitigate without new information.

**Q: Why a `LorentzScalar` trait at all? Just have `LorentzVecF32` and `LorentzVecF64`.**
A: The DB kernel will dispatch over storage type at the boundary (one collection = one storage type), but inside the metric crate, code is generic over `S`. Two concrete types means two copies of every function — twice the compile time, twice the test surface, twice the bug-fix touch points. The trait costs nothing in v1 (only two impls) and pays for itself the moment a third storage type is added or a generic batch op is written.

**Q: Why not require `From<f64>` and `Into<f64>` on the scalar instead of named methods?**
A: `From<f64> for f32` is intentionally not in std (it is lossy; std refuses infallible lossy conversions). Hand-rolled `to_f64` / `from_f64` are clearer, document the lossiness in the trait docs, and do not fight std's principled refusal.

**Q: Why `Box<[S]>` and not a DST + custom alloc + `&[S]` everywhere?**
A: DST + custom alloc says "I want to mmap a big vector arena and treat each region as a LorentzVec without a heap allocation." That is a Phase-7+ concern. v1 uses `Box<[S]>` for owned and adds a borrowed view later. Pre-optimizing the owned representation for a mmap use case Phase 1 does not have is exactly the kind of design churn this lock exists to prevent.

**Q: Why always-project rather than reject off-manifold inputs?**
A: lorentz_vec is a metric primitive, not a validation layer. The DB write path above is the validation boundary; it knows the schema, the customer, and the policy for handling bad embeddings. lorentz_vec trusts what it receives, projects it onto the manifold along the spatial direction, and proceeds. If the input was nonsense, distances and KNN reflect nonsense — visibly, not silently. This is GIGO at the right layer.

**Q: Why `|x₀ − sqrt(1 + |x_s|²)| / x₀` for the debug-build invariant and not `|⟨x,x⟩_L + 1|`?**
A: The naive `⟨x,x⟩_L + 1` has cancellation error of order `ulp(x₀²)` — at radius 30 in fp64 that is ~3 × 10⁹, larger than any tolerance that would catch real bugs without flagging legitimate high-radius vectors. The cancellation-free form has relative error ~10⁻¹⁶ for legitimate inputs and ~10⁻¹ or more for drifted/garbage inputs. 14 orders of magnitude of headroom. Same plan §"Lorentz inner product" principle applied to debug-build invariants. (The invariant exists to catch drift in `from_slice_unchecked` callers during development; release builds skip it.)

**Q: Why panic and not `Result` on bad input?**
A: MVP-stage fail-loud. Validation belongs at the DB-write boundary; if NaN reaches lorentz_vec, the layer above has a bug that should surface immediately, not get politely returned via `Result`. Panic messages include the offending value, so debugging is direct. Multi-tenant safety comes from `catch_unwind` at the request boundary — once, in one place — rather than `?`-propagation through every metric callsite.

**Q: Why expose `from_slice_unchecked` if it is a footgun?**
A: It is the right tool for the hot path. Output of `exp_map` is by-construction on the manifold; running `from_components`-level validation on it costs an inner product per call for zero benefit. Marked `unchecked`, contract documented, debug-asserts on entry to subsequent operations. This is the same pattern as `Vec::set_len` — unsafe-flavored but not actually unsafe, with a clear contract.

**Q: Why no validation on serde deserialize?**
A: Bulk persistence paths (snapshot restore, replication catch-up) cannot afford per-vector validation. The DB write path validates user data before it reaches persistence; the read path trusts the persistence layer. If someone hand-edits serialized bytes and feeds them back in, that is their problem. A `from_slice_strict` deserializer is non-breaking to add later if the threat model changes.

**Q: Why not a `TangentVec<S>` newtype to type-distinguish tangent vectors?**
A: The type "tangent vector" is not what causes bugs. The bug-prone property is "tangent at *this* base point x" — and the type system cannot express that without a phantom-base or runtime base-pointer tracking. A bare `TangentVec(Vec<f64>)` adds wrap/unwrap noise without catching the bugs that matter. Revisit only if a confusion-bug pattern emerges that the type system *could* catch.

**Q: Why free functions for binary ops instead of methods?**
A: `distance_exact(x, y)` is symmetric in its arguments. `x.distance_exact(&y)` privileges `x` arbitrarily and clutters method completion lists with crate-wide free operations. Constructors, accessors, and predicates (`origin`, `dim`, `time`, `spatial`, `is_finite`) are methods because they are inherently per-instance.

**Q: Why hand-rolled errors instead of `thiserror`?**
A: v1 has no error types — the policy is panic-on-bad-input. This decision stands as guidance for any future `Result`-returning API (e.g., a `from_slice_strict` deserializer in v2): hand-roll until the variant count exceeds a dozen, then reconsider.

**Q (Phase 5.7): Why was the "default and only" inner-product decision relitigated?**
A: Phase 5.3's boundary breakdown table surfaced evidence that closed the relitigation: at every radius in the stable range (r=25, 30, 32, 35), `log_exp_err` was ~1000× looser than `or_rel_err` — `2.9e-3 vs 2.8e-6` at r=32. The cancellation-free chain's worst-case absolute error in `u` is `~ε·cosh²(r_max)`, while at *asymmetric* pairs (one near origin, one far) the naive form has only `~ε·cosh(r_max)`. The `cosh(r_max)×` factor propagates through `log_map`'s `y[0] − cosh_d·x[0]` cancellation as a 1000× error blowup at r ≥ 30.

Four fixes were considered:
1. **Branch on geometry (hybrid)** — single dispatch in `inner/`, route stable for symmetric and naive for asymmetric. ~50 LOC, no new deps. Asymmetric envelope drops from `ε·cosh²(r_max)` to `ε·cosh(r_max)`. Pre-Phase-5.7 position was "Not recommended for v1" because the single-form decision had a reason (test surface, branch cost). Under user prioritization "precision and speed" the position flipped — the test-surface cost is small (~3 modules, ~7 ops at the dispatch site, calibrated against mpmath), and the precision win is 1000×.
2. **Double-double for the cancellation step** — keep single algorithm; promote the final `mul_add(-dt, dt, diff_norm_sq) * 0.5` to ~106-bit DD precision. Removes the asymmetric envelope entirely. ~30 LOC. Plan-compatible. Cost: ~5× cycles for that one step; chain total cost up a few %. Parked as v2 candidate if the hybrid hits limits.
3. **MCF<f64> storage tier** — 2× storage; ε drops 16 orders. Parked v3+ (cross-listed in `.plans/lorentz_vec.md`).
4. **Algorithmic alternatives** (Lorentz boost to symmetric frame, divide-and-conquer, iterative refinement). Speculative; routes back to (1)/(2)/(3) under analysis.

Option (1) won under "precision and speed". The dispatcher is private; the two forms are `pub(crate)` behind it; neither is callable externally; both are calibrated against the same mpmath reference. The single-form spirit (callers see one inner product, not a choice between two) is preserved at the public API. Calibration: `crates/lorentz_vec/calibration/inner_dispatch.json`. Customer impact pinned by Phase 5.7.6's boundary table re-extension: `log_exp_err` collapses from `2.5e-3 at r=30` (pre-5.7) to `~ε·r ≈ machine precision` throughout `r ≤ 40`.

A Phase-5.7 sibling-of-default training module exposes `log_map_strict` — a tangent-constraint-corrected `log_map` variant that derives `v[0]` from `⟨x, v⟩_L = 0` rather than the generic recovery formula. At origin x this gives `v[0] = 0` bit-exactly; at general x it eliminates a `cosh(r)` cancellation factor. Cost ~5–10% per call; available for training/optimization workloads where round-trip precision drives convergence. Default route stays on the standard recovery formula (lower per-call latency for serving).

**Q (Phase 7): Why ref-only public compute APIs and not "accept either owned or borrowed via a generic / `Borrow` trait"?**
A: Three options were on the table:
1. **Ref-only (chosen).** Every kernel takes `LorentzVecRef<'_, S>`. Owned-side callers do `.view()`; mmap-side callers feed `LorentzVecRef::from_slice_unchecked` directly. One signature, two paths, zero kernel-side branching.
2. **Owned-`&LorentzVec<S>` everywhere, plus a separate ref-taking `*_ref` family.** Doubles the public surface; mmap callers bear the cost of converting their `&[S]` rows into `LorentzVec` (one `Box<[S]>` allocation + memcpy per row), which defeats the zero-copy mmap promise.
3. **Generic over `B: Borrow<LorentzVec<S>>` or a `BorrowedVec` trait.** Keeps one signature but forces every callsite through `&owned` or `LorentzVecRef::from_slice_unchecked(...).into()` indirection, plus the trait surface and its impls have to be designed and locked. The ergonomic win is mostly imaginary: callers either had a `LorentzVec` (and did `&v`) or had a `&[S]` (and built a ref), and the trait doesn't change either path.

(1) won under "high performance precise hyperbolic DB" prioritization. The mmap-loader is a load-bearing v1 consumer, and forcing it to allocate per-row would be a perf cliff at the index/traversal layer above. The owned-side cost is `.view()` at every callsite — eight characters that read at the call site exactly the way the lifetime flows. Phase-7 tests at `tests/property.rs::distance_exact_agrees_owned_view_vs_ref_constructor_f64` and `mmap_flow_*` pin that the two paths feed bit-equal results into the same kernel.

**Q (Phase 7): Why was the Phase-0-listed `#[repr(C)]` storage struct + custom `Pod` impl not built?**
A: The mmap layout decision Phase 7 was tasked with picking turned out to be: nothing extra. The flat `[S]` slice is already `Pod` via stdlib's `f32` / `f64` impls; `bytemuck::cast_slice<u8, S>` round-trips bit-exact (Phase-6 pinned this); `LorentzVecRef::from_slice_unchecked(&[S])` wraps it in safe code with the same panic-on-`len < 2` contract as the owned side. A header struct (version tag, multi-tenant arena marker, dim sentinel, etc.) would justify a `#[repr(C)]` Pod struct and would consume the unsafe exception in §9, but no such header is needed in v1 — the layout is fully self-describing through the slice length and the layout convention from §3 ("data[0] is time, data[1..] is spatial"). The exception in §9 stays in the policy as a parking-lot for Phase-8+ versioning needs; it's not consumed in v1.

**Q: Why `Vec::with_capacity + push` for `log_map_strict`'s output buffer instead of `bytemuck::allocation::zeroed_slice_box` + indexed write?**
A: A perf review proposed switching `log_map_strict` to `zeroed_slice_box` + indexed writes, on the theory that the per-iter `push`'s capacity-check + len-update would serialize against the loop's FMA work, while the memset on a pre-zeroed `Box<[f64]>` would be dead-store-eliminated since every slot is overwritten before return. A second review caught this: the codebase's actual precedent across `vec::from_spatial`, `maps::exp_map`, `maps::log_map`, and `transport::parallel_transport` is `Vec::with_capacity + push` for fully-overwritten buffers. `zeroed_slice_box` is reserved for sites where some slots stay zero (`vec::origin`'s spatial slots) or where the all-zero state IS the output (the `u == 0` early-return paths). The DSE claim was speculative — LLVM's DSE through `chunks_exact_mut` aliasing is fragile, and even when it fires it's a wash; when it doesn't fire, you pay both the memset AND the per-element writes. The codified rule is now in §8 ("Buffer allocation pattern"). Future reviewers proposing the swap should check the rule first.

---

## Locked taste-call decisions

The six decisions that drove API shape and validation policy:

1. **Validation policy: panic on bad input.** All errors panic, no `Result` types in v1. Fail-loud for MVP. Panic conditions limited to NaN/Inf, empty spatial, dim mismatch, overflow.
2. **No residual validation.** Always reproject. lorentz_vec is GIGO at the metric layer; validation belongs at the DB-write boundary.
3. **`distance_fast` exposed in v1 as `u = -⟨x,y⟩_L − 1`.** HNSW-style indexes use it for ranking; epsilon for "switch to exact" determined empirically later.
4. **Tangent vectors as bare `Vec<f64>`.** No `TangentVec` newtype in v1. Minimal surface; revisit only if confusion bugs emerge.
5. **No `Default` impl.** Use `LorentzVec::origin(dim)` explicitly.
6. **Hand-rolled errors.** Moot in v1 (no error types). Stands as guidance if `Result`-returning APIs are added later.

API consequence of (1) and (2): the constructor is `from_spatial(spatial)`, not `from_components(t, spatial)`. Under always-reproject any user-supplied `t` is silently ignored — a parameter with that semantics is bad API.
