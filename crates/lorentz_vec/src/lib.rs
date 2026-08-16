//! Numerically stable Lorentz-model hyperbolic metric primitives.
//!
//! Metric layer of HDB-V1 (hyperbolic database for graph embeddings,
//! traversal, compression). Vectors live on the upper hyperboloid sheet
//! (`H^n`, K = 1). The crate's hybrid inner product (Phase 5.7) lifts the
//! usable radius from ~19 (naive `f64`) to ~32 with much-improved precision
//! at asymmetric pairs. See `docs/spec.md` for the design lock and
//! `.plans/lorentz_vec.md` for the per-phase implementation plan.
//!
//! # Storage versus compute
//!
//! Storage scalar is caller-chosen ([`f32`] for cost, [`f64`] for radius
//! headroom). Every metric op upcasts to `f64`, returns `f64`; downcasts
//! happen only at persistence boundaries. [`LorentzScalar`] expresses the
//! contract.
//!
//! # Serving versus training routes
//!
//! Top-level re-exports ([`distance_exact`], [`exp_map`], [`log_map`],
//! [`parallel_transport`]) target serving-path latency. The [`training`]
//! module re-exports the same shared surface and adds
//! [`training::log_map_strict`] — a tangent-constraint-corrected variant of
//! [`log_map`] whose `v[0]` is derived from `⟨x, v⟩_L = 0` rather than from
//! the generic recovery formula. At origin x the strict variant gives
//! `v[0] = 0` bit-exactly; at general x it eliminates a `cosh(r)`
//! cancellation factor, tightening the `exp(log(y)) ≈ y` roundtrip envelope
//! at the cost of ~5–10% per call.
//!
//! [`distance_batch`] is the batch geodesic-distance API (one query, many
//! candidates) added in Phase 6. The hybrid inner product is private by
//! design (`docs/spec.md` §8) — the dispatch and both forms (stable / naive)
//! are `pub(crate)` behind the `inner` module.
//!
//! # Owned versus borrowed vectors
//!
//! Phase 7 splits the type surface in two:
//!
//! - [`LorentzVec`] — owned; allocates a `Box<[S]>`.
//! - [`LorentzVecRef`] — borrowed; wraps `&[S]`. `Copy`, zero-allocation,
//!   builds in zero copies from mmap'd bytes via
//!   `bytemuck::cast_slice<u8, S>`.
//!
//! All public compute APIs ([`distance_exact`], [`exp_map`], [`log_map`],
//! [`parallel_transport`], [`distance_batch`], [`training::log_map_strict`])
//! consume `LorentzVecRef<'_, S>`. Owned-vector callers obtain a ref via
//! [`LorentzVec::view`]; mmap-source callers feed
//! [`LorentzVecRef::from_slice_unchecked`] directly.

#![deny(missing_docs)]
#![forbid(unsafe_code)]

mod batch;
mod distance;
mod inner;
mod maps;
mod scalar;
mod transport;
mod vec;
mod vec_ref;

pub mod training;

#[cfg(test)]
mod test_helpers;

pub use crate::batch::distance_batch;
pub use crate::distance::{distance_exact, distance_fast};
pub use crate::maps::{exp_map, log_map};
pub use crate::scalar::LorentzScalar;
pub use crate::transport::parallel_transport;
pub use crate::vec::{project_unchecked, LorentzVec};
pub use crate::vec_ref::LorentzVecRef;
