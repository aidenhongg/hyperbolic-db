//! Training-route metric primitives — sibling of the default serving route.
//!
//! The default re-exports at the crate root ([`crate::distance_exact`],
//! [`crate::exp_map`], [`crate::log_map`], [`crate::parallel_transport`])
//! prioritize serving-path latency. The training route here re-exports the
//! same surface where the function is identical between serving and training,
//! and exposes [`log_map_strict`] — the tangent-constraint-corrected variant
//! that pays ~5–10% per call to tightened the `exp(log(y)) ≈ y` roundtrip
//! envelope (the form gradient solvers and convergence-sensitive training
//! loops care about).
//!
//! # When to choose this module
//!
//! - **Training / optimization workloads** where `⟨x, v⟩_L = 0` is consumed
//!   downstream by a gradient solver (the bit-exact zero at origin in
//!   [`log_map_strict`] eliminates a class of gradient-noise issues at
//!   early-training base points).
//! - **High-radius `exp(log(y))` roundtrip precision matters** (the strict
//!   variant tightens the v[0] envelope from `~ε·r·cosh²(r)/sinh(r)` (default)
//!   to `~ε·r` (strict), gaining a `cosh(r)/sinh(r) ≈ 1` factor at large r —
//!   modest in absolute units but load-bearing for SGD where errors compound
//!   across iterations).
//!
//! # When to stay on the default route
//!
//! Serving paths where `v` is just an intermediate to a single
//! [`exp_map`](crate::exp_map) call — the round-trip envelope doesn't matter,
//! and the strict variant's `+1 dot product + 1 division` per call is pure
//! overhead.
//!
//! See `.plans/lorentz_vec.md` Phase 5.7 for the full trade-table and the
//! Phase 5.3 boundary breakdown that motivated the split.

mod maps;

pub use crate::batch::distance_batch;
pub use crate::distance::{distance_exact, distance_fast};
pub use crate::maps::exp_map;
pub use crate::transport::parallel_transport;
pub use maps::log_map_strict;
