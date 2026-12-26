//! Centralized memory accounting, budgeting, reservations and cooperative reclamation.
//!
//! Apple Silicon uses unified memory for CPU + Metal. Unbounded KV/state growth during long
//! conversations can exhaust the usable working set and make macOS terminate the process.
//! This module tracks every major consumer (weights, sequence state, expert caches, prefix
//! cache, vision, transient scratch and persistent GPU scratch) against the real physical
//! RAM budget, enforced both logically and via macOS `phys_footprint`.
//!
//! Strategy:
//! - A **soft limit** leaves working slack below the safe budget; cache capacities and the
//!   background pressure watchdog (`mist-mem-guard`) reclaim toward it.
//! - A **hard limit** keeps a small emergency guard; request-critical growth may borrow the
//!   soft slack and retries briefly while returning allocator/Metal pages to the OS.
//! - Growth evicts reclaimable caches (experts / MTP experts / prefix RAM / scratch cache) and
//!   converts genuinely impossible allocations into clean `Result` errors instead of crashing.

mod global;
mod manager;
mod types;

pub use global::{
    adopt_global, charge_global, charge_static_global, clear_global, global, install_global,
    is_allocation_error, release_global, reserve_transient, set_current_global, try_clone_slice,
    try_push_f32_slice, try_resize, try_vec, try_vec_with_capacity, TransientGuard,
};
pub use manager::{MemoryManager, PressureWatchdog, ReservationGuard};
pub use types::*;

#[cfg(test)]
pub(crate) static GLOBAL_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
