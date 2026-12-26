//! Global manager slot, host-memory probes and fallible allocation helpers.

use std::sync::{Arc, OnceLock, RwLock, Weak};

use anyhow::Result;

use super::manager::{MemoryManager, ReservationGuard};
use super::types::{ClaimClass, HostMemorySnapshot, MemoryAccount};

#[cfg(target_os = "macos")]
pub(super) fn read_process_footprint_bytes() -> Option<u64> {
    extern "C" {
        fn mist_macos_process_footprint_bytes() -> u64;
    }
    let footprint = unsafe { mist_macos_process_footprint_bytes() };
    if footprint > 0 {
        Some(footprint)
    } else {
        None
    }
}

#[cfg(not(target_os = "macos"))]
pub(super) fn read_process_footprint_bytes() -> Option<u64> {
    None
}

pub(super) fn read_memory_pressure_level() -> u32 {
    crate::weights::macos_memory_pressure_level()
}

#[cfg(target_os = "macos")]
pub(super) fn read_host_memory() -> HostMemorySnapshot {
    extern "C" {
        fn mist_macos_available_bytes() -> u64;
        fn mist_macos_process_footprint_bytes() -> u64;
    }
    let total = crate::weights::detect_total_ram_bytes();
    let avail = unsafe { mist_macos_available_bytes() };
    let footprint = unsafe { mist_macos_process_footprint_bytes() };
    let pressure = Some(crate::weights::macos_memory_pressure_level());
    HostMemorySnapshot {
        total_ram_bytes: total,
        available_bytes: if avail > 0 { Some(avail) } else { None },
        resident_bytes: None,
        pressure_level: pressure,
        process_footprint_bytes: if footprint > 0 { Some(footprint) } else { None },
    }
}

#[cfg(not(target_os = "macos"))]
pub(super) fn read_host_memory() -> HostMemorySnapshot {
    let total = crate::weights::detect_total_ram_bytes();
    HostMemorySnapshot {
        total_ram_bytes: total,
        available_bytes: None,
        resident_bytes: None,
        pressure_level: Some(0),
        process_footprint_bytes: None,
    }
}

static GLOBAL_MEMORY: OnceLock<RwLock<Option<Arc<MemoryManager>>>> = OnceLock::new();

fn global_slot() -> &'static RwLock<Option<Arc<MemoryManager>>> {
    GLOBAL_MEMORY.get_or_init(|| RwLock::new(None))
}

pub fn install_global(manager: Arc<MemoryManager>) {
    if let Ok(mut g) = global_slot().write() {
        let old = g.take();
        let freed = crate::metal::clear_scratch_cache();
        if let Some(old) = old {
            if freed > 0 {
                old.release(MemoryAccount::Backend, freed);
            }
        }
        *g = Some(Arc::clone(&manager));
    }
    crate::metal::register_scratch_cache_reclaimer(&manager);
}

pub fn clear_global() {
    if let Ok(mut g) = global_slot().write() {
        let old = g.take();
        let freed = crate::metal::clear_scratch_cache();
        if let Some(old) = old {
            if freed > 0 {
                old.release(MemoryAccount::Backend, freed);
            }
        }
    }
}

pub fn global() -> Option<Arc<MemoryManager>> {
    global_slot()
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(Arc::clone))
}

pub fn charge_global(account: MemoryAccount, bytes: u64, label: &str) -> Result<()> {
    if let Some(mgr) = global() {
        mgr.charge_grow(account, bytes, label)
    } else {
        Ok(())
    }
}

pub fn charge_static_global(account: MemoryAccount, bytes: u64, label: &str) -> Result<()> {
    if let Some(mgr) = global() {
        mgr.charge(account, bytes, label)
    } else {
        Ok(())
    }
}

pub fn release_global(account: MemoryAccount, bytes: u64) {
    if let Some(mgr) = global() {
        mgr.release(account, bytes);
    }
}

pub fn adopt_global(account: MemoryAccount, bytes: u64, label: &str) -> Result<()> {
    if let Some(mgr) = global() {
        mgr.adopt(account, bytes, label)
    } else {
        Ok(())
    }
}

pub fn set_current_global(account: MemoryAccount, current: u64) {
    if let Some(mgr) = global() {
        mgr.set_account_current(account, current);
    }
}

/// RAII transient charge for temporary allocations (scratch buffers, snapshots).
pub struct TransientGuard {
    manager: Weak<MemoryManager>,
    bytes: u64,
    claim: Option<ReservationGuard>,
}

impl TransientGuard {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for TransientGuard {
    fn drop(&mut self) {
        if let Some(mgr) = self.manager.upgrade() {
            mgr.release(MemoryAccount::Transient, self.bytes);
        }
        let _ = self.claim.take();
    }
}

/// Allocate a zero-length `Vec` with `cap` elements of fallible reserved capacity.
pub fn try_vec_with_capacity<T>(cap: usize, label: &str) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|e| anyhow::anyhow!("failed to allocate {cap} elements for {label}: {e}"))?;
    Ok(v)
}

/// Allocate a `Vec` of `len` cloned `value` elements, returning a clean error on OOM.
pub fn try_vec<T: Clone>(len: usize, value: T, label: &str) -> Result<Vec<T>> {
    let mut v = try_vec_with_capacity(len, label)?;
    v.resize(len, value);
    Ok(v)
}

/// Grow `v` to `len` elements with fallible reservation, returning a clean error instead of
/// panicking if capacity cannot be allocated.
pub fn try_resize<T: Clone>(v: &mut Vec<T>, len: usize, value: T, label: &str) -> Result<()> {
    if v.capacity() < len {
        let additional = len.saturating_sub(v.len());
        v.try_reserve_exact(additional)
            .map_err(|e| anyhow::anyhow!("failed to reserve {len} elements for {label}: {e}"))?;
    }
    v.resize(len, value);
    Ok(())
}

/// Allocate a fallible copy of a slice as a `Vec<T>`.
pub fn try_clone_slice<T: Copy>(src: &[T], label: &str) -> Result<Vec<T>> {
    let mut v = try_vec_with_capacity(src.len(), label)?;
    v.extend_from_slice(src);
    Ok(v)
}

/// Push a fallible copy of `src` as a new `Vec<f32>` row in `dst`.
pub fn try_push_f32_slice(dst: &mut Vec<Vec<f32>>, src: &[f32], label: &str) -> Result<()> {
    dst.try_reserve(1)
        .map_err(|e| anyhow::anyhow!("failed to reserve row in {label}: {e}"))?;
    let mut row = try_vec(src.len(), 0.0f32, label)?;
    row.copy_from_slice(src);
    dst.push(row);
    Ok(())
}

/// True when an error was produced by the memory manager or a fallible allocation path.
pub fn is_allocation_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}");
    msg.contains("memory")
        || msg.contains("alloc")
        || msg.contains("reservation denied")
        || msg.contains("capacity overflow")
        || msg.contains("KV cache")
}

/// Reserve transient budget for `bytes` before performing a fallible allocation.
/// Returns an error (after reclaiming caches if possible) instead of panicking on OOM.
pub fn reserve_transient(bytes: u64, label: &str) -> Result<TransientGuard> {
    let Some(mgr) = global() else {
        return Ok(TransientGuard {
            manager: Weak::new(),
            bytes,
            claim: None,
        });
    };
    // Lifecycle claim marker (zero reserved bytes) + live Transient charge.
    let claim = mgr.mark_claim(ClaimClass::InService, 0)?;
    if let Err(e) = mgr.charge_grow(MemoryAccount::Transient, bytes, label) {
        drop(claim);
        return Err(e);
    }
    Ok(TransientGuard {
        manager: Arc::downgrade(&mgr),
        bytes,
        claim: Some(claim),
    })
}
