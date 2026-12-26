//! Bounded global cache of recycled Metal scratch buffers.

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use super::ffi::mist_mtl_buf_free;

#[cfg(target_os = "macos")]
struct CachedRawBuf {
    ptr: usize,
    len: usize,
}

#[cfg(target_os = "macos")]
struct ScratchBufPool {
    bufs: Vec<CachedRawBuf>,
    bytes: usize,
}

#[cfg(target_os = "macos")]
fn scratch_buf_pool() -> &'static Mutex<ScratchBufPool> {
    static POOL: OnceLock<Mutex<ScratchBufPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        Mutex::new(ScratchBufPool {
            bufs: Vec::new(),
            bytes: 0,
        })
    })
}

#[cfg(target_os = "macos")]
fn scratch_pool_limit_bytes() -> usize {
    const DEFAULT_MB: usize = 1024;
    let mb = std::env::var("MIST_METAL_BUF_CACHE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_MB);
    let configured = mb.saturating_mul(1024 * 1024);
    if let Some(mgr) = crate::memory::global() {
        // Keep recycled scratch below ~6% of the engine budget, like a bounded allocator cache.
        let budget_cap = ((mgr.limit_bytes() / 16).max(64 * 1024 * 1024)) as usize;
        configured.min(budget_cap)
    } else {
        configured
    }
}

#[cfg(target_os = "macos")]
fn free_raw_mtl_buf(ptr: usize) {
    if ptr != 0 {
        unsafe { mist_mtl_buf_free(ptr as *mut c_void) };
    }
}

#[cfg(target_os = "macos")]
pub(super) fn take_cached_from_scratch_pool(len: usize) -> Option<*mut c_void> {
    let ptr = {
        let mut pool = scratch_buf_pool().lock().ok()?;
        let idx = pool.bufs.iter().position(|b| b.len == len)?;
        let b = pool.bufs.remove(idx);
        pool.bytes = pool.bytes.saturating_sub(b.len);
        b.ptr
    };
    // The caller's transient reservation now covers this live buffer.
    crate::memory::release_global(crate::memory::MemoryAccount::Backend, len as u64);
    Some(ptr as *mut c_void)
}

#[cfg(target_os = "macos")]
pub(super) fn return_to_scratch_pool(ptr: *mut c_void, len: usize) {
    if ptr.is_null() {
        return;
    }
    if len == 0 || crate::memory::global().is_none() {
        free_raw_mtl_buf(ptr as usize);
        return;
    }
    let limit = scratch_pool_limit_bytes();
    if limit == 0 || len > limit {
        free_raw_mtl_buf(ptr as usize);
        return;
    }
    if crate::memory::adopt_global(
        crate::memory::MemoryAccount::Backend,
        len as u64,
        "Metal batch buffer cache",
    )
    .is_err()
    {
        free_raw_mtl_buf(ptr as usize);
        return;
    }

    let mut evicted_bytes = 0u64;
    let mut rejected = false;
    {
        let Ok(mut pool) = scratch_buf_pool().lock() else {
            free_raw_mtl_buf(ptr as usize);
            crate::memory::release_global(crate::memory::MemoryAccount::Backend, len as u64);
            return;
        };
        // Prefer keeping the expensive large buffers. Only evict a cached buffer that is no
        // larger than the incoming one; if the pool is full of larger buffers, reject the new
        // smaller buffer instead of thrashing the cache.
        while pool.bytes.saturating_add(len) > limit {
            let Some(idx) = pool.bufs.iter().position(|b| b.len <= len) else {
                rejected = true;
                break;
            };
            let old = pool.bufs.remove(idx);
            pool.bytes = pool.bytes.saturating_sub(old.len);
            evicted_bytes = evicted_bytes.saturating_add(old.len as u64);
            free_raw_mtl_buf(old.ptr);
        }
        if rejected {
            free_raw_mtl_buf(ptr as usize);
        } else {
            pool.bufs.push(CachedRawBuf {
                ptr: ptr as usize,
                len,
            });
            pool.bytes = pool.bytes.saturating_add(len);
        }
    }
    if rejected {
        crate::memory::release_global(crate::memory::MemoryAccount::Backend, len as u64);
    }
    if evicted_bytes > 0 {
        crate::memory::release_global(crate::memory::MemoryAccount::Backend, evicted_bytes);
    }
}

/// Total bytes currently retained in the reusable Metal scratch-buffer cache.
pub fn scratch_cache_bytes() -> usize {
    #[cfg(target_os = "macos")]
    {
        scratch_buf_pool().lock().map(|p| p.bytes).unwrap_or(0)
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

/// Physically free all cached Metal scratch buffers. Returns the freed byte count; the caller
/// is responsible for releasing that amount from the owning memory manager if needed.
pub fn clear_scratch_cache() -> u64 {
    #[cfg(target_os = "macos")]
    {
        let mut freed = 0u64;
        if let Ok(mut pool) = scratch_buf_pool().lock() {
            for b in pool.bufs.drain(..) {
                free_raw_mtl_buf(b.ptr);
                freed = freed.saturating_add(b.len as u64);
            }
            pool.bytes = 0;
        }
        freed
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

/// Register a reclaim hook that evicts cached batch-scratch buffers under memory pressure.
/// The manager subtracts the returned bytes from `MemoryAccount::Backend` itself.
pub fn register_scratch_cache_reclaimer(mgr: &std::sync::Arc<crate::memory::MemoryManager>) {
    #[cfg(target_os = "macos")]
    {
        mgr.register_reclaimer(crate::memory::MemoryAccount::Backend, move |want| {
            let mut freed = 0u64;
            let Ok(mut pool) = scratch_buf_pool().lock() else {
                return 0;
            };
            while freed < want && !pool.bufs.is_empty() {
                let idx = pool
                    .bufs
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, b)| b.len)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                let b = pool.bufs.remove(idx);
                pool.bytes = pool.bytes.saturating_sub(b.len);
                free_raw_mtl_buf(b.ptr);
                freed = freed.saturating_add(b.len as u64);
            }
            freed
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = mgr;
    }
}
