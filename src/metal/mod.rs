//! Safe Rust wrapper over the Direct Metal 3 GPU + Apple Accelerate AMX C/Obj-C backend.

#[cfg(target_os = "macos")]
mod ffi;
#[cfg(target_os = "macos")]
mod scratch;
#[cfg(all(test, target_os = "macos"))]
mod tests;

#[cfg(target_os = "macos")]
pub use ffi::*;
#[cfg(target_os = "macos")]
pub use scratch::{clear_scratch_cache, register_scratch_cache_reclaimer, scratch_cache_bytes};

#[cfg(target_os = "macos")]
use std::ffi::c_void;

#[cfg(target_os = "macos")]
use crate::metal::ffi::{
    mist_metal_configure_model, mist_metal_device_name, mist_metal_has_residency_set,
    mist_metal_init, mist_metal_init_ex, mist_metal_init_train, mist_metal_is_metal4,
    mist_metal_supports_metal4, mist_metal_uses_nax, mist_mtl_buf_alloc, mist_mtl_buf_contents,
    mist_mtl_buf_free, mist_mtl_buf_from_bytes, mist_mtl_buf_gpu_addr,
    mist_mtl_device_allocated_bytes, mist_mtl_flush_residency,
};
#[cfg(target_os = "macos")]
use crate::metal::scratch::{return_to_scratch_pool, take_cached_from_scratch_pool};

/// Initialize the Metal 3 GPU engine. Returns `true` if a Metal GPU is available.
pub fn init_metal() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_metal_init() == 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Lazily compile and initialize the native LoRA training Metal kernels.
pub fn init_train_kernels() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_metal_init_train() == 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Initialize Metal with optional EXPERIMENTAL Metal 4 (`MTL4`) backend (unverified on hardware).
pub fn init_metal_with_mode(prefer_metal4: bool) -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_metal_init_ex(if prefer_metal4 { 1 } else { 0 }) == 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = prefer_metal4;
        false
    }
}

/// Specialize model-shape Metal PSOs (`FC_GDP_HEADS`, `FC_DSA_Q_HEADS`, `FC_DSA_IDX_HEADS`).
/// Zero-cost no-op when matching the default Nano-95B shape `(24, 16, 4)`.
pub fn configure_model_shapes(gdp_heads: u32, dsa_q_heads: u32, dsa_idx_heads: u32) -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_metal_configure_model(gdp_heads, dsa_q_heads, dsa_idx_heads) == 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (gdp_heads, dsa_q_heads, dsa_idx_heads);
        true
    }
}

pub fn is_metal4() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_metal_is_metal4() != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Returns `true` when Apple10 / Metal 4 `mpp::tensor_ops` NAX prefill kernels are active.
#[allow(dead_code)]
pub fn uses_nax() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_metal_uses_nax() != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Returns `true` when a Metal residency set (`MTLResidencySet` on macOS 15+ / Metal 4) is active,
/// making indirect GPU pointer-table dereferences safe without per-buffer `useResource:` calls.
pub fn has_residency_set() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_metal_has_residency_set() != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[allow(dead_code)]
pub fn supports_metal4() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_metal_supports_metal4() != 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

pub fn device_name() -> String {
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u8; 128];
        unsafe {
            mist_metal_device_name(buf.as_mut_ptr() as *mut std::os::raw::c_char, buf.len());
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..end]).into_owned()
    }
    #[cfg(not(target_os = "macos"))]
    {
        "none".to_string()
    }
}

/// Owned zero-copy UMA Metal buffer (`MTLResourceStorageModeShared`).
/// Both CPU and Metal GPU access the exact same physical pages with zero blits.
/// Current Metal device allocation for this process (0 when Metal is unavailable).
pub fn device_allocated_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        unsafe { mist_mtl_device_allocated_bytes() }
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

/// Commit pending residency-set removals so evicted Metal buffers can be reclaimed by macOS.
pub fn flush_residency() {
    #[cfg(target_os = "macos")]
    unsafe {
        mist_mtl_flush_residency();
    }
}

pub struct MtlBuf {
    #[cfg(target_os = "macos")]
    ptr: *mut c_void,
    len: usize,
    /// `true` for temporary batch-scratch buffers that may be recycled through the global
    /// bounded Metal buffer cache (owned by `MemoryAccount::Backend` while cached).
    pooled: bool,
}

unsafe impl Send for MtlBuf {}
unsafe impl Sync for MtlBuf {}

impl MtlBuf {
    #[cfg(target_os = "macos")]
    pub fn alloc(bytes: usize) -> Option<Self> {
        let ptr = unsafe { mist_mtl_buf_alloc(bytes) };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                len: bytes,
                pooled: false,
            })
        }
    }

    /// Allocate a temporary scratch buffer that is recycled through the bounded global Metal
    /// buffer cache on drop. Useful for per-chunk batch scratch whose size repeats across chunks.
    #[cfg(target_os = "macos")]
    pub fn alloc_cached(bytes: usize) -> Option<Self> {
        if let Some(ptr) = take_cached_from_scratch_pool(bytes) {
            return Some(Self {
                ptr,
                len: bytes,
                pooled: true,
            });
        }
        let ptr = unsafe { mist_mtl_buf_alloc(bytes) };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                len: bytes,
                pooled: true,
            })
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn alloc_cached(_bytes: usize) -> Option<Self> {
        None
    }

    #[cfg(not(target_os = "macos"))]
    pub fn alloc(_bytes: usize) -> Option<Self> {
        None
    }

    #[cfg(target_os = "macos")]
    pub fn from_bytes(data: &[u8]) -> Option<Self> {
        let ptr = unsafe { mist_mtl_buf_from_bytes(data.as_ptr() as *const c_void, data.len()) };
        if ptr.is_null() {
            None
        } else {
            Some(Self {
                ptr,
                len: data.len(),
                pooled: false,
            })
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn from_bytes(_data: &[u8]) -> Option<Self> {
        None
    }

    pub fn from_f32(data: &[f32]) -> Option<Self> {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        Self::from_bytes(bytes)
    }

    pub fn from_u32(data: &[u32]) -> Option<Self> {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        Self::from_bytes(bytes)
    }

    pub fn from_i32(data: &[i32]) -> Option<Self> {
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        Self::from_bytes(bytes)
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.ptr
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn gpu_addr(&self) -> u64 {
        unsafe { mist_mtl_buf_gpu_addr(self.ptr) }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_u64_mut(&mut self) -> &mut [u64] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *mut u64;
            std::slice::from_raw_parts_mut(p, self.len / 8)
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.len
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *const u8;
            std::slice::from_raw_parts(p, self.len)
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *mut u8;
            std::slice::from_raw_parts_mut(p, self.len)
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_f32(&self) -> &[f32] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *const f32;
            std::slice::from_raw_parts(p, self.len / 4)
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_f32_mut(&mut self) -> &mut [f32] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *mut f32;
            std::slice::from_raw_parts_mut(p, self.len / 4)
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_u32(&self) -> &[u32] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *const u32;
            std::slice::from_raw_parts(p, self.len / 4)
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_u32_mut(&mut self) -> &mut [u32] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *mut u32;
            std::slice::from_raw_parts_mut(p, self.len / 4)
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_u16(&self) -> &[u16] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *const u16;
            std::slice::from_raw_parts(p, self.len / 2)
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn as_u16_mut(&mut self) -> &mut [u16] {
        unsafe {
            let p = mist_mtl_buf_contents(self.ptr) as *mut u16;
            std::slice::from_raw_parts_mut(p, self.len / 2)
        }
    }
}

impl Drop for MtlBuf {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        {
            if self.ptr.is_null() {
                return;
            }
            if self.pooled {
                let ptr = self.ptr;
                let len = self.len;
                self.ptr = std::ptr::null_mut();
                self.len = 0;
                return_to_scratch_pool(ptr, len);
            } else {
                unsafe {
                    mist_mtl_buf_free(self.ptr);
                }
            }
        }
    }
}
