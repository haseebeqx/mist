//! Apple Silicon P-core QoS pinning (`QOS_CLASS_USER_INTERACTIVE`) and 128-byte cache-line padding.

use std::thread;

#[cfg(target_os = "macos")]
extern "C" {
    fn mist_set_user_interactive_qos() -> std::os::raw::c_int;
    fn mist_perf_core_count() -> std::os::raw::c_int;
}

/// Detect Apple Silicon Performance-core count (`hw.perflevel0.physicalcpu`),
/// falling back to available parallelism on other OSes.
pub fn default_perf_threads() -> usize {
    #[cfg(target_os = "macos")]
    {
        let p = unsafe { mist_perf_core_count() };
        if p > 0 {
            return p as usize;
        }
    }
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
}

/// Elevate calling thread to macOS `QOS_CLASS_USER_INTERACTIVE` so the scheduler pins it to P-cores.
pub fn set_high_qos() {
    #[cfg(target_os = "macos")]
    unsafe {
        let _ = mist_set_user_interactive_qos();
    }
}

/// 128-byte cache-line-aligned wrapper (Apple Silicon L1/L2 cache line = 128 bytes).
#[repr(C, align(128))]
pub struct CacheAligned<T>(pub T);

impl<T> std::ops::Deref for CacheAligned<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> std::ops::DerefMut for CacheAligned<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
