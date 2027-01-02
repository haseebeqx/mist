//! Host RAM detection, byte-size parsing and the top-level expert/weight memory plan.

use std::fs::File;
use std::io;

use anyhow::{bail, ensure, Result};

use super::scales::ScaleCompressionMode;

pub fn enable_nocache(file: &File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    const F_NOCACHE: std::ffi::c_int = 48;
    extern "C" {
        fn fcntl(fd: std::ffi::c_int, cmd: std::ffi::c_int, ...) -> std::ffi::c_int;
    }
    let ret = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1 as std::ffi::c_int) };
    if ret == -1 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(not(target_os = "macos"))]
pub fn enable_nocache(_file: &File) -> io::Result<()> {
    Ok(())
}

#[cfg(target_os = "macos")]
pub fn detect_total_ram_bytes() -> Option<u64> {
    use std::ffi::{c_char, c_int, c_void};
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let mut memsize: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let name = b"hw.memsize\0";
    let ret = unsafe {
        sysctlbyname(
            name.as_ptr() as *const c_char,
            (&mut memsize as *mut u64).cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret == 0 && memsize > 0 {
        Some(memsize)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
pub fn detect_total_ram_bytes() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn detect_total_ram_bytes() -> Option<u64> {
    None
}

#[cfg(target_os = "macos")]
pub fn macos_memory_pressure_level() -> u32 {
    extern "C" {
        fn mist_macos_memory_pressure_level() -> u32;
    }
    unsafe { mist_macos_memory_pressure_level() }
}

#[cfg(not(target_os = "macos"))]
pub fn macos_memory_pressure_level() -> u32 {
    0
}

/// Breakdown of auto-headroom calculation inputs for diagnostics and warnings.
#[derive(Debug, Clone, Copy)]
pub struct AutoHeadroomDetails {
    pub headroom_bytes: u64,
    pub available_bytes: u64,
    pub recommended_working_set_bytes: u64,
    pub os_cap_bytes: u64,
    pub gpu_cap_bytes: u64,
}

#[cfg(target_os = "macos")]
pub fn detect_auto_headroom_details(total_ram_bytes: u64) -> AutoHeadroomDetails {
    extern "C" {
        fn mist_macos_available_bytes() -> u64;
        fn mist_metal_recommended_working_set_bytes() -> u64;
    }
    let avail = unsafe { mist_macos_available_bytes() };
    let rec_ws = unsafe { mist_metal_recommended_working_set_bytes() };
    let min_hr = 8u64 * 1024 * 1024 * 1024;
    let hard_cap = total_ram_bytes.saturating_sub(min_hr);
    if avail == 0 {
        return AutoHeadroomDetails {
            headroom_bytes: min_hr,
            available_bytes: 0,
            recommended_working_set_bytes: rec_ws,
            os_cap_bytes: hard_cap,
            gpu_cap_bytes: hard_cap,
        };
    }
    // Experiment 15: Empirically calibrated macOS UMA budget:
    // 1. Keep 6 GiB margin below true reclaimable RAM (including clean file-backed cache).
    // 2. Cap strictly below `MTLDevice.recommendedMaxWorkingSetSize - 4 GiB` (~47.84 GiB on
    //    64 GiB M1 Max -> empirically verified 201.5 tok/s peak with zero self-compression!).
    // 3. Paired with live `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` runtime budget shedding.
    let os_cap = avail.saturating_sub(6u64 * 1024 * 1024 * 1024);
    let gpu_cap = if rec_ws > 5u64 * 1024 * 1024 * 1024 {
        rec_ws.saturating_sub(5u64 * 1024 * 1024 * 1024)
    } else {
        hard_cap
    };
    let floor_budget = (20u64 * 1024 * 1024 * 1024).min(hard_cap);
    let safe_budget = os_cap.min(gpu_cap).min(hard_cap).max(floor_budget);
    let headroom_bytes = total_ram_bytes.saturating_sub(safe_budget).max(min_hr);
    AutoHeadroomDetails {
        headroom_bytes,
        available_bytes: avail,
        recommended_working_set_bytes: rec_ws,
        os_cap_bytes: os_cap,
        gpu_cap_bytes: gpu_cap,
    }
}

#[cfg(not(target_os = "macos"))]
pub fn detect_auto_headroom_details(total_ram_bytes: u64) -> AutoHeadroomDetails {
    let min_hr = 8u64 * 1024 * 1024 * 1024;
    let hard_cap = total_ram_bytes.saturating_sub(min_hr);
    AutoHeadroomDetails {
        headroom_bytes: min_hr,
        available_bytes: 0,
        recommended_working_set_bytes: 0,
        os_cap_bytes: hard_cap,
        gpu_cap_bytes: hard_cap,
    }
}

pub fn detect_auto_headroom_bytes(total_ram_bytes: u64) -> u64 {
    detect_auto_headroom_details(total_ram_bytes).headroom_bytes
}

/// Detect `(total_bytes, available_bytes)` on the volume containing `path` (walking up to the
/// nearest existing ancestor directory when `path` does not exist yet).
#[cfg(target_os = "macos")]
pub fn detect_volume_space(path: &std::path::Path) -> Option<(u64, u64)> {
    use std::ffi::{c_char, c_int, CString};
    use std::os::unix::ffi::OsStrExt;
    extern "C" {
        fn mist_macos_volume_space(
            path: *const c_char,
            total_out: *mut u64,
            avail_out: *mut u64,
        ) -> c_int;
    }
    let mut cur = path;
    while !cur.exists() {
        cur = cur.parent()?;
    }
    let cpath = CString::new(cur.as_os_str().as_bytes()).ok()?;
    let mut total = 0u64;
    let mut avail = 0u64;
    let rc = unsafe { mist_macos_volume_space(cpath.as_ptr(), &mut total, &mut avail) };
    if rc == 0 && total > 0 {
        Some((total, avail))
    } else {
        None
    }
}

#[cfg(not(target_os = "macos"))]
pub fn detect_volume_space(_path: &std::path::Path) -> Option<(u64, u64)> {
    None
}

pub fn parse_byte_size(input: &str) -> Result<u64> {
    let s = input.trim();
    if s.is_empty() {
        bail!("empty byte size");
    }
    if s == "0" {
        return Ok(0);
    }
    let split_idx = s
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(s.len());
    let (num_str, unit_raw) = s.split_at(split_idx);
    if num_str.is_empty() {
        bail!("invalid byte size '{input}'");
    }
    let unit = unit_raw.trim().to_ascii_lowercase();
    let mult: f64 = match unit.as_str() {
        "b" => 1.0,
        "k" | "kb" | "kib" => 1024.0,
        "m" | "mb" | "mib" => 1024.0 * 1024.0,
        "g" | "gb" | "gib" => 1024.0 * 1024.0 * 1024.0,
        "t" | "tb" | "tib" => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        "" => bail!("missing unit in byte size '{input}'"),
        other => bail!("unknown size unit '{other}' in '{input}'"),
    };
    let val: f64 = num_str.parse()?;
    ensure!(val.is_finite() && val >= 0.0);
    Ok((val * mult).round() as u64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadMode {
    RamFNoCache,
    Mmap,
}

pub fn routed_expert_region_bytes(latent_dim: usize, hidden_dim: usize) -> (u64, u64) {
    let weights = (hidden_dim * (latent_dim / 2)) + (latent_dim * (hidden_dim / 2));
    let scales = (hidden_dim * (latent_dim / 32)) + (latent_dim * (hidden_dim / 32));
    (weights as u64, scales as u64)
}

pub fn routed_expert_byte_size(latent_dim: usize, hidden_dim: usize) -> u64 {
    let (w, s) = routed_expert_region_bytes(latent_dim, hidden_dim);
    w + s
}

#[derive(Debug, Clone, Copy)]
pub struct MemoryPlan {
    pub total_ram_bytes: u64,
    pub headroom_bytes: u64,
    pub ram_budget_bytes: u64,
    pub trunk_bytes: u64,
    pub state_reserve_bytes: u64,
    pub expert_ram_budget_bytes: u64,
    #[allow(dead_code)]
    pub raw_expert_size_bytes: u64,
    pub est_expert_size_bytes: u64,
    pub scale_mode: ScaleCompressionMode,
    pub total_experts: usize,
    pub est_cached_experts: usize,
    pub est_ssd_offloaded_experts: usize,
}

impl MemoryPlan {
    pub const PROCESS_OVERHEAD_BYTES: u64 = 160 * 1024 * 1024;

    #[allow(clippy::too_many_arguments)]
    pub fn compute(
        total_ram_bytes: u64,
        headroom_bytes: u64,
        trunk_bytes: u64,
        state_bytes: u64,
        latent_dim: usize,
        hidden_dim: usize,
        total_experts: usize,
        requested_scale_mode: ScaleCompressionMode,
    ) -> Self {
        let (weights_bytes, scales_bytes) = routed_expert_region_bytes(latent_dim, hidden_dim);
        let raw_expert_size_bytes = weights_bytes + scales_bytes;

        let ram_budget_bytes = total_ram_bytes.saturating_sub(headroom_bytes);
        let state_reserve_bytes = state_bytes.saturating_add(Self::PROCESS_OVERHEAD_BYTES);
        let expert_ram_budget_bytes = ram_budget_bytes
            .saturating_sub(trunk_bytes)
            .saturating_sub(state_reserve_bytes);

        let resolved_mode = match requested_scale_mode {
            ScaleCompressionMode::Auto => {
                // On Metal, Raw single-slab zero-alloc recycler gives maximum tok/s (zero CPU
                // encode tax + 1 recycled MTLBuffer/expert vs 7 unrecycled for Pezzulli3!);
                // only switch to Pezzulli3 on ultra-tight <8 GiB expert budgets.
                if expert_ram_budget_bytes >= 8u64 * 1024 * 1024 * 1024 {
                    ScaleCompressionMode::Raw
                } else {
                    ScaleCompressionMode::Pezzulli3
                }
            }
            other => other,
        };

        let est_expert_size_bytes = weights_bytes
            + ((scales_bytes as f64) * resolved_mode.est_scale_ratio()).round() as u64;
        let est_cached_experts = expert_ram_budget_bytes
            .checked_div(est_expert_size_bytes)
            .map_or(total_experts, |n| (n as usize).min(total_experts));
        let est_ssd_offloaded_experts = total_experts.saturating_sub(est_cached_experts);
        Self {
            total_ram_bytes,
            headroom_bytes,
            ram_budget_bytes,
            trunk_bytes,
            state_reserve_bytes,
            expert_ram_budget_bytes,
            raw_expert_size_bytes,
            est_expert_size_bytes,
            scale_mode: resolved_mode,
            total_experts,
            est_cached_experts,
            est_ssd_offloaded_experts,
        }
    }

    pub fn trunk_exceeds_budget(&self) -> bool {
        self.trunk_bytes.saturating_add(self.state_reserve_bytes) > self.ram_budget_bytes
    }

    pub fn est_cached_expert_bytes(&self) -> u64 {
        (self.est_cached_experts as u64 * self.est_expert_size_bytes)
            .min(self.expert_ram_budget_bytes)
    }

    pub fn est_full_pool_bytes(&self) -> u64 {
        self.total_experts as u64 * self.est_expert_size_bytes
    }
}
