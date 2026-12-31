//! Host hardware & OS telemetry for reproducible M1–M5 community benchmark reports.

/// Static host hardware metadata gathered from macOS `sysctl` and Metal.
#[derive(Debug, Clone)]
pub struct HostHardwareInfo {
    pub chip: String,
    pub machine_model: String,
    pub os_version: String,
    pub os_build: String,
    pub perf_cores: usize,
    pub eff_cores: usize,
    pub total_cores: usize,
    pub gpu_cores: usize,
    pub recommended_gpu_ws_bytes: u64,
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    use std::ffi::{c_char, c_int, c_void, CString};
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let cname = CString::new(name).ok()?;
    let mut len: usize = 0;
    let ret = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            std::ptr::null_mut(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    let ret = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr().cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret != 0 {
        return None;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(len);
    let s = String::from_utf8_lossy(&buf[..end]).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

#[cfg(target_os = "macos")]
fn sysctl_u32(name: &str) -> Option<u32> {
    use std::ffi::{c_char, c_int, c_void, CString};
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }
    let cname = CString::new(name).ok()?;
    let mut val: u32 = 0;
    let mut len = std::mem::size_of::<u32>();
    let ret = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            (&mut val as *mut u32).cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if ret == 0 {
        Some(val)
    } else {
        None
    }
}

/// Detect Apple Silicon / host hardware and OS version for benchmark headers.
pub fn detect_host_hardware() -> HostHardwareInfo {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn mist_metal_recommended_working_set_bytes() -> u64;
            fn mist_macos_gpu_core_count() -> u32;
        }
        let mtl_name = crate::metal::device_name();
        let mtl_chip = mtl_name
            .split('[')
            .next()
            .unwrap_or(&mtl_name)
            .trim()
            .to_string();
        let cpu_brand = sysctl_string("machdep.cpu.brand_string").unwrap_or_default();
        let chip = if !mtl_chip.is_empty() && mtl_chip != "none" {
            mtl_chip
        } else if !cpu_brand.is_empty() {
            cpu_brand
        } else {
            "Apple Silicon".to_string()
        };
        let machine_model = sysctl_string("hw.model").unwrap_or_else(|| "unknown".to_string());
        let os_version =
            sysctl_string("kern.osproductversion").unwrap_or_else(|| "unknown".to_string());
        let os_build = sysctl_string("kern.osversion").unwrap_or_else(|| "unknown".to_string());
        let total_cores = sysctl_u32("hw.ncpu").unwrap_or(0) as usize;
        let perf_cores = sysctl_u32("hw.perflevel0.physicalcpu").unwrap_or(0) as usize;
        let eff_cores = sysctl_u32("hw.perflevel1.physicalcpu").unwrap_or(0) as usize;
        let gpu_cores = unsafe { mist_macos_gpu_core_count() as usize };
        let recommended_gpu_ws_bytes = unsafe { mist_metal_recommended_working_set_bytes() };

        HostHardwareInfo {
            chip,
            machine_model,
            os_version,
            os_build,
            perf_cores,
            eff_cores,
            total_cores,
            gpu_cores,
            recommended_gpu_ws_bytes,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let total_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        HostHardwareInfo {
            chip: std::env::consts::ARCH.to_string(),
            machine_model: "unknown".to_string(),
            os_version: std::env::consts::OS.to_string(),
            os_build: "unknown".to_string(),
            perf_cores: total_cores,
            eff_cores: 0,
            total_cores,
            gpu_cores: 0,
            recommended_gpu_ws_bytes: 0,
        }
    }
}

/// Live process physical memory footprint in bytes (`task_vm_info.phys_footprint` on macOS).
pub fn process_footprint_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn mist_macos_process_footprint_bytes() -> u64;
        }
        unsafe { mist_macos_process_footprint_bytes() }
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}
