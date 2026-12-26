//! Memory account categories, snapshots and pressure labels.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum MemoryAccount {
    Weights = 0,
    State = 1,
    Experts = 2,
    MtpExperts = 3,
    PrefixRam = 4,
    Vision = 5,
    Transient = 6,
    Backend = 7,
}

impl MemoryAccount {
    pub const ALL: [Self; 8] = [
        Self::Weights,
        Self::State,
        Self::Experts,
        Self::MtpExperts,
        Self::PrefixRam,
        Self::Vision,
        Self::Transient,
        Self::Backend,
    ];

    #[inline]
    pub fn idx(self) -> usize {
        self as usize
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Weights => "weights",
            Self::State => "state",
            Self::Experts => "experts",
            Self::MtpExperts => "mtp_experts",
            Self::PrefixRam => "prefix_ram",
            Self::Vision => "vision",
            Self::Transient => "transient",
            Self::Backend => "backend",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct AccountSnapshot {
    pub floor: u64,
    pub current: u64,
    pub cap: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct HostMemorySnapshot {
    pub total_ram_bytes: Option<u64>,
    pub available_bytes: Option<u64>,
    pub resident_bytes: Option<u64>,
    pub pressure_level: Option<u32>,
    pub process_footprint_bytes: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ClaimClass {
    InService,
}

impl ClaimClass {
    pub fn label(self) -> &'static str {
        match self {
            Self::InService => "InService",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ClaimInfo {
    pub id: u64,
    pub class: ClaimClass,
    pub request_id: u64,
    pub need_bytes: u64,
    pub waiting: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemorySnapshot {
    pub total_ram_bytes: u64,
    pub headroom_bytes: u64,
    pub limit_bytes: u64,
    pub live_bytes: u64,
    pub reserved_bytes: u64,
    pub denied_reservations: u64,
    pub accounts: [AccountSnapshot; 8],
    pub claims: Vec<ClaimInfo>,
    pub host: HostMemorySnapshot,
    pub pressure_level: u32,
    pub device_allocated_bytes: u64,
}

impl MemorySnapshot {
    pub fn headroom_remaining(&self) -> u64 {
        self.limit_bytes
            .saturating_sub(self.live_bytes.saturating_add(self.reserved_bytes))
    }

    pub fn brief(&self) -> String {
        format!(
            "charged={}/{} live={} reserved={} headroom={} pressure={} host_available={:?} footprint={:?} device={} denied={} accounts={} claims={}",
            self.live_bytes.saturating_add(self.reserved_bytes),
            self.limit_bytes,
            self.live_bytes,
            self.reserved_bytes,
            self.headroom_remaining(),
            pressure_label(self.pressure_level),
            self.host.available_bytes,
            self.host.process_footprint_bytes,
            self.device_allocated_bytes,
            self.denied_reservations,
            self.accounts.len(),
            self.claims.len(),
        )
    }
}

pub fn pressure_label(level: u32) -> &'static str {
    match level {
        0 => "normal",
        1 => "warning",
        _ => "critical",
    }
}
