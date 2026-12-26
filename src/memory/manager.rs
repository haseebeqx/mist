//! Central memory budget manager, accounts, claims and cooperative reclamation.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use anyhow::{bail, Result};

use super::global::{read_host_memory, read_memory_pressure_level, read_process_footprint_bytes};
use super::types::{
    pressure_label, AccountSnapshot, ClaimClass, ClaimInfo, HostMemorySnapshot, MemoryAccount,
    MemorySnapshot,
};

type ReclaimHook = Arc<dyn Fn(u64) -> u64 + Send + Sync>;

struct Reclaimer {
    account: MemoryAccount,
    hook: ReclaimHook,
}

struct InnerState {
    accounts: [AccountSnapshot; 8],
    reserved_bytes: u64,
    claims: HashMap<u64, ClaimInfo>,
    next_claim_id: u64,
    reclaimers: Vec<Reclaimer>,
    pressure_level: u32,
}

pub struct MemoryManager {
    total_ram_bytes: u64,
    headroom_bytes: u64,
    limit_bytes: u64,
    host_reserve_bytes: u64,
    host_spare_reserve_bytes: u64,
    host_margin_bytes: u64,
    host_aware: std::sync::atomic::AtomicBool,
    denied_reservations: AtomicU64,
    inner: Mutex<InnerState>,
}

impl MemoryManager {
    /// Create a manager whose budget is `total_ram_bytes - headroom_bytes`.
    pub fn new(
        total_ram_bytes: u64,
        headroom_bytes: u64,
        weights_bytes: u64,
        expert_cap_bytes: u64,
        mtp_expert_cap_bytes: u64,
        prefix_ram_cap_bytes: u64,
        vision_cap_bytes: u64,
    ) -> Arc<Self> {
        let limit_bytes = total_ram_bytes.saturating_sub(headroom_bytes);
        let mut accounts = [AccountSnapshot::default(); 8];
        accounts[MemoryAccount::Weights.idx()] = AccountSnapshot {
            floor: weights_bytes,
            current: weights_bytes,
            cap: weights_bytes,
        };
        accounts[MemoryAccount::State.idx()] = AccountSnapshot {
            floor: 0,
            current: 0,
            cap: u64::MAX,
        };
        accounts[MemoryAccount::Experts.idx()] = AccountSnapshot {
            floor: 0,
            current: 0,
            cap: expert_cap_bytes,
        };
        accounts[MemoryAccount::MtpExperts.idx()] = AccountSnapshot {
            floor: 0,
            current: 0,
            cap: mtp_expert_cap_bytes,
        };
        accounts[MemoryAccount::PrefixRam.idx()] = AccountSnapshot {
            floor: 0,
            current: 0,
            cap: prefix_ram_cap_bytes,
        };
        accounts[MemoryAccount::Vision.idx()] = AccountSnapshot {
            floor: 0,
            current: 0,
            cap: vision_cap_bytes,
        };
        accounts[MemoryAccount::Transient.idx()] = AccountSnapshot {
            floor: 0,
            current: 0,
            cap: u64::MAX,
        };
        accounts[MemoryAccount::Backend.idx()] = AccountSnapshot {
            floor: 0,
            current: 0,
            cap: u64::MAX,
        };

        Arc::new(Self {
            total_ram_bytes,
            headroom_bytes,
            limit_bytes,
            host_reserve_bytes: 1024 * 1024 * 1024,
            host_spare_reserve_bytes: 1024 * 1024 * 1024,
            host_margin_bytes: 1024 * 1024 * 1024,
            host_aware: std::sync::atomic::AtomicBool::new(false),
            denied_reservations: AtomicU64::new(0),
            inner: Mutex::new(InnerState {
                accounts,
                reserved_bytes: 0,
                claims: HashMap::new(),
                next_claim_id: 1,
                reclaimers: Vec::new(),
                pressure_level: 0,
            }),
        })
    }

    /// Enable live host-RAM / macOS-pressure checks (disabled by default for deterministic tests).
    pub fn enable_host_checks(&self) {
        self.host_aware.store(true, Ordering::Relaxed);
    }

    fn host_snapshot(&self) -> HostMemorySnapshot {
        if self.host_aware.load(Ordering::Relaxed) {
            read_host_memory()
        } else {
            HostMemorySnapshot {
                total_ram_bytes: Some(self.total_ram_bytes),
                available_bytes: None,
                resident_bytes: None,
                pressure_level: Some(0),
                process_footprint_bytes: None,
            }
        }
    }

    pub fn total_ram_bytes(&self) -> u64 {
        self.total_ram_bytes
    }

    pub fn limit_bytes(&self) -> u64 {
        self.limit_bytes
    }

    /// Soft limit used for cache budgets and background reclamation. Keeping caches below this
    /// leaves a working margin for transient/state allocations.
    fn soft_limit_bytes(&self) -> u64 {
        if !self.host_aware.load(Ordering::Relaxed) {
            return self.limit_bytes;
        }
        let slack = if self.limit_bytes >= 128 * 1024 * 1024 {
            (self.limit_bytes / 64).clamp(128 * 1024 * 1024, 1024 * 1024 * 1024)
        } else {
            self.limit_bytes / 64
        };
        self.limit_bytes.saturating_sub(slack)
    }

    /// Hard admission limit: request-critical allocations (KV pages, batch/MTP scratch, expert
    /// reads) may dip into the soft working margin but must keep a small hard guard below the
    /// absolute safe budget so transient accounting/allocator lag cannot push over the cliff.
    fn hard_limit_bytes(&self) -> u64 {
        if !self.host_aware.load(Ordering::Relaxed) {
            return self.limit_bytes;
        }
        let guard = if self.limit_bytes >= 128 * 1024 * 1024 {
            (self.limit_bytes / 256).clamp(64 * 1024 * 1024, 256 * 1024 * 1024)
        } else {
            self.limit_bytes / 64
        };
        self.limit_bytes.saturating_sub(guard)
    }

    pub fn denied_reservations(&self) -> u64 {
        self.denied_reservations.load(Ordering::Relaxed)
    }

    /// Register a reclaimer for `account`. The hook receives the number of bytes desired and
    /// returns bytes actually freed. The manager subtracts returned bytes from the account
    /// current itself, so hooks must not call `set_account_current` for the same bytes.
    pub fn register_reclaimer<F>(self: &Arc<Self>, account: MemoryAccount, hook: F)
    where
        F: Fn(u64) -> u64 + Send + Sync + 'static,
    {
        let mut st = self.inner.lock().unwrap();
        st.reclaimers.push(Reclaimer {
            account,
            hook: Arc::new(hook),
        });
    }

    fn live_locked(st: &InnerState) -> u64 {
        st.accounts
            .iter()
            .fold(0u64, |acc, a| acc.saturating_add(a.current))
    }

    fn fits_locked(&self, st: &InnerState, account: MemoryAccount, bytes: u64) -> Result<()> {
        let a = &st.accounts[account.idx()];
        if a.current.saturating_add(bytes) > a.cap {
            bail!(
                "account '{}' cap exceeded (current={} + {} > cap={})",
                account.label(),
                a.current,
                bytes,
                a.cap
            );
        }
        let charged = Self::live_locked(st).saturating_add(st.reserved_bytes);
        let limit = self.hard_limit_bytes();
        if charged.saturating_add(bytes) > limit {
            bail!(
                "memory budget exceeded (live+reserved={} + {} > limit={})",
                charged,
                bytes,
                limit
            );
        }
        Ok(())
    }

    fn fits_total_locked(&self, st: &InnerState, extra: u64) -> Result<()> {
        let charged = Self::live_locked(st).saturating_add(st.reserved_bytes);
        let limit = self.hard_limit_bytes();
        if charged.saturating_add(extra) > limit {
            bail!(
                "memory budget exceeded (live+reserved={} + {} > limit={})",
                charged,
                extra,
                limit
            );
        }
        Ok(())
    }

    /// Enforce the budget against both our logical accounting and the OS-observed physical
    /// footprint (`phys_footprint`, the value macOS jetsam actually evaluates). Unaccounted
    /// allocator/Metal/driver overhead is therefore included in every admission decision.
    fn effective_usage_locked(st: &InnerState, host: &HostMemorySnapshot) -> u64 {
        let live = Self::live_locked(st);
        let footprint = host.process_footprint_bytes.unwrap_or(0);
        live.max(footprint)
    }

    fn fits_total_with_host_locked(
        &self,
        st: &InnerState,
        host: &HostMemorySnapshot,
        extra: u64,
    ) -> Result<()> {
        self.fits_total_locked(st, extra)?;
        if let Some(footprint) = host.process_footprint_bytes {
            let live = Self::live_locked(st);
            let effective = Self::effective_usage_locked(st, host);
            let charged = effective.saturating_add(st.reserved_bytes);
            let limit = self.hard_limit_bytes();
            if charged.saturating_add(extra) > limit {
                bail!(
                    "process footprint budget exceeded (footprint={} live={} reserved={} + {} > limit={})",
                    footprint,
                    live,
                    st.reserved_bytes,
                    extra,
                    limit
                );
            }
        }
        Ok(())
    }

    fn deficit_total_with_host_locked(
        &self,
        st: &InnerState,
        host: &HostMemorySnapshot,
        extra: u64,
    ) -> u64 {
        let base = self.deficit_total_locked(st, extra);
        if host.process_footprint_bytes.is_some() {
            let effective =
                Self::effective_usage_locked(st, host).saturating_add(st.reserved_bytes);
            return base.max(
                effective
                    .saturating_add(extra)
                    .saturating_sub(self.hard_limit_bytes()),
            );
        }
        base
    }

    fn host_soft_reserve_bytes(&self) -> u64 {
        self.host_reserve_bytes
            .saturating_add(self.host_spare_reserve_bytes)
            .saturating_add(self.host_margin_bytes)
    }

    /// Required free host RAM after taking `extra`, depending on macOS pressure.
    /// Both normal and warning operation keep the 1 GiB emergency OS floor; warning pressure
    /// is handled cooperatively by proactive cache reclamation and slower work, never by
    /// hard-denying ordinary KV growth while the emergency floor is intact. Critical pressure
    /// blocks new allocations so the process is not killed by the OS.
    fn host_required_reserve_bytes(&self, pressure: u32) -> u64 {
        match pressure {
            0 | 1 => self.host_reserve_bytes,
            _ => u64::MAX,
        }
    }

    fn host_can_fit(&self, host: &HostMemorySnapshot, extra: u64) -> Result<()> {
        let pressure = host.pressure_level.unwrap_or(0);
        if pressure >= 2 {
            bail!("macOS memory pressure is critical");
        }
        let reserves = self.host_required_reserve_bytes(pressure);
        if let Some(avail) = host.available_bytes {
            if avail.saturating_sub(extra) < reserves {
                bail!(
                    "host memory reserve breached (available={} extra={} reserves={} pressure={})",
                    avail,
                    extra,
                    reserves,
                    pressure_label(pressure)
                );
            }
        }
        Ok(())
    }

    fn host_deficit(&self, host: &HostMemorySnapshot, extra: u64) -> u64 {
        let reserves = self.host_soft_reserve_bytes();
        host.available_bytes
            .map(|avail| reserves.saturating_add(extra).saturating_sub(avail))
            .unwrap_or(0)
    }

    fn deficit_locked(&self, st: &InnerState, account: MemoryAccount, bytes: u64) -> u64 {
        let a = &st.accounts[account.idx()];
        let cap_def = a.current.saturating_add(bytes).saturating_sub(a.cap);
        let charged = Self::live_locked(st).saturating_add(st.reserved_bytes);
        let limit_def = charged
            .saturating_add(bytes)
            .saturating_sub(self.hard_limit_bytes());
        cap_def.max(limit_def)
    }

    fn deficit_total_locked(&self, st: &InnerState, extra: u64) -> u64 {
        let charged = Self::live_locked(st).saturating_add(st.reserved_bytes);
        charged
            .saturating_add(extra)
            .saturating_sub(self.hard_limit_bytes())
    }

    fn reclaim_deficit(&self, mut deficit: u64) -> u64 {
        if deficit == 0 {
            return 0;
        }
        deficit = deficit.saturating_add(4 * 1024 * 1024);
        let hooks: Vec<(MemoryAccount, ReclaimHook)> = {
            let st = self.inner.lock().unwrap();
            st.reclaimers
                .iter()
                .map(|r| (r.account, Arc::clone(&r.hook)))
                .collect()
        };
        let mut freed_total = 0u64;
        for (account, hook) in hooks {
            if deficit == 0 {
                break;
            }
            // Never hold the manager lock while calling a cache-eviction hook.
            let freed = hook(deficit);
            if freed == 0 {
                continue;
            }
            freed_total = freed_total.saturating_add(freed);
            let mut st = self.inner.lock().unwrap();
            let a = &mut st.accounts[account.idx()];
            a.current = a.current.saturating_sub(freed).max(a.floor);
            deficit = deficit.saturating_sub(freed);
        }
        freed_total
    }

    /// Charge `bytes` to `account` without reclamation. Used for initial persistent pools.
    pub fn charge(&self, account: MemoryAccount, bytes: u64, label: &str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let host = self.host_snapshot();
        {
            let mut st = self.inner.lock().unwrap();
            st.pressure_level = host.pressure_level.unwrap_or(0);
            if let Err(e) = self.fits_locked(&st, account, bytes) {
                drop(st);
                self.denied_reservations.fetch_add(1, Ordering::Relaxed);
                bail!("{e} while charging {label}");
            }
            if let Err(e) = self.fits_total_with_host_locked(&st, &host, bytes) {
                drop(st);
                self.denied_reservations.fetch_add(1, Ordering::Relaxed);
                bail!("{e} while charging {label}");
            }
            if let Err(e) = self.host_can_fit(&host, bytes) {
                drop(st);
                self.denied_reservations.fetch_add(1, Ordering::Relaxed);
                bail!("{e} while charging {label}");
            }
            st.accounts[account.idx()].current =
                st.accounts[account.idx()].current.saturating_add(bytes);
        }
        Ok(())
    }

    /// Charge growth in `account`, reclaiming from caches (experts/prefix/transient) if needed.
    /// Returns a clear error if the physical budget still cannot fit the request.
    pub fn charge_grow(&self, account: MemoryAccount, bytes: u64, label: &str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        for pass in 0..8 {
            let host = self.host_snapshot();
            let (fits, deficit) = {
                let mut st = self.inner.lock().unwrap();
                st.pressure_level = host.pressure_level.unwrap_or(0);
                let fits = self.fits_locked(&st, account, bytes).is_ok()
                    && self.fits_total_with_host_locked(&st, &host, bytes).is_ok();
                let d = self
                    .deficit_locked(&st, account, bytes)
                    .max(self.deficit_total_with_host_locked(&st, &host, bytes));
                (fits, d)
            };
            if fits {
                if let Err(e) = self.host_can_fit(&host, bytes) {
                    if pass >= 7 {
                        self.denied_reservations.fetch_add(1, Ordering::Relaxed);
                        bail!("{e} while growing {label}");
                    }
                    let host_def = self.host_deficit(&host, bytes);
                    self.reclaim_deficit(host_def.max(64 * 1024 * 1024));
                    Self::release_free_pages();
                    crate::metal::flush_residency();
                    if self.host_aware.load(Ordering::Relaxed) {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                    continue;
                }
                let mut st = self.inner.lock().unwrap();
                if self.fits_locked(&st, account, bytes).is_ok()
                    && self.fits_total_with_host_locked(&st, &host, bytes).is_ok()
                {
                    st.accounts[account.idx()].current =
                        st.accounts[account.idx()].current.saturating_add(bytes);
                    return Ok(());
                }
                continue;
            }
            let freed = self.reclaim_deficit(deficit);
            Self::release_free_pages();
            crate::metal::flush_residency();
            if freed == 0 && pass >= 1 && !self.host_aware.load(Ordering::Relaxed) {
                break;
            }
            if self.host_aware.load(Ordering::Relaxed) {
                // Give Metal/allocator reclaim a brief moment to reflect in phys_footprint;
                // this is the "become slow rather than fail" path at the boundary.
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let host = self.host_snapshot();
        let mut st = self.inner.lock().unwrap();
        st.pressure_level = host.pressure_level.unwrap_or(0);
        let fit_res = self
            .fits_locked(&st, account, bytes)
            .and_then(|_| self.fits_total_with_host_locked(&st, &host, bytes))
            .and_then(|_| self.host_can_fit(&host, bytes));
        if fit_res.is_ok() {
            st.accounts[account.idx()].current =
                st.accounts[account.idx()].current.saturating_add(bytes);
            return Ok(());
        }
        let err = fit_res.unwrap_err();
        let cur = st.accounts[account.idx()].current;
        let cap = st.accounts[account.idx()].cap;
        let live = Self::live_locked(&st);
        let reserved = st.reserved_bytes;
        let footprint = host.process_footprint_bytes;
        drop(st);
        self.denied_reservations.fetch_add(1, Ordering::Relaxed);
        bail!(
            "memory budget exceeded while growing {label}: {err} (charged={}/{} live={} reserved={} footprint={:?} account={} current={} cap={})",
            live.saturating_add(reserved),
            self.limit_bytes,
            live,
            reserved,
            footprint,
            account.label(),
            cur,
            cap,
        );
    }

    /// Account bytes for memory that is already physically allocated (e.g. moving an active
    /// Metal scratch buffer into the retained buffer cache). Unlike `charge`, this does not
    /// re-check host free memory because no new physical allocation occurs.
    pub fn adopt(&self, account: MemoryAccount, bytes: u64, label: &str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut st = self.inner.lock().unwrap();
        if let Err(e) = self.fits_locked(&st, account, bytes) {
            drop(st);
            self.denied_reservations.fetch_add(1, Ordering::Relaxed);
            bail!("{e} while adopting {label}");
        }
        let a = &mut st.accounts[account.idx()];
        a.current = a.current.saturating_add(bytes);
        Ok(())
    }

    /// Release previously charged bytes (saturating at floor).
    pub fn release(&self, account: MemoryAccount, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut st = self.inner.lock().unwrap();
        let a = &mut st.accounts[account.idx()];
        a.current = a.current.saturating_sub(bytes).max(a.floor);
    }

    /// Synchronize an external pool's actual resident bytes (e.g. expert LRU cache).
    pub fn set_account_current(&self, account: MemoryAccount, current: u64) {
        let mut st = self.inner.lock().unwrap();
        st.accounts[account.idx()].current = current.max(st.accounts[account.idx()].floor);
    }

    pub fn set_account_cap(&self, account: MemoryAccount, cap: u64) {
        let mut st = self.inner.lock().unwrap();
        st.accounts[account.idx()].cap = cap;
    }

    pub fn account_current(&self, account: MemoryAccount) -> u64 {
        let st = self.inner.lock().unwrap();
        st.accounts[account.idx()].current
    }

    fn release_claim(&self, id: u64) {
        let mut st = self.inner.lock().unwrap();
        if let Some(c) = st.claims.remove(&id) {
            st.reserved_bytes = st.reserved_bytes.saturating_sub(c.need_bytes);
        }
    }

    fn snapshot_from_locked(&self, st: &InnerState, host: &HostMemorySnapshot) -> MemorySnapshot {
        let live = Self::live_locked(st);
        MemorySnapshot {
            total_ram_bytes: self.total_ram_bytes,
            headroom_bytes: self.headroom_bytes,
            limit_bytes: self.limit_bytes,
            live_bytes: live,
            reserved_bytes: st.reserved_bytes,
            denied_reservations: self.denied_reservations.load(Ordering::Relaxed),
            accounts: st.accounts,
            claims: st.claims.values().copied().collect(),
            host: host.clone(),
            pressure_level: st.pressure_level,
            device_allocated_bytes: crate::metal::device_allocated_bytes(),
        }
    }

    /// True when `extra` still fits inside the logical central RAM budget (hard limit),
    /// independent of transient footprint/host-headroom pressure. Used for advisory preflight
    /// checks whose estimate may exceed the amount a request actually uses.
    pub fn has_logical_budget_for(&self, extra: u64) -> bool {
        let st = self.inner.lock().unwrap();
        self.fits_total_locked(&st, extra).is_ok()
    }

    fn account_cap_with_host(
        limit_bytes: u64,
        live: u64,
        account_current: u64,
        reserved_bytes: u64,
        host: &HostMemorySnapshot,
        desired_cap: u64,
    ) -> u64 {
        let effective = live.max(host.process_footprint_bytes.unwrap_or(0));
        let others = effective.saturating_sub(account_current);
        let mut cap = desired_cap.min(
            limit_bytes
                .saturating_sub(others)
                .saturating_sub(reserved_bytes),
        );
        let pressure = host.pressure_level.unwrap_or(0);
        if pressure >= 1 {
            let tier = if pressure >= 2 { 65u64 } else { 85u64 };
            let target_total = limit_bytes.saturating_mul(tier) / 100;
            cap = cap.min(
                target_total
                    .saturating_sub(others)
                    .saturating_sub(reserved_bytes),
            );
        }
        cap
    }

    /// Dynamic cap for an externally-tracked account such as the expert LRU cache. Budgets this
    /// account so that `others + cap` stays below the central limit even when the real process
    /// footprint includes unaccounted overhead, and sheds it further under macOS pressure.
    pub fn effective_account_cap(&self, account: MemoryAccount, desired_cap: u64) -> u64 {
        if !self.host_aware.load(Ordering::Relaxed) {
            return desired_cap;
        }
        let footprint = read_process_footprint_bytes();
        let pressure = read_memory_pressure_level();
        let host = HostMemorySnapshot {
            total_ram_bytes: Some(self.total_ram_bytes),
            available_bytes: None,
            resident_bytes: None,
            pressure_level: Some(pressure),
            process_footprint_bytes: footprint,
        };
        let st = self.inner.lock().unwrap();
        Self::account_cap_with_host(
            self.soft_limit_bytes(),
            Self::live_locked(&st),
            st.accounts[account.idx()].current,
            st.reserved_bytes,
            &host,
            desired_cap,
        )
    }

    pub fn snapshot(&self) -> MemorySnapshot {
        let host = self.host_snapshot();
        let st = self.inner.lock().unwrap();
        self.snapshot_from_locked(&st, &host)
    }

    /// Proactively shed reclaimable cache memory under macOS pressure / low available RAM and
    /// return dirty allocator pages to the OS.
    pub fn enforce_pressure(&self) -> u64 {
        let host = self.host_snapshot();
        let lvl = host.pressure_level.unwrap_or(0);
        let (over_limit, pressure_deficit) = {
            let mut st = self.inner.lock().unwrap();
            st.pressure_level = lvl;
            let effective = Self::effective_usage_locked(&st, &host);
            let total = effective.saturating_add(st.reserved_bytes);
            let soft = self.soft_limit_bytes();
            let over_limit = total.saturating_sub(soft);
            let pressure_deficit = if lvl >= 1 {
                let tier = if lvl >= 2 { 65u64 } else { 85u64 };
                let target_total = soft.saturating_mul(tier) / 100;
                target_total.saturating_sub(effective)
            } else {
                0
            };
            (over_limit, pressure_deficit)
        };
        let mut deficit = over_limit.max(pressure_deficit);
        let soft = self.host_soft_reserve_bytes();
        if let Some(avail) = host.available_bytes {
            // Under warning/critical pressure leave an extra cushion; in normal operation
            // reclaim only toward the soft target so requests keep useful caches warm.
            let target = if lvl >= 1 {
                soft.saturating_add(1024 * 1024 * 1024)
            } else {
                soft
            };
            if avail < target {
                deficit = deficit.max(target.saturating_sub(avail));
            }
        }
        let freed = if deficit > 0 {
            self.reclaim_deficit(deficit)
        } else {
            0
        };
        // Reclaim dirty allocator pages even when logical/footprint pressure looks normal:
        // a large gap between live accounting and phys_footprint is often freed CPU buffers
        // retained by malloc arenas, which still count toward macOS jetsam.
        let (live, footprint) = {
            let st = self.inner.lock().unwrap();
            (Self::live_locked(&st), host.process_footprint_bytes)
        };
        let untracked_gap = footprint.map(|fp| fp.saturating_sub(live)).unwrap_or(0);
        if freed > 0 || lvl > 0 || over_limit > 0 || untracked_gap > 128 * 1024 * 1024 {
            Self::release_free_pages();
            crate::metal::flush_residency();
        }
        freed
    }

    /// Release all currently reclaimable caches (experts, MTP experts, prefix RAM,
    /// recycled Metal scratch) back to the OS. Used by idle release.
    pub fn release_reclaimable_caches(&self) -> u64 {
        let freed = self.reclaim_deficit(self.limit_bytes);
        Self::release_free_pages();
        crate::metal::flush_residency();
        freed
    }

    /// Ask the OS allocator to return freed pages to macOS immediately.
    pub fn release_free_pages() -> u64 {
        #[cfg(target_os = "macos")]
        {
            extern "C" {
                fn mist_macos_release_free_memory() -> u64;
            }
            unsafe { mist_macos_release_free_memory() }
        }
        #[cfg(not(target_os = "macos"))]
        {
            0
        }
    }

    /// Spawn a low-overhead background guard that continuously enforces memory pressure even
    /// during a long prefill/decode or while idle. The guard stops and joins on drop.
    pub fn spawn_pressure_watchdog(self: &Arc<Self>) -> PressureWatchdog {
        let interval_ms = std::env::var("MIST_MEM_GUARD_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(250)
            .clamp(25, 5_000);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let mgr = Arc::clone(self);
        let handle = std::thread::Builder::new()
            .name("mist-mem-guard".into())
            .spawn(move || {
                while !stop_thread.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_millis(interval_ms));
                    if stop_thread.load(Ordering::Relaxed) {
                        break;
                    }
                    mgr.enforce_pressure();
                }
            })
            .ok();
        PressureWatchdog { stop, handle }
    }

    /// Log a compact status line when `MIST_MEM_LOG` is enabled.
    pub fn maybe_log(&self, context: &str) {
        if std::env::var_os("MIST_MEM_LOG").is_none() {
            return;
        }
        let s = self.snapshot();
        eprintln!("[mist-mem] {context}: {}", s.brief());
    }
}

/// RAII reservation guard; dropping releases the reserved bytes and removes the claim.
pub struct ReservationGuard {
    manager: Weak<MemoryManager>,
    id: u64,
    #[allow(dead_code)]
    need_bytes: u64,
}

impl std::fmt::Debug for ReservationGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReservationGuard")
            .field("id", &self.id)
            .field("need_bytes", &self.need_bytes)
            .finish()
    }
}

impl Drop for ReservationGuard {
    fn drop(&mut self) {
        if let Some(mgr) = self.manager.upgrade() {
            mgr.release_claim(self.id);
        }
    }
}

impl MemoryManager {
    /// Reserve `need_bytes` of future growth for an in-service request. The claim is visible in
    /// diagnostics and counts against the budget until dropped.
    pub fn reserve(
        self: &Arc<Self>,
        class: ClaimClass,
        request_id: u64,
        need_bytes: u64,
        label: &str,
    ) -> Result<ReservationGuard> {
        for pass in 0..8 {
            let host = self.host_snapshot();
            let (fits, deficit) = {
                let mut st = self.inner.lock().unwrap();
                st.pressure_level = host.pressure_level.unwrap_or(0);
                let fits = self
                    .fits_total_with_host_locked(&st, &host, need_bytes)
                    .is_ok();
                let d = self.deficit_total_with_host_locked(&st, &host, need_bytes);
                (fits, d)
            };
            let host_ok = self.host_can_fit(&host, need_bytes).is_ok();
            if fits && host_ok {
                let mut st = self.inner.lock().unwrap();
                if self
                    .fits_total_with_host_locked(&st, &host, need_bytes)
                    .is_ok()
                {
                    let id = st.next_claim_id;
                    st.next_claim_id = st.next_claim_id.wrapping_add(1).max(1);
                    st.reserved_bytes = st.reserved_bytes.saturating_add(need_bytes);
                    st.claims.insert(
                        id,
                        ClaimInfo {
                            id,
                            class,
                            request_id,
                            need_bytes,
                            waiting: false,
                        },
                    );
                    return Ok(ReservationGuard {
                        manager: Arc::downgrade(self),
                        id,
                        need_bytes,
                    });
                }
                continue;
            }
            let host_def = if host_ok {
                0
            } else {
                self.host_deficit(&host, need_bytes)
            };
            let freed = self.reclaim_deficit(deficit.max(host_def).max(1));
            Self::release_free_pages();
            crate::metal::flush_residency();
            if self.host_aware.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            if freed == 0 && pass >= 1 && !self.host_aware.load(Ordering::Relaxed) {
                break;
            }
        }
        self.denied_reservations.fetch_add(1, Ordering::Relaxed);
        let snap = self.snapshot();
        bail!(
            "memory reservation denied for {label} (need={} charged={}/{} live={} reserved={} footprint={:?} available={:?} pressure={})",
            need_bytes,
            snap.live_bytes.saturating_add(snap.reserved_bytes),
            snap.limit_bytes,
            snap.live_bytes,
            snap.reserved_bytes,
            snap.host.process_footprint_bytes,
            snap.host.available_bytes,
            pressure_label(snap.pressure_level),
        );
    }

    /// Create a zero-byte lifecycle claim marker (matches request diagnostics).
    pub fn mark_claim(
        self: &Arc<Self>,
        class: ClaimClass,
        request_id: u64,
    ) -> Result<ReservationGuard> {
        let mut st = self.inner.lock().unwrap();
        let id = st.next_claim_id;
        st.next_claim_id = st.next_claim_id.wrapping_add(1).max(1);
        st.claims.insert(
            id,
            ClaimInfo {
                id,
                class,
                request_id,
                need_bytes: 0,
                waiting: false,
            },
        );
        Ok(ReservationGuard {
            manager: Arc::downgrade(self),
            id,
            need_bytes: 0,
        })
    }
}

/// RAII handle for the background memory-pressure watchdog thread.
pub struct PressureWatchdog {
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for PressureWatchdog {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
use super::GLOBAL_TEST_LOCK;
