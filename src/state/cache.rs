//! HiState v3 BLAKE3 paged-radix hybrid prefix cache (RAM LRU + disk mmap pages)
//! with SSD endurance protections: RAM-first write-back / selective write-through policies,
//! rolling 24-hour SSD write budgets, free-space-aware LRU quotas, TTL expiry, and write telemetry.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use memmap2::Mmap;
use serde::Serialize;

use crate::memory::{self, MemoryAccount};

use super::codec::{blake3_hash, hex16, splitzip_f32_compress, splitzip_f32_decompress};
use super::crypto::{
    zeroize_bytes, EncryptedPayloadKind, PrefixCacheCipher, PrefixCacheKeySource, OVERHEAD_LEN,
};
use super::metal::{kv_spill_encryption_enabled, total_kv_spill_write_bytes};
use super::serialize::{
    deserialize_snapshot, read_blob, read_bytes, read_u32_le, read_u64_le, write_blob,
    write_snapshot,
};
use super::{ModelState, SharedPrefixMetalKv, StateSnapshot};

const GIB: u64 = 1024 * 1024 * 1024;
const DEFAULT_MAX_DISK_BYTES: u64 = 64 * GIB;
const DEFAULT_MIN_FREE_DISK_BYTES: u64 = 8 * GIB;
const DEFAULT_TTL_DAYS: u64 = 14;
const LEDGER_FILE_NAME: &str = ".write_budget_v1";
const LEDGER_FLUSH_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024;
const FREE_SPACE_PROBE_INTERVAL: Duration = Duration::from_secs(30);
const MAX_SEEN_RADIX_KEYS: usize = 65_536;
const ORPHAN_TMP_AGE: Duration = Duration::from_secs(300);

/// Disk write policy for the `HiState v3` prefix cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefixCacheWritePolicy {
    /// RAM-first write-back (default): keep `< ~10K` exact snapshots in the RAM LRU and flush
    /// them to SSD only when evicted/dropped after having been reused (`hits >= 1`), while
    /// persisting content-addressed 1,024-token `SplitZip` radix pages within the write budget.
    #[default]
    WriteBack,
    /// Selective write-through: absorb one-off prompts strictly in RAM and write both exact
    /// snapshots and 1,024-token radix pages to SSD only after a prefix/page has been seen at
    /// least twice (`hits >= 2`), eliminating SSD writes for unique batch prompts.
    Selective,
    /// Eager write-through: persist both exact snapshots and 1,024-token radix pages immediately
    /// on first prefill (still bounded by disk quota, free-space floor, and 24h write budget).
    WriteThrough,
}

impl PrefixCacheWritePolicy {
    pub fn parse_str(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "write-back" | "write_back" | "writeback" | "auto" => Ok(Self::WriteBack),
            "selective" | "write-through-selective" | "write_through_selective" => {
                Ok(Self::Selective)
            }
            "write-through" | "write_through" | "writethrough" => Ok(Self::WriteThrough),
            other => bail!(
                "invalid prefix cache policy '{other}' (expected: write-back, selective, write-through)"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::WriteBack => "write-back",
            Self::Selective => "selective",
            Self::WriteThrough => "write-through",
        }
    }
}

/// Configuration for `HiState v3` disk persistence and SSD endurance protection.
#[derive(Debug, Clone)]
pub struct PrefixCacheDiskConfig {
    /// Maximum on-disk cache size in bytes (`None` = auto from env/free volume space up to 64 GiB;
    /// `Some(0)` disables disk persistence and stays RAM-only).
    pub max_disk_bytes: Option<u64>,
    /// Rolling 24-hour SSD write budget in bytes (`None` = auto-calibrated from volume capacity;
    /// `Some(0)` disables disk writes; `Some(u64::MAX)` disables the write cap).
    pub max_disk_writes_24h: Option<u64>,
    /// Disk write policy (`WriteBack` by default).
    pub write_policy: PrefixCacheWritePolicy,
    /// Auto-expire cache files untouched for longer than `ttl_days` (`0` disables TTL cleanup).
    pub ttl_days: u64,
    /// Minimum free volume space floor below which optional prefix-cache disk writes pause.
    pub min_free_disk_bytes: u64,
    /// Optional AEAD cipher (`XChaCha20-Poly1305`) encrypting all on-disk `HiState v3` files.
    pub cipher: Option<Arc<PrefixCacheCipher>>,
}

impl Default for PrefixCacheDiskConfig {
    fn default() -> Self {
        Self {
            max_disk_bytes: None,
            max_disk_writes_24h: None,
            write_policy: PrefixCacheWritePolicy::WriteBack,
            ttl_days: DEFAULT_TTL_DAYS,
            min_free_disk_bytes: DEFAULT_MIN_FREE_DISK_BYTES,
            cipher: None,
        }
    }
}

impl PrefixCacheDiskConfig {
    /// Resolve `PrefixCacheDiskConfig` from CLI overrides and environment fallbacks
    /// (`MIST_MAX_CACHE_DISK`, `MIST_PREFIX_CACHE_MAX_GB`, `MIST_MAX_CACHE_DISK_WRITES`,
    /// `MIST_PREFIX_CACHE_POLICY`, `MIST_PREFIX_CACHE_TTL_DAYS`, `MIST_PREFIX_CACHE_ENCRYPT`,
    /// `MIST_PREFIX_CACHE_KEY`).
    pub fn from_env_and_overrides(
        max_disk_bytes: Option<u64>,
        max_disk_writes_24h: Option<u64>,
        write_policy: Option<PrefixCacheWritePolicy>,
    ) -> Result<Self> {
        Self::from_env_and_overrides_with_encryption(
            max_disk_bytes,
            max_disk_writes_24h,
            write_policy,
            false,
            None,
        )
    }

    /// Resolve `PrefixCacheDiskConfig` including optional SSD encryption CLI flags and env vars.
    pub fn from_env_and_overrides_with_encryption(
        max_disk_bytes: Option<u64>,
        max_disk_writes_24h: Option<u64>,
        write_policy: Option<PrefixCacheWritePolicy>,
        encrypt_flag: bool,
        key_spec_override: Option<&str>,
    ) -> Result<Self> {
        let resolved_disk = match max_disk_bytes {
            Some(v) => Some(v),
            None => parse_optional_size_env("MIST_MAX_CACHE_DISK")?.or_else(|| {
                std::env::var("MIST_PREFIX_CACHE_MAX_GB")
                    .ok()
                    .and_then(|s| s.trim().parse::<u64>().ok())
                    .map(|gb| gb.saturating_mul(GIB))
            }),
        };
        let resolved_writes = match max_disk_writes_24h {
            Some(v) => Some(v),
            None => parse_optional_size_env("MIST_MAX_CACHE_DISK_WRITES")?,
        };
        let resolved_policy = match write_policy {
            Some(p) => p,
            None => match std::env::var("MIST_PREFIX_CACHE_POLICY") {
                Ok(raw) if !raw.trim().is_empty() => PrefixCacheWritePolicy::parse_str(&raw)?,
                _ => PrefixCacheWritePolicy::WriteBack,
            },
        };
        let ttl_days = std::env::var("MIST_PREFIX_CACHE_TTL_DAYS")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(DEFAULT_TTL_DAYS);

        let key_source =
            if let Some(raw) = key_spec_override.map(str::trim).filter(|s| !s.is_empty()) {
                Some(PrefixCacheKeySource::parse(raw)?)
            } else if let Ok(env_key) = std::env::var("MIST_PREFIX_CACHE_KEY") {
                let trimmed = env_key.trim();
                if !trimmed.is_empty() {
                    Some(PrefixCacheKeySource::parse(trimmed)?)
                } else if encrypt_flag || parse_bool_env("MIST_PREFIX_CACHE_ENCRYPT") {
                    Some(PrefixCacheKeySource::Ephemeral)
                } else {
                    None
                }
            } else if encrypt_flag || parse_bool_env("MIST_PREFIX_CACHE_ENCRYPT") {
                Some(PrefixCacheKeySource::Ephemeral)
            } else {
                None
            };

        let cipher = key_source
            .as_ref()
            .map(PrefixCacheCipher::from_source)
            .transpose()?
            .map(Arc::new);

        Ok(Self {
            max_disk_bytes: resolved_disk,
            max_disk_writes_24h: resolved_writes,
            write_policy: resolved_policy,
            ttl_days,
            min_free_disk_bytes: DEFAULT_MIN_FREE_DISK_BYTES,
            cipher,
        })
    }
}

fn parse_bool_env(name: &str) -> bool {
    let Ok(raw) = std::env::var(name) else {
        return false;
    };
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on" | "ephemeral"
    )
}

fn parse_optional_size_env(name: &str) -> Result<Option<u64>> {
    let Ok(raw) = std::env::var(name) else {
        return Ok(None);
    };
    let s = raw.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    if s.eq_ignore_ascii_case("unlimited") || s.eq_ignore_ascii_case("off") {
        return Ok(Some(u64::MAX));
    }
    if s.eq_ignore_ascii_case("none") || s == "0" {
        return Ok(Some(0));
    }
    Ok(Some(crate::weights::parse_byte_size(s)?))
}

/// Auto-calibrate a safe rolling 24-hour SSD write budget from total volume capacity.
pub fn auto_disk_write_budget_24h(total_volume_bytes: Option<u64>) -> u64 {
    const GB_DEC: u64 = 1_000_000_000;
    match total_volume_bytes {
        Some(total) if total <= 300 * GB_DEC => 25 * GIB,
        Some(total) if total <= 600 * GB_DEC => 50 * GIB,
        Some(total) if total <= 1_200 * GB_DEC => 100 * GIB,
        Some(_) => 200 * GIB,
        None => 50 * GIB,
    }
}

/// Auto-calibrate disk quota as `min(64 GiB, 25% of available space)` when volume info is available.
pub fn auto_disk_quota_bytes(avail_volume_bytes: Option<u64>) -> u64 {
    match avail_volume_bytes {
        Some(avail) => (avail / 4).min(DEFAULT_MAX_DISK_BYTES),
        None => DEFAULT_MAX_DISK_BYTES,
    }
}

/// Live SSD write, prefix-cache, and Tier-2 KV spill telemetry exposed via `/health` and `--stats`.
#[derive(Debug, Clone, Serialize)]
pub struct StorageStats {
    pub disk_cache_enabled: bool,
    pub disk_cache_encrypted: bool,
    pub kv_spill_encrypted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encryption_mode: Option<String>,
    pub write_policy: PrefixCacheWritePolicy,
    pub ram_cache_cap_bytes: usize,
    pub ram_cache_bytes: usize,
    pub ram_cache_entries: usize,
    pub disk_quota_bytes: u64,
    /// Rolling 24h prefix-cache write budget in bytes (`None` = unlimited).
    pub disk_write_budget_24h_bytes: Option<u64>,
    pub disk_writes_24h_bytes: u64,
    pub disk_writes_session_bytes: u64,
    pub kv_spill_writes_session_bytes: u64,
    pub total_ssd_writes_session_bytes: u64,
    pub disk_writes_skipped_budget: u64,
    pub disk_writes_skipped_policy: u64,
    pub disk_tokens_reused: u64,
    pub ram_tokens_reused: u64,
    pub ttl_days: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct HourlyBucket {
    hour_epoch: u64,
    bytes: u64,
}

struct WriteBudgetState {
    buckets: [HourlyBucket; 24],
    unsaved_bytes: u64,
    dirty: bool,
    last_free_check: Option<(Instant, bool)>,
}

impl WriteBudgetState {
    fn new() -> Self {
        Self {
            buckets: [HourlyBucket::default(); 24],
            unsaved_bytes: 0,
            dirty: false,
            last_free_check: None,
        }
    }

    fn current_hour() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() / 3600)
            .unwrap_or(0)
    }

    fn load_from(path: &Path) -> Self {
        let mut st = Self::new();
        let Ok(text) = fs::read_to_string(path) else {
            return st;
        };
        let now_h = Self::current_hour();
        for line in text.lines() {
            let mut it = line.split_whitespace();
            let (Some(h_s), Some(b_s)) = (it.next(), it.next()) else {
                continue;
            };
            let (Ok(h), Ok(b)) = (h_s.parse::<u64>(), b_s.parse::<u64>()) else {
                continue;
            };
            if h <= now_h && now_h.saturating_sub(h) < 24 && b > 0 {
                let slot = (h % 24) as usize;
                if st.buckets[slot].hour_epoch == h {
                    st.buckets[slot].bytes = st.buckets[slot].bytes.saturating_add(b);
                } else if h > st.buckets[slot].hour_epoch {
                    st.buckets[slot] = HourlyBucket {
                        hour_epoch: h,
                        bytes: b,
                    };
                }
            }
        }
        st
    }

    fn used_24h(&self, now_h: u64) -> u64 {
        let mut sum = 0u64;
        for b in &self.buckets {
            if b.bytes > 0 && b.hour_epoch <= now_h && now_h.saturating_sub(b.hour_epoch) < 24 {
                sum = sum.saturating_add(b.bytes);
            }
        }
        sum
    }

    fn record_at(&mut self, now_h: u64, bytes: u64) -> u64 {
        if bytes > 0 {
            let slot = (now_h % 24) as usize;
            if self.buckets[slot].hour_epoch == now_h {
                self.buckets[slot].bytes = self.buckets[slot].bytes.saturating_add(bytes);
            } else {
                self.buckets[slot] = HourlyBucket {
                    hour_epoch: now_h,
                    bytes,
                };
            }
            self.unsaved_bytes = self.unsaved_bytes.saturating_add(bytes);
            self.dirty = true;
        }
        self.used_24h(now_h)
    }

    fn flush_ledger(&mut self, dir: &Path) {
        if !self.dirty {
            return;
        }
        let now_h = Self::current_hour();
        let mut out = String::with_capacity(512);
        for b in &self.buckets {
            if b.bytes > 0 && b.hour_epoch <= now_h && now_h.saturating_sub(b.hour_epoch) < 24 {
                use std::fmt::Write as _;
                let _ = writeln!(&mut out, "{} {}", b.hour_epoch, b.bytes);
            }
        }
        let ledger_path = dir.join(LEDGER_FILE_NAME);
        let tmp_path = dir.join(format!("{LEDGER_FILE_NAME}.tmp"));
        if fs::write(&tmp_path, out.as_bytes()).is_ok()
            && fs::rename(&tmp_path, &ledger_path).is_ok()
        {
            self.unsaved_bytes = 0;
            self.dirty = false;
        } else {
            let _ = fs::remove_file(&tmp_path);
        }
    }
}

enum RamPayload {
    Snapshot(StateSnapshot),
    Cow(Arc<SharedPrefixMetalKv>),
}

impl RamPayload {
    fn cpu_bytes(&self) -> usize {
        match self {
            Self::Snapshot(s) => s.approx_memory_bytes(),
            Self::Cow(c) => c.cpu_bytes(),
        }
    }

    fn logical_bytes(&self) -> usize {
        match self {
            Self::Snapshot(s) => s.approx_memory_bytes(),
            Self::Cow(c) => c.approx_total_bytes(),
        }
    }

    fn to_state_snapshot(&self) -> Result<StateSnapshot> {
        match self {
            Self::Snapshot(s) => Ok(s.clone()),
            Self::Cow(c) => c.to_state_snapshot(),
        }
    }
}

struct RamCacheEntry {
    scope_seed: [u8; 32],
    prefix_ids: Vec<u32>,
    payload: RamPayload,
    /// Bytes charged directly to `MemoryAccount::PrefixRam` (excludes `SharedMetalDsaPages`,
    /// which self-account in `MemoryAccount::State` via `Drop`).
    cpu_bytes: usize,
    /// Logical RAM footprint (CPU + GPU pages) bounded by `PrefixRamState::max_ram_bytes`.
    bytes: usize,
    last_tick: u64,
    hits: u64,
    persisted_to_disk: bool,
}

struct CowLiveEntry {
    scope_seed: [u8; 32],
    prefix_ids: Vec<u32>,
    cow: Weak<SharedPrefixMetalKv>,
}

struct PrefixRamState {
    ram: HashMap<[u8; 32], RamCacheEntry>,
    ram_bytes: usize,
    ram_cpu_charged: usize,
    max_ram_bytes: usize,
    access_tick: u64,
}

/// Thread-safe handle to live SSD write & prefix-cache telemetry, shareable with `EngineHandle`.
pub struct StorageTelemetry {
    disk_enabled: bool,
    disk_encrypted: bool,
    encryption_mode: Option<String>,
    write_policy: PrefixCacheWritePolicy,
    ram_cap_bytes: usize,
    disk_quota_bytes: u64,
    /// `None` = unlimited.
    disk_write_budget_24h: Option<u64>,
    min_free_disk_bytes: u64,
    ttl_days: u64,
    disk_writes_session_bytes: AtomicU64,
    disk_writes_skipped_budget: AtomicU64,
    disk_writes_skipped_policy: AtomicU64,
    disk_tokens_reused: AtomicU64,
    ram_tokens_reused: AtomicU64,
    budget: Mutex<WriteBudgetState>,
    ram: Weak<Mutex<PrefixRamState>>,
}

impl StorageTelemetry {
    pub fn snapshot(&self) -> StorageStats {
        let now_h = WriteBudgetState::current_hour();
        let disk_writes_24h_bytes = self.budget.lock().map(|b| b.used_24h(now_h)).unwrap_or(0);
        let (ram_cache_bytes, ram_cache_entries) = self
            .ram
            .upgrade()
            .and_then(|r| r.lock().ok().map(|g| (g.ram_bytes, g.ram.len())))
            .unwrap_or((0, 0));
        let disk_writes_session_bytes = self.disk_writes_session_bytes.load(Ordering::Relaxed);
        let kv_spill_writes_session_bytes = total_kv_spill_write_bytes();
        StorageStats {
            disk_cache_enabled: self.disk_enabled,
            disk_cache_encrypted: self.disk_encrypted,
            kv_spill_encrypted: kv_spill_encryption_enabled(),
            encryption_mode: self.encryption_mode.clone(),
            write_policy: self.write_policy,
            ram_cache_cap_bytes: self.ram_cap_bytes,
            ram_cache_bytes,
            ram_cache_entries,
            disk_quota_bytes: self.disk_quota_bytes,
            disk_write_budget_24h_bytes: self.disk_write_budget_24h,
            disk_writes_24h_bytes,
            disk_writes_session_bytes,
            kv_spill_writes_session_bytes,
            total_ssd_writes_session_bytes: disk_writes_session_bytes
                .saturating_add(kv_spill_writes_session_bytes),
            disk_writes_skipped_budget: self.disk_writes_skipped_budget.load(Ordering::Relaxed),
            disk_writes_skipped_policy: self.disk_writes_skipped_policy.load(Ordering::Relaxed),
            disk_tokens_reused: self.disk_tokens_reused.load(Ordering::Relaxed),
            ram_tokens_reused: self.ram_tokens_reused.load(Ordering::Relaxed),
            ttl_days: self.ttl_days,
        }
    }

    pub fn disk_writes_session_bytes(&self) -> u64 {
        self.disk_writes_session_bytes.load(Ordering::Relaxed)
    }

    fn can_write(&self, dir: &Path, estimated_bytes: u64) -> bool {
        if !self.disk_enabled {
            return false;
        }
        let Ok(mut b) = self.budget.lock() else {
            return false;
        };
        if let Some(cap) = self.disk_write_budget_24h {
            if cap == 0 {
                return false;
            }
            let used = b.used_24h(WriteBudgetState::current_hour());
            if used.saturating_add(estimated_bytes) > cap {
                return false;
            }
        }
        if self.min_free_disk_bytes > 0 {
            let now = Instant::now();
            let free_ok = match b.last_free_check {
                Some((ts, ok)) if now.duration_since(ts) < FREE_SPACE_PROBE_INTERVAL => ok,
                _ => {
                    let ok = crate::weights::detect_volume_space(dir)
                        .map(|(_, avail)| avail >= self.min_free_disk_bytes)
                        .unwrap_or(true);
                    b.last_free_check = Some((now, ok));
                    ok
                }
            };
            if !free_ok {
                return false;
            }
        }
        true
    }

    fn record_write(&self, dir: &Path, bytes: u64) {
        if bytes == 0 {
            return;
        }
        self.disk_writes_session_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        if let Ok(mut b) = self.budget.lock() {
            b.record_at(WriteBudgetState::current_hour(), bytes);
            if b.unsaved_bytes >= LEDGER_FLUSH_THRESHOLD_BYTES {
                b.flush_ledger(dir);
            }
        }
    }

    fn flush_ledger(&self, dir: &Path) {
        if let Ok(mut b) = self.budget.lock() {
            b.flush_ledger(dir);
        }
    }
}

struct CountingWriter<W: Write> {
    inner: W,
    written: u64,
}

impl<W: Write> CountingWriter<W> {
    fn new(inner: W) -> Self {
        Self { inner, written: 0 }
    }
}

impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.written = self.written.saturating_add(n as u64);
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn create_cache_file(path: &Path, private: bool) -> io::Result<File> {
    #[cfg(unix)]
    if private {
        use std::os::unix::fs::OpenOptionsExt;
        return fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path);
    }
    #[cfg(not(unix))]
    let _ = private;
    File::create(path)
}

/// Stage 2 + Experiment 9 + Experiment 14: HiState v3 BLAKE3 Paged Radix SSD Prefix Cache.
/// - Exact full-prefix snapshots (`MISTHS02`) with zero-copy `mmap` hydration
/// - 1,024-token hash-chained **Paged Radix SSD pages** (`MISTPGK3` SplitZip KV + `MISTPGG3`
///   Hybrid GDP boundary snapshots) enabling **instant partial-prefix reuse** on branching prompts
/// - Optional **AEAD SSD encryption (`MISTENC1`, `XChaCha20-Poly1305`)** with key-isolated
///   filenames, `0600` file permissions, AAD file-swap protection, and ephemeral shutdown cleanup
/// - **Bounded RAM LRU (`DEFAULT_MAX_RAM_BYTES = 256 MiB`)** with RAM-first write-back / selective
///   write policies, rolling 24h SSD write budgets, free-space-aware disk quotas, and TTL expiry.
pub struct HiStatePrefixCache {
    ram: Arc<Mutex<PrefixRamState>>,
    /// Live weak registry of active CoW prefix slabs across concurrent sessions (allows zero-copy
    /// prefix sharing even for > 256 MiB prompts while auto-freeing once the last session ends).
    cow_live: Mutex<HashMap<[u8; 32], CowLiveEntry>>,
    disk_dir: Option<PathBuf>,
    model_fingerprint: [u8; 32],
    disk_quota_bytes: u64,
    write_policy: PrefixCacheWritePolicy,
    ttl_days: u64,
    cipher: Option<Arc<PrefixCacheCipher>>,
    ephemeral_files: Mutex<Vec<PathBuf>>,
    seen_radix_keys: Mutex<HashMap<[u8; 32], u64>>,
    telemetry: Arc<StorageTelemetry>,
}

impl Drop for HiStatePrefixCache {
    fn drop(&mut self) {
        let is_ephemeral = self.cipher.as_ref().is_some_and(|c| c.is_ephemeral());
        // Under WriteBack / Selective, flush any reused (`hits >= 1`) RAM entries that were not
        // yet written to disk so hot conversations survive clean server restarts without writing
        // one-off prompts to SSD. Skip write-back when using an ephemeral key since the key is
        // about to be destroyed.
        let mut to_flush: Vec<([u8; 32], Vec<u32>, RamPayload)> = Vec::new();
        if let Ok(mut g) = self.ram.lock() {
            if self.disk_dir.is_some() && !is_ephemeral {
                for (key, entry) in g.ram.drain() {
                    if !entry.persisted_to_disk && entry.hits >= 1 {
                        to_flush.push((key, entry.prefix_ids, entry.payload));
                    }
                }
            } else {
                g.ram.clear();
            }
            let bytes = g.ram_cpu_charged as u64;
            if bytes > 0 {
                memory::release_global(MemoryAccount::PrefixRam, bytes);
            }
            g.ram_bytes = 0;
            g.ram_cpu_charged = 0;
        }
        if let Some(ref dir) = self.disk_dir {
            if is_ephemeral {
                if let Ok(mut paths) = self.ephemeral_files.lock() {
                    for p in paths.drain(..) {
                        let _ = fs::remove_file(&p);
                    }
                }
            } else {
                for (key, ids, payload) in to_flush {
                    if let Ok(snap) = payload.to_state_snapshot() {
                        let _ = self.write_exact_snapshot_to_disk(dir, &key, &ids, &snap);
                    }
                }
            }
            self.telemetry.flush_ledger(dir);
        }
    }
}

impl StateSnapshot {
    pub fn approx_memory_bytes(&self) -> usize {
        let gdp_b: usize = self.gdp.iter().map(|g| g.memory_bytes()).sum();
        let dsa_b: usize = self.dsa.iter().map(|d| d.memory_bytes()).sum();
        gdp_b + dsa_b + self.mtp_dsa.memory_bytes() + self.last_hidden_pre_norm.len() * 4
    }
}

impl HiStatePrefixCache {
    pub const RADIX_PAGE_TOKENS: usize = 1024;
    pub const DEFAULT_MAX_RAM_BYTES: usize = 256 * 1024 * 1024;

    pub fn new(disk_dir: Option<PathBuf>) -> Self {
        Self::with_max_ram_bytes(disk_dir, Self::DEFAULT_MAX_RAM_BYTES)
    }

    pub fn with_max_ram_bytes(disk_dir: Option<PathBuf>, max_ram_bytes: usize) -> Self {
        Self::with_config(
            disk_dir,
            max_ram_bytes,
            [0u8; 32],
            PrefixCacheDiskConfig::default(),
        )
    }

    pub fn with_model_fingerprint(
        disk_dir: Option<PathBuf>,
        max_ram_bytes: usize,
        model_fingerprint: [u8; 32],
    ) -> Self {
        let cfg =
            PrefixCacheDiskConfig::from_env_and_overrides(None, None, None).unwrap_or_default();
        Self::with_config(disk_dir, max_ram_bytes, model_fingerprint, cfg)
    }

    /// Construct a `HiStatePrefixCache` with explicit disk quota, rolling 24-hour SSD write
    /// budget, write policy, and TTL configuration.
    pub fn with_config(
        disk_dir: Option<PathBuf>,
        max_ram_bytes: usize,
        model_fingerprint: [u8; 32],
        disk_cfg: PrefixCacheDiskConfig,
    ) -> Self {
        let explicit_zero_disk =
            disk_cfg.max_disk_bytes == Some(0) || disk_cfg.max_disk_writes_24h == Some(0);
        let active_dir = if explicit_zero_disk { None } else { disk_dir };

        let (disk_quota_bytes, disk_write_budget_24h, budget_state) =
            if let Some(ref dir) = active_dir {
                let _ = fs::create_dir_all(dir);
                let vol = crate::weights::detect_volume_space(dir);
                let quota = disk_cfg
                    .max_disk_bytes
                    .unwrap_or_else(|| auto_disk_quota_bytes(vol.map(|(_, avail)| avail)));
                let budget_cap = match disk_cfg.max_disk_writes_24h {
                    Some(u64::MAX) => None,
                    Some(cap) => Some(cap),
                    None => Some(auto_disk_write_budget_24h(vol.map(|(total, _)| total))),
                };
                let ledger = WriteBudgetState::load_from(&dir.join(LEDGER_FILE_NAME));
                (quota, budget_cap, ledger)
            } else {
                (0, Some(0), WriteBudgetState::new())
            };

        let ram = Arc::new(Mutex::new(PrefixRamState {
            ram: HashMap::new(),
            ram_bytes: 0,
            ram_cpu_charged: 0,
            max_ram_bytes,
            access_tick: 0,
        }));
        if let Some(mgr) = memory::global() {
            let weak: Weak<Mutex<PrefixRamState>> = Arc::downgrade(&ram);
            mgr.register_reclaimer(MemoryAccount::PrefixRam, move |need| {
                let Some(ram) = weak.upgrade() else {
                    return 0;
                };
                let Ok(mut g) = ram.lock() else {
                    return 0;
                };
                let mut freed = 0u64;
                while freed < need {
                    let victim = g
                        .ram
                        .iter()
                        .min_by_key(|(_, e)| e.last_tick)
                        .map(|(k, _)| *k);
                    let Some(key) = victim else {
                        break;
                    };
                    if let Some(entry) = g.ram.remove(&key) {
                        g.ram_bytes = g.ram_bytes.saturating_sub(entry.bytes);
                        g.ram_cpu_charged = g.ram_cpu_charged.saturating_sub(entry.cpu_bytes);
                        freed = freed.saturating_add(entry.cpu_bytes as u64);
                    } else {
                        break;
                    }
                }
                freed
            });
        }

        let active_cipher = if active_dir.is_some() {
            disk_cfg.cipher
        } else {
            None
        };
        let disk_encrypted = active_cipher.is_some();
        let encryption_mode = active_cipher.as_ref().map(|c| c.mode_label().to_string());

        let telemetry = Arc::new(StorageTelemetry {
            disk_enabled: active_dir.is_some(),
            disk_encrypted,
            encryption_mode,
            write_policy: disk_cfg.write_policy,
            ram_cap_bytes: max_ram_bytes,
            disk_quota_bytes,
            disk_write_budget_24h,
            min_free_disk_bytes: disk_cfg.min_free_disk_bytes,
            ttl_days: disk_cfg.ttl_days,
            disk_writes_session_bytes: AtomicU64::new(0),
            disk_writes_skipped_budget: AtomicU64::new(0),
            disk_writes_skipped_policy: AtomicU64::new(0),
            disk_tokens_reused: AtomicU64::new(0),
            ram_tokens_reused: AtomicU64::new(0),
            budget: Mutex::new(budget_state),
            ram: Arc::downgrade(&ram),
        });

        let cache = Self {
            ram,
            cow_live: Mutex::new(HashMap::new()),
            disk_dir: active_dir,
            model_fingerprint,
            disk_quota_bytes,
            write_policy: disk_cfg.write_policy,
            ttl_days: disk_cfg.ttl_days,
            cipher: active_cipher,
            ephemeral_files: Mutex::new(Vec::new()),
            seen_radix_keys: Mutex::new(HashMap::new()),
            telemetry,
        };
        if let Some(ref dir) = cache.disk_dir {
            cache.startup_hygiene(dir);
        }
        cache
    }

    pub fn telemetry(&self) -> Arc<StorageTelemetry> {
        Arc::clone(&self.telemetry)
    }

    pub fn storage_stats(&self) -> StorageStats {
        self.telemetry.snapshot()
    }

    pub fn disk_writes_session_bytes(&self) -> u64 {
        self.telemetry.disk_writes_session_bytes()
    }

    pub fn model_fingerprint(&self) -> &[u8; 32] {
        &self.model_fingerprint
    }

    pub fn is_encrypted(&self) -> bool {
        self.cipher.is_some()
    }

    /// Derive the effective cache scope seed for a request with optional LoRA adapter fingerprint
    /// and optional SSD encryption key salt.
    /// Returns `self.model_fingerprint` unchanged when both `adapter_fp` and encryption are `None`
    /// (100% compatible with existing unencrypted base-model cache files).
    pub fn scoped_fingerprint(&self, adapter_fp: Option<&[u8; 32]>) -> [u8; 32] {
        let base_or_lora = match adapter_fp {
            None => self.model_fingerprint,
            Some(afp) => {
                let mut buf = [0u8; 16 + 32 + 32];
                buf[..16].copy_from_slice(b"MIST_LORA_FP_V1\0");
                buf[16..48].copy_from_slice(&self.model_fingerprint);
                buf[48..80].copy_from_slice(afp);
                blake3_hash(&buf)
            }
        };
        let Some(ref cipher) = self.cipher else {
            return base_or_lora;
        };
        let mut buf = [0u8; 16 + 32 + 32];
        buf[..16].copy_from_slice(b"MIST_ENC_FP_V1\0\0");
        buf[16..48].copy_from_slice(&base_or_lora);
        buf[48..80].copy_from_slice(cipher.scope_salt());
        blake3_hash(&buf)
    }

    /// Compute a stable 256-bit BLAKE3 spot fingerprint for a checkpoint (`params.json` contents,
    /// `tekken.json` length, and sorted `*.safetensors` names/lengths for Safetensors; or sorted
    /// shard names, lengths, and head/middle/tail 64 KiB samples for GGUF) to isolate different
    /// models, quant recipes, and fine-tunes sharing `~/.cache/mist/prefix-cache`.
    pub fn compute_model_fingerprint(model_dir: &Path) -> [u8; 32] {
        if crate::weights::is_gguf_path(model_dir) {
            let mut buf = Vec::with_capacity(4096);
            buf.extend_from_slice(b"MIST_GGUF_FP_V1\0");
            let shards = crate::weights::discover_gguf_shards(model_dir)
                .unwrap_or_else(|_| vec![model_dir.to_path_buf()]);
            buf.extend_from_slice(&(shards.len() as u64).to_le_bytes());
            let mut sample = vec![0u8; 64 * 1024];
            for sp in shards {
                let name = sp.file_name().and_then(|n| n.to_str()).unwrap_or("");
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                if let Ok(mut f) = fs::File::open(&sp) {
                    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
                    buf.extend_from_slice(&len.to_le_bytes());
                    let _ = crate::weights::feed_shard_spot_samples(
                        &mut f,
                        len,
                        &mut sample,
                        |chunk| buf.extend_from_slice(chunk),
                    );
                }
            }
            return blake3_hash(&buf);
        }

        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(b"MIST_MODEL_FP_V1\0");
        if let Ok(params_bytes) = fs::read(model_dir.join("params.json")) {
            buf.extend_from_slice(&(params_bytes.len() as u64).to_le_bytes());
            buf.extend_from_slice(&params_bytes);
        }
        if let Ok(md) = fs::metadata(model_dir.join("tekken.json")) {
            buf.extend_from_slice(&md.len().to_le_bytes());
        }
        if let Ok(rd) = fs::read_dir(model_dir) {
            let mut shards: Vec<(String, u64)> = Vec::new();
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    if let (Some(name), Ok(md)) =
                        (p.file_name().and_then(|n| n.to_str()), ent.metadata())
                    {
                        shards.push((name.to_string(), md.len()));
                    }
                }
            }
            shards.sort();
            buf.extend_from_slice(&(shards.len() as u64).to_le_bytes());
            for (name, len) in shards {
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                buf.extend_from_slice(&len.to_le_bytes());
            }
        }
        blake3_hash(&buf)
    }

    /// True when 1,024-token radix pages can be persisted to disk (requires 1,024-token
    /// prefill chunk boundaries so each page boundary emits an exact snapshot).
    pub fn has_disk_cache(&self) -> bool {
        self.disk_dir.is_some()
    }

    #[allow(dead_code)]
    pub fn ram_resident_bytes(&self) -> usize {
        self.ram.lock().map(|g| g.ram_bytes).unwrap_or(0)
    }

    #[allow(dead_code)]
    pub fn ram_entry_count(&self) -> usize {
        self.ram.lock().map(|g| g.ram.len()).unwrap_or(0)
    }

    pub fn hash_tokens_blake3(tokens: &[u32]) -> [u8; 32] {
        let bytes =
            unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, tokens.len() * 4) };
        blake3_hash(bytes)
    }

    pub fn hash_tokens_with_seed(seed: &[u8; 32], tokens: &[u32]) -> [u8; 32] {
        if *seed == [0u8; 32] {
            return Self::hash_tokens_blake3(tokens);
        }
        let mut buf = Vec::with_capacity(32 + tokens.len() * 4);
        buf.extend_from_slice(seed);
        for &t in tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        blake3_hash(&buf)
    }

    /// Hash-chain page `p`: `BLAKE3(prev_key || page_tokens_le)` (exact Radix Tree chain!).
    pub fn chain_page_key(prev: &[u8; 32], page_tokens: &[u32]) -> Result<[u8; 32]> {
        let mut buf =
            memory::try_vec_with_capacity(32 + page_tokens.len() * 4, "radix page key bytes")?;
        buf.extend_from_slice(prev);
        for &t in page_tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        Ok(blake3_hash(&buf))
    }

    fn legacy_hash_tokens(tokens: &[u32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &t in tokens {
            h ^= t as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Record a radix page key observation and return whether the active write policy allows
    /// persisting it to SSD (`Selective` requires `seen >= 2`).
    fn should_persist_radix_key(&self, key: &[u8; 32]) -> bool {
        if self.write_policy != PrefixCacheWritePolicy::Selective {
            return true;
        }
        let Ok(mut seen) = self.seen_radix_keys.lock() else {
            return false;
        };
        if seen.len() >= MAX_SEEN_RADIX_KEYS && !seen.contains_key(key) {
            // Simple bounded clear to avoid unbounded growth in long-running servers.
            seen.clear();
        }
        let count = seen.entry(*key).or_insert(0);
        *count = count.saturating_add(1);
        *count >= 2
    }

    fn estimate_radix_kv_page_bytes(state: &ModelState, end_tok: usize) -> u64 {
        let pt = Self::RADIX_PAGE_TOKENS as u64;
        if let Some(ref m) = state.metal {
            let layers = m.dsa.len() as u64 + u64::from(m.mtp_dsa.len >= end_tok);
            // ~85% SplitZip F32: 2.5 KiB/tok/layer raw -> ~2.18 KiB/tok/layer
            layers * pt * (256 * 2 + 128) * 4 * 85 / 100
        } else {
            let per_tok: u64 = state
                .dsa
                .iter()
                .map(|d| ((2 * d.head_dim + d.idx_head_dim) * 4) as u64)
                .sum();
            let mtp_tok = if state.mtp_dsa.len >= end_tok {
                ((2 * state.mtp_dsa.head_dim + state.mtp_dsa.idx_head_dim) * 4) as u64
            } else {
                0
            };
            (per_tok + mtp_tok) * pt * 85 / 100
        }
    }

    fn estimate_radix_gdp_bytes(state: &ModelState) -> u64 {
        let raw: u64 = if let Some(ref m) = state.metal {
            m.gdp
                .iter()
                .map(|g| {
                    (g.q_conv.byte_len()
                        + g.k_conv.byte_len()
                        + g.v_conv.byte_len()
                        + g.ssm.byte_len()) as u64
                })
                .sum()
        } else {
            state.gdp.iter().map(|g| g.memory_bytes() as u64).sum()
        };
        raw * 85 / 100
    }

    fn track_ephemeral_file(&self, path: &Path) {
        if self.cipher.as_ref().is_some_and(|c| c.is_ephemeral()) {
            if let Ok(mut paths) = self.ephemeral_files.lock() {
                paths.push(path.to_path_buf());
            }
        }
    }

    fn write_payload_atomic<F>(
        &self,
        path: &Path,
        kind: EncryptedPayloadKind,
        key: &[u8; 32],
        write_plain: F,
    ) -> Result<u64>
    where
        F: FnOnce(&mut dyn Write) -> Result<()>,
    {
        let tmp = path.with_extension("tmp");
        let bytes_written = if let Some(ref cipher) = self.cipher {
            let mut plain = Vec::new();
            write_plain(&mut plain)?;
            let sealed = cipher.seal(kind, key, &plain)?;
            zeroize_bytes(&mut plain);
            let write_res = (|| -> Result<u64> {
                let mut f = create_cache_file(&tmp, true)?;
                f.write_all(&sealed)?;
                f.flush()?;
                Ok(sealed.len() as u64)
            })();
            match write_res {
                Ok(n) => n,
                Err(e) => {
                    let _ = fs::remove_file(&tmp);
                    return Err(e);
                }
            }
        } else {
            let write_res = (|| -> Result<u64> {
                let f = create_cache_file(&tmp, false)?;
                let mut w = CountingWriter::new(BufWriter::with_capacity(1024 * 1024, f));
                write_plain(&mut w)?;
                w.flush()?;
                Ok(w.written)
            })();
            match write_res {
                Ok(n) => n,
                Err(e) => {
                    let _ = fs::remove_file(&tmp);
                    return Err(e);
                }
            }
        };
        if let Err(e) = fs::rename(&tmp, path) {
            let _ = fs::remove_file(&tmp);
            return Err(e.into());
        }
        self.track_ephemeral_file(path);
        Ok(bytes_written)
    }

    fn write_radix_kv_page(
        &self,
        dir: &Path,
        key: &[u8; 32],
        start_tok: usize,
        state: &ModelState,
    ) -> Result<bool> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let end_tok = start_tok + pt;
        let tag = hex16(key);
        let kv_path = dir.join(format!("page_{tag}_kv.bin"));
        if kv_path.exists() {
            return Ok(true);
        }
        let enc_extra = if self.cipher.is_some() {
            OVERHEAD_LEN as u64
        } else {
            0
        };
        let est = Self::estimate_radix_kv_page_bytes(state, end_tok).saturating_add(enc_extra);
        if !self.telemetry.can_write(dir, est) {
            self.telemetry
                .disk_writes_skipped_budget
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }

        // Stream ONLY this page's 1,024 tokens of DSA KV + mtp_dsa KV via SplitZip F32!
        let bytes_written =
            self.write_payload_atomic(&kv_path, EncryptedPayloadKind::RadixKvPage, key, |w| {
                w.write_all(b"MISTPGK3")?;
                w.write_all(key)?;
                w.write_all(&(pt as u32).to_le_bytes())?;
                if let Some(ref m) = state.metal {
                    w.write_all(&(m.dsa.len() as u32).to_le_bytes())?;
                    let mut k_tmp = memory::try_vec(pt * 256, 0.0f32, "radix page K temp")?;
                    let mut v_tmp = memory::try_vec(pt * 256, 0.0f32, "radix page V temp")?;
                    let mut ik_tmp = memory::try_vec(pt * 128, 0.0f32, "radix page idx K temp")?;
                    for md in &m.dsa {
                        md.copy_range_to_cpu(start_tok, pt, &mut k_tmp, &mut v_tmp, &mut ik_tmp);
                        write_blob(w, &splitzip_f32_compress(&k_tmp)?)?;
                        write_blob(w, &splitzip_f32_compress(&v_tmp)?)?;
                        write_blob(w, &splitzip_f32_compress(&ik_tmp)?)?;
                    }
                    let has_mtp = m.mtp_dsa.len >= end_tok;
                    w.write_all(&[if has_mtp { 1 } else { 0 }])?;
                    if has_mtp {
                        m.mtp_dsa.copy_range_to_cpu(
                            start_tok,
                            pt,
                            &mut k_tmp,
                            &mut v_tmp,
                            &mut ik_tmp,
                        );
                        write_blob(w, &splitzip_f32_compress(&k_tmp)?)?;
                        write_blob(w, &splitzip_f32_compress(&v_tmp)?)?;
                        write_blob(w, &splitzip_f32_compress(&ik_tmp)?)?;
                    }
                } else {
                    w.write_all(&(state.dsa.len() as u32).to_le_bytes())?;
                    for cd in &state.dsa {
                        let k_sl = &cd.k_cache[start_tok * cd.head_dim..end_tok * cd.head_dim];
                        let v_sl = &cd.v_cache[start_tok * cd.head_dim..end_tok * cd.head_dim];
                        let ik_sl =
                            &cd.idx_k_cache[start_tok * cd.idx_head_dim..end_tok * cd.idx_head_dim];
                        write_blob(w, &splitzip_f32_compress(k_sl)?)?;
                        write_blob(w, &splitzip_f32_compress(v_sl)?)?;
                        write_blob(w, &splitzip_f32_compress(ik_sl)?)?;
                    }
                    let has_mtp = state.mtp_dsa.len >= end_tok;
                    w.write_all(&[if has_mtp { 1 } else { 0 }])?;
                    if has_mtp {
                        let cd = &state.mtp_dsa;
                        let k_sl = &cd.k_cache[start_tok * cd.head_dim..end_tok * cd.head_dim];
                        let v_sl = &cd.v_cache[start_tok * cd.head_dim..end_tok * cd.head_dim];
                        let ik_sl =
                            &cd.idx_k_cache[start_tok * cd.idx_head_dim..end_tok * cd.idx_head_dim];
                        write_blob(w, &splitzip_f32_compress(k_sl)?)?;
                        write_blob(w, &splitzip_f32_compress(v_sl)?)?;
                        write_blob(w, &splitzip_f32_compress(ik_sl)?)?;
                    }
                }
                Ok(())
            })?;
        self.telemetry.record_write(dir, bytes_written);
        Ok(true)
    }

    /// Save one 1,024-token BLAKE3-chained Radix Page (`page_<hash>_kv.bin` SplitZip F32 KV
    /// and `page_<hash>_gdp.bin` Hybrid GDP boundary snapshot) directly from `state`.
    /// Called at every 1,024-token prefill chunk boundary so branching prompts reuse all matching
    /// pages. If any earlier page in the chain is missing its KV file on disk (e.g. restored from
    /// an exact snapshot or skipped under transient pressure), backfills its KV directly from
    /// `state` so the full chain up to `prefix_so_far.len()` remains restorable.
    pub fn save_radix_page(
        &self,
        prefix_so_far: &[u32],
        prev_key: &[u8; 32],
        state: &ModelState,
    ) -> Result<[u8; 32]> {
        self.save_radix_page_scoped(prefix_so_far, prev_key, state, None)
    }

    pub fn save_radix_page_scoped(
        &self,
        prefix_so_far: &[u32],
        prev_key: &[u8; 32],
        state: &ModelState,
        adapter_fp: Option<&[u8; 32]>,
    ) -> Result<[u8; 32]> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let end_tok = prefix_so_far.len();
        let start_tok = end_tok - pt;
        let page_tokens = &prefix_so_far[start_tok..end_tok];
        let key = Self::chain_page_key(prev_key, page_tokens)?;
        let Some(ref dir) = self.disk_dir else {
            return Ok(key);
        };
        let tag = hex16(&key);
        let kv_path = dir.join(format!("page_{tag}_kv.bin"));
        let gdp_path = dir.join(format!("page_{tag}_gdp.bin"));
        let prior_missing = start_tok > 0
            && !dir
                .join(format!("page_{}_kv.bin", hex16(prev_key)))
                .exists();
        if kv_path.exists() && gdp_path.exists() && !prior_missing {
            return Ok(key);
        }
        if !self.should_persist_radix_key(&key) {
            self.telemetry
                .disk_writes_skipped_policy
                .fetch_add(1, Ordering::Relaxed);
            return Ok(key);
        }

        // Reserve transient budget for the bounded per-page staging buffers before allocating.
        // Each layer is compressed and streamed to disk one at a time (no giant in-RAM page Vec).
        let scratch_bytes = (pt * (256 * 2 + 128) * 8 + 4 * 1024 * 1024) as u64;
        let _transient = memory::reserve_transient(scratch_bytes, "radix page save")?;

        // Backfill any missing earlier KV pages from `state` so the chain is contiguous on disk.
        let mut chain_ok = true;
        if prior_missing {
            let mut chain = self.scoped_fingerprint(adapter_fp);
            for p in 0..(start_tok / pt) {
                chain = Self::chain_page_key(&chain, &prefix_so_far[p * pt..(p + 1) * pt])?;
                if !self.write_radix_kv_page(dir, &chain, p * pt, state)? {
                    chain_ok = false;
                    break;
                }
            }
        }

        if chain_ok && self.write_radix_kv_page(dir, &key, start_tok, state)? {
            let _ = self.write_radix_gdp_checkpoint(dir, &key, end_tok, state)?;
        }
        self.prune_disk_cache_if_needed(dir);
        Ok(key)
    }

    fn write_radix_gdp_checkpoint(
        &self,
        dir: &Path,
        key: &[u8; 32],
        end_tok: usize,
        state: &ModelState,
    ) -> Result<bool> {
        let tag = hex16(key);
        let gdp_path = dir.join(format!("page_{tag}_gdp.bin"));
        if gdp_path.exists() {
            return Ok(true);
        }
        let enc_extra = if self.cipher.is_some() {
            OVERHEAD_LEN as u64
        } else {
            0
        };
        let est = Self::estimate_radix_gdp_bytes(state).saturating_add(enc_extra);
        if !self.telemetry.can_write(dir, est) {
            self.telemetry
                .disk_writes_skipped_budget
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let bytes_written = self.write_payload_atomic(
            &gdp_path,
            EncryptedPayloadKind::RadixGdpBoundary,
            key,
            |w| {
                w.write_all(b"MISTPGG3")?;
                w.write_all(key)?;
                w.write_all(&(end_tok as u64).to_le_bytes())?;
                if let Some(ref m) = state.metal {
                    w.write_all(&(m.gdp.len() as u32).to_le_bytes())?;
                    for mg in &m.gdp {
                        w.write_all(&mg.q_head.to_le_bytes())?;
                        w.write_all(&mg.k_head.to_le_bytes())?;
                        w.write_all(&mg.v_head.to_le_bytes())?;
                        write_blob(w, &splitzip_f32_compress(mg.q_conv.as_f32())?)?;
                        write_blob(w, &splitzip_f32_compress(mg.k_conv.as_f32())?)?;
                        write_blob(w, &splitzip_f32_compress(mg.v_conv.as_f32())?)?;
                        write_blob(w, &splitzip_f32_compress(mg.ssm.as_f32())?)?;
                    }
                } else {
                    w.write_all(&(state.gdp.len() as u32).to_le_bytes())?;
                    for cg in &state.gdp {
                        w.write_all(&(cg.q_head as u32).to_le_bytes())?;
                        w.write_all(&(cg.k_head as u32).to_le_bytes())?;
                        w.write_all(&(cg.v_head as u32).to_le_bytes())?;
                        write_blob(w, &splitzip_f32_compress(&cg.q_conv)?)?;
                        write_blob(w, &splitzip_f32_compress(&cg.k_conv)?)?;
                        write_blob(w, &splitzip_f32_compress(&cg.v_conv)?)?;
                        write_blob(w, &splitzip_f32_compress(&cg.ssm)?)?;
                    }
                }
                write_blob(
                    w,
                    &splitzip_f32_compress(&state.scratch.last_hidden_pre_norm)?,
                )?;
                Ok(())
            },
        )?;
        self.telemetry.record_write(dir, bytes_written);
        Ok(true)
    }

    /// Exp 27: Emit all completed 1,024-token `_kv.bin` radix pages across `[prev_pos .. end_tok)`
    /// after a balanced 4K-8K prefill chunk, plus a strided `_gdp.bin` checkpoint at `end_tok`
    /// (every chunk `<= 64K`, whenever crossing a `16K` boundary beyond `64K`, or whenever
    /// `force_gdp` is true) provided `state.pos == end_tok`.
    pub fn save_radix_chunk_range(
        &self,
        prefix_so_far: &[u32],
        prev_pos: usize,
        prev_key: &[u8; 32],
        state: &ModelState,
        force_gdp: bool,
    ) -> Result<[u8; 32]> {
        self.save_radix_chunk_range_scoped(
            prefix_so_far,
            prev_pos,
            prev_key,
            state,
            force_gdp,
            None,
        )
    }

    pub fn save_radix_chunk_range_scoped(
        &self,
        prefix_so_far: &[u32],
        prev_pos: usize,
        prev_key: &[u8; 32],
        state: &ModelState,
        force_gdp: bool,
        adapter_fp: Option<&[u8; 32]>,
    ) -> Result<[u8; 32]> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let end_tok = prefix_so_far.len();
        debug_assert!(end_tok.is_multiple_of(pt) && prev_pos.is_multiple_of(pt));
        if end_tok <= prev_pos {
            return Ok(*prev_key);
        }
        let Some(ref dir) = self.disk_dir else {
            let mut key = *prev_key;
            for s in (prev_pos..end_tok).step_by(pt) {
                key = Self::chain_page_key(&key, &prefix_so_far[s..s + pt])?;
            }
            return Ok(key);
        };

        // Always compute the exact BLAKE3 chain keys for this range up front so callers keep a
        // consistent chain even when policy/budget skips writing some or all pages.
        let mut range_pages: Vec<(usize, [u8; 32])> = Vec::with_capacity((end_tok - prev_pos) / pt);
        let mut key = *prev_key;
        for s in (prev_pos..end_tok).step_by(pt) {
            key = Self::chain_page_key(&key, &prefix_so_far[s..s + pt])?;
            range_pages.push((s, key));
        }

        // Under Selective policy, check which pages in this range have reached hit_threshold >= 2.
        let mut persist_up_to = 0usize;
        if self.write_policy == PrefixCacheWritePolicy::Selective {
            for (idx, (_, pk)) in range_pages.iter().enumerate() {
                if self.should_persist_radix_key(pk) {
                    persist_up_to = idx + 1;
                } else {
                    // Chain must stay contiguous from page 0; stop persisting after the first
                    // unseen page while still recording observations for the remaining pages.
                    for (_, rem_k) in &range_pages[idx + 1..] {
                        let _ = self.should_persist_radix_key(rem_k);
                    }
                    break;
                }
            }
            if persist_up_to == 0 {
                self.telemetry
                    .disk_writes_skipped_policy
                    .fetch_add(range_pages.len() as u64, Ordering::Relaxed);
                return Ok(key);
            }
        } else {
            persist_up_to = range_pages.len();
        }

        let scratch_bytes = (pt * (256 * 2 + 128) * 8 + 4 * 1024 * 1024) as u64;
        let _transient = memory::reserve_transient(scratch_bytes, "radix chunk range save")?;

        // Backfill missing earlier KV pages if restored from a non-radix snapshot.
        let prior_missing = prev_pos > 0
            && !dir
                .join(format!("page_{}_kv.bin", hex16(prev_key)))
                .exists();
        let mut chain_ok = true;
        if prior_missing {
            let mut chain = self.scoped_fingerprint(adapter_fp);
            for p in 0..(prev_pos / pt) {
                chain = Self::chain_page_key(&chain, &prefix_so_far[p * pt..(p + 1) * pt])?;
                if !self.write_radix_kv_page(dir, &chain, p * pt, state)? {
                    chain_ok = false;
                    break;
                }
            }
        }

        let mut wrote_any = false;
        let mut all_persisted = chain_ok && persist_up_to == range_pages.len();
        if chain_ok {
            for &(s, ref pk) in &range_pages[..persist_up_to] {
                if !self.write_radix_kv_page(dir, pk, s, state)? {
                    all_persisted = false;
                    break;
                }
                wrote_any = true;
            }
        }

        let crossed_16k = (end_tok / 16_384) > (prev_pos / 16_384);
        let want_gdp = force_gdp || end_tok <= 65_536 || crossed_16k;
        if all_persisted && want_gdp && state.pos == end_tok {
            let _ = self.write_radix_gdp_checkpoint(dir, &key, end_tok, state)?;
            wrote_any = true;
        }
        if wrote_any {
            self.prune_disk_cache_if_needed(dir);
        }
        Ok(key)
    }

    fn startup_hygiene(&self, dir: &Path) {
        let now = SystemTime::now();
        if let Ok(rd) = fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("tmp") {
                    if let Ok(md) = ent.metadata() {
                        let age = md
                            .modified()
                            .ok()
                            .and_then(|mt| now.duration_since(mt).ok())
                            .unwrap_or(Duration::ZERO);
                        if age >= ORPHAN_TMP_AGE {
                            let _ = fs::remove_file(&p);
                        }
                    }
                }
            }
        }
        self.prune_disk_cache_if_needed(dir);
    }

    /// Bounded mtime-LRU disk quota + optional TTL expiry for `HiState v3`.
    fn prune_disk_cache_if_needed(&self, dir: &Path) {
        let max_bytes = self.disk_quota_bytes;
        let ttl_secs = self.ttl_days.saturating_mul(86_400);
        if max_bytes == 0 && ttl_secs == 0 {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else { return };
        let now = SystemTime::now();
        let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
        let mut total: u64 = 0;
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) != Some("bin") {
                continue;
            }
            if let Ok(md) = ent.metadata() {
                if md.is_file() {
                    let len = md.len();
                    let mt = md.modified().unwrap_or(UNIX_EPOCH);
                    if ttl_secs > 0 {
                        if let Ok(age) = now.duration_since(mt) {
                            if age.as_secs() > ttl_secs && fs::remove_file(&p).is_ok() {
                                continue;
                            }
                        }
                    }
                    total = total.saturating_add(len);
                    files.push((mt, len, p));
                }
            }
        }
        if max_bytes == 0 || total <= max_bytes {
            return;
        }
        files.sort_by_key(|(mt, _, _)| *mt);
        let target = (max_bytes * 9) / 10;
        for (_, len, p) in files {
            if total <= target {
                break;
            }
            if fs::remove_file(&p).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }

    fn try_restore_exact_disk(
        &self,
        dir: &Path,
        seed: &[u8; 32],
        prefix: &[u32],
        state: &mut ModelState,
    ) -> Result<bool> {
        let b3 = Self::hash_tokens_with_seed(seed, prefix);
        let b3_path = dir.join(format!("histate_b3_{}_{}.bin", hex16(&b3), prefix.len()));
        if let Ok(file) = File::open(&b3_path) {
            if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                let res = if let Some(ref cipher) = self.cipher {
                    match cipher.open(EncryptedPayloadKind::ExactSnapshot, &b3, &mmap) {
                        Ok(mut plain) => {
                            let r = self.try_restore_deserialized(&plain, prefix, state);
                            zeroize_bytes(&mut plain);
                            r
                        }
                        Err(_) => Ok(false),
                    }
                } else {
                    self.try_restore_deserialized(&mmap, prefix, state)
                };
                match res {
                    Ok(true) => {
                        self.telemetry
                            .disk_tokens_reused
                            .fetch_add(prefix.len() as u64, Ordering::Relaxed);
                        return Ok(true);
                    }
                    Ok(false) => {}
                    Err(e) if memory::is_allocation_error(&e) => {
                        state.reset();
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        // Only fall back to un-fingerprinted legacy snapshot filenames when no model/adapter seed
        // is set AND encryption is disabled.
        if self.cipher.is_none() && *seed == [0u8; 32] {
            let leg_h = Self::legacy_hash_tokens(prefix);
            let leg_path = dir.join(format!("histate_{:016x}_{}.bin", leg_h, prefix.len()));
            if let Ok(file) = File::open(&leg_path) {
                if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                    match self.try_restore_deserialized(&mmap, prefix, state) {
                        Ok(true) => {
                            self.telemetry
                                .disk_tokens_reused
                                .fetch_add(prefix.len() as u64, Ordering::Relaxed);
                            return Ok(true);
                        }
                        Ok(false) => {}
                        Err(e) if memory::is_allocation_error(&e) => {
                            state.reset();
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        Ok(false)
    }

    /// Walk BLAKE3-chained 1,024-token radix pages on disk. Intermediate pages only need their
    /// KV file (`page_<tag>_kv.bin`); the terminal page must also have its GDP boundary snapshot
    /// (`page_<tag>_gdp.bin`).
    fn find_radix_page_keys(
        &self,
        dir: &Path,
        seed: &[u8; 32],
        prompt_ids: &[u32],
        max_pages: usize,
    ) -> Result<Vec<[u8; 32]>> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let mut matched_keys = memory::try_vec_with_capacity(max_pages, "radix matched keys")?;
        let mut prev_key = *seed;
        let mut best_valid_len = 0usize;
        for p in 0..max_pages {
            let page_toks = &prompt_ids[p * pt..(p + 1) * pt];
            let key = Self::chain_page_key(&prev_key, page_toks)?;
            let tag = hex16(&key);
            let kv_path = dir.join(format!("page_{tag}_kv.bin"));
            if !kv_path.exists() {
                break;
            }
            matched_keys.push(key);
            let gdp_path = dir.join(format!("page_{tag}_gdp.bin"));
            if gdp_path.exists() {
                best_valid_len = matched_keys.len();
            }
            prev_key = key;
        }
        matched_keys.truncate(best_valid_len);
        Ok(matched_keys)
    }

    /// Find the longest cached exact OR partial-page radix prefix strictly shorter than
    /// `prompt_ids` and hydrate it directly into `state` (zero-copy `mmap` hydration on SSD!).
    pub fn try_restore_longest(&self, prompt_ids: &[u32], state: &mut ModelState) -> Result<usize> {
        self.try_restore_longest_scoped(prompt_ids, state, None)
    }

    /// Adapter-scoped variant of [`Self::try_restore_longest`]: isolates base and LoRA prefix
    /// caches in both RAM and SSD.
    pub fn try_restore_longest_scoped(
        &self,
        prompt_ids: &[u32],
        state: &mut ModelState,
        adapter_fp: Option<&[u8; 32]>,
    ) -> Result<usize> {
        if prompt_ids.len() < 2 {
            return Ok(0);
        }
        let seed = self.scoped_fingerprint(adapter_fp);
        let prefix = &prompt_ids[..prompt_ids.len() - 1];

        // 1. Scan live active CoW prefixes (zero-copy GPU page sharing across concurrent sessions,
        //    including giant > 256 MiB prompts) and in-RAM exact prefixes matching `(model, adapter)`.
        let mut best_cow_len = 0usize;
        let mut best_cow_arc: Option<Arc<SharedPrefixMetalKv>> = None;
        if state.metal.is_some() && std::env::var("MIST_NO_COW_KV").as_deref() != Ok("1") {
            if let Ok(mut live) = self.cow_live.lock() {
                live.retain(|_, e| e.cow.strong_count() > 0);
                for entry in live.values() {
                    if entry.scope_seed != seed {
                        continue;
                    }
                    let l = entry.prefix_ids.len();
                    if l > best_cow_len
                        && l < prompt_ids.len()
                        && &prompt_ids[..l] == entry.prefix_ids.as_slice()
                    {
                        if let Some(arc) = entry.cow.upgrade() {
                            best_cow_len = l;
                            best_cow_arc = Some(arc);
                        }
                    }
                }
            }
        }

        let mut best_ram_len = 0usize;
        let mut best_ram_key: Option<[u8; 32]> = None;
        if let Ok(g) = self.ram.lock() {
            for (key, entry) in g.ram.iter() {
                if entry.scope_seed != seed {
                    continue;
                }
                let l = entry.prefix_ids.len();
                if l > best_ram_len
                    && l < prompt_ids.len()
                    && &prompt_ids[..l] == entry.prefix_ids.as_slice()
                {
                    best_ram_len = l;
                    best_ram_key = Some(*key);
                }
            }
        }

        let best_in_mem_len = best_ram_len.max(best_cow_len);
        // Exact full-prefix hit in RAM or live CoW cannot be beaten in length; restore immediately.
        if best_in_mem_len == prefix.len() {
            if best_cow_len == prefix.len() {
                if let Some(cow) = best_cow_arc.take() {
                    if state.restore_cow(&cow).is_ok() {
                        self.telemetry
                            .ram_tokens_reused
                            .fetch_add(best_cow_len as u64, Ordering::Relaxed);
                        return Ok(best_cow_len);
                    }
                    state.reset();
                }
            }
            if let Some(key) = best_ram_key.take() {
                if self.restore_ram_entry(&key, state)? {
                    return Ok(best_ram_len);
                }
                best_ram_len = 0;
            }
        }
        let best_in_mem_len = best_ram_len.max(best_cow_len);

        let mut tried_radix = false;
        if let Some(ref dir) = self.disk_dir {
            // 2. Check exact full-prefix SSD snapshot (`MISTHS02`) via mmap!
            if prefix.len() > best_in_mem_len
                && self.try_restore_exact_disk(dir, &seed, prefix, state)?
            {
                return Ok(prefix.len());
            }

            // 3. Walk BLAKE3-chained 1,024-token Paged Radix SSD cache when it can beat RAM/CoW.
            let pt = Self::RADIX_PAGE_TOKENS;
            let max_pages = prefix.len() / pt;
            if max_pages * pt > best_in_mem_len {
                tried_radix = true;
                let matched_keys = self.find_radix_page_keys(dir, &seed, prompt_ids, max_pages)?;
                let radix_len = matched_keys.len() * pt;
                if radix_len > best_in_mem_len {
                    match self.hydrate_radix_pages(dir, &matched_keys, state) {
                        Ok(()) => {
                            self.telemetry
                                .disk_tokens_reused
                                .fetch_add(radix_len as u64, Ordering::Relaxed);
                            return Ok(radix_len);
                        }
                        Err(_) => state.reset(),
                    }
                }
            }
        }

        // 4. Restore the longest live CoW or in-RAM prefix when nothing longer came from disk.
        if best_cow_len >= best_ram_len && best_cow_len > 0 {
            if let Some(cow) = best_cow_arc.take() {
                if state.restore_cow(&cow).is_ok() {
                    self.telemetry
                        .ram_tokens_reused
                        .fetch_add(best_cow_len as u64, Ordering::Relaxed);
                    return Ok(best_cow_len);
                }
                state.reset();
            }
        }
        if let Some(key) = best_ram_key {
            if self.restore_ram_entry(&key, state)? {
                return Ok(best_ram_len);
            }
            // RAM entry was evicted or could not be restored; fall back to disk radix pages.
            if !tried_radix {
                if let Some(ref dir) = self.disk_dir {
                    let pt = Self::RADIX_PAGE_TOKENS;
                    let max_pages = prefix.len() / pt;
                    if max_pages > 0 {
                        let matched_keys =
                            self.find_radix_page_keys(dir, &seed, prompt_ids, max_pages)?;
                        if !matched_keys.is_empty() {
                            let radix_len = matched_keys.len() * pt;
                            match self.hydrate_radix_pages(dir, &matched_keys, state) {
                                Ok(()) => {
                                    self.telemetry
                                        .disk_tokens_reused
                                        .fetch_add(radix_len as u64, Ordering::Relaxed);
                                    return Ok(radix_len);
                                }
                                Err(_) => state.reset(),
                            }
                        }
                    }
                }
            }
        }

        Ok(0)
    }

    fn try_restore_deserialized(
        &self,
        mmap: &[u8],
        prefix: &[u32],
        state: &mut ModelState,
    ) -> Result<bool> {
        let snap = match deserialize_snapshot(mmap, prefix) {
            Ok(s) => s,
            Err(e) if memory::is_allocation_error(&e) => return Ok(false),
            Err(_) => return Ok(false),
        };
        let bytes = snap.approx_memory_bytes() as u64;
        let _guard = match memory::reserve_transient(bytes, "prefix snapshot restore") {
            Ok(g) => g,
            Err(e) if memory::is_allocation_error(&e) => return Ok(false),
            Err(e) => return Err(e),
        };
        match state.restore(&snap) {
            Ok(()) => Ok(true),
            Err(e) if memory::is_allocation_error(&e) => {
                state.reset();
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    fn restore_ram_entry(&self, key: &[u8; 32], state: &mut ModelState) -> Result<bool> {
        let taken = {
            let mut g = self
                .ram
                .lock()
                .map_err(|_| anyhow::anyhow!("prefix cache lock poisoned"))?;
            let Some(entry) = g.ram.remove(key) else {
                return Ok(false);
            };
            g.ram_bytes = g.ram_bytes.saturating_sub(entry.bytes);
            g.ram_cpu_charged = g.ram_cpu_charged.saturating_sub(entry.cpu_bytes);
            entry
        };
        let scope_seed = taken.scope_seed;
        let len = taken.prefix_ids.len();
        let cpu_bytes = taken.cpu_bytes;
        let next_hits = taken.hits.saturating_add(1);
        let persisted = taken.persisted_to_disk;
        let ids = taken.prefix_ids;
        let payload = taken.payload;
        memory::release_global(MemoryAccount::PrefixRam, cpu_bytes as u64);
        let _guard = match memory::reserve_transient(cpu_bytes as u64, "prefix RAM restore temp") {
            Ok(g) => g,
            Err(e) if memory::is_allocation_error(&e) => return Ok(false),
            Err(e) => return Err(e),
        };
        let restore_res = match &payload {
            RamPayload::Snapshot(snap) => state.restore(snap),
            RamPayload::Cow(cow) => state.restore_cow(cow),
        };
        drop(_guard);
        match restore_res {
            Ok(()) => {
                self.telemetry
                    .ram_tokens_reused
                    .fetch_add(len as u64, Ordering::Relaxed);
            }
            Err(e) if memory::is_allocation_error(&e) => {
                state.reset();
                return Ok(false);
            }
            Err(e) => return Err(e),
        }
        if let Err(e) =
            self.insert_ram_payload_with_meta(*key, scope_seed, ids, payload, next_hits, persisted)
        {
            if memory::is_allocation_error(&e) {
                return Ok(true);
            }
            return Err(e);
        }
        Ok(len > 0)
    }

    fn hydrate_radix_pages(
        &self,
        dir: &Path,
        keys: &[[u8; 32]],
        state: &mut ModelState,
    ) -> Result<()> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let total_toks = keys.len() * pt;
        state.reset();
        let scratch_bytes = (pt * (256 * 2 + 128) * 4 + 2 * 1024 * 1024) as u64;
        let _scratch_guard = memory::reserve_transient(scratch_bytes, "radix hydrate scratch")?;
        let mut k_tmp = memory::try_vec(pt * 256, 0.0f32, "radix hydrate K temp")?;
        let mut v_tmp = memory::try_vec(pt * 256, 0.0f32, "radix hydrate V temp")?;
        let mut ik_tmp = memory::try_vec(pt * 128, 0.0f32, "radix hydrate idx K temp")?;

        if let Some(ref mut m) = state.metal {
            for md in &mut m.dsa {
                md.ensure_cap(total_toks)?;
            }
            m.mtp_dsa.ensure_cap(total_toks)?;
        } else {
            for cd in &mut state.dsa {
                cd.ensure_for_tokens(total_toks, "prefix CPU KV hydrate")?;
            }
            state
                .mtp_dsa
                .ensure_for_tokens(total_toks, "prefix CPU KV hydrate")?;
        }

        for (pi, key) in keys.iter().enumerate() {
            let tag = hex16(key);
            let f = File::open(dir.join(format!("page_{tag}_kv.bin")))?;
            let mmap = unsafe { Mmap::map(&f)? };
            let start_tok = pi * pt;
            if let Some(ref cipher) = self.cipher {
                let mut plain = cipher.open(EncryptedPayloadKind::RadixKvPage, key, &mmap)?;
                let parse_res = Self::hydrate_radix_kv_payload(
                    &plain,
                    key,
                    pt,
                    start_tok,
                    &mut k_tmp,
                    &mut v_tmp,
                    &mut ik_tmp,
                    state,
                );
                zeroize_bytes(&mut plain);
                parse_res?;
            } else {
                Self::hydrate_radix_kv_payload(
                    &mmap,
                    key,
                    pt,
                    start_tok,
                    &mut k_tmp,
                    &mut v_tmp,
                    &mut ik_tmp,
                    state,
                )?;
            }
        }

        // Hydrate ONLY the last matched page's Hybrid GDP Boundary Snapshot!
        let last_key = keys.last().unwrap();
        let last_tag = hex16(last_key);
        let gf = File::open(dir.join(format!("page_{last_tag}_gdp.bin")))?;
        let gmmap = unsafe { Mmap::map(&gf)? };
        if let Some(ref cipher) = self.cipher {
            let mut plain =
                cipher.open(EncryptedPayloadKind::RadixGdpBoundary, last_key, &gmmap)?;
            let parse_res = Self::hydrate_radix_gdp_payload(&plain, last_key, total_toks, state);
            zeroize_bytes(&mut plain);
            parse_res?;
        } else {
            Self::hydrate_radix_gdp_payload(&gmmap, last_key, total_toks, state)?;
        }
        state.pos = total_toks;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn hydrate_radix_kv_payload(
        buf: &[u8],
        key: &[u8; 32],
        pt: usize,
        start_tok: usize,
        k_tmp: &mut [f32],
        v_tmp: &mut [f32],
        ik_tmp: &mut [f32],
        state: &mut ModelState,
    ) -> Result<()> {
        anyhow::ensure!(buf.len() >= 48 && &buf[0..8] == b"MISTPGK3");
        anyhow::ensure!(&buf[8..40] == key);
        let mut pos = 40usize;
        let file_pt = read_u32_le(buf, &mut pos)? as usize;
        anyhow::ensure!(file_pt == pt);
        let n_dsa = read_u32_le(buf, &mut pos)? as usize;

        if let Some(ref mut m) = state.metal {
            anyhow::ensure!(n_dsa == m.dsa.len());
            for md in &mut m.dsa {
                let kb = read_blob(buf, &mut pos)?;
                let vb = read_blob(buf, &mut pos)?;
                let ikb = read_blob(buf, &mut pos)?;
                splitzip_f32_decompress(kb, k_tmp)?;
                splitzip_f32_decompress(vb, v_tmp)?;
                splitzip_f32_decompress(ikb, ik_tmp)?;
                md.copy_range_from_cpu(start_tok, pt, k_tmp, v_tmp, ik_tmp)?;
                md.len = start_tok + pt;
            }
            let has_mtp = read_bytes(buf, &mut pos, 1)?[0] != 0;
            if has_mtp {
                let kb = read_blob(buf, &mut pos)?;
                let vb = read_blob(buf, &mut pos)?;
                let ikb = read_blob(buf, &mut pos)?;
                splitzip_f32_decompress(kb, k_tmp)?;
                splitzip_f32_decompress(vb, v_tmp)?;
                splitzip_f32_decompress(ikb, ik_tmp)?;
                m.mtp_dsa
                    .copy_range_from_cpu(start_tok, pt, k_tmp, v_tmp, ik_tmp)?;
                m.mtp_dsa.len = start_tok + pt;
            }
        } else {
            anyhow::ensure!(n_dsa == state.dsa.len());
            for cd in &mut state.dsa {
                let kb = read_blob(buf, &mut pos)?;
                let vb = read_blob(buf, &mut pos)?;
                let ikb = read_blob(buf, &mut pos)?;
                let mut kt = memory::try_vec(pt * cd.head_dim, 0.0f32, "radix hydrate CPU K")?;
                let mut vt = memory::try_vec(pt * cd.head_dim, 0.0f32, "radix hydrate CPU V")?;
                let mut ikt =
                    memory::try_vec(pt * cd.idx_head_dim, 0.0f32, "radix hydrate CPU idx K")?;
                splitzip_f32_decompress(kb, &mut kt)?;
                splitzip_f32_decompress(vb, &mut vt)?;
                splitzip_f32_decompress(ikb, &mut ikt)?;
                cd.k_cache.extend_from_slice(&kt);
                cd.v_cache.extend_from_slice(&vt);
                cd.idx_k_cache.extend_from_slice(&ikt);
                cd.len = start_tok + pt;
            }
            let has_mtp = read_bytes(buf, &mut pos, 1)?[0] != 0;
            if has_mtp {
                let cd = &mut state.mtp_dsa;
                let kb = read_blob(buf, &mut pos)?;
                let vb = read_blob(buf, &mut pos)?;
                let ikb = read_blob(buf, &mut pos)?;
                let mut kt = memory::try_vec(pt * cd.head_dim, 0.0f32, "radix hydrate CPU K")?;
                let mut vt = memory::try_vec(pt * cd.head_dim, 0.0f32, "radix hydrate CPU V")?;
                let mut ikt =
                    memory::try_vec(pt * cd.idx_head_dim, 0.0f32, "radix hydrate CPU idx K")?;
                splitzip_f32_decompress(kb, &mut kt)?;
                splitzip_f32_decompress(vb, &mut vt)?;
                splitzip_f32_decompress(ikb, &mut ikt)?;
                cd.k_cache.extend_from_slice(&kt);
                cd.v_cache.extend_from_slice(&vt);
                cd.idx_k_cache.extend_from_slice(&ikt);
                cd.len = start_tok + pt;
            }
        }
        Ok(())
    }

    fn hydrate_radix_gdp_payload(
        buf: &[u8],
        last_key: &[u8; 32],
        total_toks: usize,
        state: &mut ModelState,
    ) -> Result<()> {
        anyhow::ensure!(buf.len() >= 52 && &buf[0..8] == b"MISTPGG3");
        anyhow::ensure!(&buf[8..40] == last_key);
        let mut pos = 40usize;
        let end_tok = read_u64_le(buf, &mut pos)? as usize;
        anyhow::ensure!(end_tok == total_toks);
        let n_gdp = read_u32_le(buf, &mut pos)? as usize;

        if let Some(ref mut m) = state.metal {
            anyhow::ensure!(n_gdp == m.gdp.len());
            for mg in &mut m.gdp {
                mg.q_head = read_u32_le(buf, &mut pos)?;
                mg.k_head = read_u32_le(buf, &mut pos)?;
                mg.v_head = read_u32_le(buf, &mut pos)?;
                let qb = read_blob(buf, &mut pos)?;
                let kb = read_blob(buf, &mut pos)?;
                let vb = read_blob(buf, &mut pos)?;
                let sb = read_blob(buf, &mut pos)?;
                splitzip_f32_decompress(qb, mg.q_conv.as_f32_mut())?;
                splitzip_f32_decompress(kb, mg.k_conv.as_f32_mut())?;
                splitzip_f32_decompress(vb, mg.v_conv.as_f32_mut())?;
                splitzip_f32_decompress(sb, mg.ssm.as_f32_mut())?;
            }
        } else {
            anyhow::ensure!(n_gdp == state.gdp.len());
            for cg in &mut state.gdp {
                cg.q_head = read_u32_le(buf, &mut pos)? as usize;
                cg.k_head = read_u32_le(buf, &mut pos)? as usize;
                cg.v_head = read_u32_le(buf, &mut pos)? as usize;
                let qb = read_blob(buf, &mut pos)?;
                let kb = read_blob(buf, &mut pos)?;
                let vb = read_blob(buf, &mut pos)?;
                let sb = read_blob(buf, &mut pos)?;
                splitzip_f32_decompress(qb, &mut cg.q_conv)?;
                splitzip_f32_decompress(kb, &mut cg.k_conv)?;
                splitzip_f32_decompress(vb, &mut cg.v_conv)?;
                splitzip_f32_decompress(sb, &mut cg.ssm)?;
            }
        }
        let hb = read_blob(buf, &mut pos)?;
        splitzip_f32_decompress(hb, &mut state.scratch.last_hidden_pre_norm)?;
        Ok(())
    }

    fn write_exact_snapshot_to_disk(
        &self,
        dir: &Path,
        key: &[u8; 32],
        prefix_ids: &[u32],
        snap: &StateSnapshot,
    ) -> Result<bool> {
        let path = dir.join(format!(
            "histate_b3_{}_{}.bin",
            hex16(key),
            prefix_ids.len()
        ));
        if path.exists() {
            return Ok(true);
        }
        let enc_extra = if self.cipher.is_some() {
            OVERHEAD_LEN as u64
        } else {
            0
        };
        let est = (snap.approx_memory_bytes() + prefix_ids.len() * 4 + 4096) as u64 + enc_extra;
        if !self.telemetry.can_write(dir, est) {
            self.telemetry
                .disk_writes_skipped_budget
                .fetch_add(1, Ordering::Relaxed);
            return Ok(false);
        }
        let bytes_written =
            self.write_payload_atomic(&path, EncryptedPayloadKind::ExactSnapshot, key, |w| {
                write_snapshot(w, prefix_ids, snap)
            })?;
        self.telemetry.record_write(dir, bytes_written);
        self.prune_disk_cache_if_needed(dir);
        Ok(true)
    }

    /// Save a zero-copy Copy-on-Write (CoW) in-RAM checkpoint at a `1,024`-token radix boundary
    /// (`prefix_ids.len() >= 256`) with ZERO disk writes and ZERO duplicate GPU KV slabs.
    ///
    /// Re-attaches the exported `Arc<SharedMetalDsaPages>` onto `state` so the prefilling leader
    /// and any concurrent followers sharing the same prefix read the exact same physical Metal
    /// pages without duplicating KV memory or re-prefilling the shared prefix.
    pub fn save_cow_radix_boundary_scoped(
        &self,
        prefix_ids: &[u32],
        state: &mut ModelState,
        adapter_fp: Option<&[u8; 32]>,
    ) -> Result<()> {
        if state.metal.is_none()
            || prefix_ids.len() < super::MetalDsaState::PAGE_TOKENS
            || std::env::var("MIST_NO_COW_KV").as_deref() == Ok("1")
        {
            return Ok(());
        }
        let seed = self.scoped_fingerprint(adapter_fp);
        let key = Self::hash_tokens_with_seed(&seed, prefix_ids);
        if let Ok(g) = self.ram.lock() {
            if g.ram.contains_key(&key) {
                return Ok(());
            }
        }
        if let Ok(live) = self.cow_live.lock() {
            if live.get(&key).is_some_and(|e| e.cow.strong_count() > 0) {
                return Ok(());
            }
        }
        let cow_opt = match state.snapshot_cow() {
            Ok(c) => c,
            Err(e) if memory::is_allocation_error(&e) => None,
            Err(e) => return Err(e),
        };
        let Some(cow) = cow_opt else {
            return Ok(());
        };
        let _ = state.attach_cow_kv(&cow);

        let mut ids = memory::try_vec_with_capacity(prefix_ids.len(), "cow radix prefix ids")?;
        ids.extend_from_slice(prefix_ids);
        if let Ok(mut live) = self.cow_live.lock() {
            live.retain(|_, e| e.cow.strong_count() > 0);
            if live.len() < 64 {
                live.insert(
                    key,
                    CowLiveEntry {
                        scope_seed: seed,
                        prefix_ids: ids.clone(),
                        cow: Arc::downgrade(&cow),
                    },
                );
            }
        }
        let max_ram_bytes = self.ram.lock().map(|g| g.max_ram_bytes).unwrap_or(0);
        let logical = cow
            .approx_total_bytes()
            .saturating_add(ids.len().saturating_mul(4));
        if max_ram_bytes > 0 && logical <= max_ram_bytes {
            let _ =
                self.insert_ram_payload_with_meta(key, seed, ids, RamPayload::Cow(cow), 0, false);
        }
        Ok(())
    }

    pub fn save_prefix(&mut self, prefix_ids: &[u32], state: &mut ModelState) -> Result<()> {
        self.save_prefix_scoped(prefix_ids, state, None)
    }

    pub fn save_prefix_scoped(
        &mut self,
        prefix_ids: &[u32],
        state: &mut ModelState,
        adapter_fp: Option<&[u8; 32]>,
    ) -> Result<()> {
        if prefix_ids.is_empty() {
            return Ok(());
        }
        let seed = self.scoped_fingerprint(adapter_fp);
        let key = Self::hash_tokens_with_seed(&seed, prefix_ids);
        let max_ram_bytes = self.ram.lock().map(|g| g.max_ram_bytes).unwrap_or(0);
        let cow_enabled =
            state.metal.is_some() && std::env::var("MIST_NO_COW_KV").as_deref() != Ok("1");

        // Zero-copy CoW path for Metal states with >= 1 full 256-token page:
        // Export immutable GPU pages once, re-bind the leader session to them (freeing duplicate
        // private pages), register a live Weak for concurrent followers (any length!), and keep
        // in the bounded RAM LRU when within `max_ram_bytes`.
        if cow_enabled && prefix_ids.len() >= super::MetalDsaState::PAGE_TOKENS {
            let cow_opt = match state.snapshot_cow() {
                Ok(c) => c,
                Err(e) if memory::is_allocation_error(&e) => None,
                Err(e) => return Err(e),
            };
            if let Some(cow) = cow_opt {
                // Re-bind the leader session onto `cow`'s immutable GPU slabs so leader and
                // concurrent followers share the exact same physical pages with zero duplication!
                let _ = state.attach_cow_kv(&cow);

                let mut ids = memory::try_vec_with_capacity(prefix_ids.len(), "prefix ids")?;
                ids.extend_from_slice(prefix_ids);
                if let Ok(mut live) = self.cow_live.lock() {
                    live.retain(|_, e| e.cow.strong_count() > 0);
                    if live.len() < 64 {
                        live.insert(
                            key,
                            CowLiveEntry {
                                scope_seed: seed,
                                prefix_ids: ids.clone(),
                                cow: Arc::downgrade(&cow),
                            },
                        );
                    }
                }

                let mut persisted = false;
                let logical = cow
                    .approx_total_bytes()
                    .saturating_add(ids.len().saturating_mul(4));
                if max_ram_bytes == 0 || logical > max_ram_bytes {
                    return Ok(());
                }
                if let Some(ref dir) = self.disk_dir {
                    if self.write_policy == PrefixCacheWritePolicy::WriteThrough {
                        if let Ok(snap) = cow.to_state_snapshot() {
                            persisted =
                                self.write_exact_snapshot_to_disk(dir, &key, prefix_ids, &snap)?;
                        }
                    } else {
                        self.telemetry
                            .disk_writes_skipped_policy
                            .fetch_add(1, Ordering::Relaxed);
                    }
                }
                return match self.insert_ram_payload_with_meta(
                    key,
                    seed,
                    ids,
                    RamPayload::Cow(cow),
                    0,
                    persisted,
                ) {
                    Ok(()) => Ok(()),
                    Err(e) if memory::is_allocation_error(&e) => Ok(()),
                    Err(e) => Err(e),
                };
            }
        }

        let est_snapshot = state.estimated_snapshot_bytes() as usize;
        let est_entry = est_snapshot.saturating_add(prefix_ids.len().saturating_mul(4));
        // Exact full-prefix snapshots are bounded by the RAM prefix-cache cap. Larger
        // contexts are already covered by the 1024-token radix pages; materializing a
        // multi-GB full snapshot copy under pressure is both risky and unnecessary.
        if max_ram_bytes == 0 || est_entry > max_ram_bytes {
            return Ok(());
        }
        let snap = match state.snapshot() {
            Ok(s) => s,
            Err(e) if memory::is_allocation_error(&e) => return Ok(()),
            Err(e) => return Err(e),
        };
        let snap_bytes = snap.approx_memory_bytes() as u64;
        // Keep the in-memory snapshot accounted while it is serialized/staged.
        let _snap_guard = match memory::reserve_transient(snap_bytes, "prefix snapshot") {
            Ok(g) => g,
            Err(e) if memory::is_allocation_error(&e) => return Ok(()),
            Err(e) => return Err(e),
        };
        let mut persisted = false;
        if let Some(ref dir) = self.disk_dir {
            if self.write_policy == PrefixCacheWritePolicy::WriteThrough {
                persisted = self.write_exact_snapshot_to_disk(dir, &key, prefix_ids, &snap)?;
            } else {
                // RAM-first WriteBack / Selective: keep exact snapshots in RAM without hitting SSD
                // on first sight; only reused entries (`hits >= 1`) flush on eviction or shutdown.
                self.telemetry
                    .disk_writes_skipped_policy
                    .fetch_add(1, Ordering::Relaxed);
            }
        }
        let mut ids = memory::try_vec_with_capacity(prefix_ids.len(), "prefix ids")?;
        ids.extend_from_slice(prefix_ids);
        drop(_snap_guard);
        match self.insert_ram_payload_with_meta(
            key,
            seed,
            ids,
            RamPayload::Snapshot(snap),
            0,
            persisted,
        ) {
            Ok(()) => Ok(()),
            Err(e) if memory::is_allocation_error(&e) => Ok(()),
            Err(e) => Err(e),
        }
    }

    #[cfg(test)]
    pub(super) fn insert_ram_bounded(
        &self,
        key: [u8; 32],
        prefix_ids: Vec<u32>,
        snap: StateSnapshot,
    ) -> Result<()> {
        self.insert_ram_payload_with_meta(
            key,
            self.model_fingerprint,
            prefix_ids,
            RamPayload::Snapshot(snap),
            0,
            false,
        )
    }

    fn insert_ram_payload_with_meta(
        &self,
        key: [u8; 32],
        scope_seed: [u8; 32],
        prefix_ids: Vec<u32>,
        payload: RamPayload,
        hits: u64,
        persisted_to_disk: bool,
    ) -> Result<()> {
        let ids_bytes = prefix_ids.len().saturating_mul(4);
        let entry_bytes = payload.logical_bytes().saturating_add(ids_bytes);
        let cpu_bytes = payload.cpu_bytes().saturating_add(ids_bytes);
        let mut to_release = 0u64;
        let mut evicted_for_writeback: Vec<([u8; 32], Vec<u32>, RamPayload)> = Vec::new();
        {
            let mut g = self
                .ram
                .lock()
                .map_err(|_| anyhow::anyhow!("prefix cache lock poisoned"))?;
            if entry_bytes > g.max_ram_bytes {
                return Ok(());
            }
            if let Some(old) = g.ram.remove(&key) {
                g.ram_bytes = g.ram_bytes.saturating_sub(old.bytes);
                g.ram_cpu_charged = g.ram_cpu_charged.saturating_sub(old.cpu_bytes);
                to_release = to_release.saturating_add(old.cpu_bytes as u64);
            }
            while g.ram_bytes.saturating_add(entry_bytes) > g.max_ram_bytes {
                let victim = g
                    .ram
                    .iter()
                    .min_by_key(|(_, e)| e.last_tick)
                    .map(|(k, _)| *k);
                if let Some(evict_key) = victim {
                    if let Some(old) = g.ram.remove(&evict_key) {
                        g.ram_bytes = g.ram_bytes.saturating_sub(old.bytes);
                        g.ram_cpu_charged = g.ram_cpu_charged.saturating_sub(old.cpu_bytes);
                        to_release = to_release.saturating_add(old.cpu_bytes as u64);
                        if self.disk_dir.is_some() && !old.persisted_to_disk && old.hits >= 1 {
                            evicted_for_writeback.push((evict_key, old.prefix_ids, old.payload));
                        }
                    }
                } else {
                    break;
                }
            }
        }
        if to_release > 0 {
            memory::release_global(MemoryAccount::PrefixRam, to_release);
        }
        if let Some(ref dir) = self.disk_dir {
            for (ek, eids, epayload) in evicted_for_writeback {
                if let Ok(esnap) = epayload.to_state_snapshot() {
                    let _ = self.write_exact_snapshot_to_disk(dir, &ek, &eids, &esnap);
                }
            }
        }
        memory::charge_global(
            MemoryAccount::PrefixRam,
            cpu_bytes as u64,
            "prefix cache RAM",
        )?;
        let mut evicted_after = 0u64;
        let mut evicted_after_wb: Vec<([u8; 32], Vec<u32>, RamPayload)> = Vec::new();
        {
            let mut g = self
                .ram
                .lock()
                .map_err(|_| anyhow::anyhow!("prefix cache lock poisoned"))?;
            while g.ram_bytes.saturating_add(entry_bytes) > g.max_ram_bytes {
                let victim = g
                    .ram
                    .iter()
                    .min_by_key(|(_, e)| e.last_tick)
                    .map(|(k, _)| *k);
                if let Some(evict_key) = victim {
                    if let Some(old) = g.ram.remove(&evict_key) {
                        g.ram_bytes = g.ram_bytes.saturating_sub(old.bytes);
                        g.ram_cpu_charged = g.ram_cpu_charged.saturating_sub(old.cpu_bytes);
                        evicted_after = evicted_after.saturating_add(old.cpu_bytes as u64);
                        if self.disk_dir.is_some() && !old.persisted_to_disk && old.hits >= 1 {
                            evicted_after_wb.push((evict_key, old.prefix_ids, old.payload));
                        }
                    }
                } else {
                    break;
                }
            }
            g.access_tick += 1;
            let tick = g.access_tick;
            g.ram_bytes = g.ram_bytes.saturating_add(entry_bytes);
            g.ram_cpu_charged = g.ram_cpu_charged.saturating_add(cpu_bytes);
            g.ram.insert(
                key,
                RamCacheEntry {
                    scope_seed,
                    prefix_ids,
                    payload,
                    cpu_bytes,
                    bytes: entry_bytes,
                    last_tick: tick,
                    hits,
                    persisted_to_disk,
                },
            );
        }
        if evicted_after > 0 {
            memory::release_global(MemoryAccount::PrefixRam, evicted_after);
        }
        if let Some(ref dir) = self.disk_dir {
            for (ek, eids, epayload) in evicted_after_wb {
                if let Ok(esnap) = epayload.to_state_snapshot() {
                    let _ = self.write_exact_snapshot_to_disk(dir, &ek, &eids, &esnap);
                }
            }
        }
        Ok(())
    }
}
