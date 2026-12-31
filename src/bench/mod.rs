//! Frontier benchmarking (`mist bench`) for instantaneous prefill & decode across context depths.
//!
//! Designed for reproducible Apple Silicon M1–M5 community regression tracking:
//! - Advances one `ModelState` monotonically across sorted context frontiers `d`, measuring
//!   instantaneous prefill (`[d, d + pp)`) and instantaneous decode (`tg` tokens at `d + pp`)
//!   at every frontier while using sub-2ms O(1) GDP-only rollbacks to keep context clean.
//! - Reports hardware/OS/Metal/KV-tier fingerprints alongside structured JSON & Markdown outputs
//!   and optional baseline JSON regression diffs (`--compare`).

pub mod corpus;
pub mod format;
pub mod sysinfo;
#[cfg(test)]
mod tests;

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

pub const BENCH_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_FRONTIERS: &str = "0,2k,4k,8k,16k,32k";
/// Power-of-two context ladder up to 1M (`1,048,576`) tokens used by `mist bench --1m`.
pub const FULL_CONTEXT_LADDER: &[usize] = &[
    0, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576,
];
pub const DEFAULT_PP: usize = 1024;
pub const DEFAULT_TG: usize = 64;
pub const DEFAULT_WARMUP: usize = 512;
pub const DEFAULT_WARMUP_DECODE: usize = 16;
pub const DEFAULT_REPS: usize = 1;
pub const DEFAULT_SEED: u64 = 42;

/// Configuration for a `mist bench` context-frontier sweep.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchConfig {
    /// Sorted, deduplicated prior context depths (tokens) at which to run instantaneous probes.
    /// When `full_context` is `true`, populated automatically up to the model's 1M / `max_context`
    /// ceiling.
    pub frontiers: Vec<usize>,
    /// Sweep the full power-of-two ladder up to the model's 1M / `max_context` ceiling (`--1m`).
    #[serde(default)]
    pub full_context: bool,
    /// Number of prefill tokens measured at each frontier (`[d, d + pp)`).
    pub pp: usize,
    /// Number of timed decode tokens measured at each frontier (`d + pp`).
    pub tg: usize,
    /// Warmup prefill tokens executed before frontier 0 (`0` = cold start, no warmup).
    pub warmup_tokens: usize,
    /// Warmup decode tokens executed when `warmup_tokens > 0`.
    pub warmup_decode: usize,
    /// Sampling temperature (`0.0` = deterministic greedy `L-Exact`).
    pub temperature: f32,
    /// Deterministic RNG seed for sampling.
    pub seed: u64,
    /// Number of decode repetitions per frontier (median reported when `> 1`).
    pub reps: usize,
    /// Optional user-supplied text file for the benchmark prompt corpus.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_file: Option<PathBuf>,
    /// Optional loaded LoRA adapter name to apply during the benchmark sweep.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lora_name: Option<String>,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            frontiers: vec![0, 2048, 4096, 8192, 16384, 32768],
            full_context: false,
            pp: DEFAULT_PP,
            tg: DEFAULT_TG,
            warmup_tokens: DEFAULT_WARMUP,
            warmup_decode: DEFAULT_WARMUP_DECODE,
            temperature: 0.0,
            seed: DEFAULT_SEED,
            reps: DEFAULT_REPS,
            prompt_file: None,
            lora_name: None,
        }
    }
}

/// Hardware, OS, model, and memory placement fingerprint for a benchmark report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchSystemInfo {
    pub mist_version: String,
    pub git_sha: String,
    pub chip: String,
    pub machine_model: String,
    pub os_version: String,
    pub os_build: String,
    pub perf_cores: usize,
    pub eff_cores: usize,
    pub total_cores: usize,
    /// Detected Apple Silicon GPU core count (`0` if unavailable or legacy report).
    #[serde(default)]
    pub gpu_cores: usize,
    pub total_ram_bytes: u64,
    pub recommended_gpu_ws_bytes: u64,
    pub backend: String,
    pub kv_dtype: String,
    /// In-RAM DSA KV token capacity before Tier-2 NVMe spill (`None` = unlimited / all-RAM).
    pub kv_ram_tier_tokens: Option<usize>,
    pub has_mtp: bool,
    pub model_id: String,
    pub headroom_bytes: u64,
    pub trunk_bytes: u64,
    pub expert_budget_bytes: u64,
    pub est_cached_experts: usize,
    pub total_experts: usize,
    pub expert_residency_pct: f64,
    pub scale_mode: String,
    pub max_context: usize,
    pub load_secs: f64,
}

/// Instantaneous prefill, decode, cache, and memory telemetry at one context frontier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrontierMetrics {
    /// Prior context depth `d` before the instantaneous prefill probe.
    pub context_depth: usize,
    /// Prefill probe length (`pp`).
    pub prefill_tokens: usize,
    /// Wall seconds for `[d, d + pp)` including final token sampling.
    pub prefill_secs: f64,
    /// Instantaneous prefill throughput (`prefill_tokens / prefill_secs`).
    pub prefill_tps: f64,
    pub prefill_ms_per_tok: f64,
    pub prefill_expert_hit_pct: f64,
    pub prefill_ssd_read_bytes: u64,

    /// Context depth at which decode starts (`context_depth + prefill_tokens`).
    pub decode_depth: usize,
    /// Timed decode tokens generated (`tg`).
    pub decode_tokens: usize,
    /// Wall seconds for timed decode tokens (median across `reps`).
    pub decode_secs: f64,
    /// Instantaneous decode throughput (`decode_tokens / decode_secs`, median across `reps`).
    pub decode_tps: f64,
    pub decode_tps_min: f64,
    pub decode_tps_max: f64,
    pub decode_ms_per_tok: f64,
    pub mtp_steps: u64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub mtp_accept_pct: f64,
    pub decode_expert_hit_pct: f64,
    pub decode_ssd_read_bytes: u64,

    /// Cumulative prefill tokens processed from `0` up to `decode_depth`.
    pub cumulative_prefill_tokens: usize,
    /// Cumulative prefill seconds (fills + probes, excluding decode probes & rollbacks).
    pub cumulative_prefill_secs: f64,
    pub cumulative_prefill_tps: f64,

    /// Live inference state & host memory telemetry at this frontier.
    pub state_bytes: usize,
    pub kv_spilled: bool,
    pub kv_spilled_pages: u64,
    pub kv_cold_ssd_read_bytes: u64,
    pub phys_footprint_bytes: u64,
    pub memory_pressure: u32,
    /// Compact 16-hex-char BLAKE3 digest of emitted decode token IDs for cross-chip parity checks.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub output_hash: String,
}

/// Aggregate min/median/max statistics across all benchmarked frontiers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchSummary {
    pub total_secs: f64,
    pub warmup_secs: f64,
    pub prefill_min_tps: f64,
    pub prefill_median_tps: f64,
    pub prefill_max_tps: f64,
    pub decode_min_tps: f64,
    pub decode_median_tps: f64,
    pub decode_max_tps: f64,
}

/// Complete versioned benchmark report suitable for JSON storage and `--compare` diffs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    pub schema_version: u32,
    pub timestamp_unix: u64,
    pub system: BenchSystemInfo,
    pub config: BenchConfig,
    pub frontiers: Vec<FrontierMetrics>,
    pub summary: BenchSummary,
}

/// Streaming events emitted by the engine worker during `mist bench`.
#[derive(Debug, Clone)]
pub enum BenchEvent {
    Started {
        system: Box<BenchSystemInfo>,
        config: BenchConfig,
    },
    WarmupStarted {
        tokens: usize,
        decode_tokens: usize,
    },
    WarmupDone {
        secs: f64,
    },
    Filling {
        from: usize,
        to: usize,
    },
    FillProgress {
        pos: usize,
        target: usize,
        chunk_tps: f64,
    },
    FrontierDone(Box<FrontierMetrics>),
    Done(Box<BenchReport>),
    Error(String),
}

/// Parse a token count supporting plain integers and binary `K` (`1024`) / `M` (`1_048_576`)
/// suffixes (e.g. `0`, `512`, `2k`, `32K`, `128k`, `1M`, `32_768`).
pub fn parse_token_count(raw: &str) -> Result<usize> {
    let cleaned: String = raw.trim().chars().filter(|&c| c != '_').collect();
    if cleaned.is_empty() {
        bail!("empty token count");
    }
    let lower = cleaned.to_ascii_lowercase();
    let (num_str, mult): (&str, usize) = if let Some(s) = lower.strip_suffix('k') {
        (s, 1024)
    } else if let Some(s) = lower.strip_suffix('m') {
        (s, 1024 * 1024)
    } else {
        (lower.as_str(), 1)
    };
    if num_str.is_empty() {
        bail!("invalid token count '{raw}'");
    }
    if num_str.contains('.') {
        let f: f64 = num_str
            .parse()
            .with_context(|| format!("invalid token count '{raw}'"))?;
        if !f.is_finite() || f < 0.0 {
            bail!("invalid token count '{raw}'");
        }
        let val = (f * mult as f64).round();
        if val > usize::MAX as f64 {
            bail!("token count '{raw}' overflows usize");
        }
        return Ok(val as usize);
    }
    let base: usize = num_str
        .parse()
        .with_context(|| format!("invalid token count '{raw}'"))?;
    base.checked_mul(mult)
        .with_context(|| format!("token count '{raw}' overflows usize"))
}

/// Parse a comma-separated list of context frontiers into a sorted, deduplicated `Vec<usize>`.
pub fn parse_frontiers(raw: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(parse_token_count(trimmed)?);
    }
    if out.is_empty() {
        bail!("--frontiers must contain at least one context depth (e.g. '0,2k,4k,8k,16k,32k')");
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// Build the full power-of-two context-frontier ladder up to `max_context` (e.g. 1M = `1,048,576`),
/// ending with a 1K-aligned ceiling frontier so `frontier + pp + tg + mtp_depth <= max_context`.
pub fn build_full_context_frontiers(
    max_context: usize,
    pp: usize,
    tg: usize,
    mtp_depth: usize,
) -> Result<Vec<usize>> {
    let overhead = pp.saturating_add(tg).saturating_add(mtp_depth);
    if max_context < overhead {
        bail!(
            "pp={pp} + tg={tg} + mtp_depth={mtp_depth} ({overhead} tokens) exceeds max_context={max_context}"
        );
    }
    let max_safe = max_context - overhead;
    let ceiling = if max_safe >= 1024 {
        (max_safe / 1024) * 1024
    } else {
        max_safe
    };
    let mut out: Vec<usize> = FULL_CONTEXT_LADDER
        .iter()
        .copied()
        .filter(|&d| d <= max_safe)
        .collect();
    if out.is_empty() {
        out.push(0);
    }
    if ceiling > *out.last().unwrap() {
        out.push(ceiling);
    }
    Ok(out)
}

/// Compute a compact 16-hex-char BLAKE3 digest of an emitted token-ID sequence
/// (little-endian `u32`s) for cross-chip bit-exact parity verification.
pub fn hash_token_ids_hex(tokens: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(tokens.len() * 4);
    for &t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    let digest = crate::state::blake3_hash(&bytes);
    format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]
    )
}

/// Compute a single 16-hex-char aggregate BLAKE3 digest over all frontiers that recorded
/// `output_hash` (returns `None` for legacy reports without token digests).
pub fn compute_sweep_digest(frontiers: &[FrontierMetrics]) -> Option<String> {
    let mut buf = Vec::new();
    let mut count = 0usize;
    for f in frontiers {
        if !f.output_hash.is_empty() {
            count += 1;
            buf.extend_from_slice(&(f.context_depth as u64).to_le_bytes());
            buf.extend_from_slice(f.output_hash.as_bytes());
            buf.push(b'\n');
        }
    }
    if count == 0 {
        return None;
    }
    let digest = crate::state::blake3_hash(&buf);
    Some(format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        digest[0], digest[1], digest[2], digest[3], digest[4], digest[5], digest[6], digest[7]
    ))
}

/// Compute exact median of a non-empty slice of finite floats (returns `0.0` if empty).
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

/// Build `BenchSummary` from completed frontier measurements.
pub fn compute_summary(
    frontiers: &[FrontierMetrics],
    total_secs: f64,
    warmup_secs: f64,
) -> BenchSummary {
    if frontiers.is_empty() {
        return BenchSummary {
            total_secs,
            warmup_secs,
            prefill_min_tps: 0.0,
            prefill_median_tps: 0.0,
            prefill_max_tps: 0.0,
            decode_min_tps: 0.0,
            decode_median_tps: 0.0,
            decode_max_tps: 0.0,
        };
    }
    let pf: Vec<f64> = frontiers.iter().map(|f| f.prefill_tps).collect();
    let dc: Vec<f64> = frontiers.iter().map(|f| f.decode_tps).collect();
    let pf_min = pf.iter().copied().fold(f64::INFINITY, f64::min);
    let pf_max = pf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let dc_min = dc.iter().copied().fold(f64::INFINITY, f64::min);
    let dc_max = dc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    BenchSummary {
        total_secs,
        warmup_secs,
        prefill_min_tps: pf_min,
        prefill_median_tps: median(&pf),
        prefill_max_tps: pf_max,
        decode_min_tps: dc_min,
        decode_median_tps: median(&dc),
        decode_max_tps: dc_max,
    }
}

/// Load a saved JSON benchmark report for `--compare`.
pub fn load_report_json(path: &Path) -> Result<BenchReport> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read baseline report '{}'", path.display()))?;
    let report: BenchReport = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse baseline JSON '{}'", path.display()))?;
    Ok(report)
}

/// Write a benchmark report as pretty-printed JSON.
pub fn save_report_json(path: &Path, report: &BenchReport) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create output directory '{}'", parent.display())
            })?;
        }
    }
    let json = serde_json::to_string_pretty(report)?;
    fs::write(path, format!("{json}\n"))
        .with_context(|| format!("failed to write JSON report '{}'", path.display()))?;
    Ok(())
}
