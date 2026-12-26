//! Human-readable Splash-style request logging and small formatting helpers.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::engine::{FinishReason, GenerateStartInfo, GenerateStats};
use crate::output::OutputDelta;
use crate::tokenizer::ReasoningEffort;

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

pub(super) fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub(super) fn next_id(prefix: &str) -> String {
    let n = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{}-{n}", unix_timestamp())
}

// --- Splash-Style Inference Speed Logging ---

#[cfg(unix)]
fn local_hms() -> String {
    extern "C" {
        fn time(t: *mut i64) -> i64;
        fn localtime_r(timep: *const i64, result: *mut u64) -> *mut u64;
        fn strftime(s: *mut u8, max: usize, format: *const u8, tm: *const u64) -> usize;
    }
    let mut now: i64 = 0;
    let mut tm_buf = [0u64; 16]; // 128 bytes, 8-byte aligned (covers struct tm on macOS & Linux)
    let mut out = [0u8; 16];
    unsafe {
        time(&mut now);
        if !localtime_r(&now, tm_buf.as_mut_ptr()).is_null() {
            let n = strftime(
                out.as_mut_ptr(),
                out.len(),
                c"%H:%M:%S".as_ptr() as *const u8,
                tm_buf.as_ptr(),
            );
            if n > 0 && n <= out.len() {
                if let Ok(s) = std::str::from_utf8(&out[..n]) {
                    return s.to_string();
                }
            }
        }
    }
    let secs = unix_timestamp() % 86_400;
    format!(
        "{:02}:{:02}:{:02}",
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}

#[cfg(not(unix))]
fn local_hms() -> String {
    let secs = unix_timestamp() % 86_400;
    format!(
        "{:02}:{:02}:{:02}",
        secs / 3600,
        (secs % 3600) / 60,
        secs % 60
    )
}

pub(super) fn format_count(n: u64) -> String {
    let digits = n.to_string();
    let len = digits.len();
    if len <= 3 {
        return digits;
    }
    let mut out = String::with_capacity(len + (len - 1) / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

pub(super) fn format_rate(v: f64) -> String {
    let scaled = (v.max(0.0) * 10.0).round() as u64;
    format!("{}.{}", format_count(scaled / 10), scaled % 10)
}

pub(super) fn format_secs(secs: f64) -> String {
    let s = secs.max(0.0);
    if s < 10.0 {
        format!("{s:.2}s")
    } else {
        format!("{s:.1}s")
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct RequestLogMeta {
    pub(super) is_completion: bool,
    pub(super) reasoning_effort: Option<ReasoningEffort>,
    pub(super) num_tools: usize,
    pub(super) num_images: usize,
    pub(super) stream: bool,
}

pub(super) fn format_started_line(
    ts: &str,
    meta: &RequestLogMeta,
    info: &GenerateStartInfo,
) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(7);
    parts.push(format!("{ts} Started"));
    if meta.is_completion {
        parts.push("completion".to_string());
    }
    parts.push(format!("input {}", format_count(info.prompt_tokens as u64)));
    parts.push(format!(
        "cached {}",
        format_count(info.cached_prompt_tokens as u64)
    ));
    if meta.num_images > 0 {
        parts.push(format!("images {}", meta.num_images));
    }
    if let Some(effort) = meta.reasoning_effort {
        match effort {
            ReasoningEffort::None => parts.push("thinking off".to_string()),
            ReasoningEffort::Low => parts.push("effort low".to_string()),
            ReasoningEffort::High => parts.push("effort high".to_string()),
            ReasoningEffort::Max => parts.push("effort max".to_string()),
        }
    }
    if meta.num_tools > 0 {
        parts.push(format!("tools {}", meta.num_tools));
    }
    if meta.stream {
        parts.push("stream".to_string());
    }
    parts.join(" · ")
}

pub(super) fn format_done_line(
    ts: &str,
    stats: &GenerateStats,
    tool_calls_emitted: usize,
) -> String {
    if stats.finish_reason == FinishReason::Cancelled {
        let elapsed = stats.prefill_secs + stats.decode_secs;
        return format!("{ts} Cancelled · elapsed {}", format_secs(elapsed));
    }

    let mut parts: Vec<String> = Vec::with_capacity(8);
    parts.push(format!("{ts} Done"));
    parts.push(format!(
        "output {}",
        format_count(stats.completion_tokens as u64)
    ));
    if tool_calls_emitted > 0 {
        parts.push(format!("tools {tool_calls_emitted}"));
    }
    parts.push(format!("TTFT {}", format_secs(stats.prefill_secs)));

    let uncached = stats
        .prompt_tokens
        .saturating_sub(stats.cached_prompt_tokens);
    if uncached >= 2 {
        let eval_secs = if stats.prefill_eval_secs > 0.0 {
            stats.prefill_eval_secs
        } else {
            stats.prefill_secs
        };
        let pf_tps = uncached as f64 / eval_secs.max(1e-9);
        parts.push(format!("prefill {} tok/s", format_rate(pf_tps)));
    }

    let dec_steps = stats.completion_tokens.saturating_sub(1);
    if dec_steps > 0 {
        let dec_tps = dec_steps as f64 / stats.decode_secs.max(1e-9);
        parts.push(format!("decode {} tok/s", format_rate(dec_tps)));
    }

    if stats.mtp_steps > 0 {
        let acc =
            (100.0 * stats.mtp_accepted as f64 / stats.mtp_drafted.max(1) as f64).round() as u64;
        parts.push(format!("MTP {acc}%"));
    }

    if stats.ssd_read_bytes > 0 {
        parts.push(format!("experts {:.1}%", stats.expert_hit_pct));
    }

    if stats.finish_reason == FinishReason::Length {
        parts.push("length".to_string());
    }

    parts.join(" · ")
}

pub(super) fn format_cancelled_line(ts: &str, ttft_secs: Option<f64>, elapsed_secs: f64) -> String {
    match ttft_secs {
        Some(ttft) => format!(
            "{ts} Cancelled · TTFT {} · elapsed {}",
            format_secs(ttft),
            format_secs(elapsed_secs)
        ),
        None => format!("{ts} Cancelled · elapsed {}", format_secs(elapsed_secs)),
    }
}

pub(super) fn format_error_line(ts: &str, msg: &str) -> String {
    format!("{ts} Error · {msg}")
}

/// Logs Splash-style per-request `Started` / `Done` / `Cancelled` / `Error` lines to stderr,
/// including client-disconnect cancellation via `Drop`.
pub(super) struct RequestLogger {
    meta: RequestLogMeta,
    created_at: Instant,
    started_at: Option<Instant>,
    first_delta_secs: Option<f64>,
    tool_calls_emitted: usize,
    finished: bool,
}

impl RequestLogger {
    pub(super) fn new(meta: RequestLogMeta) -> Self {
        Self {
            meta,
            created_at: Instant::now(),
            started_at: None,
            first_delta_secs: None,
            tool_calls_emitted: 0,
            finished: false,
        }
    }

    pub(super) fn on_started(&mut self, info: &GenerateStartInfo) {
        self.started_at = Some(Instant::now());
        eprintln!("{}", format_started_line(&local_hms(), &self.meta, info));
    }

    pub(super) fn on_delta(&mut self, delta: &OutputDelta) {
        if self.first_delta_secs.is_none() {
            let base = self.started_at.unwrap_or(self.created_at);
            self.first_delta_secs = Some(base.elapsed().as_secs_f64());
        }
        if matches!(delta, OutputDelta::ToolCall(_)) {
            self.tool_calls_emitted += 1;
        }
    }

    pub(super) fn on_done(&mut self, stats: &GenerateStats) {
        self.finished = true;
        eprintln!(
            "{}",
            format_done_line(&local_hms(), stats, self.tool_calls_emitted)
        );
    }

    pub(super) fn on_error(&mut self, msg: &str) {
        self.finished = true;
        eprintln!("{}", format_error_line(&local_hms(), msg));
    }
}

impl Drop for RequestLogger {
    fn drop(&mut self) {
        if !self.finished {
            let base = self.started_at.unwrap_or(self.created_at);
            let elapsed = base.elapsed().as_secs_f64();
            eprintln!(
                "{}",
                format_cancelled_line(&local_hms(), self.first_delta_secs, elapsed)
            );
        }
    }
}
