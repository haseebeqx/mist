//! Core thread-safe `mist` inference engine running on a dedicated high-QoS worker thread.
//!
//! Locks in the empirically winning strictly-lossless Apple Silicon stack:
//! - Direct Metal 3 GPU (`MTLResidencySet`, `MTLFunctionConstantValues`, MLX Steel `64x64`/`32x64`
//!   GEMM, single-launch pointer-table MoE gather, on-GPU GDP & 32-core batched exact Top-K,
//!   PagedAttention KV, FlashSampling LM-head, `fastMathEnabled = NO`)
//! - 1-Blob APFS-aligned contiguous expert store (`~/.cache/mist/experts_<fp>.blob`) + single-slab
//!   UMA recycler + live 16 KiB compressor-aware auto-headroom
//! - BLAKE3 Paged Radix SSD Prefix Cache (`HiState v3` + bit-exact `SplitZip` F32 KV)
//! - Native MTP-3 + FR-Spec Top-32K + Per-Step Confidence-Gated `Bayes-SVIP` speculative decoding
//! - On-demand Pixtral Vision Tower (freed immediately after encoding)

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, RwLock};

use anyhow::{Context, Result};
use serde::Serialize;
use tokio::sync::mpsc;

use crate::bench::{BenchConfig, BenchEvent};
use crate::config::{BlockSpec, MistralParams, VisionEncoderConfig};
use crate::constrained::{CompiledConstraint, ConstrainedEngine, ConstrainedSpec};
use crate::lora::{
    infer_adapter_name, LoraAdapter, LoraInfo, LoraRegistry, LoraSpec, ModelResolution,
};
use crate::memory::MemorySnapshot;
use crate::output::OutputDelta;
use crate::prompt::RawChatMessage;
use crate::sampler::ToolChoice;
use crate::state::{ModelState, PrefixCacheDiskConfig, StorageStats, StorageTelemetry};
use crate::tokenizer::{ModelSettings, TekkenTokenizer};
use crate::weights::MemoryPlan;

const FR_SPEC_VOCAB: usize = 32_768;
const MAX_MTP_DEPTH: usize = 3;
const MAX_METAL_PREFILL_CHUNK: usize = 8192;
const MIN_PREFILL_CHUNK: usize = 16;

/// Errors raised by the top-level batched prefill scratch reservation happen before any
/// sequence-state mutation, so we can safely retry the same tokens with a smaller chunk.
fn is_retryable_batch_scratch_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}");
    msg.contains("Metal batch scratch")
}

/// Configuration for initializing the `mist` engine.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Hugging Face model handle (`org/model` or `org/model@revision`, resolved from the local HF
    /// cache) or checkpoint directory (`params.json`, `tekken.json`, `consolidated*.safetensors`).
    /// Auto-detected from the local Hugging Face cache when `None`.
    pub model_dir: Option<PathBuf>,
    /// Optional explicit path to a Pixtral vision sidecar (`mmproj-*.gguf`) for GGUF checkpoints.
    /// Auto-discovered next to the model when `None`.
    pub mmproj_path: Option<PathBuf>,
    /// Optional explicit path to a NemoChonk MTP sidecar (`mtp-*.gguf`) for GGUF checkpoints.
    /// Auto-discovered next to the model when `None`.
    pub mtp_path: Option<PathBuf>,
    /// Explicit RAM headroom in bytes (`None` = live 16 KiB compressor-aware auto-headroom).
    pub headroom_bytes: Option<u64>,
    /// Directory for BLAKE3 Paged Radix SSD Prefix Cache (`None` disables disk persistence).
    pub prefix_cache_dir: Option<PathBuf>,
    /// SSD endurance & disk persistence policy for `HiState v3` prefix caching.
    pub prefix_cache_disk: PrefixCacheDiskConfig,
    /// Maximum concurrent active sessions (`None` = auto-calibrated by RAM & expert residency:
    /// `4` on Deep-NVMe / `<=40 GiB`, `8` on `48–96 GiB`, `16` on `128+ GiB`).
    pub max_sessions: Option<usize>,
    /// Optional runtime LoRA adapters to preload at startup (`--lora [NAME=]PATH[@SCALE]`).
    pub loras: Vec<LoraSpec>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            mmproj_path: None,
            mtp_path: None,
            headroom_bytes: None,
            prefix_cache_dir: default_prefix_cache_dir(),
            prefix_cache_disk: PrefixCacheDiskConfig::default(),
            max_sessions: None,
            loras: Vec::new(),
        }
    }
}

pub fn default_prefix_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/mist/prefix-cache"))
}

/// Static metadata about the loaded model and hardware placement plan.
#[derive(Debug, Clone, Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub model_dir: String,
    pub backend: String,
    pub vocab_size: usize,
    pub max_context: usize,
    pub max_sessions: usize,
    pub has_vision: bool,
    pub has_mtp: bool,
    pub total_ram_bytes: u64,
    pub headroom_bytes: u64,
    pub trunk_bytes: u64,
    pub expert_budget_bytes: u64,
    pub est_cached_experts: usize,
    pub total_experts: usize,
    pub scale_mode: String,
    pub load_secs: f64,
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub seed: Option<u64>,
    pub stop: Vec<String>,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub tool_choice: ToolChoice,
    pub constraint: Option<CompiledConstraint>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 2048,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: None,
            stop: Vec::new(),
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            logprobs: false,
            top_logprobs: 0,
            tool_choice: ToolChoice::Auto,
            constraint: None,
        }
    }
}

/// Telemetry returned by `EngineHandle::release_memory` (`POST /v1/memory/release`).
#[derive(Debug, Clone, Serialize)]
pub struct MemoryReleaseResult {
    pub freed_bytes: u64,
    pub before: Option<MemorySnapshot>,
    pub after: Option<MemorySnapshot>,
}

#[derive(Debug, Clone)]
pub enum PromptInput {
    Chat {
        messages: Vec<RawChatMessage>,
        system: Option<String>,
        tools_json: Option<String>,
        settings: ModelSettings,
    },
    Completion {
        prompt: String,
        suffix: Option<String>,
        images: Vec<String>,
    },
    InteractiveTurn {
        text: String,
        images: Vec<String>,
        system: Option<String>,
        settings: ModelSettings,
    },
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub input: PromptInput,
    pub sampling: SamplingParams,
    /// When `true` (interactive chat), preserves `ModelState` across turns.
    /// When `false` (stateless HTTP / one-shot), resets state and uses `HiStatePrefixCache`.
    pub use_session_state: bool,
    pub log_vision: bool,
    /// Optional runtime LoRA adapter applied on top of shared immutable base weights.
    pub lora: Option<Arc<LoraAdapter>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    Cancelled,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop | Self::Cancelled => "stop",
            Self::Length => "length",
            Self::ToolCalls => "tool_calls",
        }
    }

    pub fn as_anthropic_str(self, has_stop_sequence: bool) -> &'static str {
        match self {
            Self::ToolCalls => "tool_use",
            Self::Length => "max_tokens",
            Self::Stop if has_stop_sequence => "stop_sequence",
            Self::Stop | Self::Cancelled => "end_turn",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct GenerateStartInfo {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateStats {
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub completion_tokens: usize,
    pub finish_reason: FinishReason,
    pub stop_sequence: Option<String>,
    pub prefill_secs: f64,
    pub prefill_eval_secs: f64,
    pub decode_secs: f64,
    pub mtp_steps: u64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
    pub expert_hit_pct: f64,
    pub ssd_read_bytes: u64,
    pub ssd_write_bytes: u64,
    pub state_bytes: usize,
    pub cow_shared_kv_bytes: usize,
}

#[derive(Debug, Clone)]
pub enum GenerateEvent {
    Started(GenerateStartInfo),
    Delta(OutputDelta),
    Done(GenerateStats),
    Error(String),
}

enum WorkerCommand {
    Generate {
        req: GenerateRequest,
        tx: mpsc::UnboundedSender<GenerateEvent>,
    },
    Bench {
        cfg: BenchConfig,
        tx: mpsc::UnboundedSender<BenchEvent>,
    },
    ResetSession {
        reply: std_mpsc::SyncSender<()>,
    },
    ReleaseMemory {
        reply: std_mpsc::SyncSender<MemoryReleaseResult>,
    },
    Shutdown,
}

pub(super) struct EngineReady {
    pub(super) info: ModelInfo,
    pub(super) params: Arc<MistralParams>,
    pub(super) blocks_spec: Arc<Vec<BlockSpec>>,
    pub(super) tokenizer: Arc<TekkenTokenizer>,
    pub(super) vision_cfg: Option<VisionEncoderConfig>,
    pub(super) active_sessions: Arc<AtomicUsize>,
    pub(super) queued_sessions: Arc<AtomicUsize>,
    pub(super) storage_telemetry: Arc<StorageTelemetry>,
    pub(super) loras: Arc<RwLock<LoraRegistry>>,
}

/// Live concurrent-session telemetry snapshot.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct ConcurrencyStats {
    pub active_sessions: usize,
    pub queued_sessions: usize,
    pub max_sessions: usize,
}

/// Thread-safe, clonable handle to the loaded `mist` inference engine.
#[derive(Clone)]
pub struct EngineHandle {
    info: Arc<ModelInfo>,
    params: Arc<MistralParams>,
    blocks_spec: Arc<Vec<BlockSpec>>,
    tokenizer: Arc<TekkenTokenizer>,
    vision_cfg: Option<VisionEncoderConfig>,
    tx: std_mpsc::Sender<WorkerCommand>,
    shutdown: Arc<AtomicBool>,
    active_sessions: Arc<AtomicUsize>,
    queued_sessions: Arc<AtomicUsize>,
    storage_telemetry: Arc<StorageTelemetry>,
    loras: Arc<RwLock<LoraRegistry>>,
    constrained: Arc<ConstrainedEngine>,
}

impl EngineHandle {
    /// Load the model on a dedicated high-QoS worker thread and return a ready handle.
    pub fn spawn(cfg: EngineConfig) -> Result<Self> {
        let (ready_tx, ready_rx) = std_mpsc::sync_channel::<Result<EngineReady>>(1);
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCommand>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = Arc::clone(&shutdown);

        std::thread::Builder::new()
            .name("mist-engine".into())
            .spawn(move || {
                worker::run_engine_worker(cfg, ready_tx, cmd_rx, worker_shutdown);
            })
            .context("failed to spawn mist engine worker thread")?;

        let ready = ready_rx
            .recv()
            .context("mist engine worker exited unexpectedly during startup")??;

        let constrained = Arc::new(ConstrainedEngine::new(Arc::clone(&ready.tokenizer)));
        Ok(Self {
            info: Arc::new(ready.info),
            params: ready.params,
            blocks_spec: ready.blocks_spec,
            tokenizer: ready.tokenizer,
            vision_cfg: ready.vision_cfg,
            tx: cmd_tx,
            shutdown,
            active_sessions: ready.active_sessions,
            queued_sessions: ready.queued_sessions,
            storage_telemetry: ready.storage_telemetry,
            loras: ready.loras,
            constrained,
        })
    }

    /// Compile and validate a token-level `llguidance` constraint against the loaded Tekken
    /// tokenizer (lazy-initializing `TokTrie` on first constrained request).
    pub fn compile_constraint(&self, spec: &ConstrainedSpec) -> Result<Option<CompiledConstraint>> {
        self.constrained.compile(spec)
    }

    pub fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    /// List metadata for all currently loaded runtime LoRA adapters.
    pub fn list_loras(&self) -> Vec<LoraInfo> {
        self.loras.read().map(|r| r.list_info()).unwrap_or_default()
    }

    /// Look up a loaded LoRA adapter by name.
    pub fn get_lora(&self, name: &str) -> Option<Arc<LoraAdapter>> {
        self.loras.read().ok().and_then(|r| r.get(name))
    }

    /// Resolve a request `model` string (and optional explicit `lora` name) against the base
    /// model and loaded LoRA registry.
    pub fn resolve_model(
        &self,
        model_param: Option<&str>,
        explicit_lora: Option<&str>,
    ) -> Result<ModelResolution> {
        let guard = self
            .loras
            .read()
            .map_err(|_| anyhow::anyhow!("LoRA registry lock poisoned"))?;
        guard.resolve_request(&self.info.id, model_param, explicit_lora)
    }

    /// Strict lookup for `GET /v1/models/{id}`.
    pub fn find_lora_by_model_id(&self, requested: &str) -> Option<LoraInfo> {
        self.loras
            .read()
            .ok()
            .and_then(|r| r.find_by_model_id(&self.info.id, requested))
    }

    /// Hot-load a LoRA adapter from disk (PEFT/Mistral safetensors or GGUF) onto shared Metal
    /// buffers without duplicating or interrupting the base checkpoint.
    pub fn load_lora(&self, name: Option<String>, path: &Path, scale: f32) -> Result<LoraInfo> {
        if self.shutdown.load(Ordering::Acquire) {
            anyhow::bail!("mist engine is shutting down");
        }
        let resolved_name = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_string(),
            _ => infer_adapter_name(path)?,
        };
        // Fast-fail duplicate/conflicting name before reading weights from disk.
        {
            let guard = self
                .loras
                .read()
                .map_err(|_| anyhow::anyhow!("LoRA registry lock poisoned"))?;
            if resolved_name == self.info.id {
                anyhow::bail!("LoRA adapter name '{resolved_name}' conflicts with base model ID");
            }
            if guard.get(&resolved_name).is_some() {
                anyhow::bail!("LoRA adapter '{resolved_name}' is already loaded (unload it first)");
            }
        }
        let adapter = Arc::new(LoraAdapter::load(
            resolved_name,
            path,
            scale,
            &self.params,
            &self.blocks_spec,
        )?);
        let info = adapter.info.clone();
        let mut guard = self
            .loras
            .write()
            .map_err(|_| anyhow::anyhow!("LoRA registry lock poisoned"))?;
        guard.insert(&self.info.id, adapter)?;
        Ok(info)
    }

    /// Hot-unload a LoRA adapter by name. Any in-flight sessions holding an `Arc<LoraAdapter>`
    /// finish safely and release its Metal buffers and memory charge automatically upon drop.
    pub fn unload_lora(&self, name: &str) -> Result<LoraInfo> {
        let mut guard = self
            .loras
            .write()
            .map_err(|_| anyhow::anyhow!("LoRA registry lock poisoned"))?;
        let removed = guard
            .remove(name)
            .ok_or_else(|| anyhow::anyhow!("LoRA adapter '{name}' is not loaded"))?;
        Ok(removed.info.clone())
    }

    pub fn storage_stats(&self) -> StorageStats {
        self.storage_telemetry.snapshot()
    }

    pub fn concurrency_stats(&self) -> ConcurrencyStats {
        ConcurrencyStats {
            active_sessions: self.active_sessions.load(Ordering::Relaxed),
            queued_sessions: self.queued_sessions.load(Ordering::Relaxed),
            max_sessions: self.info.max_sessions,
        }
    }

    /// Count exact prompt tokens without running inference or loading the vision tower.
    pub fn count_tokens(&self, input: &PromptInput) -> Result<usize> {
        crate::prompt::count_prompt_tokens(&self.tokenizer, self.vision_cfg.as_ref(), input)
    }

    /// Enqueue a generation request and receive a live stream of structured events.
    /// Dropping the returned receiver immediately cancels in-flight generation.
    pub fn generate(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>> {
        if self.shutdown.load(Ordering::Acquire) {
            anyhow::bail!("mist engine is shutting down");
        }
        let (tx, rx) = mpsc::unbounded_channel();
        self.tx
            .send(WorkerCommand::Generate { req, tx })
            .map_err(|_| anyhow::anyhow!("mist engine worker is no longer running"))?;
        Ok(rx)
    }

    /// Enqueue a context-frontier benchmark sweep and stream live per-frontier events.
    /// Dropping the returned receiver immediately cancels an in-flight benchmark.
    pub fn bench(&self, cfg: BenchConfig) -> Result<mpsc::UnboundedReceiver<BenchEvent>> {
        if self.shutdown.load(Ordering::Acquire) {
            anyhow::bail!("mist engine is shutting down");
        }
        let (tx, rx) = mpsc::unbounded_channel();
        self.tx
            .send(WorkerCommand::Bench { cfg, tx })
            .map_err(|_| anyhow::anyhow!("mist engine worker is no longer running"))?;
        Ok(rx)
    }

    /// Reset persistent interactive session state.
    pub fn reset_session(&self) -> Result<()> {
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        self.tx
            .send(WorkerCommand::ResetSession { reply: reply_tx })
            .map_err(|_| anyhow::anyhow!("mist engine worker is no longer running"))?;
        reply_rx
            .recv()
            .context("mist engine worker closed during reset")?;
        Ok(())
    }

    /// Release reclaimable caches (expert LRU, MTP experts, prefix RAM, idle Metal scratch,
    /// and free macOS allocator pages) back to the OS on demand.
    pub fn release_memory(&self) -> Result<MemoryReleaseResult> {
        if self.shutdown.load(Ordering::Acquire) {
            anyhow::bail!("mist engine is shutting down");
        }
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        self.tx
            .send(WorkerCommand::ReleaseMemory { reply: reply_tx })
            .map_err(|_| anyhow::anyhow!("mist engine worker is no longer running"))?;
        reply_rx
            .recv()
            .context("mist engine worker closed during memory release")
    }

    /// Gracefully stop the background engine worker thread and cancel any in-flight generation.
    pub fn shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        let _ = self.tx.send(WorkerCommand::Shutdown);
    }
}

/// Derive max context from the planned RAM budget, accounting for Exp 32 split-tiered Metal KV
/// (where `idx_k` stays in RAM while `K+V` is capped at `MIST_KV_RAM_BUDGET` and spills to NVMe,
/// unlocking the full 1,048,576-token window on 32-128 GiB Macs!).
fn derive_max_context(
    params: &MistralParams,
    n_gdp: usize,
    n_dsa: usize,
    has_mtp: bool,
    plan: &MemoryPlan,
) -> usize {
    let model_max = params.max_position_embeddings.max(1) as u64;
    let layers = n_dsa.saturating_add(usize::from(has_mtp)) as u64;
    let kv_elem = 4u64;
    let ik_per_token = layers.saturating_mul(params.dsa.head_dim as u64 * 4);
    let kv_per_token =
        layers.saturating_mul((2usize.saturating_mul(params.head_dim)) as u64 * kv_elem);
    let per_token = ik_per_token.saturating_add(kv_per_token);
    if per_token == 0 {
        return model_max.min(usize::MAX as u64) as usize;
    }
    let fixed_state = ModelState::estimated_bytes(params, n_gdp, n_dsa, 2048);
    let state_budget = plan
        .ram_budget_bytes
        .saturating_sub(plan.trunk_bytes)
        .saturating_sub(MemoryPlan::PROCESS_OVERHEAD_BYTES);
    let variable = state_budget.saturating_sub(fixed_state);

    let max_kv_pages = crate::state::resolve_kv_ram_pages_per_layer(layers.max(1) as usize);
    let tokens = if max_kv_pages == usize::MAX {
        2048u64.saturating_add(variable / per_token)
    } else {
        let kv_pg_bytes = (crate::state::MetalDsaState::KV_FLOATS_PER_PAGE as u64) * kv_elem;
        let kv_cap_bytes = layers.saturating_mul((max_kv_pages as u64).saturating_mul(kv_pg_bytes));
        let cap_tokens =
            (max_kv_pages as u64).saturating_mul(crate::state::MetalDsaState::PAGE_TOKENS as u64);
        let ram_needed_at_cap = cap_tokens
            .saturating_mul(ik_per_token)
            .saturating_add(kv_cap_bytes);
        if variable >= ram_needed_at_cap && ik_per_token > 0 {
            let extra_after_cap = (variable - ram_needed_at_cap) / ik_per_token;
            cap_tokens.saturating_add(extra_after_cap)
        } else {
            2048u64.saturating_add(variable / per_token)
        }
    };
    let floor = 2048u64.min(model_max);
    tokens.min(model_max).max(floor).min(usize::MAX as u64) as usize
}

pub(crate) fn infer_model_id(model_dir: &Path) -> String {
    // Handle Hugging Face snapshot paths like .../models--org--Name/snapshots/<hash>
    let mut cur = Some(model_dir);
    while let Some(p) = cur {
        if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
            if let Some(rest) = name.strip_prefix("models--") {
                return rest.replace("--", "/");
            }
        }
        cur = p.parent();
    }
    let raw = model_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mist-model");
    raw.strip_suffix(".gguf")
        .or_else(|| raw.strip_suffix(".GGUF"))
        .unwrap_or(raw)
        .to_string()
}

mod bench;
mod generate;
mod scheduler;
#[cfg(test)]
mod tests;
mod worker;
