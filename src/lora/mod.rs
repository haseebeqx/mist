//! Runtime LoRA / multi-LoRA adapter storage, loaders, and thread-safe registry.
//!
//! Guarantees:
//! - **Zero base-weight duplication**: base 60–240 GiB checkpoints stay immutable and shared in
//!   place; each adapter holds only its compact low-rank `(A, B^T)` F32 factors.
//! - **Strictly lossless & deterministic**: F32 accumulation with identical reduction order
//!   across single-token decode (`T=1`), MTP verify (`T=2..4`), batched prefill (`T>=2`), and
//!   heterogeneous multi-session continuous batching (`B>=2`).
//! - **Memory-accounted & hot-swappable**: every loaded adapter is charged to
//!   `MemoryAccount::Backend` and released automatically when the last `Arc<LoraAdapter>` drops
//!   (so unloading an adapter while requests are in flight is completely race-free).

mod load;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Result};
use serde::Serialize;

use crate::config::{BlockSpec, MistralParams};
use crate::memory::{self, MemoryAccount};
use crate::metal::MtlBuf;

pub use load::{load_lora_adapter, load_lora_adapter_with_metal};

/// Parsed CLI / startup specification for a LoRA adapter (`[NAME=]PATH[@SCALE]`).
#[derive(Debug, Clone, PartialEq)]
pub struct LoraSpec {
    pub name: Option<String>,
    pub path: PathBuf,
    pub scale: f32,
}

impl LoraSpec {
    /// Parse `[NAME=]PATH[@SCALE]` into a `LoraSpec`.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        ensure!(!trimmed.is_empty(), "empty --lora specification");

        // Split optional `NAME=PATH` only when the left side looks like an adapter name (no path
        // separators) so filenames containing `=` remain valid when passed without an alias.
        let (name, rest) = if let Some((lhs, rhs)) = trimmed.split_once('=') {
            let lhs_t = lhs.trim();
            if !lhs_t.is_empty() && !lhs_t.contains('/') && !lhs_t.contains('\\') {
                validate_adapter_name(lhs_t)?;
                (Some(lhs_t.to_string()), rhs.trim())
            } else {
                (None, trimmed)
            }
        } else {
            (None, trimmed)
        };
        ensure!(!rest.is_empty(), "missing adapter path in --lora '{raw}'");

        // Parse optional `@SCALE` suffix unless the entire unsplit string already exists on disk.
        let (path_str, scale) = if !Path::new(rest).exists() {
            if let Some((p_part, s_part)) = rest.rsplit_once('@') {
                if !p_part.is_empty() {
                    if let Ok(parsed_scale) = s_part.trim().parse::<f32>() {
                        ensure!(
                            parsed_scale.is_finite() && parsed_scale >= 0.0,
                            "invalid LoRA scale '{s_part}' in '{raw}' (must be finite and >= 0.0)"
                        );
                        (p_part.trim(), parsed_scale)
                    } else {
                        (rest, 1.0)
                    }
                } else {
                    (rest, 1.0)
                }
            } else {
                (rest, 1.0)
            }
        } else {
            (rest, 1.0)
        };

        let path = expand_tilde(Path::new(path_str));
        Ok(Self { name, path, scale })
    }

    /// Resolve the effective adapter name (explicit `name` or inferred from `path`).
    pub fn resolved_name(&self) -> Result<String> {
        if let Some(ref n) = self.name {
            validate_adapter_name(n)?;
            return Ok(n.clone());
        }
        infer_adapter_name(&self.path)
    }
}

pub fn validate_adapter_name(name: &str) -> Result<()> {
    let t = name.trim();
    ensure!(!t.is_empty(), "LoRA adapter name must not be empty");
    ensure!(
        !t.contains(':') && !t.chars().any(char::is_whitespace),
        "LoRA adapter name '{t}' must not contain whitespace or ':'"
    );
    Ok(())
}

pub fn infer_adapter_name(path: &Path) -> Result<String> {
    let stem = if path.is_file()
        || path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
            e.eq_ignore_ascii_case("gguf") || e.eq_ignore_ascii_case("safetensors")
        }) {
        path.file_stem().and_then(|s| s.to_str())
    } else {
        path.file_name().and_then(|s| s.to_str())
    };
    let raw = stem
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("lora");
    let sanitized: String = raw
        .chars()
        .map(|c| {
            if c == ':' || c.is_whitespace() {
                '_'
            } else {
                c
            }
        })
        .collect();
    validate_adapter_name(&sanitized)?;
    Ok(sanitized)
}

pub(crate) fn expand_tilde(p: &Path) -> PathBuf {
    let Some(s) = p.to_str() else {
        return p.to_path_buf();
    };
    if let Some(rest) = s.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return PathBuf::from(home).join(rest);
        }
    }
    p.to_path_buf()
}

/// On-disk adapter serialization format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraFormat {
    PeftSafetensors,
    Gguf,
}

impl LoraFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PeftSafetensors => "safetensors",
            Self::Gguf => "gguf",
        }
    }
}

/// Public serializable metadata about a loaded LoRA adapter.
#[derive(Debug, Clone, Serialize)]
pub struct LoraInfo {
    pub name: String,
    pub path: String,
    pub format: String,
    pub max_rank: usize,
    pub alpha: Option<f32>,
    pub scale: f32,
    pub num_modules: usize,
    pub has_embeddings: bool,
    pub has_lm_head: bool,
    pub memory_bytes: u64,
    pub fingerprint: String,
}

/// F32 matrix backing for LoRA factors (zero-copy UMA `MtlBuf` on GPU, CPU `Vec<f32>` in tests).
pub enum LoraMatrix {
    Metal(MtlBuf),
    Cpu(Vec<f32>),
}

impl LoraMatrix {
    pub fn from_f32(data: Vec<f32>, to_metal: bool) -> Result<Self> {
        if to_metal {
            let Some(buf) = MtlBuf::from_f32(&data) else {
                bail!(
                    "failed to allocate Metal buffer for LoRA factor ({} bytes)",
                    data.len() * 4
                );
            };
            Ok(Self::Metal(buf))
        } else {
            Ok(Self::Cpu(data))
        }
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        match self {
            Self::Metal(b) => b.byte_len() as u64,
            Self::Cpu(v) => (v.len() * 4) as u64,
        }
    }

    #[inline]
    pub fn mtl(&self) -> Option<&MtlBuf> {
        match self {
            Self::Metal(b) => Some(b),
            Self::Cpu(_) => None,
        }
    }

    #[inline]
    pub fn as_f32(&self) -> &[f32] {
        match self {
            Self::Metal(b) => b.as_f32(),
            Self::Cpu(v) => v.as_slice(),
        }
    }
}

/// Single low-rank linear delta `y += scale * B @ (A @ x)`.
///
/// - `a` has shape `[rank, in_features]` (row-major F32).
/// - `bt` has shape `[rank, out_features]` (transposed `B^T`, row-major F32) so Metal's
///   `lora_b_add_k` / `lora_b_add_multi_k` perform 100% unit-stride coalesced loads across output
///   rows `m` with deterministic sequential accumulation over `0..rank`.
pub struct LoraLinear {
    pub a: LoraMatrix,
    pub bt: LoraMatrix,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scale: f32,
}

impl LoraLinear {
    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.a.byte_len() + self.bt.byte_len()
    }
}

/// Low-rank token-embedding delta `emb[tok] += scale * B @ A[:, tok]`.
///
/// Stored on CPU (matching `EmbeddingTable::lookup_f32`) with:
/// - `a_tok_major`: `[vocab_size, rank]` for contiguous per-token row access
/// - `bt`: `[rank, dim]` for auto-vectorized NEON row accumulation
pub struct LoraEmbedding {
    pub a_tok_major: Vec<f32>,
    pub bt: Vec<f32>,
    pub vocab_size: usize,
    pub dim: usize,
    pub rank: usize,
    pub scale: f32,
}

impl LoraEmbedding {
    #[inline]
    pub fn byte_len(&self) -> u64 {
        ((self.a_tok_major.len() + self.bt.len()) * 4) as u64
    }

    /// Accumulate this embedding adapter's delta for `token_id` into `dst` (`len == dim`).
    #[inline]
    pub fn add_to_row(&self, token_id: usize, dst: &mut [f32]) {
        if token_id >= self.vocab_size || dst.len() < self.dim || self.rank == 0 {
            return;
        }
        let a_row = &self.a_tok_major[token_id * self.rank..(token_id + 1) * self.rank];
        let dim = self.dim;
        for (i, &av) in a_row.iter().enumerate() {
            let coeff = av * self.scale;
            if coeff == 0.0 {
                continue;
            }
            let b_row = &self.bt[i * dim..(i + 1) * dim];
            for (d, &bv) in dst[..dim].iter_mut().zip(b_row.iter()) {
                *d += coeff * bv;
            }
        }
    }
}

/// Addressable BF16 trunk linear projection slot inside a single NemoChonk block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoraBlockSlot {
    GdpWq,
    GdpWk,
    GdpWv,
    GdpWBeta,
    GdpWDecay,
    GdpWoGate,
    GdpWo,
    DsaWq,
    DsaWk,
    DsaWv,
    DsaWo,
    DsaIdxWqB,
    DsaIdxWk,
    DsaIdxWeightsProj,
    DenseW1,
    DenseW2,
    MoeGate,
    MoeDownProj,
    MoeUpProj,
    MoeSharedW1,
    MoeSharedW2,
}

/// All optional LoRA linear deltas attached to a single fused `BlockWeights` entry.
#[derive(Default)]
pub struct BlockLora {
    pub gdp_wq: Option<LoraLinear>,
    pub gdp_wk: Option<LoraLinear>,
    pub gdp_wv: Option<LoraLinear>,
    pub gdp_w_beta: Option<LoraLinear>,
    pub gdp_w_decay: Option<LoraLinear>,
    pub gdp_wo_gate: Option<LoraLinear>,
    pub gdp_wo: Option<LoraLinear>,

    pub dsa_wq: Option<LoraLinear>,
    pub dsa_wk: Option<LoraLinear>,
    pub dsa_wv: Option<LoraLinear>,
    pub dsa_wo: Option<LoraLinear>,
    pub dsa_idx_wq_b: Option<LoraLinear>,
    pub dsa_idx_wk: Option<LoraLinear>,
    pub dsa_idx_weights_proj: Option<LoraLinear>,

    pub dense_w1: Option<LoraLinear>,
    pub dense_w2: Option<LoraLinear>,

    pub moe_gate: Option<LoraLinear>,
    pub moe_down_proj: Option<LoraLinear>,
    pub moe_up_proj: Option<LoraLinear>,
    pub moe_shared_w1: Option<LoraLinear>,
    pub moe_shared_w2: Option<LoraLinear>,
}

impl BlockLora {
    pub fn get(&self, slot: LoraBlockSlot) -> Option<&LoraLinear> {
        match slot {
            LoraBlockSlot::GdpWq => self.gdp_wq.as_ref(),
            LoraBlockSlot::GdpWk => self.gdp_wk.as_ref(),
            LoraBlockSlot::GdpWv => self.gdp_wv.as_ref(),
            LoraBlockSlot::GdpWBeta => self.gdp_w_beta.as_ref(),
            LoraBlockSlot::GdpWDecay => self.gdp_w_decay.as_ref(),
            LoraBlockSlot::GdpWoGate => self.gdp_wo_gate.as_ref(),
            LoraBlockSlot::GdpWo => self.gdp_wo.as_ref(),
            LoraBlockSlot::DsaWq => self.dsa_wq.as_ref(),
            LoraBlockSlot::DsaWk => self.dsa_wk.as_ref(),
            LoraBlockSlot::DsaWv => self.dsa_wv.as_ref(),
            LoraBlockSlot::DsaWo => self.dsa_wo.as_ref(),
            LoraBlockSlot::DsaIdxWqB => self.dsa_idx_wq_b.as_ref(),
            LoraBlockSlot::DsaIdxWk => self.dsa_idx_wk.as_ref(),
            LoraBlockSlot::DsaIdxWeightsProj => self.dsa_idx_weights_proj.as_ref(),
            LoraBlockSlot::DenseW1 => self.dense_w1.as_ref(),
            LoraBlockSlot::DenseW2 => self.dense_w2.as_ref(),
            LoraBlockSlot::MoeGate => self.moe_gate.as_ref(),
            LoraBlockSlot::MoeDownProj => self.moe_down_proj.as_ref(),
            LoraBlockSlot::MoeUpProj => self.moe_up_proj.as_ref(),
            LoraBlockSlot::MoeSharedW1 => self.moe_shared_w1.as_ref(),
            LoraBlockSlot::MoeSharedW2 => self.moe_shared_w2.as_ref(),
        }
    }

    pub(crate) fn slot_mut(&mut self, slot: LoraBlockSlot) -> &mut Option<LoraLinear> {
        match slot {
            LoraBlockSlot::GdpWq => &mut self.gdp_wq,
            LoraBlockSlot::GdpWk => &mut self.gdp_wk,
            LoraBlockSlot::GdpWv => &mut self.gdp_wv,
            LoraBlockSlot::GdpWBeta => &mut self.gdp_w_beta,
            LoraBlockSlot::GdpWDecay => &mut self.gdp_w_decay,
            LoraBlockSlot::GdpWoGate => &mut self.gdp_wo_gate,
            LoraBlockSlot::GdpWo => &mut self.gdp_wo,
            LoraBlockSlot::DsaWq => &mut self.dsa_wq,
            LoraBlockSlot::DsaWk => &mut self.dsa_wk,
            LoraBlockSlot::DsaWv => &mut self.dsa_wv,
            LoraBlockSlot::DsaWo => &mut self.dsa_wo,
            LoraBlockSlot::DsaIdxWqB => &mut self.dsa_idx_wq_b,
            LoraBlockSlot::DsaIdxWk => &mut self.dsa_idx_wk,
            LoraBlockSlot::DsaIdxWeightsProj => &mut self.dsa_idx_weights_proj,
            LoraBlockSlot::DenseW1 => &mut self.dense_w1,
            LoraBlockSlot::DenseW2 => &mut self.dense_w2,
            LoraBlockSlot::MoeGate => &mut self.moe_gate,
            LoraBlockSlot::MoeDownProj => &mut self.moe_down_proj,
            LoraBlockSlot::MoeUpProj => &mut self.moe_up_proj,
            LoraBlockSlot::MoeSharedW1 => &mut self.moe_shared_w1,
            LoraBlockSlot::MoeSharedW2 => &mut self.moe_shared_w2,
        }
    }
}

/// Complete loaded LoRA adapter ready for zero-copy runtime application.
pub struct LoraAdapter {
    pub info: LoraInfo,
    pub fingerprint: [u8; 32],
    pub max_rank: usize,
    pub tok_embeddings: Option<LoraEmbedding>,
    pub blocks: Vec<BlockLora>,
    pub output: Option<LoraLinear>,
    pub(crate) charged_bytes: u64,
}

impl LoraAdapter {
    #[inline]
    pub fn block_slot(&self, block_idx: usize, slot: LoraBlockSlot) -> Option<&LoraLinear> {
        self.blocks.get(block_idx).and_then(|b| b.get(slot))
    }

    #[inline]
    pub fn has_lm_head(&self) -> bool {
        self.output.is_some()
    }

    /// Load a LoRA adapter from disk (auto-detects PEFT/Mistral safetensors or GGUF) and upload
    /// its linear factors to zero-copy UMA Metal buffers.
    pub fn load(
        name: String,
        path: &Path,
        scale: f32,
        params: &MistralParams,
        blocks_spec: &[BlockSpec],
    ) -> Result<Self> {
        load_lora_adapter(name, path, scale, params, blocks_spec)
    }
}

impl std::fmt::Debug for LoraAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoraAdapter")
            .field("name", &self.info.name)
            .field("max_rank", &self.max_rank)
            .field("num_modules", &self.info.num_modules)
            .field("memory_bytes", &self.info.memory_bytes)
            .finish()
    }
}

impl Drop for LoraAdapter {
    fn drop(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::Backend, self.charged_bytes);
            self.charged_bytes = 0;
        }
    }
}

/// Outcome of resolving an HTTP/CLI `model` string against the base model and loaded LoRAs.
#[derive(Clone)]
pub enum ModelResolution {
    /// Run the unmodified base model.
    Base,
    /// Run the specified loaded LoRA adapter on top of the shared base weights.
    Lora(Arc<LoraAdapter>),
}

/// Live registry of loaded runtime LoRA adapters (keyed by unique adapter name).
#[derive(Default)]
pub struct LoraRegistry {
    adapters: BTreeMap<String, Arc<LoraAdapter>>,
}

impl LoraRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    pub fn total_memory_bytes(&self) -> u64 {
        self.adapters
            .values()
            .map(|a| a.info.memory_bytes)
            .sum::<u64>()
    }

    pub fn insert(&mut self, base_model_id: &str, adapter: Arc<LoraAdapter>) -> Result<()> {
        let name = adapter.info.name.as_str();
        validate_adapter_name(name)?;
        if name == base_model_id {
            bail!("LoRA adapter name '{name}' conflicts with base model ID");
        }
        if self.adapters.contains_key(name) {
            bail!("LoRA adapter '{name}' is already loaded (unload it first)");
        }
        self.adapters.insert(name.to_string(), adapter);
        Ok(())
    }

    pub fn remove(&mut self, name: &str) -> Option<Arc<LoraAdapter>> {
        self.adapters.remove(name)
    }

    pub fn get(&self, name: &str) -> Option<Arc<LoraAdapter>> {
        self.adapters.get(name).cloned()
    }

    pub fn list_info(&self) -> Vec<LoraInfo> {
        self.adapters.values().map(|a| a.info.clone()).collect()
    }

    /// Resolve a `model` parameter from OpenAI/Anthropic API requests:
    /// - `None` / empty / `base_model_id` -> `Ok(ModelResolution::Base)`
    /// - `<adapter_name>` (when loaded) -> `Ok(ModelResolution::Lora(adapter))`
    /// - `<base_model_id>:<adapter_name>` -> `Ok(ModelResolution::Lora(adapter))` or `Err` if missing
    /// - Explicit `explicit_lora` override -> `Ok(ModelResolution::Lora(adapter))` or `Err` if missing
    /// - Any other generic alias (e.g. `gpt-4o`, `claude-sonnet-*`) -> `Ok(ModelResolution::Base)`
    pub fn resolve_request(
        &self,
        base_model_id: &str,
        model_param: Option<&str>,
        explicit_lora: Option<&str>,
    ) -> Result<ModelResolution> {
        if let Some(raw_lora) = explicit_lora.map(str::trim).filter(|s| !s.is_empty()) {
            let adapter = self
                .get(raw_lora)
                .ok_or_else(|| anyhow::anyhow!("LoRA adapter '{raw_lora}' is not loaded"))?;
            return Ok(ModelResolution::Lora(adapter));
        }
        let Some(raw_model) = model_param.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(ModelResolution::Base);
        };
        if raw_model == base_model_id {
            return Ok(ModelResolution::Base);
        }
        if let Some(adapter) = self.get(raw_model) {
            return Ok(ModelResolution::Lora(adapter));
        }
        if let Some(suffix) = raw_model
            .strip_prefix(base_model_id)
            .and_then(|rest| rest.strip_prefix(':'))
        {
            if suffix.is_empty() {
                return Ok(ModelResolution::Base);
            }
            let adapter = self
                .get(suffix)
                .ok_or_else(|| anyhow::anyhow!("LoRA adapter '{suffix}' is not loaded"))?;
            return Ok(ModelResolution::Lora(adapter));
        }
        Ok(ModelResolution::Base)
    }

    /// Strict lookup for `GET /v1/models/{id}`: matches exact adapter name or `<base>:<adapter>`.
    pub fn find_by_model_id(&self, base_model_id: &str, requested: &str) -> Option<LoraInfo> {
        if let Some(a) = self.adapters.get(requested) {
            return Some(a.info.clone());
        }
        if let Some(suffix) = requested
            .strip_prefix(base_model_id)
            .and_then(|rest| rest.strip_prefix(':'))
        {
            return self.adapters.get(suffix).map(|a| a.info.clone());
        }
        None
    }
}
