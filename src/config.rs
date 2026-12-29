//! Mistral `params.json` schema parsing, block-pattern expansion and validation.

use std::fs;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;

/// Official Mistral `params.json` schema for MXFP4 NemoChonk checkpoints.
#[derive(Debug, Clone, Deserialize)]
pub struct MistralParams {
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub norm_eps: f32,
    pub vocab_size: usize,
    #[allow(dead_code)]
    #[serde(default)]
    pub tied_embeddings: bool,
    #[allow(dead_code)]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub nope: Option<String>,
    pub dsa: DsaConfig,
    pub moe: MoeConfig,
    pub hybrid_layer_pattern: String,
    pub ffn_type: String,
    pub squared_relu_tanh_clamp_scale: f32,
    #[allow(dead_code)]
    #[serde(default)]
    pub unemb_logits_in_fp32: bool,
    pub gdp: GdpConfig,
    pub residual: ResidualConfig,
    #[serde(default)]
    pub vision_encoder: Option<VisionEncoderConfig>,
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    #[serde(default)]
    pub converted: Option<ConvertedConfig>,
}

/// Official Mistral `mtp` configuration in `params.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct MtpConfig {
    #[allow(dead_code)]
    #[serde(default = "default_mtp_depth")]
    pub depth: usize,
    #[serde(default)]
    pub shortcut_moe: bool,
}

fn default_mtp_depth() -> usize {
    3
}

/// Official Mistral / Pixtral `vision_encoder` configuration in `params.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct VisionEncoderConfig {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mm_projector_id: String,
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub num_channels: usize,
    #[allow(dead_code)]
    pub image_size: usize,
    pub max_image_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    #[serde(default)]
    pub add_pre_mm_projector_layer_norm: bool,
    #[allow(dead_code)]
    #[serde(default)]
    pub adapter_bias: bool,
    #[serde(default)]
    pub projector_gelu_tanh_approximate: bool,
}

impl VisionEncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn effective_patch_size(&self) -> usize {
        self.patch_size * self.spatial_merge_size
    }

    /// Estimate resident BF16 + F32 bytes for the Pixtral vision tower + patch merger + adapter.
    pub fn estimate_bytes(&self, text_dim: usize) -> u64 {
        let d = self.hidden_size as u64;
        let inter = self.intermediate_size as u64;
        let layers = self.num_hidden_layers as u64;
        let ps = self.patch_size as u64;
        let ch = self.num_channels as u64;
        let s = self.spatial_merge_size as u64;
        let td = text_dim as u64;
        let bf16 = 2u64;
        let f32b = 4u64;

        let patch_conv = d * ch * ps * ps * bf16;
        let ln_pre = d * f32b;
        let per_layer_bf16 = (4 * d * d + 3 * inter * d) * bf16;
        let per_layer_f32 = 2 * d * f32b;
        let pre_mm_norm = if self.add_pre_mm_projector_layer_norm {
            d * f32b
        } else {
            0
        };
        let patch_merger = d * (d * s * s) * bf16;
        let adapter = (td * d + td * td) * bf16;

        patch_conv
            + ln_pre
            + layers * (per_layer_bf16 + per_layer_f32)
            + pre_mm_norm
            + patch_merger
            + adapter
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    #[allow(dead_code)]
    #[serde(default)]
    pub rope_head_dim: usize,
    pub norm_eps: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
    #[serde(default)]
    pub expert_latent_rms_norm: bool,
    #[serde(default)]
    pub shortcut_moe_pos1: bool,
    pub experts_fake_quant: String,
    pub renorm_strategy: String,
    #[allow(dead_code)]
    #[serde(default)]
    pub use_load_balancing_bias: bool,
    pub router_bias_space: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub output_gate: String,
    pub decay: GdpDecayConfig,
    pub num_householder: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GdpDecayConfig {
    pub activation: String,
    #[serde(default)]
    pub lower_bound: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResidualConfig {
    pub wide_residual: WideResidualConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct WideResidualConfig {
    pub num_residuals: usize,
    #[serde(default)]
    pub wide_embedding: bool,
    pub retention: RetentionConfig,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RetentionConfig {
    pub max_forget: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConvertedConfig {
    #[serde(rename = "PackMxfp4RoutedExperts", default)]
    pub pack_mxfp4_routed_experts: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerKind {
    /// `M`: Gated DeltaProduct linear attention
    Gdp,
    /// `*`: DeepSeek Sparse Attention (MQA + Lightning Indexer)
    Dsa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FfnKind {
    None,
    /// `-`: Dense FFN
    Dense,
    /// `E`: Shortcut Latent MoE with MXFP4 routed experts + BF16 shared expert
    Moe,
}

/// One fused block parsed from `hybrid_layer_pattern` (`[M*][-E]?`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockSpec {
    /// Block index in `0..blocks.len()` (0..40 for Nano-95B).
    pub block_idx: usize,
    /// Original layer index in checkpoint `layers.{mixer_layer_idx}.*`.
    pub mixer_layer_idx: usize,
    /// Original layer index for FFN weights:
    /// - For `M-`, the dense FFN lives at `mixer_layer_idx + 1`.
    /// - For `ME` / `*E`, the MoE weights are already co-located at `mixer_layer_idx`!
    pub ffn_layer_idx: Option<usize>,
    pub mixer: MixerKind,
    pub ffn: FfnKind,
    /// Index into GDP layer states (0..32) if `mixer == Gdp`.
    pub gdp_idx: Option<usize>,
    /// Index into DSA layer states (0..8) if `mixer == Dsa`.
    pub dsa_idx: Option<usize>,
    /// Index into MoE layers (0..28) if `ffn == Moe`.
    pub moe_idx: Option<usize>,
}

impl MistralParams {
    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let path = model_dir.join("params.json");
        let text = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let params: Self = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {}", path.display()))?;
        params.validate()?;
        Ok(params)
    }

    /// Load model parameters from a `WeightSource` (GGUF metadata or official `params.json`).
    pub fn from_source(source: &crate::weights::WeightSource, model_path: &Path) -> Result<Self> {
        match source {
            crate::weights::WeightSource::Gguf(g) => g.extract_params(),
            crate::weights::WeightSource::Safetensors(_) => Self::from_dir(model_path),
        }
    }

    /// Enforce that the checkpoint matches the official MXFP4 Mistral (NemoChonk) format.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.moe.experts_fake_quant.eq_ignore_ascii_case("mxfp4"),
            "unsupported experts_fake_quant '{}': mist only supports official MXFP4 Mistral weights",
            self.moe.experts_fake_quant
        );
        ensure!(
            self.converted
                .as_ref()
                .map(|c| c.pack_mxfp4_routed_experts)
                .unwrap_or(false),
            "checkpoint missing converted.PackMxfp4RoutedExperts=true: mist only supports official MXFP4 Mistral weights"
        );
        ensure!(
            self.hybrid_layer_pattern.len() == self.n_layers,
            "hybrid_layer_pattern len ({}) != n_layers ({})",
            self.hybrid_layer_pattern.len(),
            self.n_layers
        );
        ensure!(
            self.ffn_type == "squared_relu",
            "unsupported ffn_type '{}': expected 'squared_relu'",
            self.ffn_type
        );
        ensure!(
            self.nope.as_deref() == Some("nope"),
            "unsupported positional encoding {:?}: expected nope='nope'",
            self.nope
        );
        ensure!(
            self.n_kv_heads == 1,
            "expected MQA n_kv_heads=1, got {}",
            self.n_kv_heads
        );
        ensure!(
            self.gdp.n_qk_heads == self.gdp.n_v_heads,
            "expected gdp n_qk_heads == n_v_heads"
        );
        ensure!(
            self.gdp.conv_kernel_size == 4,
            "expected gdp conv_kernel_size=4, got {}",
            self.gdp.conv_kernel_size
        );
        ensure!(
            self.gdp.output_gate == "mamba2",
            "expected gdp output_gate='mamba2', got '{}'",
            self.gdp.output_gate
        );
        ensure!(
            self.gdp.decay.activation == "softplus",
            "expected gdp decay.activation='softplus', got '{}'",
            self.gdp.decay.activation
        );
        ensure!(
            !self.residual.wide_residual.wide_embedding,
            "wide_embedding=true is not supported"
        );
        ensure!(
            self.moe.num_shared_experts == 1,
            "expected num_shared_experts=1, got {}",
            self.moe.num_shared_experts
        );
        ensure!(
            self.moe.shortcut_moe_pos1,
            "expected shortcut_moe_pos1=true"
        );
        ensure!(
            self.moe.expert_latent_rms_norm,
            "expected expert_latent_rms_norm=true"
        );
        ensure!(
            self.moe.renorm_strategy == "NORMALIZED_SIGMOID"
                || self.moe.renorm_strategy == "SIGMOID",
            "unsupported renorm_strategy '{}'",
            self.moe.renorm_strategy
        );
        ensure!(
            self.moe.router_bias_space == "score" || self.moe.router_bias_space == "logit",
            "unsupported router_bias_space '{}'",
            self.moe.router_bias_space
        );
        ensure!(
            self.moe.expert_latent_dim.is_multiple_of(32)
                && self.moe.expert_hidden_dim.is_multiple_of(32),
            "MXFP4 expert dimensions must be multiples of 32"
        );
        if let Some(ref v) = self.vision_encoder {
            ensure!(
                v.num_channels == 3,
                "unsupported vision num_channels={}, expected 3",
                v.num_channels
            );
            ensure!(
                v.hidden_size % v.num_attention_heads == 0,
                "vision hidden_size ({}) must be divisible by num_attention_heads ({})",
                v.hidden_size,
                v.num_attention_heads
            );
            ensure!(
                v.head_dim() % 4 == 0,
                "vision head_dim ({}) must be a multiple of 4 for 2D RoPE",
                v.head_dim()
            );
            ensure!(
                v.patch_size > 0
                    && v.spatial_merge_size > 0
                    && v.max_image_size >= v.effective_patch_size(),
                "invalid vision patch/merge/max_image_size configuration"
            );
            ensure!(
                v.mm_projector_id == "patch_merge",
                "unsupported vision mm_projector_id '{}': expected 'patch_merge'",
                v.mm_projector_id
            );
        }
        Ok(())
    }

    /// Parse `hybrid_layer_pattern` (`[M*][-E]?`) into fused `BlockSpec` entries.
    pub fn parse_blocks(&self) -> Result<Vec<BlockSpec>> {
        let bytes = self.hybrid_layer_pattern.as_bytes();
        let mut i = 0usize;
        let mut blocks = Vec::new();
        let mut gdp_count = 0usize;
        let mut dsa_count = 0usize;
        let mut moe_count = 0usize;

        while i < bytes.len() {
            let mixer_layer_idx = i;
            let mixer = match bytes[i] {
                b'M' => MixerKind::Gdp,
                b'*' => MixerKind::Dsa,
                other => bail!(
                    "unexpected char '{}' at position {} in hybrid_layer_pattern",
                    other as char,
                    i
                ),
            };
            i += 1;

            let (ffn, ffn_layer_idx) = if i < bytes.len() && bytes[i] == b'-' {
                let idx = i;
                i += 1;
                (FfnKind::Dense, Some(idx))
            } else if i < bytes.len() && bytes[i] == b'E' {
                // In the official Mistral checkpoint, MoE tensors live on the mixer layer index
                // while the 'E' index itself has no tensors.
                i += 1;
                (FfnKind::Moe, Some(mixer_layer_idx))
            } else {
                (FfnKind::None, None)
            };

            let gdp_idx = if mixer == MixerKind::Gdp {
                let id = gdp_count;
                gdp_count += 1;
                Some(id)
            } else {
                None
            };
            let dsa_idx = if mixer == MixerKind::Dsa {
                let id = dsa_count;
                dsa_count += 1;
                Some(id)
            } else {
                None
            };
            let moe_idx = if ffn == FfnKind::Moe {
                let id = moe_count;
                moe_count += 1;
                Some(id)
            } else {
                None
            };

            blocks.push(BlockSpec {
                block_idx: blocks.len(),
                mixer_layer_idx,
                ffn_layer_idx,
                mixer,
                ffn,
                gdp_idx,
                dsa_idx,
                moe_idx,
            });
        }

        Ok(blocks)
    }

    pub fn num_streams(&self) -> usize {
        self.residual.wide_residual.num_residuals
    }

    pub fn max_forget(&self) -> f32 {
        self.residual.wide_residual.retention.max_forget
    }

    pub fn renorm_router_weights(&self) -> bool {
        self.moe.renorm_strategy == "NORMALIZED_SIGMOID"
    }

    pub fn router_bias_on_logits(&self) -> bool {
        self.moe.router_bias_space == "logit"
    }

    #[allow(dead_code)]
    pub fn mtp_shortcut_moe(&self) -> bool {
        self.mtp.as_ref().map(|m| m.shortcut_moe).unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_nano_95b_pattern() {
        let pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
        assert_eq!(pattern.len(), 72);
        let json = serde_json::json!({
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 262144,
            "tied_embeddings": false,
            "max_position_embeddings": 1048576,
            "nope": "nope",
            "dsa": { "topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-6 },
            "moe": {
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "routed_scale": 3.16,
                "expert_hidden_dim": 4096,
                "num_shared_experts": 1,
                "expert_latent_dim": 768,
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "score"
            },
            "hybrid_layer_pattern": pattern,
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": { "activation": "softplus", "lower_bound": null },
                "num_householder": 3
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": false,
                    "retention": { "max_forget": 0.1 }
                }
            },
            "converted": { "PackMxfp4RoutedExperts": true }
        });
        let params: MistralParams = serde_json::from_value(json).unwrap();
        params.validate().unwrap();
        let blocks = params.parse_blocks().unwrap();
        assert_eq!(blocks.len(), 40);
        assert_eq!(
            blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count(),
            32
        );
        assert_eq!(
            blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count(),
            8
        );
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 28);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::None).count(), 8);
        // Block 0 is M- (layers 0 + 1)
        assert_eq!(blocks[0].mixer_layer_idx, 0);
        assert_eq!(blocks[0].ffn_layer_idx, Some(1));
        // Block 3 is *E (layer 5 has both DSA and MoE)
        assert_eq!(blocks[3].mixer_layer_idx, 5);
        assert_eq!(blocks[3].ffn_layer_idx, Some(5));
        // Block 39 is M- (layers 70 + 71)
        assert_eq!(blocks[39].mixer_layer_idx, 70);
        assert_eq!(blocks[39].ffn_layer_idx, Some(71));
    }

    #[test]
    fn parse_flash_422b_pattern() {
        let pattern =
            "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
        assert_eq!(pattern.len(), 92);
        let json = serde_json::json!({
            "dim": 5632,
            "n_layers": 92,
            "head_dim": 256,
            "hidden_dim": 22528,
            "n_heads": 32,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 262144,
            "tied_embeddings": false,
            "max_position_embeddings": 1048576,
            "nope": "nope",
            "dsa": { "topk": 2048, "n_heads": 8, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-6 },
            "moe": {
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "routed_scale": 3.16,
                "expert_hidden_dim": 7168,
                "num_shared_experts": 1,
                "expert_latent_dim": 1536,
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "logit"
            },
            "mtp": { "depth": 3 },
            "hybrid_layer_pattern": pattern,
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": 40,
                "n_v_heads": 40,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": { "activation": "softplus", "lower_bound": -20.0 },
                "num_householder": 3
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": false,
                    "retention": { "max_forget": 0.1 }
                }
            },
            "converted": { "PackMxfp4RoutedExperts": true }
        });
        let params: MistralParams = serde_json::from_value(json).unwrap();
        params.validate().unwrap();
        assert!(params.router_bias_on_logits());
        assert!(!params.mtp_shortcut_moe());
        let blocks = params.parse_blocks().unwrap();
        assert_eq!(blocks.len(), 52);
        assert_eq!(
            blocks.iter().filter(|b| b.mixer == MixerKind::Gdp).count(),
            40
        );
        assert_eq!(
            blocks.iter().filter(|b| b.mixer == MixerKind::Dsa).count(),
            12
        );
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Dense).count(), 4);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::Moe).count(), 36);
        assert_eq!(blocks.iter().filter(|b| b.ffn == FfnKind::None).count(), 12);
    }
}
