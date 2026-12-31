//! PEFT/Mistral Safetensors and GGUF LoRA adapter loaders with full shape validation,
//! rsLoRA/pattern scaling, GDP GGUF un-reordering, and `MemoryManager` accounting.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::{bf16, f16};
use serde::Deserialize;

use crate::config::{BlockSpec, FfnKind, MistralParams, MixerKind};
use crate::memory::{self, MemoryAccount};
use crate::state::blake3_hash;
use crate::weights::{is_gguf_path, GgufValue, RawGgufFile};

use super::{
    expand_tilde, validate_adapter_name, BlockLora, LoraAdapter, LoraBlockSlot, LoraEmbedding,
    LoraFormat, LoraInfo, LoraLinear, LoraMatrix,
};

#[derive(Debug, Clone, Deserialize, Default)]
struct AdapterConfigJson {
    #[serde(default)]
    base_model_name_or_path: Option<String>,
    #[serde(default)]
    r: Option<usize>,
    #[serde(default)]
    lora_alpha: Option<f32>,
    #[serde(default)]
    use_rslora: bool,
    #[serde(default)]
    fan_in_fan_out: bool,
    #[allow(dead_code)]
    #[serde(default)]
    rank_pattern: HashMap<String, usize>,
    #[serde(default)]
    alpha_pattern: HashMap<String, f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct SafetensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Clone, Deserialize)]
struct SafetensorIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum TargetKey {
    TokEmbeddings,
    Output,
    Block(usize, LoraBlockSlot),
}

struct TargetDims {
    in_features: usize,
    out_features: usize,
}

fn expected_dims(
    target: TargetKey,
    params: &MistralParams,
    blocks_spec: &[BlockSpec],
) -> Result<TargetDims> {
    let dim = params.dim;
    let h = params.gdp.n_qk_heads;
    let d = params.gdp.qk_head_dim;
    let v = params.gdp.v_head_dim;
    let r = params.gdp.num_householder;
    let nh = params.n_heads;
    let hd = params.head_dim;
    let ih = params.dsa.n_heads;
    let id = params.dsa.head_dim;
    let lat = params.moe.expert_latent_dim;
    let eh = params.moe.expert_hidden_dim;
    let ne = params.moe.num_experts;

    let dims = match target {
        TargetKey::TokEmbeddings => TargetDims {
            in_features: params.vocab_size,
            out_features: dim,
        },
        TargetKey::Output => TargetDims {
            in_features: dim,
            out_features: params.vocab_size,
        },
        TargetKey::Block(bi, slot) => {
            let spec = blocks_spec
                .get(bi)
                .ok_or_else(|| anyhow!("LoRA block index {bi} out of bounds"))?;
            match slot {
                LoraBlockSlot::GdpWq => {
                    ensure!(spec.mixer == MixerKind::Gdp, "block {bi} is not GDP");
                    TargetDims {
                        in_features: dim,
                        out_features: h * d,
                    }
                }
                LoraBlockSlot::GdpWk => {
                    ensure!(spec.mixer == MixerKind::Gdp, "block {bi} is not GDP");
                    TargetDims {
                        in_features: dim,
                        out_features: h * r * d,
                    }
                }
                LoraBlockSlot::GdpWv => {
                    ensure!(spec.mixer == MixerKind::Gdp, "block {bi} is not GDP");
                    TargetDims {
                        in_features: dim,
                        out_features: h * r * v,
                    }
                }
                LoraBlockSlot::GdpWBeta => {
                    ensure!(spec.mixer == MixerKind::Gdp, "block {bi} is not GDP");
                    TargetDims {
                        in_features: dim,
                        out_features: h * r,
                    }
                }
                LoraBlockSlot::GdpWDecay => {
                    ensure!(spec.mixer == MixerKind::Gdp, "block {bi} is not GDP");
                    TargetDims {
                        in_features: dim,
                        out_features: h,
                    }
                }
                LoraBlockSlot::GdpWoGate => {
                    ensure!(spec.mixer == MixerKind::Gdp, "block {bi} is not GDP");
                    TargetDims {
                        in_features: dim,
                        out_features: h * v,
                    }
                }
                LoraBlockSlot::GdpWo => {
                    ensure!(spec.mixer == MixerKind::Gdp, "block {bi} is not GDP");
                    TargetDims {
                        in_features: h * v,
                        out_features: dim,
                    }
                }
                LoraBlockSlot::DsaWq => {
                    ensure!(spec.mixer == MixerKind::Dsa, "block {bi} is not DSA");
                    TargetDims {
                        in_features: dim,
                        out_features: nh * hd,
                    }
                }
                LoraBlockSlot::DsaWk => {
                    ensure!(spec.mixer == MixerKind::Dsa, "block {bi} is not DSA");
                    TargetDims {
                        in_features: dim,
                        out_features: hd,
                    }
                }
                LoraBlockSlot::DsaWv => {
                    ensure!(spec.mixer == MixerKind::Dsa, "block {bi} is not DSA");
                    TargetDims {
                        in_features: dim,
                        out_features: hd,
                    }
                }
                LoraBlockSlot::DsaWo => {
                    ensure!(spec.mixer == MixerKind::Dsa, "block {bi} is not DSA");
                    TargetDims {
                        in_features: nh * hd,
                        out_features: dim,
                    }
                }
                LoraBlockSlot::DsaIdxWqB => {
                    ensure!(spec.mixer == MixerKind::Dsa, "block {bi} is not DSA");
                    TargetDims {
                        in_features: dim,
                        out_features: ih * id,
                    }
                }
                LoraBlockSlot::DsaIdxWk => {
                    ensure!(spec.mixer == MixerKind::Dsa, "block {bi} is not DSA");
                    TargetDims {
                        in_features: dim,
                        out_features: id,
                    }
                }
                LoraBlockSlot::DsaIdxWeightsProj => {
                    ensure!(spec.mixer == MixerKind::Dsa, "block {bi} is not DSA");
                    TargetDims {
                        in_features: dim,
                        out_features: ih,
                    }
                }
                LoraBlockSlot::DenseW1 => {
                    ensure!(spec.ffn == FfnKind::Dense, "block {bi} is not Dense FFN");
                    TargetDims {
                        in_features: dim,
                        out_features: params.hidden_dim,
                    }
                }
                LoraBlockSlot::DenseW2 => {
                    ensure!(spec.ffn == FfnKind::Dense, "block {bi} is not Dense FFN");
                    TargetDims {
                        in_features: params.hidden_dim,
                        out_features: dim,
                    }
                }
                LoraBlockSlot::MoeGate => {
                    ensure!(spec.ffn == FfnKind::Moe, "block {bi} is not MoE FFN");
                    TargetDims {
                        in_features: dim,
                        out_features: ne,
                    }
                }
                LoraBlockSlot::MoeDownProj => {
                    ensure!(spec.ffn == FfnKind::Moe, "block {bi} is not MoE FFN");
                    TargetDims {
                        in_features: dim,
                        out_features: lat,
                    }
                }
                LoraBlockSlot::MoeUpProj => {
                    ensure!(spec.ffn == FfnKind::Moe, "block {bi} is not MoE FFN");
                    TargetDims {
                        in_features: lat,
                        out_features: dim,
                    }
                }
                LoraBlockSlot::MoeSharedW1 => {
                    ensure!(spec.ffn == FfnKind::Moe, "block {bi} is not MoE FFN");
                    TargetDims {
                        in_features: dim,
                        out_features: eh,
                    }
                }
                LoraBlockSlot::MoeSharedW2 => {
                    ensure!(spec.ffn == FfnKind::Moe, "block {bi} is not MoE FFN");
                    TargetDims {
                        in_features: eh,
                        out_features: dim,
                    }
                }
            }
        }
    };
    Ok(dims)
}

struct BlockLookup {
    mixer_layer_to_block: HashMap<usize, usize>,
    ffn_layer_to_block: HashMap<usize, usize>,
    blocks: Vec<BlockSpec>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerIndexing {
    /// Hugging Face `transformers` / PEFT indexing (`language_model.model.layers.{block_idx}`, `0..blocks.len()`).
    FusedBlock,
    /// Official Mistral `params.json` pattern indexing (`layers.{mixer_layer_idx}` / `layers.{ffn_layer_idx}`).
    MistralPattern,
}

impl BlockLookup {
    fn new(blocks_spec: &[BlockSpec]) -> Self {
        let mut mixer_layer_to_block = HashMap::with_capacity(blocks_spec.len());
        let mut ffn_layer_to_block = HashMap::with_capacity(blocks_spec.len());
        for spec in blocks_spec {
            mixer_layer_to_block.insert(spec.mixer_layer_idx, spec.block_idx);
            if let Some(fl) = spec.ffn_layer_idx {
                ffn_layer_to_block.insert(fl, spec.block_idx);
            }
        }
        Self {
            mixer_layer_to_block,
            ffn_layer_to_block,
            blocks: blocks_spec.to_vec(),
        }
    }

    fn map_peft_module(&self, module_path: &str, indexing: LayerIndexing) -> Option<TargetKey> {
        let mut p = module_path.trim_end_matches('.');
        loop {
            if let Some(rest) = p.strip_prefix("base_model.model.") {
                p = rest;
            } else if let Some(rest) = p.strip_prefix("model.") {
                p = rest;
            } else if let Some(rest) = p.strip_prefix("language_model.") {
                p = rest;
            } else {
                break;
            }
        }
        if matches!(p, "tok_embeddings" | "embed_tokens") {
            return Some(TargetKey::TokEmbeddings);
        }
        if matches!(p, "output" | "lm_head") {
            return Some(TargetKey::Output);
        }
        let after = p.strip_prefix("layers.")?;
        let (idx_str, tail) = after.split_once('.')?;
        let layer_idx = idx_str.parse::<usize>().ok()?;

        let mixer_bi = match indexing {
            LayerIndexing::FusedBlock => (layer_idx < self.blocks.len()).then_some(layer_idx),
            LayerIndexing::MistralPattern => self.mixer_layer_to_block.get(&layer_idx).copied(),
        };
        if let Some(bi) = mixer_bi {
            let spec = self.blocks[bi];
            let slot = match spec.mixer {
                MixerKind::Gdp => match tail {
                    "attention.wq" | "self_attn.q_proj" | "linear_attn.q_proj"
                    | "attention.q_proj" => Some(LoraBlockSlot::GdpWq),
                    "attention.wk" | "self_attn.k_proj" | "linear_attn.k_proj"
                    | "attention.k_proj" => Some(LoraBlockSlot::GdpWk),
                    "attention.wv" | "self_attn.v_proj" | "linear_attn.v_proj"
                    | "attention.v_proj" => Some(LoraBlockSlot::GdpWv),
                    "attention.w_beta" | "linear_attn.b_proj" | "attention.b_proj" => {
                        Some(LoraBlockSlot::GdpWBeta)
                    }
                    "attention.w_decay" | "linear_attn.a_proj" | "attention.a_proj" => {
                        Some(LoraBlockSlot::GdpWDecay)
                    }
                    "attention.wo_gate" | "linear_attn.g_proj" | "attention.g_proj" => {
                        Some(LoraBlockSlot::GdpWoGate)
                    }
                    "attention.wo" | "self_attn.o_proj" | "linear_attn.o_proj"
                    | "attention.o_proj" => Some(LoraBlockSlot::GdpWo),
                    _ => None,
                },
                MixerKind::Dsa => match tail {
                    "attention.wq" | "self_attn.q_proj" | "attention.q_proj" => {
                        Some(LoraBlockSlot::DsaWq)
                    }
                    "attention.wk" | "self_attn.k_proj" | "attention.k_proj" => {
                        Some(LoraBlockSlot::DsaWk)
                    }
                    "attention.wv" | "self_attn.v_proj" | "attention.v_proj" => {
                        Some(LoraBlockSlot::DsaWv)
                    }
                    "attention.wo" | "self_attn.o_proj" | "attention.o_proj" => {
                        Some(LoraBlockSlot::DsaWo)
                    }
                    "attention.indexer.wq_b" | "self_attn.indexer.wq_b" => {
                        Some(LoraBlockSlot::DsaIdxWqB)
                    }
                    "attention.indexer.wk" | "self_attn.indexer.wk" => {
                        Some(LoraBlockSlot::DsaIdxWk)
                    }
                    "attention.indexer.weights_proj" | "self_attn.indexer.weights_proj" => {
                        Some(LoraBlockSlot::DsaIdxWeightsProj)
                    }
                    _ => None,
                },
            };
            if let Some(s) = slot {
                return Some(TargetKey::Block(bi, s));
            }
        }

        let ffn_bi = match indexing {
            LayerIndexing::FusedBlock => (layer_idx < self.blocks.len()).then_some(layer_idx),
            LayerIndexing::MistralPattern => self.ffn_layer_to_block.get(&layer_idx).copied(),
        };
        if let Some(bi) = ffn_bi {
            let spec = self.blocks[bi];
            let slot = match spec.ffn {
                FfnKind::None => None,
                FfnKind::Dense => match tail {
                    "ffn.ffn.w1" | "feed_forward.w1" | "mlp.up_proj" | "mlp.w1" => {
                        Some(LoraBlockSlot::DenseW1)
                    }
                    "ffn.ffn.w2" | "feed_forward.w2" | "mlp.down_proj" | "mlp.w2" => {
                        Some(LoraBlockSlot::DenseW2)
                    }
                    _ => None,
                },
                FfnKind::Moe => match tail {
                    "gate" | "mlp.gate" | "block_sparse_moe.gate" => Some(LoraBlockSlot::MoeGate),
                    "routed_expert_down_proj" | "mlp.routed_expert_down_proj" => {
                        Some(LoraBlockSlot::MoeDownProj)
                    }
                    "routed_expert_up_proj" | "mlp.routed_expert_up_proj" => {
                        Some(LoraBlockSlot::MoeUpProj)
                    }
                    "shared_experts.w1"
                    | "mlp.shared_experts.w1"
                    | "mlp.shared_experts.up_proj" => Some(LoraBlockSlot::MoeSharedW1),
                    "shared_experts.w2"
                    | "mlp.shared_experts.w2"
                    | "mlp.shared_experts.down_proj" => Some(LoraBlockSlot::MoeSharedW2),
                    _ => None,
                },
            };
            if let Some(s) = slot {
                return Some(TargetKey::Block(bi, s));
            }
        }
        None
    }

    fn map_gguf_base(&self, base_name: &str) -> Option<(TargetKey, bool)> {
        let base = base_name.strip_suffix(".weight").unwrap_or(base_name);
        if base == "token_embd" {
            return Some((TargetKey::TokEmbeddings, false));
        }
        if base == "output" {
            return Some((TargetKey::Output, false));
        }
        let after = base.strip_prefix("blk.")?;
        let (bid_str, tail) = after.split_once('.')?;
        let bi = bid_str.parse::<usize>().ok()?;
        let spec = *self.blocks.get(bi)?;

        // Returns `(target, needs_gdp_update_unreorder)` for GGUF GDP `(r, h, sub) -> (h, r, sub)`.
        let mapped = match tail {
            "attn_q" => match spec.mixer {
                MixerKind::Gdp => (LoraBlockSlot::GdpWq, false),
                MixerKind::Dsa => (LoraBlockSlot::DsaWq, false),
            },
            "attn_k" => match spec.mixer {
                MixerKind::Gdp => (LoraBlockSlot::GdpWk, true),
                MixerKind::Dsa => (LoraBlockSlot::DsaWk, false),
            },
            "attn_v" => match spec.mixer {
                MixerKind::Gdp => (LoraBlockSlot::GdpWv, true),
                MixerKind::Dsa => (LoraBlockSlot::DsaWv, false),
            },
            "attn_output" => match spec.mixer {
                MixerKind::Gdp => (LoraBlockSlot::GdpWo, false),
                MixerKind::Dsa => (LoraBlockSlot::DsaWo, false),
            },
            "attn_gate" if spec.mixer == MixerKind::Gdp => (LoraBlockSlot::GdpWoGate, false),
            "ssm_alpha" if spec.mixer == MixerKind::Gdp => (LoraBlockSlot::GdpWDecay, false),
            "ssm_beta" if spec.mixer == MixerKind::Gdp => (LoraBlockSlot::GdpWBeta, true),
            "indexer.attn_q_b" if spec.mixer == MixerKind::Dsa => (LoraBlockSlot::DsaIdxWqB, false),
            "indexer.attn_k" if spec.mixer == MixerKind::Dsa => (LoraBlockSlot::DsaIdxWk, false),
            "indexer.proj" if spec.mixer == MixerKind::Dsa => {
                (LoraBlockSlot::DsaIdxWeightsProj, false)
            }
            "ffn_up" if spec.ffn == FfnKind::Dense => (LoraBlockSlot::DenseW1, false),
            "ffn_down" if spec.ffn == FfnKind::Dense => (LoraBlockSlot::DenseW2, false),
            "ffn_gate_inp" if spec.ffn == FfnKind::Moe => (LoraBlockSlot::MoeGate, false),
            "ffn_latent_down" if spec.ffn == FfnKind::Moe => (LoraBlockSlot::MoeDownProj, false),
            "ffn_latent_up" if spec.ffn == FfnKind::Moe => (LoraBlockSlot::MoeUpProj, false),
            "ffn_up_shexp" if spec.ffn == FfnKind::Moe => (LoraBlockSlot::MoeSharedW1, false),
            "ffn_down_shexp" if spec.ffn == FfnKind::Moe => (LoraBlockSlot::MoeSharedW2, false),
            _ => return None,
        };
        Some((TargetKey::Block(bi, mapped.0), mapped.1))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LoraFactorKind {
    A,
    B,
}

/// Split a PEFT/Mistral safetensors LoRA tensor name into `(module_path, A_or_B)`.
fn split_peft_tensor_name(name: &str) -> Option<(&str, LoraFactorKind)> {
    const A_SUFFIXES: &[&str] = &[
        ".lora_A.weight",
        ".lora_A.default.weight",
        ".lora_a.weight",
        ".lora_a.default.weight",
        ".lora_embedding_A",
        ".lora_embedding_A.default",
        ".lora_A",
        ".lora_a",
    ];
    const B_SUFFIXES: &[&str] = &[
        ".lora_B.weight",
        ".lora_B.default.weight",
        ".lora_b.weight",
        ".lora_b.default.weight",
        ".lora_embedding_B",
        ".lora_embedding_B.default",
        ".lora_B",
        ".lora_b",
    ];
    for suf in A_SUFFIXES {
        if let Some(prefix) = name.strip_suffix(suf) {
            return Some((prefix, LoraFactorKind::A));
        }
    }
    for suf in B_SUFFIXES {
        if let Some(prefix) = name.strip_suffix(suf) {
            return Some((prefix, LoraFactorKind::B));
        }
    }
    None
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>> {
    ensure!(
        src.len() == rows * cols,
        "transpose_2d length mismatch ({} != {rows}*{cols})",
        src.len()
    );
    let mut dst = memory::try_vec(src.len(), 0.0f32, "LoRA transpose")?;
    for r in 0..rows {
        let src_row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = src_row[c];
        }
    }
    Ok(dst)
}

/// Invert `llama.cpp`'s `(h, r, sub) -> (r, h, sub)` row ordering on an F32 matrix `[rows, cols]`.
fn unreorder_gdp_rows_f32(
    src: &[f32],
    rows: usize,
    cols: usize,
    h: usize,
    r: usize,
) -> Result<Vec<f32>> {
    ensure!(
        h > 0 && r > 0 && rows.is_multiple_of(h * r),
        "GDP LoRA rows ({rows}) not divisible by h*r ({h}*{r})"
    );
    let sub = rows / (h * r);
    let blk = sub * cols;
    let mut dst = memory::try_vec(src.len(), 0.0f32, "GDP LoRA unreorder")?;
    for head in 0..h {
        for u in 0..r {
            let src_blk = u * h + head;
            let dst_blk = head * r + u;
            dst[dst_blk * blk..(dst_blk + 1) * blk]
                .copy_from_slice(&src[src_blk * blk..(src_blk + 1) * blk]);
        }
    }
    Ok(dst)
}

fn decode_safetensor_f32(dtype: &str, bytes: &[u8], expected_elems: usize) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            ensure!(
                bytes.len() == expected_elems * 4,
                "F32 LoRA tensor byte length {} != {}",
                bytes.len(),
                expected_elems * 4
            );
            let mut out = memory::try_vec(expected_elems, 0.0f32, "LoRA F32 tensor")?;
            let (chunks, _) = bytes.as_chunks::<4>();
            for (dst, &chunk) in out.iter_mut().zip(chunks) {
                *dst = f32::from_le_bytes(chunk);
            }
            Ok(out)
        }
        "BF16" => {
            ensure!(
                bytes.len() == expected_elems * 2,
                "BF16 LoRA tensor byte length {} != {}",
                bytes.len(),
                expected_elems * 2
            );
            let mut out = memory::try_vec(expected_elems, 0.0f32, "LoRA BF16 tensor")?;
            let (chunks, _) = bytes.as_chunks::<2>();
            for (dst, &chunk) in out.iter_mut().zip(chunks) {
                *dst = bf16::from_le_bytes(chunk).to_f32();
            }
            Ok(out)
        }
        "F16" => {
            ensure!(
                bytes.len() == expected_elems * 2,
                "F16 LoRA tensor byte length {} != {}",
                bytes.len(),
                expected_elems * 2
            );
            let mut out = memory::try_vec(expected_elems, 0.0f32, "LoRA F16 tensor")?;
            let (chunks, _) = bytes.as_chunks::<2>();
            for (dst, &chunk) in out.iter_mut().zip(chunks) {
                *dst = f16::from_le_bytes(chunk).to_f32();
            }
            Ok(out)
        }
        other => bail!("unsupported LoRA safetensors dtype '{other}' (expected F32, BF16, or F16)"),
    }
}

fn resolve_module_alpha(cfg: &AdapterConfigJson, module_path: &str, rank: usize) -> f32 {
    // PEFT `alpha_pattern` matches exact module key or trailing suffix component (e.g. `wq`,
    // `layers.0.attention.wq`). Prefer longest matching key.
    let mut best: Option<(usize, f32)> = None;
    for (pat, &alpha) in &cfg.alpha_pattern {
        let matched = module_path == pat
            || module_path
                .strip_suffix(pat.as_str())
                .is_some_and(|pre| pre.is_empty() || pre.ends_with('.'));
        if matched && best.is_none_or(|(len, _)| pat.len() > len) {
            best = Some((pat.len(), alpha));
        }
    }
    if let Some((_, a)) = best {
        return a;
    }
    cfg.lora_alpha.unwrap_or(rank as f32)
}

fn compute_lora_scale(alpha: f32, rank: usize, use_rslora: bool, user_scale: f32) -> f32 {
    let denom = if use_rslora {
        (rank as f32).sqrt()
    } else {
        rank as f32
    };
    (alpha / denom.max(1.0)) * user_scale
}

fn hex16(h: &[u8; 32]) -> String {
    let mut s = String::with_capacity(16);
    for &b in &h[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn compute_files_fingerprint(paths: &[PathBuf], scale: f32, extra: &[u8]) -> Result<[u8; 32]> {
    let mut buf = Vec::with_capacity(8192);
    buf.extend_from_slice(b"MIST_LORA_CONTENT_FP_V1\0");
    buf.extend_from_slice(&scale.to_bits().to_le_bytes());
    buf.extend_from_slice(&(extra.len() as u64).to_le_bytes());
    buf.extend_from_slice(extra);
    buf.extend_from_slice(&(paths.len() as u64).to_le_bytes());
    let mut sample = vec![0u8; 64 * 1024];
    for p in paths {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        let mut f = File::open(p).with_context(|| format!("failed to open {}", p.display()))?;
        let len = f.metadata()?.len();
        buf.extend_from_slice(&len.to_le_bytes());
        if len <= 256 * 1024 {
            let mut full = Vec::with_capacity(len as usize);
            f.read_to_end(&mut full)?;
            buf.extend_from_slice(&full);
        } else {
            crate::weights::feed_shard_spot_samples(&mut f, len, &mut sample, |chunk| {
                buf.extend_from_slice(chunk);
            })?;
        }
    }
    Ok(blake3_hash(&buf))
}

struct RawFactorPair {
    target: TargetKey,
    module_label: String,
    a: Vec<f32>,
    a_shape: [usize; 2],
    b: Vec<f32>,
    b_shape: [usize; 2],
    alpha: f32,
    use_rslora: bool,
    fan_in_fan_out: bool,
    unreorder_gdp_b: bool,
}

struct BuiltLinear {
    a: Vec<f32>,
    bt: Vec<f32>,
    rank: usize,
    in_features: usize,
    out_features: usize,
    scale: f32,
}

#[allow(clippy::too_many_arguments)]
fn assemble_adapter(
    name: String,
    path: &Path,
    format: LoraFormat,
    default_alpha: Option<f32>,
    user_scale: f32,
    fingerprint: [u8; 32],
    pairs: Vec<RawFactorPair>,
    params: &MistralParams,
    blocks_spec: &[BlockSpec],
    to_metal: bool,
) -> Result<LoraAdapter> {
    ensure!(
        !pairs.is_empty(),
        "LoRA adapter '{}' at {} contained zero recognized NemoChonk target modules",
        name,
        path.display()
    );

    // Pre-calculate exact memory footprint to charge `MemoryManager` atomically before GPU allocs.
    let mut est_bytes = 0u64;
    let mut built_emb: Option<LoraEmbedding> = None;
    let mut built_output: Option<BuiltLinear> = None;
    let mut built_blocks: Vec<(usize, LoraBlockSlot, BuiltLinear)> = Vec::new();
    let mut max_rank = 0usize;

    for pair in pairs {
        let dims = expected_dims(pair.target, params, blocks_spec).with_context(|| {
            format!(
                "LoRA target '{}' incompatible with model",
                pair.module_label
            )
        })?;

        match pair.target {
            TargetKey::TokEmbeddings => {
                // Accept either PEFT `[rank, vocab]` + `[dim, rank]` OR GGUF `[vocab, rank]` + `[dim, rank]` / `[rank, dim]`.
                let (rank, a_tok_major) = if pair.a_shape[1] == dims.in_features
                    && pair.a_shape[0] > 0
                    && pair.a_shape[0] < dims.in_features
                {
                    let r = pair.a_shape[0];
                    (r, transpose_2d(&pair.a, r, dims.in_features)?)
                } else if pair.a_shape[0] == dims.in_features
                    && pair.a_shape[1] > 0
                    && pair.a_shape[1] < dims.in_features
                {
                    (pair.a_shape[1], pair.a)
                } else {
                    bail!(
                        "embedding LoRA '{}' lora_A shape {:?} incompatible with vocab_size={}",
                        pair.module_label,
                        pair.a_shape,
                        dims.in_features
                    );
                };

                let bt = if pair.b_shape == [dims.out_features, rank] {
                    transpose_2d(&pair.b, dims.out_features, rank)?
                } else if pair.b_shape == [rank, dims.out_features] {
                    pair.b
                } else {
                    bail!(
                        "embedding LoRA '{}' lora_B shape {:?} != [{}, {}] or [{}, {}]",
                        pair.module_label,
                        pair.b_shape,
                        dims.out_features,
                        rank,
                        rank,
                        dims.out_features
                    );
                };

                let eff_scale = compute_lora_scale(pair.alpha, rank, pair.use_rslora, user_scale);
                max_rank = max_rank.max(rank);
                let emb = LoraEmbedding {
                    a_tok_major,
                    bt,
                    vocab_size: dims.in_features,
                    dim: dims.out_features,
                    rank,
                    scale: eff_scale,
                };
                est_bytes = est_bytes.saturating_add(emb.byte_len());
                built_emb = Some(emb);
            }
            TargetKey::Output | TargetKey::Block(_, _) => {
                // Standard: A is [rank, in_features], B is [out_features, rank].
                // If `fan_in_fan_out == true`, B is transposed relative to Linear weight, i.e. `[rank, out_features]`.
                let (rank, a_mat) = if pair.a_shape[1] == dims.in_features && pair.a_shape[0] > 0 {
                    (pair.a_shape[0], pair.a)
                } else if pair.fan_in_fan_out
                    && pair.a_shape[0] == dims.in_features
                    && pair.a_shape[1] > 0
                {
                    let r = pair.a_shape[1];
                    (r, transpose_2d(&pair.a, dims.in_features, r)?)
                } else {
                    bail!(
                        "LoRA '{}' lora_A shape {:?} incompatible with in_features={}",
                        pair.module_label,
                        pair.a_shape,
                        dims.in_features
                    );
                };

                let b_row_major = if pair.b_shape == [dims.out_features, rank] {
                    pair.b
                } else if pair.fan_in_fan_out && pair.b_shape == [rank, dims.out_features] {
                    transpose_2d(&pair.b, rank, dims.out_features)?
                } else {
                    bail!(
                        "LoRA '{}' lora_B shape {:?} != [{}, {}] (rank={rank})",
                        pair.module_label,
                        pair.b_shape,
                        dims.out_features,
                        rank
                    );
                };

                let b_ordered = if pair.unreorder_gdp_b {
                    unreorder_gdp_rows_f32(
                        &b_row_major,
                        dims.out_features,
                        rank,
                        params.gdp.n_qk_heads,
                        params.gdp.num_householder,
                    )?
                } else {
                    b_row_major
                };
                // Transpose `[out_features, rank] -> [rank, out_features]` for coalesced GPU loads.
                let bt = transpose_2d(&b_ordered, dims.out_features, rank)?;
                let eff_scale = compute_lora_scale(pair.alpha, rank, pair.use_rslora, user_scale);
                max_rank = max_rank.max(rank);
                est_bytes = est_bytes.saturating_add(((a_mat.len() + bt.len()) * 4) as u64);

                let built = BuiltLinear {
                    a: a_mat,
                    bt,
                    rank,
                    in_features: dims.in_features,
                    out_features: dims.out_features,
                    scale: eff_scale,
                };
                match pair.target {
                    TargetKey::Output => {
                        built_output = Some(built);
                    }
                    TargetKey::Block(bi, slot) => {
                        built_blocks.push((bi, slot, built));
                    }
                    TargetKey::TokEmbeddings => unreachable!(),
                }
            }
        }
    }

    memory::charge_global(MemoryAccount::Backend, est_bytes, "LoRA adapter weights")?;
    let upload = (|| -> Result<(Vec<BlockLora>, Option<LoraLinear>, usize)> {
        let mut blocks: Vec<BlockLora> = (0..blocks_spec.len())
            .map(|_| BlockLora::default())
            .collect();
        let mut num_modules = usize::from(built_emb.is_some());
        for (bi, slot, b) in built_blocks {
            let lin = LoraLinear {
                a: LoraMatrix::from_f32(b.a, to_metal)?,
                bt: LoraMatrix::from_f32(b.bt, to_metal)?,
                rank: b.rank,
                in_features: b.in_features,
                out_features: b.out_features,
                scale: b.scale,
            };
            let cell = blocks[bi].slot_mut(slot);
            if cell.is_some() {
                bail!("duplicate LoRA target for block {bi} slot {slot:?}");
            }
            *cell = Some(lin);
            num_modules += 1;
        }
        let output = if let Some(b) = built_output {
            num_modules += 1;
            Some(LoraLinear {
                a: LoraMatrix::from_f32(b.a, to_metal)?,
                bt: LoraMatrix::from_f32(b.bt, to_metal)?,
                rank: b.rank,
                in_features: b.in_features,
                out_features: b.out_features,
                scale: b.scale,
            })
        } else {
            None
        };
        Ok((blocks, output, num_modules))
    })();

    let (blocks, output, num_modules) = match upload {
        Ok(v) => v,
        Err(e) => {
            memory::release_global(MemoryAccount::Backend, est_bytes);
            return Err(e);
        }
    };

    let info = LoraInfo {
        name,
        path: path.display().to_string(),
        format: format.as_str().to_string(),
        max_rank,
        alpha: default_alpha,
        scale: user_scale,
        num_modules,
        has_embeddings: built_emb.is_some(),
        has_lm_head: output.is_some(),
        memory_bytes: est_bytes,
        fingerprint: hex16(&fingerprint),
    };

    Ok(LoraAdapter {
        info,
        fingerprint,
        max_rank,
        tok_embeddings: built_emb,
        blocks,
        output,
        charged_bytes: est_bytes,
    })
}

fn discover_safetensors_files(path: &Path) -> Result<(Vec<PathBuf>, Option<PathBuf>)> {
    if path.is_file() {
        let cfg = path
            .parent()
            .map(|d| d.join("adapter_config.json"))
            .filter(|p| p.is_file());
        return Ok((vec![path.to_path_buf()], cfg));
    }
    ensure!(
        path.is_dir(),
        "LoRA adapter path '{}' does not exist",
        path.display()
    );
    let cfg = Some(path.join("adapter_config.json")).filter(|p| p.is_file());

    let index_path = path.join("adapter_model.safetensors.index.json");
    if index_path.is_file() {
        let text = fs::read_to_string(&index_path)
            .with_context(|| format!("failed to read {}", index_path.display()))?;
        let idx: SafetensorIndex = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {}", index_path.display()))?;
        let mut names: Vec<String> = idx.weight_map.into_values().collect();
        names.sort();
        names.dedup();
        let files = names.into_iter().map(|n| path.join(n)).collect();
        return Ok((files, cfg));
    }

    for candidate in ["adapter_model.safetensors", "lora.safetensors"] {
        let p = path.join(candidate);
        if p.is_file() {
            return Ok((vec![p], cfg));
        }
    }

    let mut found: Vec<PathBuf> = fs::read_dir(path)
        .with_context(|| format!("failed to read LoRA directory {}", path.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
        })
        .collect();
    found.sort();
    ensure!(
        !found.is_empty(),
        "no .safetensors LoRA weights found in '{}'",
        path.display()
    );
    Ok((found, cfg))
}

fn load_peft_safetensors(
    name: String,
    path: &Path,
    user_scale: f32,
    params: &MistralParams,
    blocks_spec: &[BlockSpec],
    to_metal: bool,
) -> Result<LoraAdapter> {
    let (shard_paths, cfg_path) = discover_safetensors_files(path)?;
    let (cfg, cfg_bytes) = if let Some(ref cp) = cfg_path {
        let raw = fs::read(cp).with_context(|| format!("failed to read {}", cp.display()))?;
        let parsed: AdapterConfigJson = serde_json::from_slice(&raw)
            .with_context(|| format!("failed to parse {}", cp.display()))?;
        (parsed, raw)
    } else {
        (AdapterConfigJson::default(), Vec::new())
    };
    let fingerprint = compute_files_fingerprint(&shard_paths, user_scale, &cfg_bytes)?;
    let lookup = BlockLookup::new(blocks_spec);

    struct PendingPair {
        module_path: String,
        a: Option<(Vec<f32>, [usize; 2])>,
        b: Option<(Vec<f32>, [usize; 2])>,
    }
    let mut grouped: BTreeMap<String, PendingPair> = BTreeMap::new();
    let mut unrecognized: Vec<String> = Vec::new();

    for sp in &shard_paths {
        let mut f = File::open(sp).with_context(|| format!("failed to open {}", sp.display()))?;
        let file_len = f.metadata()?.len();
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).with_context(|| {
            format!("failed to read safetensors header len in {}", sp.display())
        })?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let data_base = 8u64 + header_len as u64;
        ensure!(
            data_base <= file_len,
            "corrupt safetensors header in {}",
            sp.display()
        );
        let mut hdr_bytes = memory::try_vec(header_len, 0u8, "LoRA safetensors header")?;
        f.read_exact(&mut hdr_bytes)?;
        let hdr_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)
            .with_context(|| format!("invalid safetensors header JSON in {}", sp.display()))?;

        // Read full payload once (LoRA safetensors are small, typically a few MiB).
        let payload_len = (file_len - data_base) as usize;
        let mut payload = memory::try_vec(payload_len, 0u8, "LoRA safetensors payload")?;
        f.read_exact(&mut payload)?;

        for (tname, val) in hdr_map {
            if tname == "__metadata__" {
                continue;
            }
            let Some((module_path, kind)) = split_peft_tensor_name(&tname) else {
                if unrecognized.len() < 8 {
                    unrecognized.push(tname);
                }
                continue;
            };
            let th: SafetensorHeader = serde_json::from_value(val)
                .with_context(|| format!("invalid tensor header for '{tname}'"))?;
            ensure!(
                th.shape.len() == 2,
                "LoRA tensor '{tname}' must be 2D, got shape {:?}",
                th.shape
            );
            let s0 = th.data_offsets[0] as usize;
            let s1 = th.data_offsets[1] as usize;
            ensure!(
                s0 <= s1 && s1 <= payload.len(),
                "LoRA tensor '{tname}' offsets out of bounds"
            );
            let elems = th.shape[0]
                .checked_mul(th.shape[1])
                .ok_or_else(|| anyhow!("LoRA tensor '{tname}' shape overflow"))?;
            let data = decode_safetensor_f32(&th.dtype, &payload[s0..s1], elems)
                .with_context(|| format!("failed to decode LoRA tensor '{tname}'"))?;
            let entry = grouped
                .entry(module_path.to_string())
                .or_insert_with(|| PendingPair {
                    module_path: module_path.to_string(),
                    a: None,
                    b: None,
                });
            match kind {
                LoraFactorKind::A => entry.a = Some((data, [th.shape[0], th.shape[1]])),
                LoraFactorKind::B => entry.b = Some((data, [th.shape[0], th.shape[1]])),
            }
        }
    }

    // Auto-detect whether this PEFT adapter indexes layers by HF fused block index (`0..blocks.len()`,
    // e.g. `language_model.model.layers.{bi}.self_attn.*` / `.mlp.*`) or by official Mistral
    // `hybrid_layer_pattern` index (`layers.{ml}.attention.*` / `layers.{fl}.ffn.ffn.*`).
    let score_indexing = |indexing: LayerIndexing| -> usize {
        let mut hits = 0usize;
        for p in grouped.values() {
            let Some(target) = lookup.map_peft_module(&p.module_path, indexing) else {
                continue;
            };
            let Ok(dims) = expected_dims(target, params, blocks_spec) else {
                continue;
            };
            let shape_ok = match (&p.a, &p.b) {
                (Some((_, a_sh)), Some((_, b_sh))) => match target {
                    TargetKey::TokEmbeddings => {
                        (a_sh[1] == dims.in_features || a_sh[0] == dims.in_features)
                            && (b_sh[0] == dims.out_features || b_sh[1] == dims.out_features)
                    }
                    _ => {
                        let a_ok = a_sh[1] == dims.in_features
                            || (cfg.fan_in_fan_out && a_sh[0] == dims.in_features);
                        let b_ok = b_sh[0] == dims.out_features
                            || (cfg.fan_in_fan_out && b_sh[1] == dims.out_features);
                        a_ok && b_ok
                    }
                },
                _ => false,
            };
            if shape_ok {
                hits += 1;
            }
        }
        hits
    };
    let fused_hits = score_indexing(LayerIndexing::FusedBlock);
    let pattern_hits = score_indexing(LayerIndexing::MistralPattern);
    let looks_hf = grouped.keys().any(|k| {
        k.contains("language_model.")
            || k.contains(".self_attn.")
            || k.contains(".mlp.")
            || k.contains(".linear_attn.")
    });
    let chosen_indexing = if fused_hits > pattern_hits {
        LayerIndexing::FusedBlock
    } else if pattern_hits > fused_hits {
        LayerIndexing::MistralPattern
    } else if looks_hf {
        LayerIndexing::FusedBlock
    } else {
        LayerIndexing::MistralPattern
    };

    let mut pairs = Vec::with_capacity(grouped.len());
    for (_, p) in grouped {
        let Some(target) = lookup.map_peft_module(&p.module_path, chosen_indexing) else {
            if unrecognized.len() < 8 {
                unrecognized.push(p.module_path);
            }
            continue;
        };
        let (a, a_shape) =
            p.a.ok_or_else(|| anyhow!("LoRA module '{}' is missing lora_A", p.module_path))?;
        let (b, b_shape) =
            p.b.ok_or_else(|| anyhow!("LoRA module '{}' is missing lora_B", p.module_path))?;
        let rank_hint = cfg.r.unwrap_or(a_shape[0].min(a_shape[1]));
        let alpha = resolve_module_alpha(&cfg, &p.module_path, rank_hint);
        pairs.push(RawFactorPair {
            target,
            module_label: p.module_path,
            a,
            a_shape,
            b,
            b_shape,
            alpha,
            use_rslora: cfg.use_rslora,
            fan_in_fan_out: cfg.fan_in_fan_out,
            unreorder_gdp_b: false,
        });
    }

    let base_hint = cfg
        .base_model_name_or_path
        .as_deref()
        .map(|b| format!(" (adapter base_model_name_or_path='{b}')"))
        .unwrap_or_default();

    if pairs.is_empty() && !unrecognized.is_empty() {
        bail!(
            "LoRA adapter '{}' had no matching NemoChonk modules{base_hint} (sample unrecognized tensors: {})",
            name,
            unrecognized.join(", ")
        );
    }

    assemble_adapter(
        name,
        path,
        LoraFormat::PeftSafetensors,
        cfg.lora_alpha,
        user_scale,
        fingerprint,
        pairs,
        params,
        blocks_spec,
        to_metal,
    )
    .with_context(|| format!("failed to assemble PEFT LoRA adapter{base_hint}"))
}

fn load_gguf_lora(
    name: String,
    path: &Path,
    user_scale: f32,
    params: &MistralParams,
    blocks_spec: &[BlockSpec],
    to_metal: bool,
) -> Result<LoraAdapter> {
    let raw = RawGgufFile::open(path)
        .with_context(|| format!("failed to open GGUF LoRA '{}'", path.display()))?;
    if let Some(ty) = raw.metadata.get("general.type").and_then(GgufValue::as_str) {
        ensure!(
            ty.eq_ignore_ascii_case("adapter"),
            "GGUF file '{}' has general.type='{ty}', expected 'adapter'",
            path.display()
        );
    }
    if let Some(aty) = raw.metadata.get("adapter.type").and_then(GgufValue::as_str) {
        ensure!(
            aty.eq_ignore_ascii_case("lora"),
            "GGUF adapter '{}' has adapter.type='{aty}', expected 'lora'",
            path.display()
        );
    }
    let gguf_alpha = raw
        .metadata
        .get("adapter.lora.alpha")
        .and_then(GgufValue::as_f32);
    let fingerprint = compute_files_fingerprint(&[path.to_path_buf()], user_scale, b"GGUF_LORA")?;
    let lookup = BlockLookup::new(blocks_spec);

    let mut base_names: BTreeMap<String, (Option<String>, Option<String>)> = BTreeMap::new();
    let mut unrecognized: Vec<String> = Vec::new();
    for tname in raw.tensors.keys() {
        if let Some(base) = tname.strip_suffix(".lora_a") {
            base_names.entry(base.to_string()).or_default().0 = Some(tname.clone());
        } else if let Some(base) = tname.strip_suffix(".lora_b") {
            base_names.entry(base.to_string()).or_default().1 = Some(tname.clone());
        } else if unrecognized.len() < 8 {
            unrecognized.push(tname.clone());
        }
    }

    let mut pairs = Vec::with_capacity(base_names.len());
    for (base, (a_opt, b_opt)) in base_names {
        let Some((target, unreorder_gdp_b)) = lookup.map_gguf_base(&base) else {
            if unrecognized.len() < 8 {
                unrecognized.push(base);
            }
            continue;
        };
        let a_name = a_opt.ok_or_else(|| anyhow!("GGUF LoRA '{base}' missing .lora_a"))?;
        let b_name = b_opt.ok_or_else(|| anyhow!("GGUF LoRA '{base}' missing .lora_b"))?;
        let a_meta = &raw.tensors[&a_name];
        let b_meta = &raw.tensors[&b_name];
        let a_shape = match a_meta.shape.as_slice() {
            &[r, c] => [r, c],
            // `llama.cpp`'s GGUF LoRA converter drops trailing singleton `ne[1]=1` for rank-1 `lora_a`.
            &[c] => [1, c],
            other => bail!(
                "GGUF LoRA '{base}' lora_a must be 1D (rank-1) or 2D (got {:?})",
                other
            ),
        };
        let b_shape = match b_meta.shape.as_slice() {
            &[r, c] => [r, c],
            &[r] => [r, 1],
            other => bail!(
                "GGUF LoRA '{base}' lora_b must be 1D (rank-1) or 2D (got {:?})",
                other
            ),
        };
        let a_data = raw.read_tensor_f32(&a_name)?;
        let b_data = raw.read_tensor_f32(&b_name)?;
        let rank_guess = a_shape[0].min(a_shape[1]);
        let alpha = gguf_alpha.unwrap_or(rank_guess as f32);
        pairs.push(RawFactorPair {
            target,
            module_label: base,
            a: a_data,
            a_shape,
            b: b_data,
            b_shape,
            alpha,
            use_rslora: false,
            fan_in_fan_out: false,
            unreorder_gdp_b,
        });
    }

    if pairs.is_empty() && !unrecognized.is_empty() {
        bail!(
            "GGUF LoRA adapter '{}' had no matching NemoChonk tensors (sample unrecognized: {})",
            name,
            unrecognized.join(", ")
        );
    }

    assemble_adapter(
        name,
        path,
        LoraFormat::Gguf,
        gguf_alpha,
        user_scale,
        fingerprint,
        pairs,
        params,
        blocks_spec,
        to_metal,
    )
}

/// Load a LoRA adapter from disk with GPU `MtlBuf` upload enabled.
pub fn load_lora_adapter(
    name: String,
    path: &Path,
    scale: f32,
    params: &MistralParams,
    blocks_spec: &[BlockSpec],
) -> Result<LoraAdapter> {
    load_lora_adapter_with_metal(name, path, scale, params, blocks_spec, true)
}

/// Load a LoRA adapter with explicit control over Metal upload (`to_metal = false` for CPU tests).
pub fn load_lora_adapter_with_metal(
    name: String,
    path: &Path,
    scale: f32,
    params: &MistralParams,
    blocks_spec: &[BlockSpec],
    to_metal: bool,
) -> Result<LoraAdapter> {
    validate_adapter_name(&name)?;
    ensure!(
        scale.is_finite() && scale >= 0.0,
        "invalid LoRA scale {scale} (must be finite and >= 0.0)"
    );
    let expanded = expand_tilde(path);
    ensure!(
        expanded.exists(),
        "LoRA adapter path '{}' does not exist",
        expanded.display()
    );
    if expanded.is_file() && is_gguf_path(&expanded) {
        load_gguf_lora(name, &expanded, scale, params, blocks_spec, to_metal)
    } else {
        load_peft_safetensors(name, &expanded, scale, params, blocks_spec, to_metal)
    }
}
