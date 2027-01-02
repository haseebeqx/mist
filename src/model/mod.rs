//! NemoChonk (Mistral 5) model weights, loading, and Direct Metal 3/4 forward-pass dispatchers.
//!
//! The implementation is split across focused submodules:
//! - `load`: checkpoint weight loading and layout assembly
//! - `metal_decode`: single-token Metal GPU forward pass
//! - `metal_verify`: speculative-draft Metal verification pass
//! - `metal_batch`: batched Metal prefill engine
//! - `metal_multi`: multi-session continuous batched Metal decode engine
//! - `helpers`: shared readout helpers

mod helpers;
mod load;
mod metal_batch;
mod metal_decode;
mod metal_multi;
mod metal_verify;

use std::time::Duration;

#[cfg(not(target_os = "macos"))]
use anyhow::bail;
use anyhow::{Context, Result};

use crate::config::{BlockSpec, FfnKind, MistralParams, MixerKind};
use crate::kernels::sigmoid;
use crate::lora::LoraAdapter;
use crate::metal::MtlBuf;
use crate::mtp::MtpHead;
use crate::sampler::Sampler;
use crate::state::ModelState;
use crate::weights::{Bf16Matrix, EmbeddingTable, ExpertBlobFile, ExpertStore, WeightSource};

/// Pre-transformed wide-residual branch weights (`num_streams` = 3).
pub(crate) struct WideConnection {
    pub(crate) read: Vec<f32>,
    pub(crate) write: Vec<f32>,
    pub(crate) retain: Vec<f32>,
}

impl WideConnection {
    fn load(store: &WeightSource, prefix: &str, n_streams: usize, max_forget: f32) -> Result<Self> {
        let (read, write, retain) =
            store.load_wide_connection_params(prefix, n_streams, max_forget)?;
        Ok(Self {
            read,
            write,
            retain,
        })
    }
}

pub(crate) struct GdpWeights<'a> {
    /// Fused 6-way input projection `[wq; wk; wv; w_beta; w_decay; wo_gate]`.
    pub(crate) w_fused: Bf16Matrix<'a>,
    pub(crate) wo: Bf16Matrix<'a>,
    // Zero-copy Metal F32 buffers (transposed `[4, ch]` conv1d weights for coalesced loads).
    pub(crate) m_q_conv_t: Option<MtlBuf>,
    pub(crate) m_k_conv_t: Option<MtlBuf>,
    pub(crate) m_v_conv_t: Option<MtlBuf>,
    pub(crate) m_neg_exp_a: Option<MtlBuf>,
    pub(crate) m_dt_bias: Option<MtlBuf>,
    pub(crate) m_o_norm: Option<MtlBuf>,
}

pub(crate) struct DsaWeights<'a> {
    pub(crate) wq: Bf16Matrix<'a>,
    pub(crate) wk: Bf16Matrix<'a>,
    pub(crate) wv: Bf16Matrix<'a>,
    pub(crate) wo: Bf16Matrix<'a>,
    pub(crate) idx_wq_b: Bf16Matrix<'a>,
    pub(crate) idx_wk: Bf16Matrix<'a>,
    pub(crate) idx_weights_proj: Bf16Matrix<'a>,
    pub(crate) m_idx_q_norm_w: Option<MtlBuf>,
    pub(crate) m_idx_q_norm_b: Option<MtlBuf>,
    pub(crate) m_idx_k_norm_w: Option<MtlBuf>,
    pub(crate) m_idx_k_norm_b: Option<MtlBuf>,
}

pub(crate) enum MixerWeights<'a> {
    Gdp { gdp_idx: usize, w: GdpWeights<'a> },
    Dsa { dsa_idx: usize, w: DsaWeights<'a> },
}

pub(crate) struct DenseFfnWeights<'a> {
    pub(crate) w1: Bf16Matrix<'a>,
    pub(crate) w2: Bf16Matrix<'a>,
}

pub(crate) struct MoeWeights<'a> {
    pub(crate) moe_idx: usize,
    pub(crate) shortcut_read: Vec<f32>,
    pub(crate) m_shortcut_pre_norm: Option<MtlBuf>,
    pub(crate) gate: Bf16Matrix<'a>,
    pub(crate) router_biases: Vec<f32>,
    pub(crate) m_router_biases: Option<MtlBuf>,
    pub(crate) down_proj: Bf16Matrix<'a>,
    pub(crate) m_routed_norm: Option<MtlBuf>,
    pub(crate) up_proj: Bf16Matrix<'a>,
    pub(crate) shared_w1: Bf16Matrix<'a>,
    pub(crate) shared_w2: Bf16Matrix<'a>,
}

#[allow(clippy::large_enum_variant)]
pub(crate) enum FfnWeights<'a> {
    None,
    Dense {
        conn: WideConnection,
        m_norm: Option<MtlBuf>,
        w: DenseFfnWeights<'a>,
    },
    Moe {
        conn: WideConnection,
        m_norm: Option<MtlBuf>,
        w: MoeWeights<'a>,
    },
}

pub(crate) struct BlockWeights<'a> {
    pub(crate) attn_conn: WideConnection,
    pub(crate) m_attn_norm: Option<MtlBuf>,
    pub(crate) mixer: MixerWeights<'a>,
    pub(crate) ffn: FfnWeights<'a>,
}

#[derive(Debug, Clone, Default)]
pub struct ProfileStats {
    pub tokens: u64,
    pub embed: Duration,
    pub gdp: Duration,
    pub dsa: Duration,
    pub dense_ffn: Duration,
    pub moe_router_proj: Duration,
    pub moe_routed_mxfp4: Duration,
    pub moe_shared: Duration,
    pub lm_head: Duration,
}

impl ProfileStats {
    pub fn total(&self) -> Duration {
        self.embed
            + self.gdp
            + self.dsa
            + self.dense_ffn
            + self.moe_router_proj
            + self.moe_routed_mxfp4
            + self.moe_shared
            + self.lm_head
    }
}

/// Optional per-position multimodal embedding overrides (e.g. projected Pixtral `[IMG]` vectors).
#[derive(Clone, Copy)]
pub struct EmbeddingOverrides<'e> {
    /// Flattened `[n_rows, dim]` f32 embedding table.
    pub table: &'e [f32],
    /// Per-position row index (`Some(row)` overrides `tok_embeddings[token_id]`).
    pub rows: &'e [Option<usize>],
    pub dim: usize,
}

impl<'e> EmbeddingOverrides<'e> {
    #[inline]
    pub fn slice(&self, start: usize, end: usize) -> Self {
        Self {
            table: self.table,
            rows: &self.rows[start..end],
            dim: self.dim,
        }
    }

    #[inline]
    pub fn get(&self, pos: usize) -> Option<&'e [f32]> {
        self.rows
            .get(pos)
            .and_then(|&opt| opt.map(|r| &self.table[r * self.dim..(r + 1) * self.dim]))
    }
}

/// Output of multi-token speculative verification (`verify_draft_batch`).
pub enum VerifyOutput {
    /// Greedy fast path (`temp <= 0`): exact argmax token ID per verified position (zero 4.2 MiB logit copy!).
    GreedyTokens(Vec<u32>),
    /// Stochastic path (`temp > 0`): full `[T][vocab_size]` target logits.
    FullLogits(Vec<Vec<f32>>),
}

pub struct ModelLoadOptions {
    pub compress_embeddings: bool,
    pub load_mtp: bool,
    pub fr_spec_vocab: usize,
    pub blob_file: Option<std::sync::Arc<ExpertBlobFile>>,
}

pub struct NemoChonkModel<'a, E: ExpertStore> {
    pub params: MistralParams,
    #[allow(dead_code)]
    pub blocks_spec: Vec<BlockSpec>,
    pub n_gdp: usize,
    pub n_dsa: usize,
    #[allow(dead_code)]
    pub n_moe: usize,
    pub(crate) mtp_pre_norm: bool,
    pub(crate) prof_verify: bool,
    pub(crate) prof_prefill: bool,

    pub tok_embeddings: EmbeddingTable<'a>,
    pub(crate) blocks: Vec<BlockWeights<'a>>,
    pub(crate) readout_read: Vec<f32>,
    pub(crate) output_norm: Vec<f32>,
    pub(crate) m_output_norm: Option<MtlBuf>,
    pub output: Bf16Matrix<'a>,
    pub mtp: Option<MtpHead<'a>>,
    pub expert_store: E,
}

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    pub fn estimate_trunk_bytes(params: &MistralParams, blocks_spec: &[BlockSpec]) -> u64 {
        let dim = params.dim as u64;
        let n_streams = params.num_streams() as u64;
        let vocab = params.vocab_size as u64;
        let bf16 = 2u64;
        let f32b = 4u64;

        let mut total = vocab * dim * bf16 * 2 + dim * f32b + n_streams * f32b;
        let h = params.gdp.n_qk_heads as u64;
        let d = params.gdp.qk_head_dim as u64;
        let v = params.gdp.v_head_dim as u64;
        let r = params.gdp.num_householder as u64;
        let k = params.gdp.conv_kernel_size as u64;

        let ih = params.dsa.n_heads as u64;
        let id = params.dsa.head_dim as u64;
        let nh = params.n_heads as u64;
        let hd = params.head_dim as u64;

        let hidden = params.hidden_dim as u64;
        let lat = params.moe.expert_latent_dim as u64;
        let eh = params.moe.expert_hidden_dim as u64;
        let ne = params.moe.num_experts as u64;
        let wide_conn = 3 * n_streams * f32b;

        for spec in blocks_spec {
            total += wide_conn + dim * f32b;
            match spec.mixer {
                MixerKind::Gdp => {
                    let mat_elems = (h * d) * dim
                        + (h * r * d) * dim
                        + (h * r * v) * dim
                        + dim * (h * v)
                        + (h * v) * dim
                        + (h * r) * dim
                        + h * dim;
                    let vec_elems = (h * d + h * r * d + h * r * v) * k + 2 * h + (h * v);
                    total += mat_elems * bf16 + vec_elems * f32b;
                }
                MixerKind::Dsa => {
                    let mat_elems = (nh * hd) * dim
                        + hd * dim
                        + hd * dim
                        + dim * (nh * hd)
                        + (ih * id) * dim
                        + id * dim
                        + ih * dim;
                    let vec_elems = 2 * dim + 2 * id;
                    total += mat_elems * bf16 + vec_elems * f32b;
                }
            }
            match spec.ffn {
                FfnKind::None => {}
                FfnKind::Dense => {
                    total += wide_conn + dim * f32b + (2 * hidden * dim) * bf16;
                }
                FfnKind::Moe => {
                    let mat_elems = ne * dim + lat * dim + dim * lat + 2 * eh * dim;
                    let vec_elems = n_streams + dim + ne + lat;
                    total += wide_conn + dim * f32b + mat_elems * bf16 + vec_elems * f32b;
                }
            }
        }
        total
    }

    /// Estimate total RAM/Metal footprint added when native MTP-3 speculative decoding is enabled:
    /// MTP BF16 trunk + F32 norms + full 512-expert MXFP4 cache + Metal verify/GDP-snap scratch.
    pub fn estimate_mtp_bytes(params: &MistralParams, n_gdp: usize) -> u64 {
        let dim = params.dim as u64;
        let bf16 = 2u64;
        let f32b = 4u64;
        let ih = params.dsa.n_heads as u64;
        let id = params.dsa.head_dim as u64;
        let nh = params.n_heads as u64;
        let hd = params.head_dim as u64;
        let lat = params.moe.expert_latent_dim as u64;
        let eh = params.moe.expert_hidden_dim as u64;
        let ne = params.moe.num_experts as u64;

        let mtp_bf16 = (dim * 2 * dim
            + (nh * hd) * dim
            + 2 * hd * dim
            + dim * (nh * hd)
            + (ih * id) * dim
            + id * dim
            + ih * dim
            + ne * dim
            + lat * dim
            + dim * lat
            + 2 * eh * dim)
            * bf16;
        let mtp_f32 = (7 * dim + 2 * id + ne + lat) * f32b;
        let full_expert_bytes = crate::weights::routed_expert_byte_size(
            params.moe.expert_latent_dim,
            params.moe.expert_hidden_dim,
        ) * ne;
        let expert_bytes = std::env::var("MIST_MTP_EXPERT_BUDGET")
            .ok()
            .and_then(|s| crate::weights::parse_byte_size(&s).ok())
            .map(|cap| cap.min(full_expert_bytes))
            .unwrap_or(full_expert_bytes);

        let h = params.gdp.n_qk_heads as u64;
        let d = params.gdp.qk_head_dim as u64;
        let v = params.gdp.v_head_dim as u64;
        let r = params.gdp.num_householder as u64;
        let conv_len = (params.gdp.conv_kernel_size - 1) as u64;
        let gdp_snap_one = (conv_len * (h * d + h * r * d + h * r * v) + h * v * d) * f32b * 3;
        // MetalVerifyScratch + MetalMtpScratch (approx 16 MiB) + MetalGdpSnap buffers
        let metal_extra = gdp_snap_one * (n_gdp as u64) + 16 * 1024 * 1024;
        mtp_bf16 + mtp_f32 + expert_bytes + metal_extra
    }

    pub fn trunk_memory_bytes(&self) -> u64 {
        let mb_bytes = |m: &Option<MtlBuf>| m.as_ref().map_or(0u64, |b| b.byte_len() as u64);
        let mut total = self.tok_embeddings.byte_len()
            + self.output.byte_len()
            + (self.readout_read.len() + self.output_norm.len()) as u64 * 4;
        if let Some(ref mtp) = self.mtp {
            total += mtp.trunk_memory_bytes();
        }
        let conn_bytes =
            |c: &WideConnection| (c.read.len() + c.write.len() + c.retain.len()) as u64 * 4;
        for b in &self.blocks {
            total += conn_bytes(&b.attn_conn) + mb_bytes(&b.m_attn_norm);
            match &b.mixer {
                MixerWeights::Gdp { w, .. } => {
                    total += w.w_fused.byte_len()
                        + w.wo.byte_len()
                        + mb_bytes(&w.m_q_conv_t)
                        + mb_bytes(&w.m_k_conv_t)
                        + mb_bytes(&w.m_v_conv_t)
                        + mb_bytes(&w.m_neg_exp_a)
                        + mb_bytes(&w.m_dt_bias)
                        + mb_bytes(&w.m_o_norm);
                }
                MixerWeights::Dsa { w, .. } => {
                    total += w.wq.byte_len()
                        + w.wk.byte_len()
                        + w.wv.byte_len()
                        + w.wo.byte_len()
                        + w.idx_wq_b.byte_len()
                        + w.idx_wk.byte_len()
                        + w.idx_weights_proj.byte_len()
                        + mb_bytes(&w.m_idx_q_norm_w)
                        + mb_bytes(&w.m_idx_q_norm_b)
                        + mb_bytes(&w.m_idx_k_norm_w)
                        + mb_bytes(&w.m_idx_k_norm_b);
                }
            }
            match &b.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense {
                    conn, m_norm, w, ..
                } => {
                    total +=
                        conn_bytes(conn) + mb_bytes(m_norm) + w.w1.byte_len() + w.w2.byte_len();
                }
                FfnWeights::Moe {
                    conn, m_norm, w, ..
                } => {
                    total += conn_bytes(conn)
                        + mb_bytes(m_norm)
                        + w.gate.byte_len()
                        + w.down_proj.byte_len()
                        + w.up_proj.byte_len()
                        + w.shared_w1.byte_len()
                        + w.shared_w2.byte_len()
                        + (w.shortcut_read.len() + w.router_biases.len()) as u64 * 4
                        + mb_bytes(&w.m_shortcut_pre_norm)
                        + mb_bytes(&w.m_routed_norm);
                }
            }
        }
        total
    }

    pub fn new_state(&self, reserve_tokens: usize) -> Result<ModelState> {
        ModelState::new(&self.params, self.n_gdp, self.n_dsa, reserve_tokens, true)
    }

    /// Allocate a lean concurrent session slot (`256`-token initial DSA KV page, KV RAM budget
    /// divided across `kv_budget_divisor` concurrent sessions, zero MTP/verify scratch overhead).
    pub fn new_concurrent_state(&self, kv_budget_divisor: usize) -> Result<ModelState> {
        let base_cap = crate::state::resolve_kv_ram_pages_per_layer(self.n_dsa + 1);
        let per_slot_cap = if base_cap == usize::MAX {
            usize::MAX
        } else {
            (base_cap / kv_budget_divisor.max(1)).max(8)
        };
        ModelState::new_with_kv_cap(
            &self.params,
            self.n_gdp,
            self.n_dsa,
            crate::state::MetalDsaState::PAGE_TOKENS,
            true,
            Some(per_slot_cap),
        )
    }

    /// Select top-k experts & normalized weights from router logits (shared by CPU & Metal).
    #[inline]
    pub(crate) fn select_moe_topk(
        &self,
        router_logits: &[f32],
        biases: &[f32],
    ) -> ([usize; 32], [f32; 32], usize) {
        let topk = self.params.moe.num_experts_per_tok;
        let routed_scale = self.params.moe.routed_scale;
        let renorm = self.params.renorm_router_weights();
        let bias_on_logits = self.params.router_bias_on_logits();

        let mut top_ids = [0usize; 32];
        let mut top_sel = [f32::NEG_INFINITY; 32];
        let mut top_prob = [0.0f32; 32];

        for (eid, &logit) in router_logits.iter().enumerate() {
            let prob = sigmoid(logit);
            let sel = if bias_on_logits { logit } else { prob } + biases[eid];
            if sel > top_sel[topk - 1] {
                let mut pos = topk - 1;
                while pos > 0 && sel > top_sel[pos - 1] {
                    top_sel[pos] = top_sel[pos - 1];
                    top_ids[pos] = top_ids[pos - 1];
                    top_prob[pos] = top_prob[pos - 1];
                    pos -= 1;
                }
                top_sel[pos] = sel;
                top_ids[pos] = eid;
                top_prob[pos] = prob;
            }
        }
        let mut weights = [0.0f32; 32];
        if renorm {
            let sum: f32 = top_prob[..topk].iter().sum();
            let denom = sum.max(6.103_515_6e-5);
            for k in 0..topk {
                weights[k] = (top_prob[k] / denom) * routed_scale;
            }
        } else {
            for k in 0..topk {
                weights[k] = top_prob[k] * routed_scale;
            }
        }
        (top_ids, weights, topk)
    }

    // =========================================================================
    // Single-Token & Batched Direct Metal 3/4 GPU Forward Pass
    // =========================================================================

    pub fn forward_token_and_sample(
        &self,
        token_id: u32,
        state: &mut ModelState,
        sampler: &mut Sampler,
        prof: Option<&mut ProfileStats>,
    ) -> Result<u32> {
        self.forward_token_and_sample_with_emb(token_id, None, state, sampler, prof)
    }

    pub fn forward_token_and_sample_with_emb(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        state: &mut ModelState,
        sampler: &mut Sampler,
        prof: Option<&mut ProfileStats>,
    ) -> Result<u32> {
        self.forward_token_and_sample_with_lora(token_id, emb_override, None, state, sampler, prof)
    }

    pub fn forward_token_and_sample_with_lora(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        lora: Option<&LoraAdapter>,
        state: &mut ModelState,
        sampler: &mut Sampler,
        prof: Option<&mut ProfileStats>,
    ) -> Result<u32> {
        #[cfg(target_os = "macos")]
        {
            anyhow::ensure!(
                state.metal.is_some(),
                "Metal GPU state not initialized on ModelState"
            );
            self.forward_token_metal(token_id, emb_override, lora, state, Some(sampler), prof)?
                .context("Metal forward produced no token")
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (token_id, emb_override, lora, state, sampler, prof);
            bail!("Direct Metal 3/4 inference requires macOS on Apple Silicon")
        }
    }

    pub fn forward_token<'s>(
        &self,
        token_id: u32,
        state: &'s mut ModelState,
        compute_logits: bool,
        prof: Option<&mut ProfileStats>,
    ) -> Result<Option<&'s [f32]>> {
        self.forward_token_with_lora(token_id, None, None, state, compute_logits, prof)
    }

    pub fn forward_token_with_emb<'s>(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        state: &'s mut ModelState,
        compute_logits: bool,
        prof: Option<&mut ProfileStats>,
    ) -> Result<Option<&'s [f32]>> {
        self.forward_token_with_lora(token_id, emb_override, None, state, compute_logits, prof)
    }

    pub fn forward_token_with_lora<'s>(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        lora: Option<&LoraAdapter>,
        state: &'s mut ModelState,
        compute_logits: bool,
        prof: Option<&mut ProfileStats>,
    ) -> Result<Option<&'s [f32]>> {
        #[cfg(target_os = "macos")]
        {
            anyhow::ensure!(
                state.metal.is_some(),
                "Metal GPU state not initialized on ModelState"
            );
            self.forward_token_metal_logits(
                token_id,
                emb_override,
                lora,
                state,
                compute_logits,
                prof,
            )?;
            if compute_logits {
                Ok(Some(&state.scratch.logits))
            } else {
                Ok(None)
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (token_id, emb_override, lora, state, compute_logits, prof);
            bail!("Direct Metal 3/4 inference requires macOS on Apple Silicon")
        }
    }

    pub fn forward_batch_tokens(
        &self,
        tokens: &[u32],
        state: &mut ModelState,
        return_last_logits: bool,
        return_all_logits: bool,
        out_hidden_pre_norm: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_batch_tokens_with_lora(
            tokens,
            None,
            None,
            state,
            return_last_logits,
            return_all_logits,
            out_hidden_pre_norm,
        )
    }

    pub fn forward_batch_tokens_with_emb(
        &self,
        tokens: &[u32],
        emb_overrides: Option<EmbeddingOverrides<'_>>,
        state: &mut ModelState,
        return_last_logits: bool,
        return_all_logits: bool,
        out_hidden_pre_norm: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_batch_tokens_with_lora(
            tokens,
            emb_overrides,
            None,
            state,
            return_last_logits,
            return_all_logits,
            out_hidden_pre_norm,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_tokens_with_lora(
        &self,
        tokens: &[u32],
        emb_overrides: Option<EmbeddingOverrides<'_>>,
        lora: Option<&LoraAdapter>,
        state: &mut ModelState,
        return_last_logits: bool,
        return_all_logits: bool,
        mut out_hidden_pre_norm: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>> {
        let t_len = tokens.len();
        assert!(t_len >= 1);
        if t_len == 1 {
            let need = return_last_logits || return_all_logits;
            let ov = emb_overrides.and_then(|o| o.get(0));
            self.forward_token_with_lora(tokens[0], ov, lora, state, need, None)?;
            if let Some(ref mut h_out) = out_hidden_pre_norm {
                crate::memory::try_push_f32_slice(
                    h_out,
                    &state.scratch.last_hidden_pre_norm,
                    "batch hidden pre_norm",
                )?;
            }
            return Ok(if return_all_logits {
                let mut out = crate::memory::try_vec_with_capacity(1, "batch logits rows")?;
                out.push(crate::memory::try_vec(
                    state.scratch.logits.len(),
                    0.0f32,
                    "batch logits row",
                )?);
                out[0].copy_from_slice(&state.scratch.logits);
                out
            } else {
                Vec::new()
            });
        }

        #[cfg(target_os = "macos")]
        {
            anyhow::ensure!(
                state.metal.is_some(),
                "Metal GPU state not initialized on ModelState"
            );
            self.forward_batch_tokens_metal(
                tokens,
                emb_overrides,
                lora,
                state,
                return_last_logits,
                return_all_logits,
                out_hidden_pre_norm,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
                emb_overrides,
                lora,
                state,
                return_last_logits,
                return_all_logits,
                out_hidden_pre_norm,
            );
            bail!("Direct Metal 3/4 inference requires macOS on Apple Silicon")
        }
    }
}
