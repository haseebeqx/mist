//! Stage 6: Strictly Lossless Native MTP-3 Speculative Decoding (`mtp_layers.0.*`)
//! — 100% Ported to Direct Metal 3 GPU (Zero-Copy UMA, Pre-DSA Shortcut Prefetching,
//!   Concurrent 10-Expert MXFP4 Dispatch, Batched GPU KV Prefill, FlashSampling LM-Head)
//! + HybridSpec Adaptive Draft Depth (`arXiv:2611.04055`).

mod cache;
mod metal;

use std::sync::Arc;

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::config::MistralParams;
use crate::kernels::{
    axpy_f32, clamped_squared_relu_inplace, dot_f32, layer_norm, matvec_bf16,
    matvec_mxfp4_serial_presplit, rms_norm, select_topk_exact, sigmoid, split_even_odd,
    ScreenedLmHead,
};
use crate::memory::{self};
use crate::metal::MtlBuf;
use crate::sampler::{DraftProposal, Sampler};
use crate::state::{DsaLayerState, ModelState};
use crate::weights::{Bf16Matrix, EmbeddingTable, ExpertBlobFile, Mxfp4Matrix, SafetensorsStore};

use cache::MtpExpertCache;

/// Complete native NemoChonk MTP-3 module loaded directly from `mtp_layers.0.*`.
/// Runs 100% on Metal 3 GPU when `metal_enabled` is true (with CPU fallback for `--cpu`).
pub struct MtpHead<'a> {
    store: &'a SafetensorsStore,
    pub metal_enabled: bool,
    #[allow(dead_code)]
    pub depth: usize,
    /// Concat order flag: `true` => `[e_norm, h_norm]`, `false` => `[h_norm, e_norm]`.
    pub concat_e_first: bool,
    /// Whether to chain pre-`mtp_norm` `x` (`true`) or post-`mtp_norm` `h_normed` (`false`) to next depth.
    pub chain_pre_norm: bool,
    /// Whether MTP uses shortcut MoE (`mtp_layers.0.shortcut_moe_pre_norm.weight` present, e.g. Nano-95B)
    /// or standard post-attention MoE on `ffn_norm` (e.g. Flash-422B).
    pub shortcut_moe: bool,

    norm_e: Vec<f32>,
    norm_h: Vec<f32>,
    mtp_linear: Bf16Matrix<'a>, // [dim, 2*dim]
    mtp_norm: Vec<f32>,

    // DSA attention
    attn_norm: Vec<f32>,
    wq: Bf16Matrix<'a>,
    wk: Bf16Matrix<'a>,
    wv: Bf16Matrix<'a>,
    wo: Bf16Matrix<'a>,
    idx_q_norm_w: Vec<f32>,
    idx_q_norm_b: Vec<f32>,
    idx_k_norm_w: Vec<f32>,
    idx_k_norm_b: Vec<f32>,
    idx_wq_b: Bf16Matrix<'a>,
    idx_wk: Bf16Matrix<'a>,
    idx_weights_proj: Bf16Matrix<'a>,

    // MoE (shortcut or post-attention)
    ffn_norm: Vec<f32>,
    shortcut_pre_norm: Option<Vec<f32>>,
    gate: Bf16Matrix<'a>,
    router_biases: Vec<f32>,
    down_proj: Bf16Matrix<'a>,
    routed_norm: Vec<f32>,
    up_proj: Bf16Matrix<'a>,
    shared_w1: Bf16Matrix<'a>,
    shared_w2: Bf16Matrix<'a>,
    experts: MtpExpertCache,

    // Zero-copy UMA Metal F32 buffers for norms & biases
    m_norm_e: Option<MtlBuf>,
    m_norm_h: Option<MtlBuf>,
    m_mtp_norm: Option<MtlBuf>,
    m_attn_norm: Option<MtlBuf>,
    m_idx_q_norm_w: Option<MtlBuf>,
    m_idx_q_norm_b: Option<MtlBuf>,
    m_idx_k_norm_w: Option<MtlBuf>,
    m_idx_k_norm_b: Option<MtlBuf>,
    m_ffn_norm: Option<MtlBuf>,
    m_shortcut_pre_norm: Option<MtlBuf>,
    m_routed_norm: Option<MtlBuf>,

    #[allow(dead_code)]
    pub fr_spec_vocab: usize,
}

/// Experiment 10A: Per-Step Confidence-Gated Dynamic Depth (`Bayes-SVIP`) parameters.
/// Decides depth `k in 0..=max_depth` dynamically per token using exact draft peak probability
/// `q_max` (a deterministic function of draft logits before sampling -> 100% `L-Exact` / `L-Dist`).
#[derive(Debug, Clone, Copy)]
pub struct ConfidenceGate {
    /// Empirically measured verify+rollback+kv_sync latency (ms) for k=0 (1-tok decode), 1, 2, 3.
    pub ema_verify_ms: [f32; 4],
    /// Empirically measured latency (ms) of a single MTP draft step.
    pub ema_draft_ms: f32,
    /// Online calibration multipliers `actual_acc[d] / pred_conf[d]` per depth `d = 0..3`.
    pub cal: [f32; 3],
    /// Optional warm-up probe depth (`1..=3`) to collect a real timing sample once early.
    pub force_probe_depth: Option<usize>,
}

impl<'a> MtpHead<'a> {
    pub fn try_load(
        store: &'a SafetensorsStore,
        p: &MistralParams,
        to_mtl: bool,
        fr_spec_vocab: usize,
        blob_file: Option<Arc<ExpertBlobFile>>,
    ) -> Result<Option<Self>> {
        if !store.has_tensor("mtp_linear.weight") {
            return Ok(None);
        }
        let dim = p.dim;
        let ih = p.dsa.n_heads;
        let id = p.dsa.head_dim;
        let lat = p.moe.expert_latent_dim;
        let eh = p.moe.expert_hidden_dim;
        let ne = p.moe.num_experts;
        let pre = "mtp_layers.0";

        let concat_e_first = std::env::var("MIST_MTP_SWAP").is_err();
        let chain_pre_norm = std::env::var("MIST_MTP_CHAIN_PRE").is_ok();
        let experts = MtpExpertCache::new(store, p, to_mtl, blob_file)?;

        let norm_e = store.load_f32_vec("mtp_norm_e.weight", &[dim])?;
        let norm_h = store.load_f32_vec("mtp_norm_h.weight", &[dim])?;
        let mtp_norm = store.load_f32_vec("mtp_norm.weight", &[dim])?;
        let attn_norm = store.load_f32_vec(&format!("{pre}.attention_norm.weight"), &[dim])?;
        let idx_q_norm_w = store.load_f32_vec(
            &format!("{pre}.attention.indexer.q_input_norm.weight"),
            &[dim],
        )?;
        let idx_q_norm_b = store.load_f32_vec(
            &format!("{pre}.attention.indexer.q_input_norm.bias"),
            &[dim],
        )?;
        let idx_k_norm_w =
            store.load_f32_vec(&format!("{pre}.attention.indexer.k_norm.weight"), &[id])?;
        let idx_k_norm_b =
            store.load_f32_vec(&format!("{pre}.attention.indexer.k_norm.bias"), &[id])?;
        let ffn_norm = store.load_f32_vec(&format!("{pre}.ffn_norm.weight"), &[dim])?;
        let shortcut_tensor = format!("{pre}.shortcut_moe_pre_norm.weight");
        let shortcut_moe = store.has_tensor(&shortcut_tensor);
        let shortcut_pre_norm = if shortcut_moe {
            Some(store.load_f32_vec(&shortcut_tensor, &[dim])?)
        } else {
            None
        };
        let routed_norm =
            store.load_f32_vec(&format!("{pre}.routed_expert_norm.weight"), &[lat])?;

        let m_norm_e = if to_mtl {
            Some(MtlBuf::from_f32(&norm_e).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_norm_h = if to_mtl {
            Some(MtlBuf::from_f32(&norm_h).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_mtp_norm = if to_mtl {
            Some(MtlBuf::from_f32(&mtp_norm).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_attn_norm = if to_mtl {
            Some(MtlBuf::from_f32(&attn_norm).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_idx_q_norm_w = if to_mtl {
            Some(MtlBuf::from_f32(&idx_q_norm_w).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_idx_q_norm_b = if to_mtl {
            Some(MtlBuf::from_f32(&idx_q_norm_b).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_idx_k_norm_w = if to_mtl {
            Some(MtlBuf::from_f32(&idx_k_norm_w).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_idx_k_norm_b = if to_mtl {
            Some(MtlBuf::from_f32(&idx_k_norm_b).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_ffn_norm = if to_mtl {
            Some(MtlBuf::from_f32(&ffn_norm).context("alloc Metal MTP buffer")?)
        } else {
            None
        };
        let m_shortcut_pre_norm = if to_mtl {
            match shortcut_pre_norm.as_deref() {
                Some(v) => Some(MtlBuf::from_f32(v).context("alloc Metal MTP buffer")?),
                None => None,
            }
        } else {
            None
        };
        let m_routed_norm = if to_mtl {
            Some(MtlBuf::from_f32(&routed_norm).context("alloc Metal MTP buffer")?)
        } else {
            None
        };

        let resolved_fr = if fr_spec_vocab == 0 || fr_spec_vocab >= p.vocab_size {
            p.vocab_size
        } else {
            fr_spec_vocab.clamp(1024, p.vocab_size)
        };
        Ok(Some(Self {
            store,
            metal_enabled: to_mtl,
            depth: 3,
            concat_e_first,
            chain_pre_norm,
            shortcut_moe,
            norm_e,
            norm_h,
            mtp_linear: store.bf16_matrix("mtp_linear.weight", dim, dim * 2, to_mtl)?,
            mtp_norm,
            attn_norm,
            wq: store.bf16_matrix(
                &format!("{pre}.attention.wq.weight"),
                p.n_heads * p.head_dim,
                dim,
                to_mtl,
            )?,
            wk: store.bf16_matrix(
                &format!("{pre}.attention.wk.weight"),
                p.head_dim,
                dim,
                to_mtl,
            )?,
            wv: store.bf16_matrix(
                &format!("{pre}.attention.wv.weight"),
                p.head_dim,
                dim,
                to_mtl,
            )?,
            wo: store.bf16_matrix(
                &format!("{pre}.attention.wo.weight"),
                dim,
                p.n_heads * p.head_dim,
                to_mtl,
            )?,
            idx_q_norm_w,
            idx_q_norm_b,
            idx_k_norm_w,
            idx_k_norm_b,
            idx_wq_b: store.bf16_matrix(
                &format!("{pre}.attention.indexer.wq_b.weight"),
                ih * id,
                dim,
                to_mtl,
            )?,
            idx_wk: store.bf16_matrix(
                &format!("{pre}.attention.indexer.wk.weight"),
                id,
                dim,
                to_mtl,
            )?,
            idx_weights_proj: store.bf16_matrix(
                &format!("{pre}.attention.indexer.weights_proj.weight"),
                ih,
                dim,
                to_mtl,
            )?,
            ffn_norm,
            shortcut_pre_norm,
            gate: store.bf16_matrix(&format!("{pre}.gate.weight"), ne, dim, to_mtl)?,
            router_biases: store.load_f32_vec(&format!("{pre}.router_biases"), &[ne])?,
            down_proj: store.bf16_matrix(
                &format!("{pre}.routed_expert_down_proj.weight"),
                lat,
                dim,
                to_mtl,
            )?,
            routed_norm,
            up_proj: store.bf16_matrix(
                &format!("{pre}.routed_expert_up_proj.weight"),
                dim,
                lat,
                to_mtl,
            )?,
            shared_w1: store.bf16_matrix(
                &format!("{pre}.shared_experts.w1.weight"),
                eh,
                dim,
                to_mtl,
            )?,
            shared_w2: store.bf16_matrix(
                &format!("{pre}.shared_experts.w2.weight"),
                dim,
                eh,
                to_mtl,
            )?,
            experts,
            m_norm_e,
            m_norm_h,
            m_mtp_norm,
            m_attn_norm,
            m_idx_q_norm_w,
            m_idx_q_norm_b,
            m_idx_k_norm_w,
            m_idx_k_norm_b,
            m_ffn_norm,
            m_shortcut_pre_norm,
            m_routed_norm,
            fr_spec_vocab: resolved_fr,
        }))
    }

    pub fn trunk_memory_bytes(&self) -> u64 {
        self.mtp_linear.byte_len()
            + self.wq.byte_len()
            + self.wk.byte_len()
            + self.wv.byte_len()
            + self.wo.byte_len()
            + self.idx_wq_b.byte_len()
            + self.idx_wk.byte_len()
            + self.idx_weights_proj.byte_len()
            + self.gate.byte_len()
            + self.down_proj.byte_len()
            + self.up_proj.byte_len()
            + self.shared_w1.byte_len()
            + self.shared_w2.byte_len()
    }

    #[inline]
    fn select_moe_topk(
        &self,
        p: &MistralParams,
        rlogits: &[f32],
    ) -> ([usize; 32], [f32; 32], usize) {
        let topk = p.moe.num_experts_per_tok;
        let mut top_ids = [0usize; 32];
        let mut top_sel = [f32::NEG_INFINITY; 32];
        let mut top_prob = [0.0f32; 32];
        let bias_on_logits = p.router_bias_on_logits();
        for (eid, &logit) in rlogits.iter().enumerate() {
            let prob = sigmoid(logit);
            let sel = if bias_on_logits { logit } else { prob } + self.router_biases[eid];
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
        if p.renorm_router_weights() {
            let sum: f32 = top_prob[..topk].iter().sum();
            let denom = sum.max(6.103_515_6e-5);
            for k in 0..topk {
                weights[k] = (top_prob[k] / denom) * p.moe.routed_scale;
            }
        } else {
            for k in 0..topk {
                weights[k] = top_prob[k] * p.moe.routed_scale;
            }
        }
        (top_ids, weights, topk)
    }

    /// Batched KV-only prefill for `mtp_dsa` (skips `wq`, attention, `wo`, MoE, and LM head!).
    /// Used both after prompt prefill AND to sync exact target hidden states after accepted drafts.
    pub fn prefill_batch_kv(
        &self,
        p: &MistralParams,
        h_list: &[Vec<f32>],
        next_tokens: &[u32],
        tok_embeddings: &EmbeddingTable<'_>,
        state: &mut ModelState,
    ) -> Result<()> {
        self.prefill_batch_kv_with_emb(p, h_list, next_tokens, None, tok_embeddings, state)
    }

    pub fn prefill_batch_kv_with_emb(
        &self,
        p: &MistralParams,
        h_list: &[Vec<f32>],
        next_tokens: &[u32],
        emb_overrides: Option<crate::model::EmbeddingOverrides<'_>>,
        tok_embeddings: &EmbeddingTable<'_>,
        state: &mut ModelState,
    ) -> Result<()> {
        let t_len = h_list.len();
        debug_assert_eq!(t_len, next_tokens.len());
        if t_len == 0 {
            return Ok(());
        }

        #[cfg(target_os = "macos")]
        if self.metal_enabled && state.metal.is_some() {
            self.prefill_batch_kv_metal(
                p,
                h_list,
                next_tokens,
                emb_overrides,
                tok_embeddings,
                state,
            )?;
            return Ok(());
        }

        let dim = p.dim;
        let eps = p.norm_eps;
        let hd = p.head_dim;
        let id = p.dsa.head_dim;
        let ieps = p.dsa.norm_eps;
        let mut emb = memory::try_vec(dim, 0.0f32, "MTP prefill emb")?;
        let mut e_norm = memory::try_vec(dim, 0.0f32, "MTP prefill e_norm")?;
        let mut h_norm = memory::try_vec(dim, 0.0f32, "MTP prefill h_norm")?;
        let mut cat = memory::try_vec(dim * 2, 0.0f32, "MTP prefill cat")?;
        let mut x = memory::try_vec(dim, 0.0f32, "MTP prefill x")?;
        let mut attn_in = memory::try_vec(dim, 0.0f32, "MTP prefill attn_in")?;
        let mut k = memory::try_vec(hd, 0.0f32, "MTP prefill k")?;
        let mut v = memory::try_vec(hd, 0.0f32, "MTP prefill v")?;
        let mut ik_raw = memory::try_vec(id, 0.0f32, "MTP prefill ik_raw")?;
        let mut ik = memory::try_vec(id, 0.0f32, "MTP prefill ik")?;

        for i in 0..t_len {
            if let Some(ov) = emb_overrides.and_then(|o| o.get(i)) {
                emb.copy_from_slice(ov);
            } else {
                tok_embeddings.lookup_f32(next_tokens[i] as usize, &mut emb)?;
            }
            rms_norm(&emb, &self.norm_e, eps, &mut e_norm);
            rms_norm(&h_list[i], &self.norm_h, eps, &mut h_norm);
            if self.concat_e_first {
                cat[..dim].copy_from_slice(&e_norm);
                cat[dim..].copy_from_slice(&h_norm);
            } else {
                cat[..dim].copy_from_slice(&h_norm);
                cat[dim..].copy_from_slice(&e_norm);
            }
            matvec_bf16(self.mtp_linear.as_view(), &cat, &mut x);
            rms_norm(&x, &self.attn_norm, eps, &mut attn_in);
            matvec_bf16(self.wk.as_view(), &attn_in, &mut k);
            matvec_bf16(self.wv.as_view(), &attn_in, &mut v);
            matvec_bf16(self.idx_wk.as_view(), &attn_in, &mut ik_raw);
            layer_norm(
                &ik_raw,
                &self.idx_k_norm_w,
                &self.idx_k_norm_b,
                ieps,
                &mut ik,
            );
            state.mtp_dsa.push(&k, &v, &ik)?;
        }
        Ok(())
    }

    /// Draft a chain of up to `draft_k` speculative tokens (100% on Metal GPU when enabled!).
    /// Returns `(proposals, drafts_run)` where `proposals` may be shorter than `draft_k` (including
    /// empty!) when `gate` aborts low-confidence tokens or stops early at the Bayes-optimal depth.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_chain(
        &self,
        p: &MistralParams,
        h_init: &[f32],
        first_tok: u32,
        draft_k: usize,
        gate: Option<&ConfidenceGate>,
        tok_embeddings: &EmbeddingTable<'_>,
        output_weight: &Bf16Matrix<'_>,
        screened_lm: Option<&ScreenedLmHead>,
        state: &mut ModelState,
        sampler: &mut Sampler,
    ) -> Result<(Vec<DraftProposal>, usize)> {
        #[cfg(target_os = "macos")]
        if self.metal_enabled && state.metal.is_some() && output_weight.mtl().is_some() {
            return self.draft_chain_metal(
                p,
                h_init,
                first_tok,
                draft_k,
                gate,
                tok_embeddings,
                output_weight,
                state,
                sampler,
            );
        }

        let mut proposals = memory::try_vec_with_capacity(draft_k, "MTP draft proposals")?;
        let mut drafts_run = 0usize;
        let mut emb_buf = memory::try_vec(p.dim, 0.0f32, "MTP draft emb")?;
        let mut h_cur = memory::try_vec(h_init.len(), 0.0f32, "MTP draft h_cur")?;
        h_cur.copy_from_slice(h_init);
        let mut tok_in = first_tok;
        let mut cum_p = 1.0f32;
        let mut exp_tok = 1.0f32;
        for step in 0..draft_k {
            tok_embeddings.lookup_f32(tok_in as usize, &mut emb_buf)?;
            let (h_next, prop) = self.step_draft_cpu(
                p,
                &h_cur,
                &emb_buf,
                output_weight,
                screened_lm,
                &mut state.mtp_dsa,
                sampler,
            )?;
            drafts_run += 1;
            if let Some(g) = gate {
                let p_hat = (g.cal[step] * prop.confidence).clamp(0.0, 0.99);
                let next_cum = cum_p * p_hat;
                let next_exp = exp_tok + next_cum;
                let d_spent = (step + 1) as f32 * g.ema_draft_ms;
                let rate_keep = next_exp / (d_spent + g.ema_verify_ms[step + 1]).max(1.0);
                let rate_stop = exp_tok / (d_spent + g.ema_verify_ms[step]).max(1.0);
                if g.force_probe_depth != Some(step + 1) && rate_keep <= rate_stop {
                    break;
                }
                cum_p = next_cum;
                exp_tok = next_exp;
                tok_in = prop.token;
                proposals.push(prop);
                h_cur = h_next;
                if step + 1 < draft_k {
                    let opt_p = (0.96 * g.cal[step + 1]).min(0.99);
                    let opt_exp = exp_tok + cum_p * opt_p;
                    let opt_rate = opt_exp
                        / ((step + 2) as f32 * g.ema_draft_ms + g.ema_verify_ms[step + 2]).max(1.0);
                    if g.force_probe_depth != Some(step + 2) && opt_rate <= rate_keep {
                        break;
                    }
                }
            } else {
                tok_in = prop.token;
                proposals.push(prop);
                h_cur = h_next;
            }
        }
        Ok((proposals, drafts_run))
    }

    /// CPU fallback for one MTP draft step (`--cpu` mode).
    #[allow(clippy::too_many_arguments)]
    pub fn step_draft_cpu(
        &self,
        p: &MistralParams,
        h_prev: &[f32],
        emb: &[f32],
        output_weight: &Bf16Matrix<'_>,
        screened_lm: Option<&ScreenedLmHead>,
        mtp_dsa: &mut DsaLayerState,
        sampler: &mut Sampler,
    ) -> Result<(Vec<f32>, DraftProposal)> {
        let dim = p.dim;
        let eps = p.norm_eps;
        let clamp = p.squared_relu_tanh_clamp_scale;

        let mut e_norm = memory::try_vec(dim, 0.0f32, "MTP draft e_norm")?;
        let mut h_norm = memory::try_vec(dim, 0.0f32, "MTP draft h_norm")?;
        rms_norm(emb, &self.norm_e, eps, &mut e_norm);
        rms_norm(h_prev, &self.norm_h, eps, &mut h_norm);

        let mut cat = memory::try_vec(dim * 2, 0.0f32, "MTP draft cat")?;
        if self.concat_e_first {
            cat[..dim].copy_from_slice(&e_norm);
            cat[dim..].copy_from_slice(&h_norm);
        } else {
            cat[..dim].copy_from_slice(&h_norm);
            cat[dim..].copy_from_slice(&e_norm);
        }

        let mut x = memory::try_vec(dim, 0.0f32, "MTP draft x")?;
        matvec_bf16(self.mtp_linear.as_view(), &cat, &mut x);

        let shortcut_opt = if let Some(ref spn) = self.shortcut_pre_norm {
            let mut s = memory::try_vec(dim, 0.0f32, "MTP draft shortcut")?;
            rms_norm(&x, spn, eps, &mut s);
            Some(s)
        } else {
            None
        };

        let mut attn_in = memory::try_vec(dim, 0.0f32, "MTP draft attn_in")?;
        rms_norm(&x, &self.attn_norm, eps, &mut attn_in);
        let dsa_out = self.run_dsa_cpu(p, &attn_in, mtp_dsa)?;
        for d in 0..dim {
            x[d] += dsa_out[d];
        }

        let mut ffn_in = memory::try_vec(dim, 0.0f32, "MTP draft ffn_in")?;
        rms_norm(&x, &self.ffn_norm, eps, &mut ffn_in);
        let routed_in = shortcut_opt.as_deref().unwrap_or(&ffn_in);
        let moe_out = self.run_moe_cpu(p, routed_in, &ffn_in, clamp)?;
        for d in 0..dim {
            x[d] += moe_out[d];
        }

        let mut h_normed = memory::try_vec(dim, 0.0f32, "MTP draft h_normed")?;
        rms_norm(&x, &self.mtp_norm, eps, &mut h_normed);
        let h_ret = if self.chain_pre_norm {
            x
        } else {
            let mut out = memory::try_vec(dim, 0.0f32, "MTP draft hidden return")?;
            out.copy_from_slice(&h_normed);
            out
        };

        let draft_v = self.fr_spec_vocab.min(p.vocab_size);
        if draft_v < p.vocab_size {
            let full_view = output_weight.as_view();
            let fr_view = crate::weights::Bf16MatrixView {
                data: &full_view.data[..draft_v * dim * 2],
                rows: draft_v,
                cols: dim,
            };
            let mut draft_logits = memory::try_vec(draft_v, 0.0f32, "MTP draft logits")?;
            matvec_bf16(fr_view, &h_normed, &mut draft_logits);
            let prop = sampler.sample_draft(&draft_logits);
            return Ok((h_ret, prop));
        }

        if let Some(screen) = screened_lm {
            let margin = sampler.exact_screen_margin();
            let cands =
                screen.screened_exact_candidates(output_weight.as_view(), &h_normed, margin);
            let prop = sampler.sample_draft_from_candidates(&cands);
            return Ok((h_ret, prop));
        }

        let mut draft_logits = memory::try_vec(p.vocab_size, 0.0f32, "MTP draft logits")?;
        matvec_bf16(output_weight.as_view(), &h_normed, &mut draft_logits);
        let prop = sampler.sample_draft(&draft_logits);
        Ok((h_ret, prop))
    }

    fn run_dsa_cpu(
        &self,
        p: &MistralParams,
        cur: &[f32],
        dst: &mut DsaLayerState,
    ) -> Result<Vec<f32>> {
        let nh = p.n_heads;
        let hd = p.head_dim;
        let topk = p.dsa.topk;
        let ih = p.dsa.n_heads;
        let id = p.dsa.head_dim;
        let ieps = p.dsa.norm_eps;

        let mut q = memory::try_vec(nh * hd, 0.0f32, "MTP DSA q")?;
        let mut k = memory::try_vec(hd, 0.0f32, "MTP DSA k")?;
        let mut v = memory::try_vec(hd, 0.0f32, "MTP DSA v")?;
        let mut ik_raw = memory::try_vec(id, 0.0f32, "MTP DSA ik_raw")?;
        let mut ik = memory::try_vec(id, 0.0f32, "MTP DSA ik")?;
        matvec_bf16(self.wq.as_view(), cur, &mut q);
        matvec_bf16(self.wk.as_view(), cur, &mut k);
        matvec_bf16(self.wv.as_view(), cur, &mut v);
        matvec_bf16(self.idx_wk.as_view(), cur, &mut ik_raw);
        layer_norm(
            &ik_raw,
            &self.idx_k_norm_w,
            &self.idx_k_norm_b,
            ieps,
            &mut ik,
        );
        dst.push(&k, &v, &ik)?;

        let n_kv = dst.len;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn_out = memory::try_vec(nh * hd, 0.0f32, "MTP DSA attn_out")?;

        let sel_indices: Option<Vec<usize>> = if n_kv > topk {
            let mut iq_in = memory::try_vec(p.dim, 0.0f32, "MTP DSA idx q input")?;
            let mut iq = memory::try_vec(ih * id, 0.0f32, "MTP DSA idx q")?;
            let mut iw = memory::try_vec(ih, 0.0f32, "MTP DSA idx w")?;
            layer_norm(
                cur,
                &self.idx_q_norm_w,
                &self.idx_q_norm_b,
                ieps,
                &mut iq_in,
            );
            matvec_bf16(self.idx_wq_b.as_view(), &iq_in, &mut iq);
            matvec_bf16(self.idx_weights_proj.as_view(), cur, &mut iw);
            let ws = 1.0 / ((ih * id) as f32).sqrt();
            for x in &mut iw {
                *x *= ws;
            }
            let mut scores = memory::try_vec(n_kv, 0.0f32, "MTP DSA indexer scores")?;
            scores.par_iter_mut().enumerate().for_each(|(t, score)| {
                let ikt = &dst.idx_k_cache[t * id..(t + 1) * id];
                let mut s = 0.0f32;
                for h in 0..ih {
                    s += iw[h] * dot_f32(&iq[h * id..(h + 1) * id], ikt).max(0.0);
                }
                *score = s;
            });
            let mut topk_buf = Vec::new();
            select_topk_exact(&scores, topk, &mut topk_buf)?;
            let mut sel = memory::try_vec_with_capacity(topk_buf.len(), "MTP DSA topk")?;
            for (i, _) in topk_buf {
                sel.push(i);
            }
            Some(sel)
        } else {
            None
        };

        let n_act = sel_indices.as_ref().map(|v| v.len()).unwrap_or(n_kv);
        let mut kt_tmp = memory::try_vec(hd, 0.0f32, "MTP DSA k temp")?;
        let mut vt_tmp = memory::try_vec(hd, 0.0f32, "MTP DSA v temp")?;
        let mut scores = memory::try_vec(n_act, 0.0f32, "MTP DSA attn scores")?;
        for h in 0..nh {
            let qh = &q[h * hd..(h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for i in 0..n_act {
                let t = sel_indices.as_ref().map(|s| s[i]).unwrap_or(i);
                let kt = if dst.kv_bf16 {
                    for d in 0..hd {
                        kt_tmp[d] = f32::from_bits((dst.k_cache_bf16[t * hd + d] as u32) << 16);
                    }
                    &kt_tmp[..]
                } else {
                    &dst.k_cache[t * hd..(t + 1) * hd]
                };
                let s = dot_f32(qh, kt) * scale;
                scores[i] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_e = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv = 1.0 / sum_e;
            let oh = &mut attn_out[h * hd..(h + 1) * hd];
            for i in 0..n_act {
                let t = sel_indices.as_ref().map(|s| s[i]).unwrap_or(i);
                let vt = if dst.kv_bf16 {
                    for d in 0..hd {
                        vt_tmp[d] = f32::from_bits((dst.v_cache_bf16[t * hd + d] as u32) << 16);
                    }
                    &vt_tmp[..]
                } else {
                    &dst.v_cache[t * hd..(t + 1) * hd]
                };
                axpy_f32(oh, vt, scores[i] * inv);
            }
        }

        let mut out = memory::try_vec(p.dim, 0.0f32, "MTP DSA out")?;
        matvec_bf16(self.wo.as_view(), &attn_out, &mut out);
        Ok(out)
    }

    fn run_moe_cpu(
        &self,
        p: &MistralParams,
        shortcut: &[f32],
        cur: &[f32],
        clamp: f32,
    ) -> Result<Vec<f32>> {
        let lat = p.moe.expert_latent_dim;
        let eh = p.moe.expert_hidden_dim;
        let mut rlogits = memory::try_vec(p.moe.num_experts, 0.0f32, "MTP MoE router logits")?;
        let mut lat_in = memory::try_vec(lat, 0.0f32, "MTP MoE latent_in")?;
        matvec_bf16(self.gate.as_view(), shortcut, &mut rlogits);
        matvec_bf16(self.down_proj.as_view(), shortcut, &mut lat_in);

        let (top_ids, weights, topk) = self.select_moe_topk(p, &rlogits);

        let (mut le, mut lo) = (Vec::new(), Vec::new());
        split_even_odd(&lat_in, &mut le, &mut lo)?;

        let eouts: Vec<Vec<f32>> = (0..topk)
            .into_par_iter()
            .map(|k| -> Result<Vec<f32>> {
                let eid = top_ids[k];
                let blob = self.experts.get(self.store, eid)?;
                let w1 = Mxfp4Matrix {
                    weight: std::borrow::Cow::Borrowed(blob.w1_w()),
                    scale: std::borrow::Cow::Borrowed(blob.w1_s()),
                    rows: self.experts.hidden_dim,
                    cols: self.experts.latent_dim,
                };
                let w2 = Mxfp4Matrix {
                    weight: std::borrow::Cow::Borrowed(blob.w2_w()),
                    scale: std::borrow::Cow::Borrowed(blob.w2_s()),
                    rows: self.experts.latent_dim,
                    cols: self.experts.hidden_dim,
                };
                let mut hid = memory::try_vec(eh, 0.0f32, "MTP MoE expert hidden")?;
                matvec_mxfp4_serial_presplit(&w1, &le, &lo, &lat_in, &mut hid);
                clamped_squared_relu_inplace(&mut hid, clamp);
                let (mut he, mut ho) = (Vec::new(), Vec::new());
                split_even_odd(&hid, &mut he, &mut ho)?;
                let mut out = memory::try_vec(lat, 0.0f32, "MTP MoE expert out")?;
                matvec_mxfp4_serial_presplit(&w2, &he, &ho, &hid, &mut out);
                Ok(out)
            })
            .collect::<Result<Vec<_>>>()?;

        let mut lat_acc = memory::try_vec(lat, 0.0f32, "MTP MoE latent_acc")?;
        for k in 0..topk {
            axpy_f32(&mut lat_acc, &eouts[k], weights[k]);
        }
        let mut lat_norm = memory::try_vec(lat, 0.0f32, "MTP MoE latent_norm")?;
        rms_norm(&lat_acc, &self.routed_norm, p.norm_eps, &mut lat_norm);
        let mut routed_out = memory::try_vec(p.dim, 0.0f32, "MTP MoE routed_out")?;
        matvec_bf16(self.up_proj.as_view(), &lat_norm, &mut routed_out);

        let mut sh_hid = memory::try_vec(eh, 0.0f32, "MTP MoE shared_hidden")?;
        let mut sh_out = memory::try_vec(p.dim, 0.0f32, "MTP MoE shared_out")?;
        matvec_bf16(self.shared_w1.as_view(), cur, &mut sh_hid);
        clamped_squared_relu_inplace(&mut sh_hid, clamp);
        matvec_bf16(self.shared_w2.as_view(), &sh_hid, &mut sh_out);

        for d in 0..p.dim {
            routed_out[d] += sh_out[d];
        }
        Ok(routed_out)
    }
}
