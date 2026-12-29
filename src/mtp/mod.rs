//! Strictly Lossless Native MTP-3 Speculative Decoding (`mtp_layers.0.*`)
//! on Direct Metal 3/4 GPU (Zero-Copy UMA, Pre-DSA Shortcut Prefetching,
//! Concurrent 10-Expert MXFP4 Dispatch, Batched GPU KV Prefill, FlashSampling LM-Head)
//! + Confidence-Gated Adaptive Draft Depth (`Bayes-SVIP`).

mod cache;
mod metal;

use std::sync::Arc;

use anyhow::{Context, Result};

use crate::config::MistralParams;
use crate::kernels::sigmoid;
use crate::metal::MtlBuf;
use crate::sampler::{DraftProposal, Sampler};
use crate::state::ModelState;
use crate::weights::{Bf16Matrix, EmbeddingTable, ExpertBlobFile, WeightSource};

use cache::MtpExpertCache;

/// Complete native NemoChonk MTP-3 module loaded directly from `mtp_layers.0.*`.
pub struct MtpHead<'a> {
    store: &'a WeightSource,
    #[allow(dead_code)]
    pub depth: usize,
    /// Concat order flag: `true` => `[e_norm, h_norm]`, `false` => `[h_norm, e_norm]`.
    pub concat_e_first: bool,
    /// Whether to chain pre-`mtp_norm` `x` (`true`) or post-`mtp_norm` `h_normed` (`false`) to next depth.
    pub chain_pre_norm: bool,
    /// Whether MTP uses shortcut MoE (`mtp_layers.0.shortcut_moe_pre_norm.weight` present, e.g. Nano-95B)
    /// or standard post-attention MoE on `ffn_norm` (e.g. Flash-422B).
    pub shortcut_moe: bool,

    mtp_linear: Bf16Matrix<'a>, // [dim, 2*dim]

    // DSA attention
    wq: Bf16Matrix<'a>,
    wk: Bf16Matrix<'a>,
    wv: Bf16Matrix<'a>,
    wo: Bf16Matrix<'a>,
    idx_wq_b: Bf16Matrix<'a>,
    idx_wk: Bf16Matrix<'a>,
    idx_weights_proj: Bf16Matrix<'a>,

    // MoE (shortcut or post-attention)
    gate: Bf16Matrix<'a>,
    router_biases: Vec<f32>,
    down_proj: Bf16Matrix<'a>,
    up_proj: Bf16Matrix<'a>,
    shared_w1: Bf16Matrix<'a>,
    shared_w2: Bf16Matrix<'a>,
    experts: MtpExpertCache,

    // Zero-copy UMA Metal F32 buffers for norms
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

/// Per-Step Confidence-Gated Dynamic Depth (`Bayes-SVIP`) parameters.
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
        store: &'a WeightSource,
        p: &MistralParams,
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
        let experts = MtpExpertCache::new(store, p, blob_file)?;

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

        let m_norm_e = Some(MtlBuf::from_f32(&norm_e).context("alloc Metal MTP buffer")?);
        let m_norm_h = Some(MtlBuf::from_f32(&norm_h).context("alloc Metal MTP buffer")?);
        let m_mtp_norm = Some(MtlBuf::from_f32(&mtp_norm).context("alloc Metal MTP buffer")?);
        let m_attn_norm = Some(MtlBuf::from_f32(&attn_norm).context("alloc Metal MTP buffer")?);
        let m_idx_q_norm_w =
            Some(MtlBuf::from_f32(&idx_q_norm_w).context("alloc Metal MTP buffer")?);
        let m_idx_q_norm_b =
            Some(MtlBuf::from_f32(&idx_q_norm_b).context("alloc Metal MTP buffer")?);
        let m_idx_k_norm_w =
            Some(MtlBuf::from_f32(&idx_k_norm_w).context("alloc Metal MTP buffer")?);
        let m_idx_k_norm_b =
            Some(MtlBuf::from_f32(&idx_k_norm_b).context("alloc Metal MTP buffer")?);
        let m_ffn_norm = Some(MtlBuf::from_f32(&ffn_norm).context("alloc Metal MTP buffer")?);
        let m_shortcut_pre_norm = match shortcut_pre_norm.as_deref() {
            Some(v) => Some(MtlBuf::from_f32(v).context("alloc Metal MTP buffer")?),
            None => None,
        };
        let m_routed_norm = Some(MtlBuf::from_f32(&routed_norm).context("alloc Metal MTP buffer")?);

        let resolved_fr = if fr_spec_vocab == 0 || fr_spec_vocab >= p.vocab_size {
            p.vocab_size
        } else {
            fr_spec_vocab.clamp(1024, p.vocab_size)
        };
        Ok(Some(Self {
            store,
            depth: 3,
            concat_e_first,
            chain_pre_norm,
            shortcut_moe,
            mtp_linear: store.bf16_matrix("mtp_linear.weight", dim, dim * 2, true)?,
            wq: store.bf16_matrix(
                &format!("{pre}.attention.wq.weight"),
                p.n_heads * p.head_dim,
                dim,
                true,
            )?,
            wk: store.bf16_matrix(&format!("{pre}.attention.wk.weight"), p.head_dim, dim, true)?,
            wv: store.bf16_matrix(&format!("{pre}.attention.wv.weight"), p.head_dim, dim, true)?,
            wo: store.bf16_matrix(
                &format!("{pre}.attention.wo.weight"),
                dim,
                p.n_heads * p.head_dim,
                true,
            )?,
            idx_wq_b: store.bf16_matrix(
                &format!("{pre}.attention.indexer.wq_b.weight"),
                ih * id,
                dim,
                true,
            )?,
            idx_wk: store.bf16_matrix(
                &format!("{pre}.attention.indexer.wk.weight"),
                id,
                dim,
                true,
            )?,
            idx_weights_proj: store.bf16_matrix(
                &format!("{pre}.attention.indexer.weights_proj.weight"),
                ih,
                dim,
                true,
            )?,
            gate: store.bf16_matrix(&format!("{pre}.gate.weight"), ne, dim, true)?,
            router_biases: store.load_f32_vec(&format!("{pre}.router_biases"), &[ne])?,
            down_proj: store.bf16_matrix(
                &format!("{pre}.routed_expert_down_proj.weight"),
                lat,
                dim,
                true,
            )?,
            up_proj: store.bf16_matrix(
                &format!("{pre}.routed_expert_up_proj.weight"),
                dim,
                lat,
                true,
            )?,
            shared_w1: store.bf16_matrix(
                &format!("{pre}.shared_experts.w1.weight"),
                eh,
                dim,
                true,
            )?,
            shared_w2: store.bf16_matrix(
                &format!("{pre}.shared_experts.w2.weight"),
                dim,
                eh,
                true,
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
        {
            anyhow::ensure!(
                state.metal.is_some(),
                "Metal GPU state not initialized on ModelState"
            );
            self.prefill_batch_kv_metal(
                p,
                h_list,
                next_tokens,
                emb_overrides,
                tok_embeddings,
                state,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (p, emb_overrides, tok_embeddings, state);
            anyhow::bail!("Direct Metal 3/4 inference requires macOS on Apple Silicon")
        }
    }

    /// Draft a chain of up to `draft_k` speculative tokens on Metal GPU.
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
        state: &mut ModelState,
        sampler: &mut Sampler,
    ) -> Result<(Vec<DraftProposal>, usize)> {
        #[cfg(target_os = "macos")]
        {
            anyhow::ensure!(
                state.metal.is_some() && output_weight.mtl().is_some(),
                "Metal GPU state or output weight missing for MTP draft"
            );
            self.draft_chain_metal(
                p,
                h_init,
                first_tok,
                draft_k,
                gate,
                tok_embeddings,
                output_weight,
                state,
                sampler,
            )
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (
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
            anyhow::bail!("Direct Metal 3/4 inference requires macOS on Apple Silicon")
        }
    }
}
