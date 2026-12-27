//! Direct Metal 3 GPU MTP KV prefill and speculative draft chain.

use std::sync::Arc;

use anyhow::{Context, Result};

use crate::config::MistralParams;
use crate::memory;
use crate::sampler::{DraftProposal, Sampler};
use crate::state::ModelState;
use crate::weights::{Bf16Matrix, EmbeddingTable};

use super::cache::MtpExpertBlob;
use super::{ConfidenceGate, MtpHead};

impl<'a> MtpHead<'a> {
    #[cfg(target_os = "macos")]
    pub(super) fn prefill_batch_kv_metal(
        &self,
        p: &MistralParams,
        h_list: &[Vec<f32>],
        next_tokens: &[u32],
        emb_overrides: Option<crate::model::EmbeddingOverrides<'_>>,
        tok_embeddings: &EmbeddingTable<'_>,
        state: &mut ModelState,
    ) -> Result<()> {
        use crate::metal::*;
        let t_len = h_list.len();
        let dim = p.dim;
        let eps = p.norm_eps;
        let hd = p.head_dim;
        let id = p.dsa.head_dim;
        let ieps = p.dsa.norm_eps;
        let e_first = if self.concat_e_first { 1u32 } else { 0u32 };

        let m = state.metal.as_mut().unwrap();

        // Fast zero-alloc path for small refresh batches (T <= 4, reusing MetalVerifyScratch!)
        if t_len <= 4 && p.hidden_dim >= 2 * p.dim {
            m.mtp_dsa.ensure_cap(m.mtp_dsa.len + t_len)?;
            m.ensure_verify_buffers(p)?;
            let vsc = m.verify.as_mut().unwrap();
            {
                let e_s = vsc.cur.as_f32_mut();
                let h_s = vsc.shortcut.as_f32_mut();
                for i in 0..t_len {
                    if let Some(ov) = emb_overrides.and_then(|o| o.get(i)) {
                        e_s[i * dim..(i + 1) * dim].copy_from_slice(ov);
                    } else {
                        tok_embeddings.lookup_f32(
                            next_tokens[i] as usize,
                            &mut e_s[i * dim..(i + 1) * dim],
                        )?;
                    }
                    h_s[i * dim..(i + 1) * dim].copy_from_slice(&h_list[i]);
                }
            }
            let base_pos = m.mtp_dsa.len;
            // Reuse `vsc.dense_h` (>= 4 * 12288 > 4 * 6144 = 4 * 2*dim) for `cat`!
            unsafe {
                mist_mtl_begin_batch();
                mist_mtl_enc_rms_norm_concat(
                    vsc.cur.raw(),
                    vsc.shortcut.raw(),
                    self.m_norm_e.as_ref().unwrap().raw(),
                    self.m_norm_h.as_ref().unwrap().raw(),
                    vsc.dense_h.raw(),
                    eps,
                    dim as u32,
                    e_first,
                    t_len as u32,
                );
                mist_mtl_enc_bf16_gemm_off(
                    self.mtp_linear.mtl().unwrap().raw(),
                    vsc.dense_h.raw(),
                    0,
                    vsc.update.raw(),
                    0,
                    dim as u32,
                    (2 * dim) as u32,
                    t_len as u32,
                );
                mist_mtl_enc_rms_norm_batch(
                    vsc.update.raw(),
                    self.m_attn_norm.as_ref().unwrap().raw(),
                    vsc.cur.raw(),
                    eps,
                    dim as u32,
                    t_len as u32,
                );
                mist_mtl_enc_bf16_gemm_off(
                    self.idx_wk.mtl().unwrap().raw(),
                    vsc.cur.raw(),
                    0,
                    vsc.dsa_ik_raw.raw(),
                    0,
                    id as u32,
                    dim as u32,
                    t_len as u32,
                );
                let mut done = 0usize;
                while done < t_len {
                    let pos = base_pos + done;
                    let sub = (t_len - done).min(
                        crate::state::MetalDsaState::PAGE_TOKENS
                            - (pos & crate::state::MetalDsaState::PAGE_MASK),
                    );
                    let (kv_raw, k_off, v_off, ik_raw, ik_off) = m.mtp_dsa.write_targets(pos);
                    if m.mtp_dsa.kv_bf16 {
                        mist_mtl_enc_bf16_gemm_off(
                            self.wk.mtl().unwrap().raw(),
                            vsc.cur.raw(),
                            done * dim * 4,
                            vsc.dsa_attn.raw(),
                            0,
                            hd as u32,
                            dim as u32,
                            sub as u32,
                        );
                        mist_mtl_enc_cast_f32_to_bf16(
                            vsc.dsa_attn.raw(),
                            0,
                            kv_raw,
                            k_off,
                            (sub * hd) as u32,
                        );
                        mist_mtl_enc_bf16_gemm_off(
                            self.wv.mtl().unwrap().raw(),
                            vsc.cur.raw(),
                            done * dim * 4,
                            vsc.dsa_attn.raw(),
                            0,
                            hd as u32,
                            dim as u32,
                            sub as u32,
                        );
                        mist_mtl_enc_cast_f32_to_bf16(
                            vsc.dsa_attn.raw(),
                            0,
                            kv_raw,
                            v_off,
                            (sub * hd) as u32,
                        );
                    } else {
                        mist_mtl_enc_bf16_gemm_off(
                            self.wk.mtl().unwrap().raw(),
                            vsc.cur.raw(),
                            done * dim * 4,
                            kv_raw,
                            k_off,
                            hd as u32,
                            dim as u32,
                            sub as u32,
                        );
                        mist_mtl_enc_bf16_gemm_off(
                            self.wv.mtl().unwrap().raw(),
                            vsc.cur.raw(),
                            done * dim * 4,
                            kv_raw,
                            v_off,
                            hd as u32,
                            dim as u32,
                            sub as u32,
                        );
                    }
                    mist_mtl_enc_layer_norm_batch(
                        vsc.dsa_ik_raw.raw(),
                        done * id * 4,
                        self.m_idx_k_norm_w.as_ref().unwrap().raw(),
                        self.m_idx_k_norm_b.as_ref().unwrap().raw(),
                        ik_raw,
                        ik_off,
                        ieps,
                        id as u32,
                        sub as u32,
                    );
                    done += sub;
                }
                mist_mtl_commit_and_wait();
            }
            m.mtp_dsa.len += t_len;
            return Ok(());
        }

        // General batched prompt prefill (chunked to keep temporary scratch small:
        // 512 tokens * (6 * 3072 + 128) * 4 ~= 36 MiB instead of ~676 MiB for 8K chunks).
        const MTP_PREFILL_CHUNK: usize = 512;
        const MIN_MTP_PREFILL_CHUNK: usize = 32;
        let mut chunk_cap = t_len.min(MTP_PREFILL_CHUNK);
        let _transient = loop {
            let tmp_bytes = (chunk_cap * (dim * 6 + id)) as u64 * 4;
            match memory::reserve_transient(tmp_bytes, "MTP prefill scratch") {
                Ok(g) => break g,
                Err(e)
                    if memory::is_allocation_error(&e) && chunk_cap > MIN_MTP_PREFILL_CHUNK =>
                {
                    chunk_cap = (chunk_cap / 2).max(MIN_MTP_PREFILL_CHUNK);
                }
                Err(e) => return Err(e),
            }
        };
        let mut e_m = MtlBuf::alloc_cached(chunk_cap * dim * 4).context("MTL mtp prefill e")?;
        let mut h_m = MtlBuf::alloc_cached(chunk_cap * dim * 4).context("MTL mtp prefill h")?;
        let cat_m = MtlBuf::alloc_cached(chunk_cap * 2 * dim * 4).context("MTL mtp prefill cat")?;
        let x_m = MtlBuf::alloc_cached(chunk_cap * dim * 4).context("MTL mtp prefill x")?;
        let attn_m = MtlBuf::alloc_cached(chunk_cap * dim * 4).context("MTL mtp prefill attn")?;
        let ik_m = MtlBuf::alloc_cached(chunk_cap * id * 4).context("MTL mtp prefill ik")?;

        let mut offset = 0usize;
        while offset < t_len {
            let cur_len = (t_len - offset).min(chunk_cap);
            m.mtp_dsa.ensure_cap(m.mtp_dsa.len + cur_len)?;
            {
                let e_s = e_m.as_f32_mut();
                let h_s = h_m.as_f32_mut();
                for i in 0..cur_len {
                    let src_i = offset + i;
                    if let Some(ov) = emb_overrides.and_then(|o| o.get(src_i)) {
                        e_s[i * dim..(i + 1) * dim].copy_from_slice(ov);
                    } else {
                        tok_embeddings.lookup_f32(
                            next_tokens[src_i] as usize,
                            &mut e_s[i * dim..(i + 1) * dim],
                        )?;
                    }
                    h_s[i * dim..(i + 1) * dim].copy_from_slice(&h_list[src_i]);
                }
            }
            let base_pos = m.mtp_dsa.len;
            unsafe {
                mist_mtl_begin_batch();
                mist_mtl_enc_rms_norm_concat(
                    e_m.raw(),
                    h_m.raw(),
                    self.m_norm_e.as_ref().unwrap().raw(),
                    self.m_norm_h.as_ref().unwrap().raw(),
                    cat_m.raw(),
                    eps,
                    dim as u32,
                    e_first,
                    cur_len as u32,
                );
                mist_mtl_enc_bf16_gemm_off(
                    self.mtp_linear.mtl().unwrap().raw(),
                    cat_m.raw(),
                    0,
                    x_m.raw(),
                    0,
                    dim as u32,
                    (2 * dim) as u32,
                    cur_len as u32,
                );
                mist_mtl_enc_rms_norm_batch(
                    x_m.raw(),
                    self.m_attn_norm.as_ref().unwrap().raw(),
                    attn_m.raw(),
                    eps,
                    dim as u32,
                    cur_len as u32,
                );
                mist_mtl_enc_bf16_gemm_off(
                    self.idx_wk.mtl().unwrap().raw(),
                    attn_m.raw(),
                    0,
                    ik_m.raw(),
                    0,
                    id as u32,
                    dim as u32,
                    cur_len as u32,
                );
                let mut done = 0usize;
                while done < cur_len {
                    let pos = base_pos + done;
                    let sub = (cur_len - done).min(
                        crate::state::MetalDsaState::PAGE_TOKENS
                            - (pos & crate::state::MetalDsaState::PAGE_MASK),
                    );
                    let (kv_raw, k_off, v_off, ik_raw, ik_off) = m.mtp_dsa.write_targets(pos);
                    if m.mtp_dsa.kv_bf16 {
                        mist_mtl_enc_bf16_gemm_off(
                            self.wk.mtl().unwrap().raw(),
                            attn_m.raw(),
                            done * dim * 4,
                            x_m.raw(),
                            0,
                            hd as u32,
                            dim as u32,
                            sub as u32,
                        );
                        mist_mtl_enc_cast_f32_to_bf16(
                            x_m.raw(),
                            0,
                            kv_raw,
                            k_off,
                            (sub * hd) as u32,
                        );
                        mist_mtl_enc_bf16_gemm_off(
                            self.wv.mtl().unwrap().raw(),
                            attn_m.raw(),
                            done * dim * 4,
                            x_m.raw(),
                            0,
                            hd as u32,
                            dim as u32,
                            sub as u32,
                        );
                        mist_mtl_enc_cast_f32_to_bf16(
                            x_m.raw(),
                            0,
                            kv_raw,
                            v_off,
                            (sub * hd) as u32,
                        );
                    } else {
                        mist_mtl_enc_bf16_gemm_off(
                            self.wk.mtl().unwrap().raw(),
                            attn_m.raw(),
                            done * dim * 4,
                            kv_raw,
                            k_off,
                            hd as u32,
                            dim as u32,
                            sub as u32,
                        );
                        mist_mtl_enc_bf16_gemm_off(
                            self.wv.mtl().unwrap().raw(),
                            attn_m.raw(),
                            done * dim * 4,
                            kv_raw,
                            v_off,
                            hd as u32,
                            dim as u32,
                            sub as u32,
                        );
                    }
                    mist_mtl_enc_layer_norm_batch(
                        ik_m.raw(),
                        done * id * 4,
                        self.m_idx_k_norm_w.as_ref().unwrap().raw(),
                        self.m_idx_k_norm_b.as_ref().unwrap().raw(),
                        ik_raw,
                        ik_off,
                        ieps,
                        id as u32,
                        sub as u32,
                    );
                    done += sub;
                }
                mist_mtl_commit_and_wait();
            }
            m.mtp_dsa.len += cur_len;
            offset += cur_len;
        }
        drop(_transient);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_chain_metal(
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
        use crate::metal::*;
        let dim = p.dim as u32;
        let eps = p.norm_eps;
        let clamp = p.squared_relu_tanh_clamp_scale;
        let hd = p.head_dim;
        let id = p.dsa.head_dim;
        let ih = p.dsa.n_heads;
        let ieps = p.dsa.norm_eps;
        let topk_dsa = p.dsa.topk;
        let lat = p.moe.expert_latent_dim as u32;
        let eh = p.moe.expert_hidden_dim as u32;
        let ne = p.moe.num_experts as u32;
        // Experiment 4: True Frequency-Ranked FR-Spec Draft LM-Head (Tekken v15 IDs 0..fr_spec_vocab
        // are special tokens + BPE merge-rank ordered -> 0 extra RAM, 8x less DRAM at 32K, 100% lossless!)
        let draft_v = self.fr_spec_vocab as u32;
        let e_first = if self.concat_e_first { 1u32 } else { 0u32 };
        let is_greedy = sampler.is_greedy();
        let need_logits = !is_greedy || gate.is_some();

        let m = state.metal.as_mut().unwrap();
        m.ensure_mtp_buffers(p)?;
        m.mtp_dsa.ensure_cap(m.mtp_dsa.len + draft_k)?;

        // Copy initial target hidden state ONCE into zero-copy UMA GPU buffer!
        m.mtp
            .as_mut()
            .unwrap()
            .h_prev
            .as_f32_mut()
            .copy_from_slice(h_init);

        let mut proposals = memory::try_vec_with_capacity(draft_k, "MTP metal draft proposals")?;
        let mut drafts_run = 0usize;
        let mut tok_in = first_tok;
        let mut cum_p = 1.0f32;
        let mut exp_tok = 1.0f32;

        for step in 0..draft_k {
            // 1. Lookup single token embedding (12 KiB) directly into UMA `m.mtp.emb`!
            {
                let mtp_sc = m.mtp.as_mut().unwrap();
                tok_embeddings.lookup_f32(tok_in as usize, mtp_sc.emb.as_f32_mut())?;
            }

            let (top_ids, topk, misses) = if self.shortcut_moe {
                // 2. CB 1 (Shortcut MoE, e.g. Nano-95B): RMSNorm+Concat -> mtp_linear -> shortcut_pre_norm -> router gate!
                {
                    let mtp_sc = m.mtp.as_ref().unwrap();
                    unsafe {
                        mist_mtl_begin_batch();
                        mist_mtl_enc_rms_norm_concat(
                            mtp_sc.emb.raw(),
                            mtp_sc.h_prev.raw(),
                            self.m_norm_e.as_ref().unwrap().raw(),
                            self.m_norm_h.as_ref().unwrap().raw(),
                            mtp_sc.cat.raw(),
                            eps,
                            dim,
                            e_first,
                            1,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.mtp_linear.mtl().unwrap().raw(),
                            0,
                            mtp_sc.cat.raw(),
                            0,
                            mtp_sc.x.raw(),
                            0,
                            dim,
                            2 * dim,
                        );
                        mist_mtl_enc_rms_norm(
                            mtp_sc.x.raw(),
                            self.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                            mtp_sc.shortcut.raw(),
                            eps,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.gate.mtl().unwrap().raw(),
                            0,
                            mtp_sc.shortcut.raw(),
                            0,
                            m.sc.router_logits.raw(),
                            0,
                            ne,
                            dim,
                        );
                        mist_mtl_commit_and_wait();
                    }
                }

                // 3. Top-10 router selection (512 floats, ~2 us) + detect cold MTP experts!
                let (top_ids, weights, topk) =
                    self.select_moe_topk(p, m.sc.router_logits.as_f32());
                m.sc.exp_weights.as_f32_mut()[..topk].copy_from_slice(&weights[..topk]);
                let misses: Vec<usize> = top_ids[..topk]
                    .iter()
                    .copied()
                    .filter(|&eid| !self.experts.is_cached(eid))
                    .collect();

                // 4. CB 2: DSA attention + down_proj(shortcut) + shared expert
                let mtp_sc = m.mtp.as_ref().unwrap();
                let pos_idx = m.mtp_dsa.len;
                let is_bf16 = m.mtp_dsa.kv_bf16;
                let (kv_raw, k_off, v_off, ik_raw, ik_off) = m.mtp_dsa.write_targets(pos_idx);
                unsafe {
                    mist_mtl_begin_batch();
                    mist_mtl_enc_rms_norm(
                        mtp_sc.x.raw(),
                        self.m_attn_norm.as_ref().unwrap().raw(),
                        mtp_sc.attn_in.raw(),
                        eps,
                        dim,
                    );
                    mist_mtl_enc_bf16_gemv(
                        self.wq.mtl().unwrap().raw(),
                        0,
                        mtp_sc.attn_in.raw(),
                        0,
                        m.sc.dsa_q.raw(),
                        0,
                        (p.n_heads * hd) as u32,
                        dim,
                    );
                    if is_bf16 {
                        mist_mtl_enc_bf16_gemv(
                            self.wk.mtl().unwrap().raw(),
                            0,
                            mtp_sc.attn_in.raw(),
                            0,
                            m.sc.dsa_k.raw(),
                            0,
                            hd as u32,
                            dim,
                        );
                        mist_mtl_enc_cast_f32_to_bf16(
                            m.sc.dsa_k.raw(),
                            0,
                            kv_raw,
                            k_off,
                            hd as u32,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.wv.mtl().unwrap().raw(),
                            0,
                            mtp_sc.attn_in.raw(),
                            0,
                            m.sc.dsa_v.raw(),
                            0,
                            hd as u32,
                            dim,
                        );
                        mist_mtl_enc_cast_f32_to_bf16(
                            m.sc.dsa_v.raw(),
                            0,
                            kv_raw,
                            v_off,
                            hd as u32,
                        );
                    } else {
                        mist_mtl_enc_bf16_gemv(
                            self.wk.mtl().unwrap().raw(),
                            0,
                            mtp_sc.attn_in.raw(),
                            0,
                            kv_raw,
                            k_off,
                            hd as u32,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.wv.mtl().unwrap().raw(),
                            0,
                            mtp_sc.attn_in.raw(),
                            0,
                            kv_raw,
                            v_off,
                            hd as u32,
                            dim,
                        );
                    }
                    mist_mtl_enc_bf16_gemv(
                        self.idx_wk.mtl().unwrap().raw(),
                        0,
                        mtp_sc.attn_in.raw(),
                        0,
                        m.sc.dsa_idx_k_raw.raw(),
                        0,
                        id as u32,
                        dim,
                    );
                    mist_mtl_enc_layer_norm(
                        m.sc.dsa_idx_k_raw.raw(),
                        self.m_idx_k_norm_w.as_ref().unwrap().raw(),
                        self.m_idx_k_norm_b.as_ref().unwrap().raw(),
                        ik_raw,
                        ik_off,
                        ieps,
                        id as u32,
                    );
                }
                m.mtp_dsa.len += 1;
                let n_kv = m.mtp_dsa.len;

                if n_kv <= topk_dsa {
                    unsafe {
                        if n_kv >= 256 {
                            if is_bf16 {
                                mist_mtl_enc_dsa_mqa_split_bf16(
                                    m.sc.dsa_q.raw(),
                                    m.mtp_dsa.kv_page_table_raw(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    m.sc.dsa_part_o.raw(),
                                    m.sc.dsa_part_m.raw(),
                                    m.sc.dsa_part_l.raw(),
                                    m.sc.dsa_attn_out.raw(),
                                    n_kv as u32,
                                    0,
                                    8,
                                );
                            } else {
                                mist_mtl_enc_dsa_mqa_split(
                                    m.sc.dsa_q.raw(),
                                    m.mtp_dsa.kv_page_table_raw(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    m.sc.dsa_part_o.raw(),
                                    m.sc.dsa_part_m.raw(),
                                    m.sc.dsa_part_l.raw(),
                                    m.sc.dsa_attn_out.raw(),
                                    n_kv as u32,
                                    0,
                                    8,
                                );
                            }
                        } else if is_bf16 {
                            mist_mtl_enc_dsa_mqa_bf16(
                                m.sc.dsa_q.raw(),
                                m.mtp_dsa.kv_page_table_raw(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                m.sc.dsa_attn_out.raw(),
                                n_kv as u32,
                                0,
                            );
                        } else {
                            mist_mtl_enc_dsa_mqa(
                                m.sc.dsa_q.raw(),
                                m.mtp_dsa.kv_page_table_raw(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                m.sc.dsa_attn_out.raw(),
                                n_kv as u32,
                                0,
                            );
                        }
                        mist_mtl_enc_bf16_gemv(
                            self.wo.mtl().unwrap().raw(),
                            0,
                            m.sc.dsa_attn_out.raw(),
                            0,
                            mtp_sc.dsa_out.raw(),
                            0,
                            dim,
                            (p.n_heads * hd) as u32,
                        );
                    }
                } else {
                    if m.sc.dsa_scores.byte_len() < n_kv * 4 {
                        let step_sz = 4096usize;
                        let n_alloc = n_kv.div_ceil(step_sz) * step_sz;
                        m.ensure_dsa_scores(n_alloc * 4)?;
                    }
                    let mtp_sc = m.mtp.as_ref().unwrap();
                    unsafe {
                        mist_mtl_enc_layer_norm(
                            mtp_sc.attn_in.raw(),
                            self.m_idx_q_norm_w.as_ref().unwrap().raw(),
                            self.m_idx_q_norm_b.as_ref().unwrap().raw(),
                            m.sc.dsa_idx_q_in.raw(),
                            0,
                            ieps,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.idx_wq_b.mtl().unwrap().raw(),
                            0,
                            m.sc.dsa_idx_q_in.raw(),
                            0,
                            m.sc.dsa_idx_q.raw(),
                            0,
                            (ih * id) as u32,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.idx_weights_proj.mtl().unwrap().raw(),
                            0,
                            mtp_sc.attn_in.raw(),
                            0,
                            m.sc.dsa_idx_w.raw(),
                            0,
                            ih as u32,
                            dim,
                        );
                        mist_mtl_enc_dsa_indexer(
                            m.sc.dsa_idx_q.raw(),
                            m.sc.dsa_idx_w.raw(),
                            m.mtp_dsa.ik_page_table_raw(),
                            m.sc.dsa_scores.raw(),
                            n_kv as u32,
                        );
                        mist_mtl_enc_dsa_topk(
                            m.sc.dsa_scores.raw(),
                            0,
                            m.sc.dsa_topk_scratch.raw(),
                            m.sc.dsa_sel_idx.raw(),
                            0,
                            n_kv as u32,
                            topk_dsa as u32,
                        );
                        let cold_kv = if m.mtp_dsa.has_spilled() {
                            mist_mtl_commit_and_wait();
                            let ptr = m
                                .mtp_dsa
                                .prepare_cold_kv_gather(
                                    &mut m.sc.dsa_sel_idx.as_u32_mut()[..topk_dsa],
                                    None,
                                )?
                                .unwrap_or(std::ptr::null_mut());
                            mist_mtl_begin_batch();
                            ptr
                        } else {
                            std::ptr::null_mut()
                        };
                        if is_bf16 {
                            mist_mtl_enc_dsa_mqa_split_bf16(
                                m.sc.dsa_q.raw(),
                                m.mtp_dsa.kv_page_table_raw(),
                                m.sc.dsa_sel_idx.raw(),
                                cold_kv,
                                m.sc.dsa_part_o.raw(),
                                m.sc.dsa_part_m.raw(),
                                m.sc.dsa_part_l.raw(),
                                m.sc.dsa_attn_out.raw(),
                                topk_dsa as u32,
                                1,
                                8,
                            );
                        } else {
                            mist_mtl_enc_dsa_mqa_split(
                                m.sc.dsa_q.raw(),
                                m.mtp_dsa.kv_page_table_raw(),
                                m.sc.dsa_sel_idx.raw(),
                                cold_kv,
                                m.sc.dsa_part_o.raw(),
                                m.sc.dsa_part_m.raw(),
                                m.sc.dsa_part_l.raw(),
                                m.sc.dsa_attn_out.raw(),
                                topk_dsa as u32,
                                1,
                                8,
                            );
                        }
                        mist_mtl_enc_bf16_gemv(
                            self.wo.mtl().unwrap().raw(),
                            0,
                            m.sc.dsa_attn_out.raw(),
                            0,
                            mtp_sc.dsa_out.raw(),
                            0,
                            dim,
                            (p.n_heads * hd) as u32,
                        );
                    }
                }

                let mtp_sc = m.mtp.as_ref().unwrap();
                unsafe {
                    // Residual x += dsa_out, FFN norm, down_proj(shortcut), and shared expert!
                    mist_mtl_enc_vec_add(mtp_sc.x.raw(), mtp_sc.dsa_out.raw(), mtp_sc.x.raw(), dim);
                    mist_mtl_enc_rms_norm(
                        mtp_sc.x.raw(),
                        self.m_ffn_norm.as_ref().unwrap().raw(),
                        mtp_sc.ffn_in.raw(),
                        eps,
                        dim,
                    );
                    mist_mtl_enc_bf16_gemv(
                        self.down_proj.mtl().unwrap().raw(),
                        0,
                        mtp_sc.shortcut.raw(),
                        0,
                        m.sc.latent_in.raw(),
                        0,
                        lat,
                        dim,
                    );
                    mist_mtl_enc_bf16_gemv(
                        self.shared_w1.mtl().unwrap().raw(),
                        0,
                        mtp_sc.ffn_in.raw(),
                        0,
                        m.sc.shared_hidden.raw(),
                        0,
                        eh,
                        dim,
                    );
                    mist_mtl_enc_clamped_sq_relu(m.sc.shared_hidden.raw(), 0, eh, clamp);
                    mist_mtl_enc_bf16_gemv(
                        self.shared_w2.mtl().unwrap().raw(),
                        0,
                        m.sc.shared_hidden.raw(),
                        0,
                        m.sc.shared_out.raw(),
                        0,
                        dim,
                        eh,
                    );
                }
                (top_ids, topk, misses)
            } else {
                // Standard post-attention MTP MoE (e.g. Flash-422B: no shortcut_moe_pre_norm):
                // CB 1: RMSNorm+Concat -> mtp_linear -> DSA attention -> x += dsa_out -> ffn_norm -> gate + down_proj + shared!
                let pos_idx = m.mtp_dsa.len;
                let is_bf16 = m.mtp_dsa.kv_bf16;
                let (kv_raw, k_off, v_off, ik_raw, ik_off) = m.mtp_dsa.write_targets(pos_idx);
                {
                    let mtp_sc = m.mtp.as_ref().unwrap();
                    unsafe {
                        mist_mtl_begin_batch();
                        mist_mtl_enc_rms_norm_concat(
                            mtp_sc.emb.raw(),
                            mtp_sc.h_prev.raw(),
                            self.m_norm_e.as_ref().unwrap().raw(),
                            self.m_norm_h.as_ref().unwrap().raw(),
                            mtp_sc.cat.raw(),
                            eps,
                            dim,
                            e_first,
                            1,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.mtp_linear.mtl().unwrap().raw(),
                            0,
                            mtp_sc.cat.raw(),
                            0,
                            mtp_sc.x.raw(),
                            0,
                            dim,
                            2 * dim,
                        );
                        mist_mtl_enc_rms_norm(
                            mtp_sc.x.raw(),
                            self.m_attn_norm.as_ref().unwrap().raw(),
                            mtp_sc.attn_in.raw(),
                            eps,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.wq.mtl().unwrap().raw(),
                            0,
                            mtp_sc.attn_in.raw(),
                            0,
                            m.sc.dsa_q.raw(),
                            0,
                            (p.n_heads * hd) as u32,
                            dim,
                        );
                        if is_bf16 {
                            mist_mtl_enc_bf16_gemv(
                                self.wk.mtl().unwrap().raw(),
                                0,
                                mtp_sc.attn_in.raw(),
                                0,
                                m.sc.dsa_k.raw(),
                                0,
                                hd as u32,
                                dim,
                            );
                            mist_mtl_enc_cast_f32_to_bf16(
                                m.sc.dsa_k.raw(),
                                0,
                                kv_raw,
                                k_off,
                                hd as u32,
                            );
                            mist_mtl_enc_bf16_gemv(
                                self.wv.mtl().unwrap().raw(),
                                0,
                                mtp_sc.attn_in.raw(),
                                0,
                                m.sc.dsa_v.raw(),
                                0,
                                hd as u32,
                                dim,
                            );
                            mist_mtl_enc_cast_f32_to_bf16(
                                m.sc.dsa_v.raw(),
                                0,
                                kv_raw,
                                v_off,
                                hd as u32,
                            );
                        } else {
                            mist_mtl_enc_bf16_gemv(
                                self.wk.mtl().unwrap().raw(),
                                0,
                                mtp_sc.attn_in.raw(),
                                0,
                                kv_raw,
                                k_off,
                                hd as u32,
                                dim,
                            );
                            mist_mtl_enc_bf16_gemv(
                                self.wv.mtl().unwrap().raw(),
                                0,
                                mtp_sc.attn_in.raw(),
                                0,
                                kv_raw,
                                v_off,
                                hd as u32,
                                dim,
                            );
                        }
                        mist_mtl_enc_bf16_gemv(
                            self.idx_wk.mtl().unwrap().raw(),
                            0,
                            mtp_sc.attn_in.raw(),
                            0,
                            m.sc.dsa_idx_k_raw.raw(),
                            0,
                            id as u32,
                            dim,
                        );
                        mist_mtl_enc_layer_norm(
                            m.sc.dsa_idx_k_raw.raw(),
                            self.m_idx_k_norm_w.as_ref().unwrap().raw(),
                            self.m_idx_k_norm_b.as_ref().unwrap().raw(),
                            ik_raw,
                            ik_off,
                            ieps,
                            id as u32,
                        );
                    }
                }
                m.mtp_dsa.len += 1;
                let n_kv = m.mtp_dsa.len;

                if n_kv <= topk_dsa {
                    let mtp_sc = m.mtp.as_ref().unwrap();
                    unsafe {
                        if n_kv >= 256 {
                            if is_bf16 {
                                mist_mtl_enc_dsa_mqa_split_bf16(
                                    m.sc.dsa_q.raw(),
                                    m.mtp_dsa.kv_page_table_raw(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    m.sc.dsa_part_o.raw(),
                                    m.sc.dsa_part_m.raw(),
                                    m.sc.dsa_part_l.raw(),
                                    m.sc.dsa_attn_out.raw(),
                                    n_kv as u32,
                                    0,
                                    8,
                                );
                            } else {
                                mist_mtl_enc_dsa_mqa_split(
                                    m.sc.dsa_q.raw(),
                                    m.mtp_dsa.kv_page_table_raw(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    m.sc.dsa_part_o.raw(),
                                    m.sc.dsa_part_m.raw(),
                                    m.sc.dsa_part_l.raw(),
                                    m.sc.dsa_attn_out.raw(),
                                    n_kv as u32,
                                    0,
                                    8,
                                );
                            }
                        } else if is_bf16 {
                            mist_mtl_enc_dsa_mqa_bf16(
                                m.sc.dsa_q.raw(),
                                m.mtp_dsa.kv_page_table_raw(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                m.sc.dsa_attn_out.raw(),
                                n_kv as u32,
                                0,
                            );
                        } else {
                            mist_mtl_enc_dsa_mqa(
                                m.sc.dsa_q.raw(),
                                m.mtp_dsa.kv_page_table_raw(),
                                std::ptr::null_mut(),
                                std::ptr::null_mut(),
                                m.sc.dsa_attn_out.raw(),
                                n_kv as u32,
                                0,
                            );
                        }
                        mist_mtl_enc_bf16_gemv(
                            self.wo.mtl().unwrap().raw(),
                            0,
                            m.sc.dsa_attn_out.raw(),
                            0,
                            mtp_sc.dsa_out.raw(),
                            0,
                            dim,
                            (p.n_heads * hd) as u32,
                        );
                    }
                } else {
                    if m.sc.dsa_scores.byte_len() < n_kv * 4 {
                        let step_sz = 4096usize;
                        let n_alloc = n_kv.div_ceil(step_sz) * step_sz;
                        m.ensure_dsa_scores(n_alloc * 4)?;
                    }
                    let mtp_sc = m.mtp.as_ref().unwrap();
                    unsafe {
                        mist_mtl_enc_layer_norm(
                            mtp_sc.attn_in.raw(),
                            self.m_idx_q_norm_w.as_ref().unwrap().raw(),
                            self.m_idx_q_norm_b.as_ref().unwrap().raw(),
                            m.sc.dsa_idx_q_in.raw(),
                            0,
                            ieps,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.idx_wq_b.mtl().unwrap().raw(),
                            0,
                            m.sc.dsa_idx_q_in.raw(),
                            0,
                            m.sc.dsa_idx_q.raw(),
                            0,
                            (ih * id) as u32,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            self.idx_weights_proj.mtl().unwrap().raw(),
                            0,
                            mtp_sc.attn_in.raw(),
                            0,
                            m.sc.dsa_idx_w.raw(),
                            0,
                            ih as u32,
                            dim,
                        );
                        mist_mtl_enc_dsa_indexer(
                            m.sc.dsa_idx_q.raw(),
                            m.sc.dsa_idx_w.raw(),
                            m.mtp_dsa.ik_page_table_raw(),
                            m.sc.dsa_scores.raw(),
                            n_kv as u32,
                        );
                        mist_mtl_enc_dsa_topk(
                            m.sc.dsa_scores.raw(),
                            0,
                            m.sc.dsa_topk_scratch.raw(),
                            m.sc.dsa_sel_idx.raw(),
                            0,
                            n_kv as u32,
                            topk_dsa as u32,
                        );
                        let cold_kv = if m.mtp_dsa.has_spilled() {
                            mist_mtl_commit_and_wait();
                            let ptr = m
                                .mtp_dsa
                                .prepare_cold_kv_gather(
                                    &mut m.sc.dsa_sel_idx.as_u32_mut()[..topk_dsa],
                                    None,
                                )?
                                .unwrap_or(std::ptr::null_mut());
                            mist_mtl_begin_batch();
                            ptr
                        } else {
                            std::ptr::null_mut()
                        };
                        if is_bf16 {
                            mist_mtl_enc_dsa_mqa_split_bf16(
                                m.sc.dsa_q.raw(),
                                m.mtp_dsa.kv_page_table_raw(),
                                m.sc.dsa_sel_idx.raw(),
                                cold_kv,
                                m.sc.dsa_part_o.raw(),
                                m.sc.dsa_part_m.raw(),
                                m.sc.dsa_part_l.raw(),
                                m.sc.dsa_attn_out.raw(),
                                topk_dsa as u32,
                                1,
                                8,
                            );
                        } else {
                            mist_mtl_enc_dsa_mqa_split(
                                m.sc.dsa_q.raw(),
                                m.mtp_dsa.kv_page_table_raw(),
                                m.sc.dsa_sel_idx.raw(),
                                cold_kv,
                                m.sc.dsa_part_o.raw(),
                                m.sc.dsa_part_m.raw(),
                                m.sc.dsa_part_l.raw(),
                                m.sc.dsa_attn_out.raw(),
                                topk_dsa as u32,
                                1,
                                8,
                            );
                        }
                        mist_mtl_enc_bf16_gemv(
                            self.wo.mtl().unwrap().raw(),
                            0,
                            m.sc.dsa_attn_out.raw(),
                            0,
                            mtp_sc.dsa_out.raw(),
                            0,
                            dim,
                            (p.n_heads * hd) as u32,
                        );
                    }
                }

                let mtp_sc = m.mtp.as_ref().unwrap();
                unsafe {
                    mist_mtl_enc_vec_add(mtp_sc.x.raw(), mtp_sc.dsa_out.raw(), mtp_sc.x.raw(), dim);
                    mist_mtl_enc_rms_norm(
                        mtp_sc.x.raw(),
                        self.m_ffn_norm.as_ref().unwrap().raw(),
                        mtp_sc.ffn_in.raw(),
                        eps,
                        dim,
                    );
                    mist_mtl_enc_bf16_gemv(
                        self.gate.mtl().unwrap().raw(),
                        0,
                        mtp_sc.ffn_in.raw(),
                        0,
                        m.sc.router_logits.raw(),
                        0,
                        ne,
                        dim,
                    );
                    mist_mtl_enc_bf16_gemv(
                        self.down_proj.mtl().unwrap().raw(),
                        0,
                        mtp_sc.ffn_in.raw(),
                        0,
                        m.sc.latent_in.raw(),
                        0,
                        lat,
                        dim,
                    );
                    mist_mtl_enc_bf16_gemv(
                        self.shared_w1.mtl().unwrap().raw(),
                        0,
                        mtp_sc.ffn_in.raw(),
                        0,
                        m.sc.shared_hidden.raw(),
                        0,
                        eh,
                        dim,
                    );
                    mist_mtl_enc_clamped_sq_relu(m.sc.shared_hidden.raw(), 0, eh, clamp);
                    mist_mtl_enc_bf16_gemv(
                        self.shared_w2.mtl().unwrap().raw(),
                        0,
                        m.sc.shared_hidden.raw(),
                        0,
                        m.sc.shared_out.raw(),
                        0,
                        dim,
                        eh,
                    );
                    mist_mtl_commit_and_wait();
                }

                let (top_ids, weights, topk) =
                    self.select_moe_topk(p, m.sc.router_logits.as_f32());
                m.sc.exp_weights.as_f32_mut()[..topk].copy_from_slice(&weights[..topk]);
                let misses: Vec<usize> = top_ids[..topk]
                    .iter()
                    .copied()
                    .filter(|&eid| !self.experts.is_cached(eid))
                    .collect();
                unsafe {
                    mist_mtl_begin_batch();
                }
                (top_ids, topk, misses)
            };
            let mtp_sc = m.mtp.as_ref().unwrap();

            // Overlap cold MTP expert NVMe reads concurrently with GPU DSA + shared expert + HIT experts!
            let mut hit_blobs = memory::try_vec_with_capacity(topk, "MTP draft hit blobs")?;
            let mut miss_slots: Vec<(u32, usize)> = Vec::new();
            for (k, &eid) in top_ids[..topk].iter().enumerate() {
                if self.experts.is_cached(eid) {
                    hit_blobs.push((k as u32, self.experts.get(self.store, eid)?));
                } else {
                    miss_slots.push((k as u32, eid));
                }
            }

            let encode_mtp_group = |group: &[(u32, Arc<MtpExpertBlob>)]| {
                if group.is_empty() {
                    return;
                }
                let n = group.len();
                let mut w1_b = [std::ptr::null_mut(); 32];
                let mut w1_o = [0u32; 32];
                let mut s1_b = [std::ptr::null_mut(); 32];
                let mut s1_o = [0u32; 32];
                let mut w2_b = [std::ptr::null_mut(); 32];
                let mut w2_o = [0u32; 32];
                let mut s2_b = [std::ptr::null_mut(); 32];
                let mut s2_o = [0u32; 32];
                let mut slots = [0u32; 32];
                for (i, (slot, blob)) in group.iter().enumerate() {
                    let (wb1, wo1, sb1, so1) = blob.metal_raw_ptrs(true).unwrap();
                    let (wb2, wo2, sb2, so2) = blob.metal_raw_ptrs(false).unwrap();
                    w1_b[i] = wb1;
                    w1_o[i] = wo1;
                    s1_b[i] = sb1;
                    s1_o[i] = so1;
                    w2_b[i] = wb2;
                    w2_o[i] = wo2;
                    s2_b[i] = sb2;
                    s2_o[i] = so2;
                    slots[i] = *slot;
                }
                unsafe {
                    mist_mtl_enc_mxfp4_gather_gemv(
                        w1_b.as_ptr(),
                        w1_o.as_ptr(),
                        s1_b.as_ptr(),
                        s1_o.as_ptr(),
                        slots.as_ptr(),
                        n as u32,
                        m.sc.latent_in.raw(),
                        m.sc.exp_hidden.raw(),
                        eh,
                        lat,
                        1,
                        clamp,
                    );
                    mist_mtl_enc_mxfp4_gather_gemv(
                        w2_b.as_ptr(),
                        w2_o.as_ptr(),
                        s2_b.as_ptr(),
                        s2_o.as_ptr(),
                        slots.as_ptr(),
                        n as u32,
                        m.sc.exp_hidden.raw(),
                        m.sc.exp_out.raw(),
                        lat,
                        eh,
                        0,
                        0.0,
                    );
                }
            };

            encode_mtp_group(&hit_blobs);
            let mut miss_blobs: Vec<(u32, Arc<MtpExpertBlob>)> = Vec::new();
            if !misses.is_empty() {
                unsafe {
                    mist_mtl_flush_async();
                }
                self.experts.prefetch(self.store, &misses);
                for (slot, eid) in miss_slots {
                    miss_blobs.push((slot, self.experts.get(self.store, eid)?));
                }
                encode_mtp_group(&miss_blobs);
            }

            unsafe {
                mist_mtl_enc_moe_accum(
                    m.sc.exp_out.raw(),
                    m.sc.exp_weights.raw(),
                    m.sc.latent_acc.raw(),
                    lat,
                    topk as u32,
                );
                mist_mtl_enc_rms_norm(
                    m.sc.latent_acc.raw(),
                    self.m_routed_norm.as_ref().unwrap().raw(),
                    m.sc.latent_norm.raw(),
                    eps,
                    lat,
                );
                mist_mtl_enc_bf16_gemv(
                    self.up_proj.mtl().unwrap().raw(),
                    0,
                    m.sc.latent_norm.raw(),
                    0,
                    m.sc.routed_out.raw(),
                    0,
                    dim,
                    lat,
                );
                mist_mtl_enc_vec_add(
                    m.sc.shared_out.raw(),
                    m.sc.routed_out.raw(),
                    m.sc.update.raw(),
                    dim,
                );
                mist_mtl_enc_vec_add(mtp_sc.x.raw(), m.sc.update.raw(), mtp_sc.x.raw(), dim);
                mist_mtl_enc_rms_norm(
                    mtp_sc.x.raw(),
                    self.m_mtp_norm.as_ref().unwrap().raw(),
                    mtp_sc.h_normed.raw(),
                    eps,
                    dim,
                );

                // Chain next depth's h_prev directly on GPU (zero host copy)!
                if step + 1 < draft_k {
                    let src_h = if self.chain_pre_norm {
                        mtp_sc.x.raw()
                    } else {
                        mtp_sc.h_normed.raw()
                    };
                    mist_mtl_enc_copy_f32(src_h, 0, mtp_sc.h_prev.raw(), 0, dim);
                }

                // FR-Spec Frequency-Ranked Metal LM-head (full 32K logits in 128 KiB L2 when gating or stochastic)
                if !need_logits {
                    mist_mtl_enc_flash_lm(
                        output_weight.mtl().unwrap().raw(),
                        mtp_sc.h_normed.raw(),
                        m.sc.flash_blk_max.raw(),
                        m.sc.flash_blk_idx.raw(),
                        draft_v,
                        dim,
                        0.0,
                        0,
                    );
                } else {
                    mist_mtl_enc_bf16_gemv(
                        output_weight.mtl().unwrap().raw(),
                        0,
                        mtp_sc.h_normed.raw(),
                        0,
                        m.sc.logits.raw(),
                        0,
                        draft_v,
                        dim,
                    );
                }
                mist_mtl_commit_and_wait();
            }
            drop(hit_blobs);
            drop(miss_blobs);
            drafts_run += 1;

            let prop = if !need_logits {
                let n_tg = draft_v.div_ceil(32) as usize;
                let mv = m.sc.flash_blk_max.as_f32();
                let mi = m.sc.flash_blk_idx.as_u32();
                let mut bv = f32::NEG_INFINITY;
                let mut best = 0u32;
                for g in 0..n_tg {
                    if mv[g] > bv {
                        bv = mv[g];
                        best = mi[g];
                    }
                }
                DraftProposal::greedy(best)
            } else {
                let logits = &m.sc.logits.as_f32()[..draft_v as usize];
                sampler.sample_draft(logits)
            };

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
            }
        }

        Ok((proposals, drafts_run))
    }
}
