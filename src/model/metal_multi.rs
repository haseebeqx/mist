//! Production multi-session continuous batched decode engine on Direct Metal 3/4.
//!
//! Executes `B >= 2` independent sessions in a single strictly-lossless (`fastMathEnabled = NO`)
//! forward pass, amortizing all BF16 trunk weights, shared experts, deduplicated routed MXFP4
//! experts, and NVMe prefetch waves across all active sessions while keeping per-session GDP and
//! paged DSA KV states completely isolated.

use std::sync::Arc;

use anyhow::{Context, Result};

use crate::lora::{LoraAdapter, LoraBlockSlot};
use crate::memory;
use crate::sampler::Sampler;
use crate::state::{MetalBatchDecodeScratch, ModelState};
use crate::weights::{ExpertBlob, ExpertStore};

use super::helpers::*;
use super::{FfnWeights, MixerWeights, NemoChonkModel};

/// Encode a group of routed MoE experts strictly bit-exact to single-token `mxfp4_gemv_k`!
/// Splits any expert with `cnt > 4` into slices of `<= 4` (`mxfp4_gather_gemv_k` for `1`,
/// `mxfp4_gather_gemm_batch_k` for `2..=4`), avoiding `mxfp4_gemm_sg64_k` MMA K-reordering.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
unsafe fn encode_moe_group_batch(
    x_pack: &crate::metal::MtlBuf,
    hid_pack: &crate::metal::MtlBuf,
    out_pack: &crate::metal::MtlBuf,
    group: &[(Arc<ExpertBlob>, usize, usize)],
    lat: usize,
    eh: usize,
    clamp: f32,
) {
    use crate::metal::*;
    if group.is_empty() {
        return;
    }

    type SingleEntry = (
        *mut std::ffi::c_void,
        u32,
        *mut std::ffi::c_void,
        u32,
        *mut std::ffi::c_void,
        u32,
        *mut std::ffi::c_void,
        u32,
        u32,
    );
    type SmallEntry = (
        *mut std::ffi::c_void,
        u32,
        *mut std::ffi::c_void,
        u32,
        *mut std::ffi::c_void,
        u32,
        *mut std::ffi::c_void,
        u32,
        u32,
        u32,
    );

    let mut singles: Vec<SingleEntry> = Vec::new();
    let mut smalls: Vec<SmallEntry> = Vec::new();
    let mut pezzulli_slices: Vec<(usize, usize, usize)> = Vec::new();

    for (gi, (blob, start_slot, cnt)) in group.iter().enumerate() {
        if let (Some((wb1, wo1, sb1, so1)), Some((wb2, wo2, sb2, so2))) =
            (blob.metal_raw_ptrs(true), blob.metal_raw_ptrs(false))
        {
            let mut off = 0usize;
            while off < *cnt {
                let take = (*cnt - off).min(4);
                let sl = (*start_slot + off) as u32;
                if take == 1 {
                    singles.push((wb1, wo1, sb1, so1, wb2, wo2, sb2, so2, sl));
                } else {
                    smalls.push((wb1, wo1, sb1, so1, wb2, wo2, sb2, so2, sl, take as u32));
                }
                off += take;
            }
        } else {
            // Pezzulli 3-bit scales: also chunk to <= 4 so we stay on `pezzulli_mxfp4_gemm_batch_k`.
            let mut off = 0usize;
            while off < *cnt {
                let take = (*cnt - off).min(4);
                pezzulli_slices.push((gi, *start_slot + off, take));
                off += take;
            }
        }
    }

    for chunk in singles.chunks(64) {
        let mut w1b = [std::ptr::null_mut(); 64];
        let mut w1o = [0u32; 64];
        let mut s1b = [std::ptr::null_mut(); 64];
        let mut s1o = [0u32; 64];
        let mut w2b = [std::ptr::null_mut(); 64];
        let mut w2o = [0u32; 64];
        let mut s2b = [std::ptr::null_mut(); 64];
        let mut s2o = [0u32; 64];
        let mut sl = [0u32; 64];
        for (i, e) in chunk.iter().enumerate() {
            w1b[i] = e.0;
            w1o[i] = e.1;
            s1b[i] = e.2;
            s1o[i] = e.3;
            w2b[i] = e.4;
            w2o[i] = e.5;
            s2b[i] = e.6;
            s2o[i] = e.7;
            sl[i] = e.8;
        }
        mist_mtl_enc_mxfp4_gather_gemv(
            w1b.as_ptr(),
            w1o.as_ptr(),
            s1b.as_ptr(),
            s1o.as_ptr(),
            sl.as_ptr(),
            chunk.len() as u32,
            x_pack.raw(),
            hid_pack.raw(),
            eh as u32,
            lat as u32,
            0,
            clamp,
        );
        mist_mtl_enc_mxfp4_gather_gemv(
            w2b.as_ptr(),
            w2o.as_ptr(),
            s2b.as_ptr(),
            s2o.as_ptr(),
            sl.as_ptr(),
            chunk.len() as u32,
            hid_pack.raw(),
            out_pack.raw(),
            lat as u32,
            eh as u32,
            0,
            0.0,
        );
    }

    for chunk in smalls.chunks(64) {
        let mut w1b = [std::ptr::null_mut(); 64];
        let mut w1o = [0u32; 64];
        let mut s1b = [std::ptr::null_mut(); 64];
        let mut s1o = [0u32; 64];
        let mut w2b = [std::ptr::null_mut(); 64];
        let mut w2o = [0u32; 64];
        let mut s2b = [std::ptr::null_mut(); 64];
        let mut s2o = [0u32; 64];
        let mut st = [0u32; 64];
        let mut cn = [0u32; 64];
        for (i, e) in chunk.iter().enumerate() {
            w1b[i] = e.0;
            w1o[i] = e.1;
            s1b[i] = e.2;
            s1o[i] = e.3;
            w2b[i] = e.4;
            w2o[i] = e.5;
            s2b[i] = e.6;
            s2o[i] = e.7;
            st[i] = e.8;
            cn[i] = e.9;
        }
        mist_mtl_enc_mxfp4_gather_gemm_batch(
            w1b.as_ptr(),
            w1o.as_ptr(),
            s1b.as_ptr(),
            s1o.as_ptr(),
            st.as_ptr(),
            cn.as_ptr(),
            chunk.len() as u32,
            x_pack.raw(),
            hid_pack.raw(),
            eh as u32,
            lat as u32,
            clamp,
        );
        mist_mtl_enc_mxfp4_gather_gemm_batch(
            w2b.as_ptr(),
            w2o.as_ptr(),
            s2b.as_ptr(),
            s2o.as_ptr(),
            st.as_ptr(),
            cn.as_ptr(),
            chunk.len() as u32,
            hid_pack.raw(),
            out_pack.raw(),
            lat as u32,
            eh as u32,
            0.0,
        );
    }

    if !pezzulli_slices.is_empty() {
        mist_mtl_begin_concurrent();
        for &(gi, start_slot, cnt) in &pezzulli_slices {
            let blob = &group[gi].0;
            let ok1 = if cnt == 1 {
                blob.encode_metal_gemv(
                    true,
                    x_pack,
                    start_slot * lat * 4,
                    hid_pack,
                    start_slot * eh * 4,
                    eh as u32,
                    lat as u32,
                    clamp,
                )
            } else {
                blob.encode_metal_gemm_batch(
                    true,
                    x_pack,
                    start_slot * lat * 4,
                    hid_pack,
                    start_slot * eh * 4,
                    eh as u32,
                    lat as u32,
                    cnt as u32,
                    clamp,
                )
            };
            debug_assert!(ok1);
        }
        mist_mtl_concurrent_barrier();
        for &(gi, start_slot, cnt) in &pezzulli_slices {
            let blob = &group[gi].0;
            let ok2 = if cnt == 1 {
                blob.encode_metal_gemv(
                    false,
                    hid_pack,
                    start_slot * eh * 4,
                    out_pack,
                    start_slot * lat * 4,
                    lat as u32,
                    eh as u32,
                    0.0,
                )
            } else {
                blob.encode_metal_gemm_batch(
                    false,
                    hid_pack,
                    start_slot * eh * 4,
                    out_pack,
                    start_slot * lat * 4,
                    lat as u32,
                    eh as u32,
                    cnt as u32,
                    0.0,
                )
            };
            debug_assert!(ok2);
        }
        mist_mtl_end_concurrent();
    }
}

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    /// Advance `B` concurrent sessions by 1 decode token each and sample each session's next token.
    ///
    /// - On Metal with `B >= 2`, executes a unified batched GPU step with shared BF16 trunk GEMMs,
    ///   concurrent GDP mixer encoding, unified pre-mixer shortcut MoE routing + overlapped NVMe
    ///   prefetch, and FlashSampling (all-greedy) or single-pass batched logits (mixed sampling).
    /// - Falls back cleanly to single-token `forward_token_and_sample` when `B == 1` or on CPU.
    pub fn forward_decode_batch_and_sample(
        &self,
        states: &mut [&mut ModelState],
        tokens: &[u32],
        samplers: &mut [&mut Sampler],
        batch_sc: Option<&mut MetalBatchDecodeScratch>,
    ) -> Result<Vec<u32>> {
        let none_loras = vec![None; states.len()];
        self.forward_decode_batch_and_sample_with_lora(
            states,
            tokens,
            samplers,
            &none_loras,
            batch_sc,
        )
    }

    /// Advance `B` concurrent sessions by 1 decode token each with heterogeneous per-session
    /// LoRA adapters (`loras[i] = None` runs unmodified base weights for session `i`).
    pub fn forward_decode_batch_and_sample_with_lora(
        &self,
        states: &mut [&mut ModelState],
        tokens: &[u32],
        samplers: &mut [&mut Sampler],
        loras: &[Option<&LoraAdapter>],
        batch_sc: Option<&mut MetalBatchDecodeScratch>,
    ) -> Result<Vec<u32>> {
        let b = states.len();
        anyhow::ensure!(b == tokens.len() && b == samplers.len() && b == loras.len());
        if b == 0 {
            return Ok(Vec::new());
        }
        #[cfg(target_os = "macos")]
        if b >= 2 && states.iter().all(|s| s.metal.is_some()) {
            if let Some(batch_sc) = batch_sc {
                return self.forward_decode_batch_metal(states, tokens, samplers, loras, batch_sc);
            }
        }

        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            let next_tok = self.forward_token_and_sample_with_lora(
                tokens[i],
                None,
                loras[i],
                states[i],
                samplers[i],
                None,
            )?;
            out.push(next_tok);
        }
        Ok(out)
    }

    #[cfg(target_os = "macos")]
    fn forward_decode_batch_metal(
        &self,
        states: &mut [&mut ModelState],
        tokens: &[u32],
        samplers: &mut [&mut Sampler],
        loras: &[Option<&LoraAdapter>],
        sc: &mut MetalBatchDecodeScratch,
    ) -> Result<Vec<u32>> {
        use crate::metal::*;
        let b = states.len();
        anyhow::ensure!(
            b >= 2 && b <= sc.max_batch,
            "batch size {b} out of bounds for MetalBatchDecodeScratch (max={})",
            sc.max_batch
        );

        let dim = self.params.dim;
        let dim_u32 = dim as u32;
        let b_u32 = b as u32;
        let n_streams = self.params.num_streams();
        let eps = self.params.norm_eps;
        let clamp = self.params.squared_relu_tanh_clamp_scale;
        let h = self.params.gdp.n_qk_heads;
        let d = self.params.gdp.qk_head_dim;
        let v = self.params.gdp.v_head_dim;
        let r = self.params.gdp.num_householder;
        let lower_bnd = self.params.gdp.decay.lower_bound.unwrap_or(1.0);
        let q_len = h * d;
        let k_len = h * r * d;
        let v_len = h * r * v;
        let b_len = h * r;
        let dec_len = h;
        let gdp_fused_rows = q_len + k_len + v_len + b_len + dec_len + h * v;
        let q_off_f = 0usize;
        let k_off_f = q_len;
        let v_off_f = q_len + k_len;
        let b_off_f = q_len + k_len + v_len;
        let dec_off_f = q_len + k_len + v_len + b_len;
        let gate_off_f = q_len + k_len + v_len + b_len + dec_len;

        let nh = self.params.n_heads;
        let hd = self.params.head_dim;
        let ih = self.params.dsa.n_heads;
        let id = self.params.dsa.head_dim;
        let ieps = self.params.dsa.norm_eps;
        let topk_dsa = self.params.dsa.topk;
        let ne = self.params.moe.num_experts;
        let topk_moe = self.params.moe.num_experts_per_tok;
        let lat = self.params.moe.expert_latent_dim;
        let eh = self.params.moe.expert_hidden_dim;
        let v_sz = self.params.vocab_size;
        let router_flags = (if self.params.router_bias_on_logits() {
            1u32
        } else {
            0u32
        }) | (if self.params.renorm_router_weights() {
            2u32
        } else {
            0u32
        });

        let max_lora_rank: usize = loras
            .iter()
            .filter_map(|opt| opt.map(|a| a.max_rank))
            .max()
            .unwrap_or(0);
        let lora_h = if max_lora_rank > 0 {
            Some(
                MtlBuf::alloc_cached(b * max_lora_rank * 4)
                    .context("MTL multi-LoRA intermediate scratch")?,
            )
        } else {
            None
        };

        // 1. Embed all B tokens into contiguous zero-copy `sc.streams` [B, 3, dim]
        {
            let s_slice = sc.streams.as_f32_mut();
            let mut emb_tmp = memory::try_vec(dim, 0.0f32, "Metal batch-decode emb")?;
            for (bi, &tok) in tokens.iter().enumerate() {
                self.tok_embeddings.lookup_f32(tok as usize, &mut emb_tmp)?;
                if let Some(el) = loras[bi].and_then(|l| l.tok_embeddings.as_ref()) {
                    el.add_to_row(tok as usize, &mut emb_tmp);
                }
                for s in 0..n_streams {
                    let off = (bi * n_streams + s) * dim;
                    s_slice[off..off + dim].copy_from_slice(&emb_tmp);
                }
            }
        }

        let mut step_live_blobs: Vec<Arc<ExpertBlob>> =
            memory::try_vec_with_capacity(b * topk_moe * 2, "Metal batch-decode live blobs")?;
        let mut batch_open = false;

        for (block_idx, block) in self.blocks.iter().enumerate() {
            // Pre-Mixer Exact Shortcut Routing (unified across all B sessions!)
            struct PreRoutedDecodeBatch {
                total_slots: usize,
                hit_blobs: Vec<(Arc<ExpertBlob>, usize, usize)>,
                miss_active: Vec<(usize, usize, usize)>,
                misses: Vec<usize>,
            }
            let mut pre_routed: Option<PreRoutedDecodeBatch> = None;

            if let FfnWeights::Moe { w, .. } = &block.ffn {
                unsafe {
                    if !batch_open {
                        mist_mtl_begin_batch();
                    }
                    mist_mtl_enc_wide_read_batch(
                        sc.streams.raw(),
                        block.m_attn_norm.as_ref().unwrap().raw(),
                        sc.cur.raw(),
                        std::ptr::null_mut(),
                        block.attn_conn.read[0],
                        block.attn_conn.read[1],
                        block.attn_conn.read[2],
                        eps,
                        dim_u32,
                        0,
                        b_u32,
                    );
                    mist_mtl_enc_wide_read_batch(
                        sc.streams.raw(),
                        w.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                        sc.shortcut.raw(),
                        std::ptr::null_mut(),
                        w.shortcut_read[0],
                        w.shortcut_read[1],
                        w.shortcut_read[2],
                        eps,
                        dim_u32,
                        0,
                        b_u32,
                    );
                    mist_mtl_enc_bf16_gemm_decode_off(
                        w.gate.mtl().unwrap().raw(),
                        sc.shortcut.raw(),
                        0,
                        sc.rlogits.raw(),
                        0,
                        ne as u32,
                        dim_u32,
                        b_u32,
                    );
                    encode_lora_multi_block_slot(
                        loras,
                        block_idx,
                        LoraBlockSlot::MoeGate,
                        sc.shortcut.raw(),
                        0,
                        lora_h.as_ref(),
                        sc.rlogits.raw(),
                        0,
                        dim,
                        ne,
                        0,
                    );
                    mist_mtl_enc_moe_router_topk_batch(
                        sc.rlogits.raw(),
                        w.m_router_biases.as_ref().unwrap().raw(),
                        sc.router_top_ids.raw(),
                        sc.router_top_wts.raw(),
                        ne as u32,
                        topk_moe as u32,
                        self.params.moe.routed_scale,
                        router_flags,
                        b_u32,
                    );
                    mist_mtl_commit_and_wait();
                }
                step_live_blobs.clear();

                for bucket in &mut sc.buckets {
                    bucket.clear();
                }
                {
                    let ids_s = sc.router_top_ids.as_u32();
                    let wts_s = sc.router_top_wts.as_f32();
                    for bi in 0..b {
                        for k in 0..topk_moe {
                            let eid = ids_s[bi * topk_moe + k] as usize;
                            let wt = wts_s[bi * topk_moe + k];
                            let bucket = &mut sc.buckets[eid];
                            bucket.try_reserve(1).map_err(|e| {
                                anyhow::anyhow!("failed to reserve MoE bucket entry: {e}")
                            })?;
                            bucket.push((bi, k, wt));
                        }
                    }
                }

                let mut hit_active: Vec<(usize, usize, usize)> = Vec::new();
                let mut miss_active: Vec<(usize, usize, usize)> = Vec::new();
                let mut misses: Vec<usize> = Vec::new();
                let mut slot_cursor = 0usize;
                {
                    let st_u32 = sc.slot_tok.as_u32_mut();
                    let ts_u32 = sc.tok_slots.as_u32_mut();
                    let tw_f32 = sc.tok_wts.as_f32_mut();
                    for (eid, items_b) in sc.buckets.iter().enumerate() {
                        if items_b.is_empty() {
                            continue;
                        }
                        let start_slot = slot_cursor;
                        for &(bi, k, wt) in items_b {
                            st_u32[slot_cursor] = bi as u32;
                            // Write in exact router-rank `k` order (bit-exact to single-token decode!)
                            ts_u32[bi * topk_moe + k] = slot_cursor as u32;
                            tw_f32[bi * topk_moe + k] = wt;
                            slot_cursor += 1;
                        }
                        let entry = (eid, start_slot, items_b.len());
                        if self.expert_store.is_cached(w.moe_idx, eid) {
                            hit_active.push(entry);
                        } else {
                            misses.push(eid);
                            miss_active.push(entry);
                        }
                    }
                }

                let mut hit_blobs = memory::try_vec_with_capacity(
                    hit_active.len(),
                    "Metal batch-decode hit blobs",
                )?;
                for &(eid, start_slot, cnt) in &hit_active {
                    let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                    if let Some(blob) = ew.blob() {
                        hit_blobs.push((Arc::clone(blob), start_slot, cnt));
                    }
                }

                pre_routed = Some(PreRoutedDecodeBatch {
                    total_slots: slot_cursor,
                    hit_blobs,
                    miss_active,
                    misses,
                });

                unsafe {
                    mist_mtl_begin_batch();
                    batch_open = true;
                }
            } else {
                unsafe {
                    if !batch_open {
                        mist_mtl_begin_batch();
                        batch_open = true;
                    }
                    mist_mtl_enc_wide_read_batch(
                        sc.streams.raw(),
                        block.m_attn_norm.as_ref().unwrap().raw(),
                        sc.cur.raw(),
                        std::ptr::null_mut(),
                        block.attn_conn.read[0],
                        block.attn_conn.read[1],
                        block.attn_conn.read[2],
                        eps,
                        dim_u32,
                        0,
                        b_u32,
                    );
                }
            }

            let moe_idx_opt = match &block.ffn {
                FfnWeights::Moe { w, .. } => Some(w.moe_idx),
                _ => None,
            };

            // Overlap background NVMe prefetch of miss experts with ALL B sessions' mixers +
            // shared expert + cached hit experts!
            std::thread::scope(|scope| -> Result<()> {
                let bg_misses = match (moe_idx_opt, &pre_routed) {
                    (Some(moe_idx), Some(pr)) if !pr.misses.is_empty() => {
                        let miss_ids = pr.misses.clone();
                        let es = &self.expert_store;
                        Some(scope.spawn(move || {
                            es.prefetch_experts(moe_idx, &miss_ids);
                        }))
                    }
                    _ => None,
                };

                // -----------------------------------------------------------------
                // 1. MIXER (GDP or DSA) across all B sessions
                // -----------------------------------------------------------------
                match &block.mixer {
                    MixerWeights::Gdp { gdp_idx, w } => unsafe {
                        mist_mtl_enc_bf16_gemm_decode_off(
                            w.w_fused.mtl().unwrap().raw(),
                            sc.cur.raw(),
                            0,
                            sc.gdp_fused.raw(),
                            0,
                            gdp_fused_rows as u32,
                            dim_u32,
                            b_u32,
                        );
                        encode_lora_multi_gdp_fused(
                            loras,
                            block_idx,
                            sc.cur.raw(),
                            lora_h.as_ref(),
                            sc.gdp_fused.raw(),
                            dim,
                            gdp_fused_rows,
                            q_off_f,
                            k_off_f,
                            v_off_f,
                            b_off_f,
                            dec_off_f,
                            gate_off_f,
                        );
                        // Concurrent encoder executes all B sessions' disjoint conv1d & recurrence in parallel!
                        mist_mtl_begin_concurrent();
                        for (bi, st) in states.iter_mut().enumerate() {
                            let base_f = bi * gdp_fused_rows;
                            let gst = &mut st.metal.as_mut().unwrap().gdp[*gdp_idx];
                            mist_mtl_enc_gdp_conv1d(
                                sc.gdp_fused.raw(),
                                (base_f + q_off_f) * 4,
                                gst.q_conv.raw(),
                                w.m_q_conv_t.as_ref().unwrap().raw(),
                                sc.gdp_q.raw(),
                                bi * q_len * 4,
                                q_len as u32,
                                gst.q_head,
                            );
                            mist_mtl_enc_gdp_conv1d(
                                sc.gdp_fused.raw(),
                                (base_f + k_off_f) * 4,
                                gst.k_conv.raw(),
                                w.m_k_conv_t.as_ref().unwrap().raw(),
                                sc.gdp_k.raw(),
                                bi * k_len * 4,
                                k_len as u32,
                                gst.k_head,
                            );
                            mist_mtl_enc_gdp_conv1d(
                                sc.gdp_fused.raw(),
                                (base_f + v_off_f) * 4,
                                gst.v_conv.raw(),
                                w.m_v_conv_t.as_ref().unwrap().raw(),
                                sc.gdp_v.raw(),
                                bi * v_len * 4,
                                v_len as u32,
                                gst.v_head,
                            );
                            gst.q_head = (gst.q_head + 1) % 3;
                            gst.k_head = (gst.k_head + 1) % 3;
                            gst.v_head = (gst.v_head + 1) % 3;
                        }
                        mist_mtl_concurrent_barrier();
                        for (bi, st) in states.iter_mut().enumerate() {
                            let base_f = bi * gdp_fused_rows;
                            let gst = &mut st.metal.as_mut().unwrap().gdp[*gdp_idx];
                            mist_mtl_enc_gdp_recurrent_off(
                                gst.ssm.raw(),
                                sc.gdp_q.raw(),
                                bi * q_len * 4,
                                sc.gdp_k.raw(),
                                bi * k_len * 4,
                                sc.gdp_v.raw(),
                                bi * v_len * 4,
                                sc.gdp_fused.raw(),
                                (base_f + b_off_f) * 4,
                                sc.gdp_fused.raw(),
                                (base_f + dec_off_f) * 4,
                                w.m_neg_exp_a.as_ref().unwrap().raw(),
                                w.m_dt_bias.as_ref().unwrap().raw(),
                                sc.gdp_fused.raw(),
                                (base_f + gate_off_f) * 4,
                                w.m_o_norm.as_ref().unwrap().raw(),
                                sc.gdp_out.raw(),
                                bi * h * v * 4,
                                eps,
                                lower_bnd,
                            );
                        }
                        mist_mtl_end_concurrent();

                        mist_mtl_enc_bf16_gemm_decode_off(
                            w.wo.mtl().unwrap().raw(),
                            sc.gdp_out.raw(),
                            0,
                            sc.update.raw(),
                            0,
                            dim_u32,
                            (h * v) as u32,
                            b_u32,
                        );
                        encode_lora_multi_block_slot(
                            loras,
                            block_idx,
                            LoraBlockSlot::GdpWo,
                            sc.gdp_out.raw(),
                            0,
                            lora_h.as_ref(),
                            sc.update.raw(),
                            0,
                            h * v,
                            dim,
                            0,
                        );
                    },
                    MixerWeights::Dsa { dsa_idx, w } => {
                        let any_sparse = states
                            .iter()
                            .any(|st| st.metal.as_ref().unwrap().dsa[*dsa_idx].len + 1 > topk_dsa);

                        unsafe {
                            mist_mtl_enc_bf16_gemm_decode_off(
                                w.wq.mtl().unwrap().raw(),
                                sc.cur.raw(),
                                0,
                                sc.dsa_q.raw(),
                                0,
                                (nh * hd) as u32,
                                dim_u32,
                                b_u32,
                            );
                            encode_lora_multi_block_slot(
                                loras,
                                block_idx,
                                LoraBlockSlot::DsaWq,
                                sc.cur.raw(),
                                0,
                                lora_h.as_ref(),
                                sc.dsa_q.raw(),
                                0,
                                dim,
                                nh * hd,
                                0,
                            );
                            mist_mtl_enc_bf16_gemm_decode_off(
                                w.idx_wk.mtl().unwrap().raw(),
                                sc.cur.raw(),
                                0,
                                sc.dsa_ik_raw.raw(),
                                0,
                                id as u32,
                                dim_u32,
                                b_u32,
                            );
                            encode_lora_multi_block_slot(
                                loras,
                                block_idx,
                                LoraBlockSlot::DsaIdxWk,
                                sc.cur.raw(),
                                0,
                                lora_h.as_ref(),
                                sc.dsa_ik_raw.raw(),
                                0,
                                dim,
                                id,
                                0,
                            );
                            if any_sparse {
                                mist_mtl_enc_layer_norm_batch(
                                    sc.cur.raw(),
                                    0,
                                    w.m_idx_q_norm_w.as_ref().unwrap().raw(),
                                    w.m_idx_q_norm_b.as_ref().unwrap().raw(),
                                    sc.dsa_iq_in.raw(),
                                    0,
                                    ieps,
                                    dim_u32,
                                    b_u32,
                                );
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.idx_wq_b.mtl().unwrap().raw(),
                                    sc.dsa_iq_in.raw(),
                                    0,
                                    sc.dsa_iq.raw(),
                                    0,
                                    (ih * id) as u32,
                                    dim_u32,
                                    b_u32,
                                );
                                encode_lora_multi_block_slot(
                                    loras,
                                    block_idx,
                                    LoraBlockSlot::DsaIdxWqB,
                                    sc.dsa_iq_in.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    sc.dsa_iq.raw(),
                                    0,
                                    dim,
                                    ih * id,
                                    0,
                                );
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.idx_weights_proj.mtl().unwrap().raw(),
                                    sc.cur.raw(),
                                    0,
                                    sc.dsa_iw.raw(),
                                    0,
                                    ih as u32,
                                    dim_u32,
                                    b_u32,
                                );
                                encode_lora_multi_block_slot(
                                    loras,
                                    block_idx,
                                    LoraBlockSlot::DsaIdxWeightsProj,
                                    sc.cur.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    sc.dsa_iw.raw(),
                                    0,
                                    dim,
                                    ih,
                                    0,
                                );
                            }
                        }

                        for (bi, st) in states.iter_mut().enumerate() {
                            let dst = &mut st.metal.as_mut().unwrap().dsa[*dsa_idx];
                            let pos_idx = dst.len;
                            dst.ensure_cap_for_write(pos_idx + 1, pos_idx)?;
                            let (kv_raw, k_off, v_off, ik_raw, ik_off) = dst.write_targets(pos_idx);

                            unsafe {
                                mist_mtl_enc_bf16_gemv(
                                    w.wk.mtl().unwrap().raw(),
                                    0,
                                    sc.cur.raw(),
                                    bi * dim * 4,
                                    kv_raw,
                                    k_off,
                                    hd as u32,
                                    dim_u32,
                                );
                                encode_lora_block_slot(
                                    loras[bi],
                                    block_idx,
                                    LoraBlockSlot::DsaWk,
                                    sc.cur.raw(),
                                    bi * dim * 4,
                                    lora_h.as_ref(),
                                    kv_raw,
                                    k_off,
                                    1,
                                    dim,
                                    hd,
                                    0,
                                );
                                mist_mtl_enc_bf16_gemv(
                                    w.wv.mtl().unwrap().raw(),
                                    0,
                                    sc.cur.raw(),
                                    bi * dim * 4,
                                    kv_raw,
                                    v_off,
                                    hd as u32,
                                    dim_u32,
                                );
                                encode_lora_block_slot(
                                    loras[bi],
                                    block_idx,
                                    LoraBlockSlot::DsaWv,
                                    sc.cur.raw(),
                                    bi * dim * 4,
                                    lora_h.as_ref(),
                                    kv_raw,
                                    v_off,
                                    1,
                                    dim,
                                    hd,
                                    0,
                                );
                                mist_mtl_enc_layer_norm_batch(
                                    sc.dsa_ik_raw.raw(),
                                    bi * id * 4,
                                    w.m_idx_k_norm_w.as_ref().unwrap().raw(),
                                    w.m_idx_k_norm_b.as_ref().unwrap().raw(),
                                    ik_raw,
                                    ik_off,
                                    ieps,
                                    id as u32,
                                    1,
                                );
                            }
                            dst.len += 1;
                            let n_kv = dst.len;

                            if n_kv <= topk_dsa {
                                unsafe {
                                    // Unified n_kv >= 256, n_splits = 8 (bit-exact to single-token decode!)
                                    if n_kv >= 256 {
                                        mist_mtl_enc_dsa_mqa_split_off(
                                            sc.dsa_q.raw(),
                                            bi * nh * hd * 4,
                                            dst.kv_page_table_raw(),
                                            std::ptr::null_mut(),
                                            0,
                                            std::ptr::null_mut(),
                                            sc.dsa_part_o.raw(),
                                            0,
                                            sc.dsa_part_m.raw(),
                                            0,
                                            sc.dsa_part_l.raw(),
                                            0,
                                            sc.dsa_attn.raw(),
                                            bi * nh * hd * 4,
                                            n_kv as u32,
                                            0,
                                            8,
                                        );
                                    } else {
                                        mist_mtl_enc_dsa_mqa_off(
                                            sc.dsa_q.raw(),
                                            bi * nh * hd * 4,
                                            dst.kv_page_table_raw(),
                                            std::ptr::null_mut(),
                                            0,
                                            std::ptr::null_mut(),
                                            sc.dsa_attn.raw(),
                                            bi * nh * hd * 4,
                                            n_kv as u32,
                                            0,
                                        );
                                    }
                                }
                            } else {
                                sc.ensure_dsa_scores(n_kv * 4)?;
                                unsafe {
                                    mist_mtl_enc_dsa_indexer_off(
                                        sc.dsa_iq.raw(),
                                        bi * ih * id * 4,
                                        sc.dsa_iw.raw(),
                                        bi * ih * 4,
                                        dst.ik_page_table_raw(),
                                        sc.dsa_scores.raw(),
                                        0,
                                        n_kv as u32,
                                    );
                                    mist_mtl_enc_dsa_topk(
                                        sc.dsa_scores.raw(),
                                        0,
                                        sc.dsa_topk_scratch.raw(),
                                        sc.dsa_sel.raw(),
                                        bi * topk_dsa * 4,
                                        n_kv as u32,
                                        topk_dsa as u32,
                                    );
                                    let cold_kv = if dst.has_spilled() {
                                        mist_mtl_commit_and_wait();
                                        let ptr = dst
                                            .prepare_cold_kv_gather(
                                                &mut sc.dsa_sel.as_u32_mut()
                                                    [bi * topk_dsa..(bi + 1) * topk_dsa],
                                                None,
                                            )?
                                            .unwrap_or(std::ptr::null_mut());
                                        mist_mtl_begin_batch();
                                        ptr
                                    } else {
                                        std::ptr::null_mut()
                                    };
                                    mist_mtl_enc_dsa_mqa_split_off(
                                        sc.dsa_q.raw(),
                                        bi * nh * hd * 4,
                                        dst.kv_page_table_raw(),
                                        sc.dsa_sel.raw(),
                                        bi * topk_dsa * 4,
                                        cold_kv,
                                        sc.dsa_part_o.raw(),
                                        0,
                                        sc.dsa_part_m.raw(),
                                        0,
                                        sc.dsa_part_l.raw(),
                                        0,
                                        sc.dsa_attn.raw(),
                                        bi * nh * hd * 4,
                                        topk_dsa as u32,
                                        1,
                                        8,
                                    );
                                }
                            }
                        }

                        unsafe {
                            mist_mtl_enc_bf16_gemm_decode_off(
                                w.wo.mtl().unwrap().raw(),
                                sc.dsa_attn.raw(),
                                0,
                                sc.update.raw(),
                                0,
                                dim_u32,
                                (nh * hd) as u32,
                                b_u32,
                            );
                            encode_lora_multi_block_slot(
                                loras,
                                block_idx,
                                LoraBlockSlot::DsaWo,
                                sc.dsa_attn.raw(),
                                0,
                                lora_h.as_ref(),
                                sc.update.raw(),
                                0,
                                nh * hd,
                                dim,
                                0,
                            );
                        }
                    }
                }

                // Write mixer update to wide residual streams
                unsafe {
                    mist_mtl_enc_wide_write_batch(
                        sc.streams.raw(),
                        sc.update.raw(),
                        block.attn_conn.retain[0],
                        block.attn_conn.retain[1],
                        block.attn_conn.retain[2],
                        block.attn_conn.write[0],
                        block.attn_conn.write[1],
                        block.attn_conn.write[2],
                        dim_u32,
                        b_u32,
                    );
                }

                // -----------------------------------------------------------------
                // 2. FFN (Dense or Unified Shortcut MoE across all B sessions!)
                // -----------------------------------------------------------------
                match &block.ffn {
                    FfnWeights::None => {}
                    FfnWeights::Dense {
                        conn, m_norm, w, ..
                    } => unsafe {
                        mist_mtl_enc_wide_read_batch(
                            sc.streams.raw(),
                            m_norm.as_ref().unwrap().raw(),
                            sc.cur.raw(),
                            std::ptr::null_mut(),
                            conn.read[0],
                            conn.read[1],
                            conn.read[2],
                            eps,
                            dim_u32,
                            0,
                            b_u32,
                        );
                        mist_mtl_enc_bf16_gemm_decode_off(
                            w.w1.mtl().unwrap().raw(),
                            sc.cur.raw(),
                            0,
                            sc.dense_h.raw(),
                            0,
                            w.w1.rows as u32,
                            dim_u32,
                            b_u32,
                        );
                        encode_lora_multi_block_slot(
                            loras,
                            block_idx,
                            LoraBlockSlot::DenseW1,
                            sc.cur.raw(),
                            0,
                            lora_h.as_ref(),
                            sc.dense_h.raw(),
                            0,
                            dim,
                            w.w1.rows,
                            0,
                        );
                        mist_mtl_enc_clamped_sq_relu(
                            sc.dense_h.raw(),
                            0,
                            (b * w.w1.rows) as u32,
                            clamp,
                        );
                        mist_mtl_enc_bf16_gemm_decode_off(
                            w.w2.mtl().unwrap().raw(),
                            sc.dense_h.raw(),
                            0,
                            sc.update.raw(),
                            0,
                            dim_u32,
                            w.w2.cols as u32,
                            b_u32,
                        );
                        encode_lora_multi_block_slot(
                            loras,
                            block_idx,
                            LoraBlockSlot::DenseW2,
                            sc.dense_h.raw(),
                            0,
                            lora_h.as_ref(),
                            sc.update.raw(),
                            0,
                            w.w2.cols,
                            dim,
                            0,
                        );
                        mist_mtl_enc_wide_write_batch(
                            sc.streams.raw(),
                            sc.update.raw(),
                            conn.retain[0],
                            conn.retain[1],
                            conn.retain[2],
                            conn.write[0],
                            conn.write[1],
                            conn.write[2],
                            dim_u32,
                            b_u32,
                        );
                    },
                    FfnWeights::Moe {
                        conn, m_norm, w, ..
                    } => {
                        let pr = pre_routed.take().unwrap();
                        unsafe {
                            mist_mtl_enc_wide_read_batch(
                                sc.streams.raw(),
                                m_norm.as_ref().unwrap().raw(),
                                sc.cur.raw(),
                                std::ptr::null_mut(),
                                conn.read[0],
                                conn.read[1],
                                conn.read[2],
                                eps,
                                dim_u32,
                                0,
                                b_u32,
                            );
                            mist_mtl_enc_bf16_gemm_decode_off(
                                w.down_proj.mtl().unwrap().raw(),
                                sc.shortcut.raw(),
                                0,
                                sc.lat_in.raw(),
                                0,
                                lat as u32,
                                dim_u32,
                                b_u32,
                            );
                            encode_lora_multi_block_slot(
                                loras,
                                block_idx,
                                LoraBlockSlot::MoeDownProj,
                                sc.shortcut.raw(),
                                0,
                                lora_h.as_ref(),
                                sc.lat_in.raw(),
                                0,
                                dim,
                                lat,
                                0,
                            );
                            mist_mtl_enc_moe_gather(
                                sc.lat_in.raw(),
                                sc.slot_tok.raw(),
                                sc.x_pack.raw(),
                                lat as u32,
                                pr.total_slots as u32,
                            );
                            mist_mtl_enc_bf16_gemm_decode_off(
                                w.shared_w1.mtl().unwrap().raw(),
                                sc.cur.raw(),
                                0,
                                sc.sh_h.raw(),
                                0,
                                eh as u32,
                                dim_u32,
                                b_u32,
                            );
                            encode_lora_multi_block_slot(
                                loras,
                                block_idx,
                                LoraBlockSlot::MoeSharedW1,
                                sc.cur.raw(),
                                0,
                                lora_h.as_ref(),
                                sc.sh_h.raw(),
                                0,
                                dim,
                                eh,
                                0,
                            );
                            mist_mtl_enc_clamped_sq_relu(sc.sh_h.raw(), 0, (b * eh) as u32, clamp);
                            mist_mtl_enc_bf16_gemm_decode_off(
                                w.shared_w2.mtl().unwrap().raw(),
                                sc.sh_h.raw(),
                                0,
                                sc.sh_out.raw(),
                                0,
                                dim_u32,
                                eh as u32,
                                b_u32,
                            );
                            encode_lora_multi_block_slot(
                                loras,
                                block_idx,
                                LoraBlockSlot::MoeSharedW2,
                                sc.sh_h.raw(),
                                0,
                                lora_h.as_ref(),
                                sc.sh_out.raw(),
                                0,
                                eh,
                                dim,
                                0,
                            );

                            if !pr.hit_blobs.is_empty() {
                                encode_moe_group_batch(
                                    &sc.x_pack,
                                    &sc.hid_pack,
                                    &sc.out_pack,
                                    &pr.hit_blobs,
                                    lat,
                                    eh,
                                    clamp,
                                );
                                for (blob, _, _) in pr.hit_blobs {
                                    step_live_blobs.push(blob);
                                }
                            }
                        }

                        if let Some(bg_h) = bg_misses {
                            unsafe {
                                mist_mtl_flush_async();
                            }
                            bg_h.join().map_err(|_| {
                                anyhow::anyhow!("NVMe expert prefetch thread panicked")
                            })?;

                            let mut miss_blobs = memory::try_vec_with_capacity(
                                pr.miss_active.len(),
                                "Metal batch-decode miss blobs",
                            )?;
                            for &(eid, start_slot, cnt) in &pr.miss_active {
                                let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                                if let Some(blob) = ew.blob() {
                                    miss_blobs.push((Arc::clone(blob), start_slot, cnt));
                                }
                            }
                            unsafe {
                                encode_moe_group_batch(
                                    &sc.x_pack,
                                    &sc.hid_pack,
                                    &sc.out_pack,
                                    &miss_blobs,
                                    lat,
                                    eh,
                                    clamp,
                                );
                            }
                            for (blob, _, _) in miss_blobs {
                                step_live_blobs.push(blob);
                            }
                        }

                        unsafe {
                            mist_mtl_enc_moe_gather_accum_topk(
                                sc.out_pack.raw(),
                                sc.tok_slots.raw(),
                                sc.tok_wts.raw(),
                                sc.lat_acc.raw(),
                                lat as u32,
                                topk_moe as u32,
                                b_u32,
                            );
                            mist_mtl_enc_rms_norm_batch(
                                sc.lat_acc.raw(),
                                w.m_routed_norm.as_ref().unwrap().raw(),
                                sc.lat_norm.raw(),
                                eps,
                                lat as u32,
                                b_u32,
                            );
                            mist_mtl_enc_bf16_gemm_decode_off(
                                w.up_proj.mtl().unwrap().raw(),
                                sc.lat_norm.raw(),
                                0,
                                sc.routed_out.raw(),
                                0,
                                dim_u32,
                                lat as u32,
                                b_u32,
                            );
                            encode_lora_multi_block_slot(
                                loras,
                                block_idx,
                                LoraBlockSlot::MoeUpProj,
                                sc.lat_norm.raw(),
                                0,
                                lora_h.as_ref(),
                                sc.routed_out.raw(),
                                0,
                                lat,
                                dim,
                                0,
                            );
                            mist_mtl_enc_vec_add(
                                sc.sh_out.raw(),
                                sc.routed_out.raw(),
                                sc.update.raw(),
                                (b * dim) as u32,
                            );
                            mist_mtl_enc_wide_write_batch(
                                sc.streams.raw(),
                                sc.update.raw(),
                                conn.retain[0],
                                conn.retain[1],
                                conn.retain[2],
                                conn.write[0],
                                conn.write[1],
                                conn.write[2],
                                dim_u32,
                                b_u32,
                            );
                        }
                    }
                }
                Ok(())
            })?;
        }

        for st in states.iter_mut() {
            st.pos += 1;
        }
        self.expert_store.trim_slab_pool(32);

        // 3. Final Readout + LM-Head (FlashSampling when all-greedy & no LM-head LoRA;
        //    single-pass batched logits + multi-LoRA otherwise)
        let any_lm_lora = loras
            .iter()
            .any(|l| l.is_some_and(LoraAdapter::has_lm_head));
        let all_greedy = samplers.iter().all(|s| s.can_use_fast_greedy_argmax()) && !any_lm_lora;
        let lm_w_raw = self
            .output
            .mtl()
            .context("output.weight Metal buffer missing")?
            .raw();
        let cur_raw = sc.cur.raw();

        unsafe {
            if !batch_open {
                mist_mtl_begin_batch();
            }
            mist_mtl_enc_wide_read_batch(
                sc.streams.raw(),
                self.m_output_norm.as_ref().unwrap().raw(),
                cur_raw,
                sc.pre_hidden.raw(),
                self.readout_read[0],
                self.readout_read[1],
                self.readout_read[2],
                eps,
                dim_u32,
                1,
                b_u32,
            );
        }

        let next_tokens = if all_greedy {
            let n_tg = v_sz.div_ceil(32);
            let mut off = 0usize;
            while off < b {
                let take = (b - off).min(4);
                unsafe {
                    mist_mtl_enc_flash_lm_batch_off(
                        lm_w_raw,
                        cur_raw,
                        off * dim * 4,
                        sc.flash_blk_max.raw(),
                        off * n_tg * 4,
                        sc.flash_blk_idx.raw(),
                        off * n_tg * 4,
                        v_sz as u32,
                        dim_u32,
                        take as u32,
                    );
                }
                off += take;
            }
            unsafe {
                mist_mtl_commit_and_wait();
            }
            let mv = sc.flash_blk_max.as_f32();
            let mi = sc.flash_blk_idx.as_u32();
            let mut toks = Vec::with_capacity(b);
            for bi in 0..b {
                let base = bi * n_tg;
                let mut bv = f32::NEG_INFINITY;
                let mut best = 0u32;
                for g in 0..n_tg {
                    if mv[base + g] > bv {
                        bv = mv[base + g];
                        best = mi[base + g];
                    }
                }
                toks.push(best);
            }
            toks
        } else {
            let logits_raw = sc.ensure_logits_buf(b, v_sz)?.raw();
            unsafe {
                mist_mtl_enc_bf16_gemm_decode_off(
                    lm_w_raw,
                    cur_raw,
                    0,
                    logits_raw,
                    0,
                    v_sz as u32,
                    dim_u32,
                    b_u32,
                );
                if any_lm_lora {
                    encode_lora_multi(
                        loras,
                        |a| a.output.as_ref(),
                        cur_raw,
                        0,
                        lora_h.as_ref(),
                        logits_raw,
                        0,
                        dim,
                        v_sz,
                        0,
                    );
                }
                mist_mtl_commit_and_wait();
            }
            let flat = sc.logits_b.as_ref().unwrap().as_f32();
            let mut toks = Vec::with_capacity(b);
            for (bi, sampler) in samplers.iter_mut().enumerate() {
                toks.push(sampler.sample(&flat[bi * v_sz..(bi + 1) * v_sz]));
            }
            toks
        };

        drop(step_live_blobs);

        let src_h = if !self.mtp_pre_norm {
            sc.cur.as_f32()
        } else {
            sc.pre_hidden.as_f32()
        };
        for (bi, st) in states.iter_mut().enumerate() {
            st.scratch
                .last_hidden_pre_norm
                .copy_from_slice(&src_h[bi * dim..(bi + 1) * dim]);
        }

        Ok(next_tokens)
    }
}
