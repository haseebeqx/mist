//! Batched Metal 3 GPU prefill and verification engine.

use std::time::Instant;

use anyhow::{Context, Result};

use crate::lora::{LoraAdapter, LoraBlockSlot};
use crate::memory;
use crate::state::ModelState;
use crate::weights::ExpertStore;

use super::helpers::*;
use super::{EmbeddingOverrides, FfnWeights, MixerWeights, NemoChonkModel};

#[cfg(target_os = "macos")]
struct MoeGroupedScratch {
    w_bufs: Vec<*mut std::ffi::c_void>,
    w_offs: Vec<u32>,
    s_bufs: Vec<*mut std::ffi::c_void>,
    s_offs: Vec<u32>,
    starts: Vec<u32>,
    cnts: Vec<u32>,
}

#[cfg(target_os = "macos")]
impl MoeGroupedScratch {
    fn new(cap: usize) -> Self {
        Self {
            w_bufs: Vec::with_capacity(cap),
            w_offs: Vec::with_capacity(cap),
            s_bufs: Vec::with_capacity(cap),
            s_offs: Vec::with_capacity(cap),
            starts: Vec::with_capacity(cap),
            cnts: Vec::with_capacity(cap),
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn encode_pass<'b, I>(
        &mut self,
        items: I,
        is_w1: bool,
        x_buf: &crate::metal::MtlBuf,
        out_buf: &crate::metal::MtlBuf,
        m: usize,
        k: usize,
        relu_limit: f32,
    ) where
        I: IntoIterator<Item = (&'b crate::weights::ExpertBlob, usize, usize)>,
    {
        self.w_bufs.clear();
        self.w_offs.clear();
        self.s_bufs.clear();
        self.s_offs.clear();
        self.starts.clear();
        self.cnts.clear();
        for (blob, start_tok, cnt) in items {
            if cnt == 0 {
                continue;
            }
            if let Some((wb, wo, sb, so)) = blob.metal_raw_ptrs(is_w1) {
                self.w_bufs.push(wb);
                self.w_offs.push(wo);
                self.s_bufs.push(sb);
                self.s_offs.push(so);
                self.starts.push(start_tok as u32);
                self.cnts.push(cnt as u32);
            } else {
                let ok = blob.encode_metal_gemm_batch(
                    is_w1,
                    x_buf,
                    start_tok * k * 4,
                    out_buf,
                    start_tok * m * 4,
                    m as u32,
                    k as u32,
                    cnt as u32,
                    relu_limit,
                );
                debug_assert!(ok);
            }
        }
        if !self.w_bufs.is_empty() {
            crate::metal::mist_mtl_enc_mxfp4_grouped_prefill(
                self.w_bufs.as_ptr(),
                self.w_offs.as_ptr(),
                self.s_bufs.as_ptr(),
                self.s_offs.as_ptr(),
                self.starts.as_ptr(),
                self.cnts.as_ptr(),
                self.w_bufs.len() as u32,
                x_buf.raw(),
                out_buf.raw(),
                m as u32,
                k as u32,
                relu_limit,
            );
        }
    }
}

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    // =========================================================================
    // Metal 3/4 GPU Batched Prefill Engine!
    // - Hardware simdgroup_float8x8 BF16 GEMM (100% L-Exact F32 MMA, zero F32 unpack!)
    // - Concurrent Token-Grouped Metal MXFP4 GEMM (reads each expert weight ONCE per 8 tokens!)
    // - 100% On-GPU Metal GDP Prefill & Batched Causal Metal DSA MQA Attention!
    // =========================================================================
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_batch_tokens_metal(
        &self,
        tokens: &[u32],
        emb_overrides: Option<EmbeddingOverrides<'_>>,
        lora: Option<&LoraAdapter>,
        state: &mut ModelState,
        return_last_logits: bool,
        return_all_logits: bool,
        mut out_hidden_pre_norm: Option<&mut Vec<Vec<f32>>>,
    ) -> Result<Vec<Vec<f32>>> {
        use crate::metal::*;
        let t_len = tokens.len();
        let t_wall_start = Instant::now();

        let dim = self.params.dim;
        let n_streams = self.params.num_streams();
        let eps = self.params.norm_eps;
        let clamp = self.params.squared_relu_tanh_clamp_scale;
        let h = self.params.gdp.n_qk_heads;
        let d = self.params.gdp.qk_head_dim;
        let v = self.params.gdp.v_head_dim;
        let r = self.params.gdp.num_householder;
        let q_len = h * d;
        let k_len = h * r * d;
        let v_len = h * r * v;
        let b_len = h * r;
        let dec_len = h;
        let gdp_fused_rows = q_len + k_len + v_len + b_len + dec_len + h * v;
        let lower_bnd = self.params.gdp.decay.lower_bound.unwrap_or(1.0);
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

        // Reusable zero-copy UMA scratch buffers for the entire T-token chunk (100% GPU-resident)!
        // Only reserve readout/logit buffers when the caller actually requests them: normal
        // prefill passes `return_all_logits = false`, so charging `T * vocab_size` here made
        // the reservation ~1 GiB too pessimistic and could reject viable chunks.
        let mut transient_elems = t_len * n_streams * dim
            + t_len * dim * 3
            + t_len * ne.max(id)
            + t_len * lat.max(ih)
            + t_len * lat
            + t_len * dim.max(ih * id)
            + t_len * eh.max(q_len).max(dim)
            + t_len * dim.max(h * v).max(topk_dsa)
            + (t_len * topk_moe * lat)
                .max(t_len * k_len)
                .max(t_len * nh * hd)
            + (t_len * topk_moe * eh)
                .max(t_len * gdp_fused_rows)
                .max(t_len * self.params.hidden_dim)
            + (t_len * topk_moe * lat)
                .max(t_len * v_len)
                .max(t_len * nh * hd)
            + t_len * topk_moe * 3 // slot_tok, tok_slots, tok_wts
            + t_len.min(256) * (dim + ne); // lookahead cur + rlog
        if out_hidden_pre_norm.is_some() {
            transient_elems = transient_elems.saturating_add(t_len * dim);
        }
        if return_all_logits {
            // `cur_all_m` + `o_mtl` + host-side copied logits rows.
            transient_elems = transient_elems
                .saturating_add(t_len * dim)
                .saturating_add(t_len.saturating_mul(2 * self.params.vocab_size));
        }
        if let Some(a) = lora {
            transient_elems = transient_elems.saturating_add(t_len.saturating_mul(a.max_rank));
        }
        let transient_bytes = (transient_elems as u64).saturating_mul(4);
        let _transient_guard =
            crate::memory::reserve_transient(transient_bytes, "Metal batch scratch")?;
        let lora_h = match lora {
            Some(a) if a.max_rank > 0 => Some(
                MtlBuf::alloc_cached(t_len * a.max_rank * 4).context("MTL batch LoRA scratch")?,
            ),
            _ => None,
        };
        let mut streams_m =
            MtlBuf::alloc_cached(t_len * n_streams * dim * 4).context("MTL batch streams")?;
        {
            let streams_b = streams_m.as_f32_mut();
            let mut emb_tmp = memory::try_vec(dim, 0.0f32, "Metal batch emb")?;
            let emb_lora = lora.and_then(|l| l.tok_embeddings.as_ref());
            for (ti, &tok) in tokens.iter().enumerate() {
                if let Some(ov) = emb_overrides.and_then(|o| o.get(ti)) {
                    emb_tmp.copy_from_slice(ov);
                } else {
                    self.tok_embeddings.lookup_f32(tok as usize, &mut emb_tmp)?;
                    if let Some(el) = emb_lora {
                        el.add_to_row(tok as usize, &mut emb_tmp);
                    }
                }
                for s in 0..n_streams {
                    streams_b[(ti * n_streams + s) * dim..(ti * n_streams + s + 1) * dim]
                        .copy_from_slice(&emb_tmp);
                }
            }
        }

        // Experiment 12: Aliased Metal Prefill Arena — Mixer (GDP/DSA) and FFN (Dense/MoE) phases
        // are strictly sequential and mutually exclusive, so reusing the MoE buffers for GDP/DSA/Dense
        // cuts prefill scratch from ~647 MiB -> ~339 MiB (-308 MiB peak!) and eliminates 49+ per-chunk
        // MtlBuf alloc/free + MTLResidencySet churn cycles (incl. all 8x per-DSA-layer sparse allocs)!
        let cur_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL batch cur")?;
        let shortcut_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL batch shortcut")?;
        let update_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL batch update")?;
        let rlogits_m =
            MtlBuf::alloc_cached(t_len * ne.max(id) * 4).context("MTL batch rlogits")?;
        let lat_in_m = MtlBuf::alloc_cached(t_len * lat.max(ih) * 4).context("MTL batch lat_in")?;
        let lat_norm_m = MtlBuf::alloc_cached(t_len * lat * 4).context("MTL batch lat_norm")?;
        let routed_out_m =
            MtlBuf::alloc_cached(t_len * dim.max(ih * id) * 4).context("MTL batch routed_out")?;
        let sh_h_m =
            MtlBuf::alloc_cached(t_len * eh.max(q_len).max(dim) * 4).context("MTL batch sh_h")?;
        let mut sh_out_m = MtlBuf::alloc_cached(t_len * dim.max(h * v).max(topk_dsa) * 4)
            .context("MTL batch sh_out")?;

        let total_routed = t_len * topk_moe;
        let x_pack_m =
            MtlBuf::alloc_cached((total_routed * lat).max(t_len * k_len).max(t_len * nh * hd) * 4)
                .context("MTL batch x_pack")?;
        let hid_pack_m = MtlBuf::alloc_cached(
            (total_routed * eh)
                .max(t_len * gdp_fused_rows)
                .max(t_len * self.params.hidden_dim)
                * 4,
        )
        .context("MTL batch hid_pack")?;
        let out_pack_m =
            MtlBuf::alloc_cached((total_routed * lat).max(t_len * v_len).max(t_len * nh * hd) * 4)
                .context("MTL batch out_pack")?;
        let mut slot_tok_m =
            MtlBuf::alloc_cached(total_routed * 4).context("MTL batch slot_tok")?;
        let mut tok_slots_m =
            MtlBuf::alloc_cached(total_routed * 4).context("MTL batch tok_slots")?;
        let mut tok_wts_m = MtlBuf::alloc_cached(total_routed * 4).context("MTL batch tok_wts")?;
        let mut buckets: Vec<Vec<(usize, usize, f32)>> =
            memory::try_vec(ne, Vec::new(), "Metal prefill MoE buckets")?;
        let mut grp_scratch = MoeGroupedScratch::new(ne);

        let prof_pf = self.prof_prefill;
        let (
            mut dt_gdp_gemm,
            mut dt_gdp_wy,
            mut dt_dsa,
            mut dt_dense,
            mut dt_moe_sh,
            mut dt_moe_pf,
            mut dt_moe_mx,
            mut dt_moe_up,
        ) = (
            0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64,
        );

        let dim_u32 = dim as u32;
        let t_u32 = t_len as u32;
        let q_off = 0u32;
        let k_off = q_len as u32;
        let v_off = (q_len + k_len) as u32;
        let b_off = (q_len + k_len + v_len) as u32;
        let dec_off = (q_len + k_len + v_len + b_len) as u32;
        let gate_off = (q_len + k_len + v_len + b_len + dec_len) as u32;
        let use_scan_resist = t_len >= 16 && std::env::var("MIST_NO_SCAN_RESIST").is_err();
        let is_small_expert =
            self.params.moe.expert_latent_dim * self.params.moe.expert_hidden_dim <= 6_000_000;
        let wave0_sz: usize = if is_small_expert && t_len >= 256 {
            256
        } else if is_small_expert {
            128
        } else {
            64
        };
        let pre_wave_sz: usize = if is_small_expert { 128 } else { 64 };
        let use_lookahead =
            t_len >= 256 && use_scan_resist && std::env::var("MIST_NO_LOOKAHEAD").is_err();
        let look_t: usize = t_len.min(256);
        let look_cur_m = if use_lookahead {
            Some(MtlBuf::alloc_cached(look_t * dim * 4).context("MTL lookahead cur")?)
        } else {
            None
        };
        let look_rlog_m = if use_lookahead {
            Some(MtlBuf::alloc_cached(look_t * ne * 4).context("MTL lookahead rlog")?)
        } else {
            None
        };

        let mut batch_open = false;
        for (bi, block) in self.blocks.iter().enumerate() {
            // Stage 3 Prefill: Exact Pre-Mixer Shortcut Routing + True Mixer/NVMe Overlap!
            // Because NemoChonk MoE routes from pre-mixer `shortcut_m`, compute `w.gate` BEFORE
            // the GDP/DSA mixer and start background NVMe preads for Wave 0 while the GPU crunches
            // the entire GDP/DSA mixer + down_proj + GPU moe_gather + shared_expert + cached hits!
            struct PreRoutedBatch {
                total_slots: usize,
                hit_blobs: Vec<(std::sync::Arc<crate::weights::ExpertBlob>, usize, usize)>,
                miss_active: Vec<(usize, usize, usize)>,
                misses: Vec<usize>,
                wave_vecs: Vec<Vec<(usize, usize, usize)>>,
            }
            let mut pre_routed: Option<PreRoutedBatch> = None;

            if let FfnWeights::Moe { w, .. } = &block.ffn {
                let t_ms = Instant::now();
                unsafe {
                    if !batch_open {
                        mist_mtl_begin_batch();
                    }
                    mist_mtl_enc_wide_read_batch(
                        streams_m.raw(),
                        block.m_attn_norm.as_ref().unwrap().raw(),
                        cur_m.raw(),
                        std::ptr::null_mut(),
                        block.attn_conn.read[0],
                        block.attn_conn.read[1],
                        block.attn_conn.read[2],
                        eps,
                        dim_u32,
                        0,
                        t_u32,
                    );
                    mist_mtl_enc_wide_read_batch(
                        streams_m.raw(),
                        w.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                        shortcut_m.raw(),
                        std::ptr::null_mut(),
                        w.shortcut_read[0],
                        w.shortcut_read[1],
                        w.shortcut_read[2],
                        eps,
                        dim_u32,
                        0,
                        t_u32,
                    );
                    mist_mtl_enc_bf16_gemm(
                        w.gate.mtl().unwrap().raw(),
                        shortcut_m.raw(),
                        rlogits_m.raw(),
                        ne as u32,
                        dim_u32,
                        t_u32,
                    );
                    encode_lora_block_slot(
                        lora,
                        bi,
                        LoraBlockSlot::MoeGate,
                        shortcut_m.raw(),
                        0,
                        lora_h.as_ref(),
                        rlogits_m.raw(),
                        0,
                        t_len,
                        dim,
                        ne,
                        0,
                    );
                    mist_mtl_commit_and_wait();
                }

                // Parallel P-core exact top-k routing + ascending-eid deterministic bucket tables!
                for b in &mut buckets {
                    b.clear();
                }
                let rl_s = rlogits_m.as_f32();
                if t_len >= 128 {
                    use rayon::prelude::*;
                    let routed: Vec<_> = (0..t_len)
                        .into_par_iter()
                        .map(|ti| {
                            self.select_moe_topk(&rl_s[ti * ne..(ti + 1) * ne], &w.router_biases)
                        })
                        .collect();
                    for (ti, (top_ids, weights, tk)) in routed.into_iter().enumerate() {
                        for k in 0..tk {
                            let bucket = &mut buckets[top_ids[k]];
                            bucket.try_reserve(1).map_err(|e| {
                                anyhow::anyhow!("failed to reserve MoE bucket entry: {e}")
                            })?;
                            bucket.push((ti, k, weights[k]));
                        }
                    }
                } else {
                    for ti in 0..t_len {
                        let (top_ids, weights, tk) =
                            self.select_moe_topk(&rl_s[ti * ne..(ti + 1) * ne], &w.router_biases);
                        for k in 0..tk {
                            let bucket = &mut buckets[top_ids[k]];
                            bucket.try_reserve(1).map_err(|e| {
                                anyhow::anyhow!("failed to reserve MoE bucket entry: {e}")
                            })?;
                            bucket.push((ti, k, weights[k]));
                        }
                    }
                }

                let mut hit_active: Vec<(usize, usize, usize)> = Vec::new();
                let mut miss_active: Vec<(usize, usize, usize)> = Vec::new();
                let mut misses: Vec<usize> = Vec::new();
                let mut tok_cursor = 0usize;
                {
                    let st_u32 = slot_tok_m.as_u32_mut();
                    let ts_u32 = tok_slots_m.as_u32_mut();
                    let tw_f32 = tok_wts_m.as_f32_mut();
                    for (eid, items) in buckets.iter().enumerate() {
                        if items.is_empty() {
                            continue;
                        }
                        let start_tok = tok_cursor;
                        for &(ti, k, wt) in items {
                            st_u32[tok_cursor] = ti as u32;
                            ts_u32[ti * topk_moe + k] = tok_cursor as u32;
                            tw_f32[ti * topk_moe + k] = wt;
                            tok_cursor += 1;
                        }
                        let entry = (eid, start_tok, items.len());
                        if self.expert_store.is_cached(w.moe_idx, eid) {
                            hit_active.push(entry);
                        } else {
                            misses.push(eid);
                            miss_active.push(entry);
                        }
                    }
                }

                let mut hit_blobs =
                    memory::try_vec_with_capacity(hit_active.len(), "Metal prefill hit blobs")?;
                if use_scan_resist && !hit_active.is_empty() {
                    let hit_counts: Vec<(usize, usize)> =
                        hit_active.iter().map(|&(eid, _, cnt)| (eid, cnt)).collect();
                    self.expert_store
                        .record_prefill_hits(w.moe_idx, &hit_counts);
                }
                for &(eid, start_tok, cnt) in &hit_active {
                    let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                    if let Some(blob) = ew.blob() {
                        hit_blobs.push((std::sync::Arc::clone(blob), start_tok, cnt));
                    }
                }

                miss_active.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));
                let wave_vecs: Vec<Vec<(usize, usize, usize)>> =
                    if use_scan_resist && !miss_active.is_empty() {
                        let mut wv = Vec::new();
                        let n0 = wave0_sz.min(miss_active.len());
                        wv.push(miss_active[..n0].to_vec());
                        for c in miss_active[n0..].chunks(pre_wave_sz) {
                            wv.push(c.to_vec());
                        }
                        wv
                    } else {
                        Vec::new()
                    };

                dt_moe_sh += t_ms.elapsed().as_secs_f64() * 1000.0;
                pre_routed = Some(PreRoutedBatch {
                    total_slots: tok_cursor,
                    hit_blobs,
                    miss_active,
                    misses,
                    wave_vecs,
                });
                unsafe {
                    mist_mtl_begin_batch();
                    batch_open = true;
                }
            }

            if pre_routed.is_none() {
                unsafe {
                    if !batch_open {
                        mist_mtl_begin_batch();
                        batch_open = true;
                    }
                    mist_mtl_enc_wide_read_batch(
                        streams_m.raw(),
                        block.m_attn_norm.as_ref().unwrap().raw(),
                        cur_m.raw(),
                        std::ptr::null_mut(),
                        block.attn_conn.read[0],
                        block.attn_conn.read[1],
                        block.attn_conn.read[2],
                        eps,
                        dim_u32,
                        0,
                        t_u32,
                    );
                }
            }

            // Spawn background NVMe fetch for Wave 0 (or non-scan-resist misses) RIGHT NOW so it
            // overlaps concurrently with the ENTIRE GDP/DSA mixer + shared_expert + cached hits!
            let pre_moe_idx = match &block.ffn {
                FfnWeights::Moe { w, .. } => Some(w.moe_idx),
                _ => None,
            };
            std::thread::scope(|bg_scope| -> Result<()> {
                let bg_wave0 = if let (Some(pr), Some(moe_idx)) = (&pre_routed, pre_moe_idx) {
                    if use_scan_resist && !pr.wave_vecs.is_empty() {
                        let req0: Vec<(usize, usize)> = pr.wave_vecs[0]
                            .iter()
                            .map(|&(eid, _, cnt)| (eid, cnt))
                            .collect();
                        Some(bg_scope.spawn(move || {
                            let tw = Instant::now();
                            let blobs = self
                                .expert_store
                                .fetch_prefill_misses_scan_resistant(moe_idx, &req0);
                            (Some(blobs), tw.elapsed().as_secs_f64() * 1000.0)
                        }))
                    } else if !use_scan_resist && !pr.misses.is_empty() {
                        let miss_ids = pr.misses.clone();
                        Some(bg_scope.spawn(move || {
                            let tw = Instant::now();
                            self.expert_store.prefetch_experts(moe_idx, &miss_ids);
                            (None, tw.elapsed().as_secs_f64() * 1000.0)
                        }))
                    } else {
                        None
                    }
                } else {
                    None
                };

                // 2. Mixer: 100% On-GPU Metal GDP (w_fused + conv1d + register-resident GDP + wo + wide_write)
                //    OR Metal Batched DSA! (Aliased onto idle FFN arena buffers: zero extra RAM!)
                match &block.mixer {
                    MixerWeights::Gdp { gdp_idx, w } => {
                        let gdp_fused_m = &hid_pack_m;
                        let gdp_q_conv_m = &sh_h_m;
                        let gdp_k_conv_m = &x_pack_m;
                        let gdp_v_conv_m = &out_pack_m;
                        let gdp_out_m = &mut sh_out_m;
                        // 100% On-GPU Metal GDP Prefill
                        let t_g0 = Instant::now();
                        unsafe {
                            mist_mtl_enc_bf16_gemm(
                                w.w_fused.mtl().unwrap().raw(),
                                cur_m.raw(),
                                gdp_fused_m.raw(),
                                w.w_fused.rows as u32,
                                dim_u32,
                                t_u32,
                            );
                            encode_lora_gdp_fused(
                                lora,
                                bi,
                                cur_m.raw(),
                                lora_h.as_ref(),
                                gdp_fused_m.raw(),
                                t_len,
                                dim,
                                gdp_fused_rows,
                                q_off as usize,
                                k_off as usize,
                                v_off as usize,
                                b_off as usize,
                                dec_off as usize,
                                gate_off as usize,
                            );
                        }
                        if prof_pf {
                            unsafe {
                                mist_mtl_commit_and_wait();
                                dt_gdp_gemm += t_g0.elapsed().as_secs_f64() * 1000.0;
                                mist_mtl_begin_batch();
                            }
                        }

                        let t_g1 = Instant::now();
                        {
                            let mg = &mut state.metal.as_mut().unwrap().gdp[*gdp_idx];
                            unsafe {
                                mist_mtl_begin_concurrent();
                                mist_mtl_enc_gdp_conv1d_batch(
                                    gdp_fused_m.raw(),
                                    mg.q_conv.raw(),
                                    w.m_q_conv_t.as_ref().unwrap().raw(),
                                    gdp_q_conv_m.raw(),
                                    std::ptr::null_mut(),
                                    q_len as u32,
                                    mg.q_head,
                                    t_u32,
                                    gdp_fused_rows as u32,
                                    q_off,
                                    0,
                                );
                                mist_mtl_enc_gdp_conv1d_batch(
                                    gdp_fused_m.raw(),
                                    mg.k_conv.raw(),
                                    w.m_k_conv_t.as_ref().unwrap().raw(),
                                    gdp_k_conv_m.raw(),
                                    std::ptr::null_mut(),
                                    k_len as u32,
                                    mg.k_head,
                                    t_u32,
                                    gdp_fused_rows as u32,
                                    k_off,
                                    0,
                                );
                                mist_mtl_enc_gdp_conv1d_batch(
                                    gdp_fused_m.raw(),
                                    mg.v_conv.raw(),
                                    w.m_v_conv_t.as_ref().unwrap().raw(),
                                    gdp_v_conv_m.raw(),
                                    std::ptr::null_mut(),
                                    v_len as u32,
                                    mg.v_head,
                                    t_u32,
                                    gdp_fused_rows as u32,
                                    v_off,
                                    0,
                                );
                                mist_mtl_end_concurrent();
                                mg.q_head = 0;
                                mg.k_head = 0;
                                mg.v_head = 0;
                                if t_len >= 64 {
                                    // Zero-barrier 2-pass recurrence (8 TGs/head, bit-exact with
                                    // 4-way split) reusing idle `lat_in_m` for [T, 4*H] decay/beta!
                                    mist_mtl_enc_gdp_recurrent_batch_nobarrier(
                                        mg.ssm.raw(),
                                        gdp_q_conv_m.raw(),
                                        gdp_k_conv_m.raw(),
                                        gdp_v_conv_m.raw(),
                                        gdp_fused_m.raw(),
                                        w.m_neg_exp_a.as_ref().unwrap().raw(),
                                        w.m_dt_bias.as_ref().unwrap().raw(),
                                        lat_in_m.raw(),
                                        gdp_out_m.raw(),
                                        t_u32,
                                        gdp_fused_rows as u32,
                                        b_off,
                                        dec_off,
                                        gate_off,
                                        lower_bnd,
                                    );
                                    mist_mtl_enc_gdp_out_norm_batch(
                                        gdp_out_m.raw(),
                                        w.m_o_norm.as_ref().unwrap().raw(),
                                        t_u32,
                                        eps,
                                    );
                                } else {
                                    mist_mtl_enc_gdp_recurrent_batch(
                                        mg.ssm.raw(),
                                        gdp_q_conv_m.raw(),
                                        gdp_k_conv_m.raw(),
                                        gdp_v_conv_m.raw(),
                                        gdp_fused_m.raw(),
                                        w.m_neg_exp_a.as_ref().unwrap().raw(),
                                        w.m_dt_bias.as_ref().unwrap().raw(),
                                        w.m_o_norm.as_ref().unwrap().raw(),
                                        gdp_out_m.raw(),
                                        std::ptr::null_mut(),
                                        t_u32,
                                        gdp_fused_rows as u32,
                                        b_off,
                                        dec_off,
                                        gate_off,
                                        eps,
                                        lower_bnd,
                                        0,
                                    );
                                }
                            }
                        }
                        if prof_pf {
                            unsafe {
                                mist_mtl_commit_and_wait();
                                dt_gdp_wy += t_g1.elapsed().as_secs_f64() * 1000.0;
                                mist_mtl_begin_batch();
                            }
                        }

                        let t_g2 = Instant::now();
                        unsafe {
                            mist_mtl_enc_bf16_gemm(
                                w.wo.mtl().unwrap().raw(),
                                gdp_out_m.raw(),
                                update_m.raw(),
                                dim_u32,
                                (h * v) as u32,
                                t_u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::GdpWo,
                                gdp_out_m.raw(),
                                0,
                                lora_h.as_ref(),
                                update_m.raw(),
                                0,
                                t_len,
                                h * v,
                                dim,
                                0,
                            );
                            mist_mtl_enc_wide_write_batch(
                                streams_m.raw(),
                                update_m.raw(),
                                block.attn_conn.retain[0],
                                block.attn_conn.retain[1],
                                block.attn_conn.retain[2],
                                block.attn_conn.write[0],
                                block.attn_conn.write[1],
                                block.attn_conn.write[2],
                                dim_u32,
                                t_u32,
                            );
                        }
                        if prof_pf {
                            unsafe {
                                mist_mtl_commit_and_wait();
                            }
                            batch_open = false;
                            dt_gdp_gemm += t_g2.elapsed().as_secs_f64() * 1000.0;
                        }
                    }
                    MixerWeights::Dsa { dsa_idx, w } => {
                        let dsa_q_m = &x_pack_m;
                        let dsa_ik_raw_m = &rlogits_m;
                        let dsa_attn_m = &out_pack_m;
                        let t_d0 = Instant::now();
                        let md = &mut state.metal.as_mut().unwrap().dsa[*dsa_idx];
                        let base_pos = md.len;
                        md.ensure_cap_for_write(base_pos + t_len, base_pos)?;
                        unsafe {
                            if lora.is_none() {
                                mist_mtl_begin_concurrent();
                            }
                            mist_mtl_enc_bf16_gemm(
                                w.wq.mtl().unwrap().raw(),
                                cur_m.raw(),
                                dsa_q_m.raw(),
                                (nh * hd) as u32,
                                dim_u32,
                                t_u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaWq,
                                cur_m.raw(),
                                0,
                                lora_h.as_ref(),
                                dsa_q_m.raw(),
                                0,
                                t_len,
                                dim,
                                nh * hd,
                                0,
                            );
                            mist_mtl_enc_bf16_gemm(
                                w.idx_wk.mtl().unwrap().raw(),
                                cur_m.raw(),
                                dsa_ik_raw_m.raw(),
                                id as u32,
                                dim_u32,
                                t_u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaIdxWk,
                                cur_m.raw(),
                                0,
                                lora_h.as_ref(),
                                dsa_ik_raw_m.raw(),
                                0,
                                t_len,
                                dim,
                                id,
                                0,
                            );
                            if lora.is_none() {
                                mist_mtl_end_concurrent();
                            }
                            let mut done = 0usize;
                            while done < t_len {
                                let pos = base_pos + done;
                                let sub = (t_len - done).min(
                                    crate::state::MetalDsaState::PAGE_TOKENS
                                        - (pos & crate::state::MetalDsaState::PAGE_MASK),
                                );
                                let (kv_raw, k_off, v_off, ik_raw, ik_off) = md.write_targets(pos);
                                mist_mtl_enc_bf16_gemm_off(
                                    w.wk.mtl().unwrap().raw(),
                                    cur_m.raw(),
                                    done * dim * 4,
                                    kv_raw,
                                    k_off,
                                    hd as u32,
                                    dim_u32,
                                    sub as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaWk,
                                    cur_m.raw(),
                                    done * dim * 4,
                                    lora_h.as_ref(),
                                    kv_raw,
                                    k_off,
                                    sub,
                                    dim,
                                    hd,
                                    0,
                                );
                                mist_mtl_enc_bf16_gemm_off(
                                    w.wv.mtl().unwrap().raw(),
                                    cur_m.raw(),
                                    done * dim * 4,
                                    kv_raw,
                                    v_off,
                                    hd as u32,
                                    dim_u32,
                                    sub as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaWv,
                                    cur_m.raw(),
                                    done * dim * 4,
                                    lora_h.as_ref(),
                                    kv_raw,
                                    v_off,
                                    sub,
                                    dim,
                                    hd,
                                    0,
                                );
                                mist_mtl_enc_layer_norm_batch(
                                    dsa_ik_raw_m.raw(),
                                    done * id * 4,
                                    w.m_idx_k_norm_w.as_ref().unwrap().raw(),
                                    w.m_idx_k_norm_b.as_ref().unwrap().raw(),
                                    ik_raw,
                                    ik_off,
                                    ieps,
                                    id as u32,
                                    sub as u32,
                                );
                                done += sub;
                            }
                        }
                        md.len += t_len;

                        // Experiment 5 + 9 + 12 + 30A + 31 + 32 + 35: Split-Tiered On-GPU Tiled MMA
                        // Lightning Indexer + 32-Core Batched Exact Radix Top-K + optional Cold Gather!
                        let need_sparse = base_pos + t_len > topk_dsa;
                        let md = &mut state.metal.as_mut().unwrap().dsa[*dsa_idx];
                        let mut fallback_scores: Option<MtlBuf> = None;
                        let sel_idx_raw = if need_sparse {
                            let iq_in_m = &sh_h_m;
                            let iq_m = &routed_out_m;
                            let iw_m = &lat_in_m;
                            let sel_buf = &sh_out_m;
                            let max_n_kv = base_pos + t_len;
                            // Experiment 31: Raise aliased score_cap 64 -> 256 MiB so 1M still launches >= 64Q!
                            let score_cap = hid_pack_m.byte_len().min(256 * 1024 * 1024);
                            let (max_sub, scores_raw) = if max_n_kv * 4 <= hid_pack_m.byte_len() {
                                let ms =
                                    (score_cap / (max_n_kv.max(1) * 4)).clamp(1, 256).min(t_len);
                                (ms, hid_pack_m.raw())
                            } else {
                                let ms = ((128 * 1024 * 1024) / (max_n_kv.max(1) * 4))
                                    .clamp(1, 256)
                                    .min(t_len);
                                let fb = MtlBuf::alloc(ms * max_n_kv * 4)
                                    .context("MTL prefill idx scores")?;
                                let raw = fb.raw();
                                fallback_scores = Some(fb);
                                (ms, raw)
                            };
                            unsafe {
                                mist_mtl_enc_layer_norm_batch(
                                    cur_m.raw(),
                                    0,
                                    w.m_idx_q_norm_w.as_ref().unwrap().raw(),
                                    w.m_idx_q_norm_b.as_ref().unwrap().raw(),
                                    iq_in_m.raw(),
                                    0,
                                    ieps,
                                    dim_u32,
                                    t_u32,
                                );
                                mist_mtl_enc_bf16_gemm(
                                    w.idx_wq_b.mtl().unwrap().raw(),
                                    iq_in_m.raw(),
                                    iq_m.raw(),
                                    (ih * id) as u32,
                                    dim_u32,
                                    t_u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaIdxWqB,
                                    iq_in_m.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    iq_m.raw(),
                                    0,
                                    t_len,
                                    dim,
                                    ih * id,
                                    0,
                                );
                                mist_mtl_enc_bf16_gemm(
                                    w.idx_weights_proj.mtl().unwrap().raw(),
                                    cur_m.raw(),
                                    iw_m.raw(),
                                    ih as u32,
                                    dim_u32,
                                    t_u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaIdxWeightsProj,
                                    cur_m.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    iw_m.raw(),
                                    0,
                                    t_len,
                                    dim,
                                    ih,
                                    0,
                                );
                                let mut t_start = 0usize;
                                while t_start < t_len {
                                    let sub = (t_len - t_start).min(max_sub);
                                    let sub_base = base_pos + t_start;
                                    if sub_base + sub <= topk_dsa {
                                        t_start += sub;
                                        continue;
                                    }
                                    let sub_max_kv = sub_base + sub;
                                    mist_mtl_enc_dsa_indexer_batch_off(
                                        iq_m.raw(),
                                        t_start * ih * id * 4,
                                        iw_m.raw(),
                                        t_start * ih * 4,
                                        md.ik_page_table_raw(),
                                        scores_raw,
                                        sub as u32,
                                        sub_base as u32,
                                        sub_max_kv as u32,
                                    );
                                    mist_mtl_enc_dsa_topk_batch_tg(
                                        scores_raw,
                                        sel_buf.raw(),
                                        t_start * topk_dsa * 4,
                                        sub as u32,
                                        sub_base as u32,
                                        sub_max_kv as u32,
                                        topk_dsa as u32,
                                    );
                                    t_start += sub;
                                }
                            }
                            sel_buf.raw()
                        } else {
                            std::ptr::null_mut()
                        };

                        unsafe {
                            if need_sparse && md.has_spilled() {
                                if batch_open {
                                    mist_mtl_commit_and_wait();
                                }
                                let mut t_start = 0usize;
                                while t_start < t_len {
                                    let sub = (t_len - t_start).min(512);
                                    let cold_kv = md
                                        .prepare_cold_kv_gather(
                                            &mut sh_out_m.as_u32_mut()
                                                [t_start * topk_dsa..(t_start + sub) * topk_dsa],
                                            Some((base_pos + t_start, topk_dsa, sub)),
                                        )?
                                        .unwrap_or(std::ptr::null_mut());
                                    mist_mtl_begin_batch();
                                    mist_mtl_enc_dsa_mqa_batch_off(
                                        dsa_q_m.raw(),
                                        t_start * nh * hd * 4,
                                        md.kv_page_table_raw(),
                                        sh_out_m.raw(),
                                        t_start * topk_dsa * 4,
                                        cold_kv,
                                        dsa_attn_m.raw(),
                                        t_start * nh * hd * 4,
                                        sub as u32,
                                        (base_pos + t_start) as u32,
                                        topk_dsa as u32,
                                    );
                                    mist_mtl_commit_and_wait();
                                    t_start += sub;
                                }
                                md.shrink_cold_kv_buf();
                                mist_mtl_begin_batch();
                                batch_open = true;
                            } else {
                                mist_mtl_enc_dsa_mqa_batch(
                                    dsa_q_m.raw(),
                                    md.kv_page_table_raw(),
                                    sel_idx_raw,
                                    std::ptr::null_mut(),
                                    dsa_attn_m.raw(),
                                    t_u32,
                                    base_pos as u32,
                                    topk_dsa as u32,
                                );
                            }
                            mist_mtl_enc_bf16_gemm(
                                w.wo.mtl().unwrap().raw(),
                                dsa_attn_m.raw(),
                                update_m.raw(),
                                dim_u32,
                                (nh * hd) as u32,
                                t_u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaWo,
                                dsa_attn_m.raw(),
                                0,
                                lora_h.as_ref(),
                                update_m.raw(),
                                0,
                                t_len,
                                nh * hd,
                                dim,
                                0,
                            );
                            mist_mtl_enc_wide_write_batch(
                                streams_m.raw(),
                                update_m.raw(),
                                block.attn_conn.retain[0],
                                block.attn_conn.retain[1],
                                block.attn_conn.retain[2],
                                block.attn_conn.write[0],
                                block.attn_conn.write[1],
                                block.attn_conn.write[2],
                                dim_u32,
                                t_u32,
                            );
                            if prof_pf || fallback_scores.is_some() {
                                mist_mtl_commit_and_wait();
                                batch_open = false;
                            }
                        }
                        drop(fallback_scores);
                        dt_dsa += t_d0.elapsed().as_secs_f64() * 1000.0;
                    }
                }

                // 3. FFN: Dense or Token-Grouped Concurrent Metal MXFP4 Shortcut MoE!
                match &block.ffn {
                    FfnWeights::None => {
                        if batch_open && prof_pf {
                            unsafe {
                                mist_mtl_commit_and_wait();
                            }
                            batch_open = false;
                        }
                    }
                    FfnWeights::Dense {
                        conn, m_norm, w, ..
                    } => {
                        let dense_h_m = &hid_pack_m;
                        let t_df = Instant::now();
                        unsafe {
                            if !batch_open {
                                mist_mtl_begin_batch();
                                batch_open = true;
                            }
                            mist_mtl_enc_wide_read_batch(
                                streams_m.raw(),
                                m_norm.as_ref().unwrap().raw(),
                                cur_m.raw(),
                                std::ptr::null_mut(),
                                conn.read[0],
                                conn.read[1],
                                conn.read[2],
                                eps,
                                dim_u32,
                                0,
                                t_u32,
                            );
                            mist_mtl_enc_bf16_gemm(
                                w.w1.mtl().unwrap().raw(),
                                cur_m.raw(),
                                dense_h_m.raw(),
                                w.w1.rows as u32,
                                dim_u32,
                                t_u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DenseW1,
                                cur_m.raw(),
                                0,
                                lora_h.as_ref(),
                                dense_h_m.raw(),
                                0,
                                t_len,
                                dim,
                                w.w1.rows,
                                0,
                            );
                            mist_mtl_enc_clamped_sq_relu(
                                dense_h_m.raw(),
                                0,
                                (t_len * w.w1.rows) as u32,
                                clamp,
                            );
                            mist_mtl_enc_bf16_gemm(
                                w.w2.mtl().unwrap().raw(),
                                dense_h_m.raw(),
                                update_m.raw(),
                                dim_u32,
                                w.w2.cols as u32,
                                t_u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DenseW2,
                                dense_h_m.raw(),
                                0,
                                lora_h.as_ref(),
                                update_m.raw(),
                                0,
                                t_len,
                                w.w2.cols,
                                dim,
                                0,
                            );
                            mist_mtl_enc_wide_write_batch(
                                streams_m.raw(),
                                update_m.raw(),
                                conn.retain[0],
                                conn.retain[1],
                                conn.retain[2],
                                conn.write[0],
                                conn.write[1],
                                conn.write[2],
                                dim_u32,
                                t_u32,
                            );
                            if prof_pf {
                                mist_mtl_commit_and_wait();
                                batch_open = false;
                            }
                        }
                        dt_dense += t_df.elapsed().as_secs_f64() * 1000.0;
                    }
                    FfnWeights::Moe {
                        conn, m_norm, w, ..
                    } => {
                        let mut pr = pre_routed.take().unwrap();

                        // PHASE A (TRUE GPU + NVMe OVERLAP): Overlap independent FFN setup kernels
                        // (wide_read || down_proj -> moe_gather || shared_w1 -> shared_relu2 || hit W1
                        // -> shared_w2 || hit W2) on the active Mixer command buffer, then flush async!
                        unsafe {
                            if !batch_open {
                                mist_mtl_begin_batch();
                            }
                            if lora.is_none() {
                                mist_mtl_begin_concurrent();
                                mist_mtl_enc_wide_read_batch(
                                    streams_m.raw(),
                                    m_norm.as_ref().unwrap().raw(),
                                    cur_m.raw(),
                                    std::ptr::null_mut(),
                                    conn.read[0],
                                    conn.read[1],
                                    conn.read[2],
                                    eps,
                                    dim_u32,
                                    0,
                                    t_u32,
                                );
                                mist_mtl_enc_bf16_gemm(
                                    w.down_proj.mtl().unwrap().raw(),
                                    shortcut_m.raw(),
                                    lat_in_m.raw(),
                                    lat as u32,
                                    dim_u32,
                                    t_u32,
                                );
                                mist_mtl_concurrent_barrier();
                                mist_mtl_enc_moe_gather(
                                    lat_in_m.raw(),
                                    slot_tok_m.raw(),
                                    x_pack_m.raw(),
                                    lat as u32,
                                    pr.total_slots as u32,
                                );
                                mist_mtl_enc_bf16_gemm(
                                    w.shared_w1.mtl().unwrap().raw(),
                                    cur_m.raw(),
                                    sh_h_m.raw(),
                                    eh as u32,
                                    dim as u32,
                                    t_len as u32,
                                );
                                mist_mtl_concurrent_barrier();
                                mist_mtl_enc_clamped_sq_relu(
                                    sh_h_m.raw(),
                                    0,
                                    (t_len * eh) as u32,
                                    clamp,
                                );
                                if !pr.hit_blobs.is_empty() {
                                    grp_scratch.encode_pass(
                                        pr.hit_blobs
                                            .iter()
                                            .map(|(b, st, cnt)| (b.as_ref(), *st, *cnt)),
                                        true,
                                        &x_pack_m,
                                        &hid_pack_m,
                                        eh,
                                        lat,
                                        clamp,
                                    );
                                }
                                mist_mtl_concurrent_barrier();
                                mist_mtl_enc_bf16_gemm(
                                    w.shared_w2.mtl().unwrap().raw(),
                                    sh_h_m.raw(),
                                    sh_out_m.raw(),
                                    dim as u32,
                                    eh as u32,
                                    t_len as u32,
                                );
                                if !pr.hit_blobs.is_empty() {
                                    grp_scratch.encode_pass(
                                        pr.hit_blobs
                                            .iter()
                                            .map(|(b, st, cnt)| (b.as_ref(), *st, *cnt)),
                                        false,
                                        &hid_pack_m,
                                        &out_pack_m,
                                        lat,
                                        eh,
                                        0.0,
                                    );
                                }
                                mist_mtl_end_concurrent();
                            } else {
                                mist_mtl_enc_wide_read_batch(
                                    streams_m.raw(),
                                    m_norm.as_ref().unwrap().raw(),
                                    cur_m.raw(),
                                    std::ptr::null_mut(),
                                    conn.read[0],
                                    conn.read[1],
                                    conn.read[2],
                                    eps,
                                    dim_u32,
                                    0,
                                    t_u32,
                                );
                                mist_mtl_enc_bf16_gemm(
                                    w.down_proj.mtl().unwrap().raw(),
                                    shortcut_m.raw(),
                                    lat_in_m.raw(),
                                    lat as u32,
                                    dim_u32,
                                    t_u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::MoeDownProj,
                                    shortcut_m.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    lat_in_m.raw(),
                                    0,
                                    t_len,
                                    dim,
                                    lat,
                                    0,
                                );
                                mist_mtl_enc_moe_gather(
                                    lat_in_m.raw(),
                                    slot_tok_m.raw(),
                                    x_pack_m.raw(),
                                    lat as u32,
                                    pr.total_slots as u32,
                                );
                                mist_mtl_enc_bf16_gemm(
                                    w.shared_w1.mtl().unwrap().raw(),
                                    cur_m.raw(),
                                    sh_h_m.raw(),
                                    eh as u32,
                                    dim as u32,
                                    t_len as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::MoeSharedW1,
                                    cur_m.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    sh_h_m.raw(),
                                    0,
                                    t_len,
                                    dim,
                                    eh,
                                    0,
                                );
                                mist_mtl_enc_clamped_sq_relu(
                                    sh_h_m.raw(),
                                    0,
                                    (t_len * eh) as u32,
                                    clamp,
                                );
                                mist_mtl_enc_bf16_gemm(
                                    w.shared_w2.mtl().unwrap().raw(),
                                    sh_h_m.raw(),
                                    sh_out_m.raw(),
                                    dim as u32,
                                    eh as u32,
                                    t_len as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::MoeSharedW2,
                                    sh_h_m.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    sh_out_m.raw(),
                                    0,
                                    t_len,
                                    eh,
                                    dim,
                                    0,
                                );
                                if !pr.hit_blobs.is_empty() {
                                    mist_mtl_begin_concurrent();
                                    grp_scratch.encode_pass(
                                        pr.hit_blobs
                                            .iter()
                                            .map(|(b, st, cnt)| (b.as_ref(), *st, *cnt)),
                                        true,
                                        &x_pack_m,
                                        &hid_pack_m,
                                        eh,
                                        lat,
                                        clamp,
                                    );
                                    mist_mtl_concurrent_barrier();
                                    grp_scratch.encode_pass(
                                        pr.hit_blobs
                                            .iter()
                                            .map(|(b, st, cnt)| (b.as_ref(), *st, *cnt)),
                                        false,
                                        &hid_pack_m,
                                        &out_pack_m,
                                        lat,
                                        eh,
                                        0.0,
                                    );
                                    mist_mtl_end_concurrent();
                                }
                            }
                        }

                        if !pr.misses.is_empty() {
                            // Submit Mixer + Shared + Hits non-blocking BEFORE joining background Wave 0!
                            // Note: mist_mtl_flush_async() commits current CB and opens a fresh CB+encoder!
                            unsafe {
                                mist_mtl_flush_async();
                            }
                            let mut wave0_blobs_pre: Option<
                                Vec<std::sync::Arc<crate::weights::ExpertBlob>>,
                            > = None;
                            let used_bg = bg_wave0.is_some();
                            if let Some(h) = bg_wave0 {
                                let t_wait0 = Instant::now();
                                let (blobs_opt, _bg_ms) = h.join().map_err(|_| {
                                    anyhow::anyhow!("NVMe wave-0 expert prefetch thread panicked")
                                })?;
                                dt_moe_pf += t_wait0.elapsed().as_secs_f64() * 1000.0;
                                if let Some(res) = blobs_opt {
                                    wave0_blobs_pre = Some(res?);
                                }
                            }
                            if use_scan_resist {
                                let n_waves = pr.wave_vecs.len();
                                let fetch_one = |wi: usize| -> Result<
                                    Vec<std::sync::Arc<crate::weights::ExpertBlob>>,
                                > {
                                    let req: Vec<(usize, usize)> = pr.wave_vecs[wi]
                                        .iter()
                                        .map(|&(eid, _, cnt)| (eid, cnt))
                                        .collect();
                                    self.expert_store
                                        .fetch_prefill_misses_scan_resistant(w.moe_idx, &req)
                                };
                                let mut wave_blobs = if let Some(b0) = wave0_blobs_pre.take() {
                                    b0
                                } else {
                                    let t_w0 = Instant::now();
                                    let b0 = fetch_one(0)?;
                                    dt_moe_pf += t_w0.elapsed().as_secs_f64() * 1000.0;
                                    b0
                                };

                                // Prepare optional 100% lossless next-layer lookahead router logits on
                                // the penultimate wave so NVMe prefetch of block `bi+1` overlaps the
                                // FINAL wave's GPU compute without ever altering any routing decision!
                                let next_moe = if use_lookahead && n_waves >= 2 {
                                    self.blocks.get(bi + 1).and_then(|nb| match &nb.ffn {
                                        FfnWeights::Moe { w: nw, .. } => Some(nw),
                                        _ => None,
                                    })
                                } else {
                                    None
                                };
                                let mut next_pred_misses: Vec<(usize, usize)> = Vec::new();

                                for (wi, wave_vec) in pr.wave_vecs.iter().enumerate() {
                                    anyhow::ensure!(
                                        wave_blobs.len() == wave_vec.len(),
                                        "MoE wave {} expert count mismatch: got {} blobs for {} experts",
                                        wi,
                                        wave_blobs.len(),
                                        wave_vec.len()
                                    );
                                    let t_mx = Instant::now();
                                    unsafe {
                                        if wi > 0 {
                                            mist_mtl_begin_batch();
                                        }
                                        mist_mtl_begin_concurrent();
                                        grp_scratch.encode_pass(
                                            wave_blobs
                                                .iter()
                                                .zip(wave_vec.iter())
                                                .map(|(b, &(_, st, cnt))| (b.as_ref(), st, cnt)),
                                            true,
                                            &x_pack_m,
                                            &hid_pack_m,
                                            eh,
                                            lat,
                                            clamp,
                                        );
                                        mist_mtl_concurrent_barrier();
                                        grp_scratch.encode_pass(
                                            wave_blobs
                                                .iter()
                                                .zip(wave_vec.iter())
                                                .map(|(b, &(_, st, cnt))| (b.as_ref(), st, cnt)),
                                            false,
                                            &hid_pack_m,
                                            &out_pack_m,
                                            lat,
                                            eh,
                                            0.0,
                                        );
                                        mist_mtl_end_concurrent();
                                        if wi + 2 == n_waves {
                                            if let (Some(nw), Some(ref lc), Some(ref lr)) =
                                                (next_moe, &look_cur_m, &look_rlog_m)
                                            {
                                                mist_mtl_enc_wide_read_batch(
                                                    streams_m.raw(),
                                                    nw.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                                                    lc.raw(),
                                                    std::ptr::null_mut(),
                                                    nw.shortcut_read[0],
                                                    nw.shortcut_read[1],
                                                    nw.shortcut_read[2],
                                                    eps,
                                                    dim_u32,
                                                    0,
                                                    look_t as u32,
                                                );
                                                mist_mtl_enc_bf16_gemm(
                                                    nw.gate.mtl().unwrap().raw(),
                                                    lc.raw(),
                                                    lr.raw(),
                                                    ne as u32,
                                                    dim_u32,
                                                    look_t as u32,
                                                );
                                            }
                                        }
                                        mist_mtl_flush_async();
                                    }
                                    let next = if wi + 1 < n_waves {
                                        let (blobs_res, fetch_ms) = std::thread::scope(|scope| {
                                            let handle = scope.spawn(|| {
                                                let tw = Instant::now();
                                                (
                                                    fetch_one(wi + 1),
                                                    tw.elapsed().as_secs_f64() * 1000.0,
                                                )
                                            });
                                            unsafe {
                                                mist_mtl_commit_and_wait();
                                            }
                                            handle.join().map_err(|_| {
                                                anyhow::anyhow!(
                                                    "NVMe expert wave prefetch thread panicked"
                                                )
                                            })
                                        })?;
                                        dt_moe_pf += fetch_ms;
                                        let blobs = blobs_res?;
                                        if wi + 2 == n_waves {
                                            if let (Some(nw), Some(ref lr)) =
                                                (next_moe, &look_rlog_m)
                                            {
                                                let mut pred_cnt = vec![0usize; ne];
                                                let rls = lr.as_f32();
                                                for ti in 0..look_t {
                                                    let (tids, _, tk) = self.select_moe_topk(
                                                        &rls[ti * ne..(ti + 1) * ne],
                                                        &nw.router_biases,
                                                    );
                                                    for &eid in &tids[..tk] {
                                                        pred_cnt[eid] += 1;
                                                    }
                                                }
                                                let mut pm: Vec<(usize, usize)> = pred_cnt
                                                    .into_iter()
                                                    .enumerate()
                                                    .filter(|&(eid, c)| {
                                                        c > 0
                                                            && !self
                                                                .expert_store
                                                                .is_cached(nw.moe_idx, eid)
                                                    })
                                                    .collect();
                                                pm.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
                                                pm.truncate(64);
                                                next_pred_misses = pm;
                                            }
                                        }
                                        Some(blobs)
                                    } else {
                                        if let (Some(nw), false) =
                                            (next_moe, next_pred_misses.is_empty())
                                        {
                                            let pm = std::mem::take(&mut next_pred_misses);
                                            let n_moe_idx = nw.moe_idx;
                                            std::thread::scope(|scope| {
                                                let handle = scope.spawn(move || {
                                                    let _ = self
                                                        .expert_store
                                                        .fetch_prefill_misses_scan_resistant(
                                                            n_moe_idx, &pm,
                                                        );
                                                });
                                                unsafe {
                                                    mist_mtl_commit_and_wait();
                                                }
                                                let _ = handle.join();
                                            });
                                        } else {
                                            unsafe {
                                                mist_mtl_commit_and_wait();
                                            }
                                        }
                                        None
                                    };
                                    drop(wave_blobs);
                                    if wi == 0 {
                                        pr.hit_blobs.clear();
                                    }
                                    dt_moe_mx += t_mx.elapsed().as_secs_f64() * 1000.0;
                                    match next {
                                        Some(b) => wave_blobs = b,
                                        None => break,
                                    }
                                }
                            } else {
                                if !used_bg {
                                    let t_pf = Instant::now();
                                    self.expert_store.prefetch_experts(w.moe_idx, &pr.misses);
                                    dt_moe_pf += t_pf.elapsed().as_secs_f64() * 1000.0;
                                }

                                let t_mx = Instant::now();
                                let mut miss_blobs = memory::try_vec_with_capacity(
                                    pr.miss_active.len(),
                                    "Metal prefill miss blobs",
                                )?;
                                for &(eid, start_tok, cnt) in &pr.miss_active {
                                    let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                                    if let Some(blob) = ew.blob() {
                                        miss_blobs.push((
                                            std::sync::Arc::clone(blob),
                                            start_tok,
                                            cnt,
                                        ));
                                    }
                                }
                                unsafe {
                                    mist_mtl_begin_concurrent();
                                    grp_scratch.encode_pass(
                                        miss_blobs
                                            .iter()
                                            .map(|(b, st, cnt)| (b.as_ref(), *st, *cnt)),
                                        true,
                                        &x_pack_m,
                                        &hid_pack_m,
                                        eh,
                                        lat,
                                        clamp,
                                    );
                                    mist_mtl_concurrent_barrier();
                                    grp_scratch.encode_pass(
                                        miss_blobs
                                            .iter()
                                            .map(|(b, st, cnt)| (b.as_ref(), *st, *cnt)),
                                        false,
                                        &hid_pack_m,
                                        &out_pack_m,
                                        lat,
                                        eh,
                                        0.0,
                                    );
                                    mist_mtl_end_concurrent();
                                    mist_mtl_commit_and_wait();
                                }
                                drop(miss_blobs);
                                drop(pr.hit_blobs);
                                dt_moe_mx += t_mx.elapsed().as_secs_f64() * 1000.0;
                            }
                        } else {
                            let t_mx = Instant::now();
                            unsafe {
                                mist_mtl_commit_and_wait();
                            }
                            drop(pr.hit_blobs);
                            dt_moe_mx += t_mx.elapsed().as_secs_f64() * 1000.0;
                        }

                        // 100% ON-GPU deterministic O(K) gather-accumulate + RMSNorm + up_proj + wide_write!
                        // Reuses idle `x_pack_m` as `lat_acc` (0 extra RAM, 0 single-threaded CPU scatter!)
                        let t_up = Instant::now();
                        unsafe {
                            mist_mtl_begin_batch();
                            batch_open = true;
                            mist_mtl_enc_moe_gather_accum_topk(
                                out_pack_m.raw(),
                                tok_slots_m.raw(),
                                tok_wts_m.raw(),
                                x_pack_m.raw(),
                                lat as u32,
                                topk_moe as u32,
                                t_u32,
                            );
                            mist_mtl_enc_rms_norm_batch(
                                x_pack_m.raw(),
                                w.m_routed_norm.as_ref().unwrap().raw(),
                                lat_norm_m.raw(),
                                eps,
                                lat as u32,
                                t_u32,
                            );
                            mist_mtl_enc_bf16_gemm(
                                w.up_proj.mtl().unwrap().raw(),
                                lat_norm_m.raw(),
                                routed_out_m.raw(),
                                dim_u32,
                                lat as u32,
                                t_u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeUpProj,
                                lat_norm_m.raw(),
                                0,
                                lora_h.as_ref(),
                                routed_out_m.raw(),
                                0,
                                t_len,
                                lat,
                                dim,
                                0,
                            );
                            mist_mtl_enc_vec_add(
                                sh_out_m.raw(),
                                routed_out_m.raw(),
                                update_m.raw(),
                                (t_len * dim) as u32,
                            );
                            mist_mtl_enc_wide_write_batch(
                                streams_m.raw(),
                                update_m.raw(),
                                conn.retain[0],
                                conn.retain[1],
                                conn.retain[2],
                                conn.write[0],
                                conn.write[1],
                                conn.write[2],
                                dim_u32,
                                t_u32,
                            );
                            if prof_pf {
                                mist_mtl_commit_and_wait();
                                batch_open = false;
                            }
                        }
                        dt_moe_up += t_up.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                Ok(())
            })?; // end bg_scope
        }
        if batch_open {
            unsafe {
                mist_mtl_commit_and_wait();
            }
        }

        state.pos += t_len;
        self.expert_store.trim_slab_pool(32);
        if prof_pf {
            let wall_ms = t_wall_start.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[prefill-metal T={}] wall={:.0}ms ({:.1} tok/s) | gdp_gemm={:.0} gdp_gpu={:.0} dsa={:.0} dense={:.0} moe_sh={:.0} moe_pf={:.0} moe_mx={:.0} moe_up={:.0}",
                t_len, wall_ms, t_len as f64 / (wall_ms / 1000.0).max(1e-6),
                dt_gdp_gemm, dt_gdp_wy, dt_dsa, dt_dense, dt_moe_sh, dt_moe_pf, dt_moe_mx, dt_moe_up
            );
        }
        let streams_b = streams_m.as_f32();
        state
            .scratch
            .streams
            .copy_from_slice(&streams_b[(t_len - 1) * n_streams * dim..t_len * n_streams * dim]);

        let mut all_logits = Vec::new();
        let v_sz = self.params.vocab_size;
        let use_pre_norm = self.mtp_pre_norm;
        if return_all_logits {
            let mut cur_all_m = MtlBuf::alloc(t_len * dim * 4).context("MTL cur_all")?;
            {
                let cur_s = cur_all_m.as_f32_mut();
                for ti in 0..t_len {
                    let mut pre_h = memory::try_vec(dim, 0.0f32, "Metal prefill pre hidden")?;
                    wide_read(
                        &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                        &self.readout_read,
                        &self.output_norm,
                        eps,
                        dim,
                        &mut pre_h,
                        &mut cur_s[ti * dim..(ti + 1) * dim],
                    );
                    let mut mtp_h = if use_pre_norm {
                        pre_h
                    } else {
                        memory::try_vec(dim, 0.0f32, "Metal prefill post hidden")?
                    };
                    if !use_pre_norm {
                        mtp_h.copy_from_slice(&cur_s[ti * dim..(ti + 1) * dim]);
                    }
                    if ti == t_len - 1 {
                        state.scratch.last_hidden_pre_norm.copy_from_slice(&mtp_h);
                    }
                    if let Some(ref mut h_out) = out_hidden_pre_norm {
                        h_out.try_reserve(1).map_err(|e| {
                            anyhow::anyhow!("failed to reserve Metal prefill hidden row: {e}")
                        })?;
                        h_out.push(mtp_h);
                    }
                }
            }
            let o_mtl = MtlBuf::alloc(t_len * v_sz * 4).context("MTL logits_b")?;
            unsafe {
                mist_mtl_begin_batch();
                mist_mtl_enc_bf16_gemm(
                    self.output.mtl().unwrap().raw(),
                    cur_all_m.raw(),
                    o_mtl.raw(),
                    v_sz as u32,
                    dim as u32,
                    t_len as u32,
                );
                encode_lora_linear(
                    lora.and_then(|l| l.output.as_ref()),
                    cur_all_m.raw(),
                    0,
                    lora_h.as_ref(),
                    o_mtl.raw(),
                    0,
                    t_len,
                    dim,
                    v_sz,
                    0,
                );
                mist_mtl_commit_and_wait();
            }
            let flat = o_mtl.as_f32();
            for ti in 0..t_len {
                memory::try_push_f32_slice(
                    &mut all_logits,
                    &flat[ti * v_sz..(ti + 1) * v_sz],
                    "Metal prefill logits row",
                )?;
            }
            state.scratch.logits.copy_from_slice(&all_logits[t_len - 1]);
        } else if return_last_logits {
            wide_read(
                &state.scratch.streams,
                &self.readout_read,
                &self.output_norm,
                eps,
                dim,
                &mut state.scratch.tmp_dim,
                &mut state.scratch.cur,
            );
            if use_pre_norm {
                state
                    .scratch
                    .last_hidden_pre_norm
                    .copy_from_slice(&state.scratch.tmp_dim);
            } else {
                state
                    .scratch
                    .last_hidden_pre_norm
                    .copy_from_slice(&state.scratch.cur);
            }
            if let Some(ref mut h_out) = out_hidden_pre_norm {
                for ti in 0..t_len {
                    let mut pre_h = memory::try_vec(dim, 0.0f32, "Metal prefill pre hidden")?;
                    let mut tmp = memory::try_vec(dim, 0.0f32, "Metal prefill post hidden")?;
                    wide_read(
                        &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                        &self.readout_read,
                        &self.output_norm,
                        eps,
                        dim,
                        &mut pre_h,
                        &mut tmp,
                    );
                    h_out.try_reserve(1).map_err(|e| {
                        anyhow::anyhow!("failed to reserve Metal prefill hidden row: {e}")
                    })?;
                    h_out.push(if !use_pre_norm { tmp } else { pre_h });
                }
            }
            let m = state.metal.as_mut().unwrap();
            m.sc.cur.as_f32_mut().copy_from_slice(&state.scratch.cur);
            unsafe {
                mist_mtl_begin_batch();
                mist_mtl_enc_bf16_gemv(
                    self.output.mtl().unwrap().raw(),
                    0,
                    m.sc.cur.raw(),
                    0,
                    m.sc.logits.raw(),
                    0,
                    v_sz as u32,
                    dim as u32,
                );
                encode_lora_linear(
                    lora.and_then(|l| l.output.as_ref()),
                    m.sc.cur.raw(),
                    0,
                    lora_h.as_ref(),
                    m.sc.logits.raw(),
                    0,
                    1,
                    dim,
                    v_sz,
                    0,
                );
                mist_mtl_commit_and_wait();
            }
            state
                .scratch
                .logits
                .copy_from_slice(&m.sc.logits.as_f32()[..v_sz]);
        } else if let Some(ref mut h_out) = out_hidden_pre_norm {
            for ti in 0..t_len {
                let mut pre_h = memory::try_vec(dim, 0.0f32, "Metal prefill pre hidden")?;
                let mut tmp = memory::try_vec(dim, 0.0f32, "Metal prefill post hidden")?;
                wide_read(
                    &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                    &self.readout_read,
                    &self.output_norm,
                    eps,
                    dim,
                    &mut pre_h,
                    &mut tmp,
                );
                h_out.try_reserve(1).map_err(|e| {
                    anyhow::anyhow!("failed to reserve Metal prefill hidden row: {e}")
                })?;
                h_out.push(if !use_pre_norm { tmp } else { pre_h });
            }
        }

        // Drop the transient scratch reservation before the cached Metal buffers return to
        // the retained pool, so adoption charges don't temporarily double-count the scratch.
        drop(_transient_guard);
        Ok(all_logits)
    }
}
