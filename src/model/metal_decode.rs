//! Single-token Direct Metal 3 GPU forward pass.

use std::time::Instant;

use anyhow::{Context, Result};

use crate::lora::{LoraAdapter, LoraBlockSlot};
use crate::memory;
use crate::sampler::Sampler;
use crate::state::ModelState;
use crate::weights::ExpertStore;

use super::helpers::*;
use super::{FfnWeights, MixerWeights, NemoChonkModel, ProfileStats};

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    // -------------------------------------------------------------------------
    // Direct Metal 3 GPU Forward Pass (Batched Command Buffers + FlashSampling!)
    // -------------------------------------------------------------------------
    #[cfg(target_os = "macos")]
    pub(super) fn forward_token_metal(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        lora: Option<&LoraAdapter>,
        state: &mut ModelState,
        sampler: Option<&mut Sampler>,
        mut prof: Option<&mut ProfileStats>,
    ) -> Result<Option<u32>> {
        use crate::metal::*;
        let dim = self.params.dim as u32;
        let dim_us = self.params.dim;
        let eps = self.params.norm_eps;
        let clamp = self.params.squared_relu_tanh_clamp_scale;
        let h = self.params.gdp.n_qk_heads;
        let d = self.params.gdp.qk_head_dim;
        let v = self.params.gdp.v_head_dim;
        let r = self.params.gdp.num_householder;
        let lower_bnd = self.params.gdp.decay.lower_bound.unwrap_or(1.0);
        let lora_h = match lora {
            Some(a) if a.max_rank > 0 => {
                Some(MtlBuf::alloc_cached(a.max_rank * 4).context("MTL decode LoRA scratch")?)
            }
            _ => None,
        };

        let t0 = Instant::now();
        // Embed token on CPU (1 row = 6 KiB) and write straight into zero-copy UMA `streams` MtlBuf!
        let mut emb = memory::try_vec(self.params.dim, 0.0f32, "Metal token emb")?;
        if let Some(ov) = emb_override {
            emb.copy_from_slice(ov);
        } else {
            self.tok_embeddings
                .lookup_f32(token_id as usize, &mut emb)?;
            if let Some(emb_lora) = lora.and_then(|l| l.tok_embeddings.as_ref()) {
                emb_lora.add_to_row(token_id as usize, &mut emb);
            }
        }
        {
            let m = state.metal.as_mut().unwrap();
            let s_slice = m.sc.streams.as_f32_mut();
            let d_us = self.params.dim;
            s_slice[0..d_us].copy_from_slice(&emb);
            s_slice[d_us..2 * d_us].copy_from_slice(&emb);
            s_slice[2 * d_us..3 * d_us].copy_from_slice(&emb);
        }
        if let Some(ref mut p) = prof {
            p.embed += t0.elapsed();
            p.tokens += 1;
        }

        // Start batched Metal command buffer!
        unsafe {
            mist_mtl_begin_batch();
        }
        let mut token_live_blobs = memory::try_vec_with_capacity(
            self.n_moe * self.params.moe.num_experts_per_tok,
            "Metal decode live blobs",
        )?;

        let mut in_batch = true;
        for (bi, block) in self.blocks.iter().enumerate() {
            let m = state.metal.as_mut().unwrap();
            let streams = m.sc.streams.raw();
            let cur = m.sc.cur.raw();
            let shortcut = m.sc.shortcut.raw();
            let update = m.sc.update.raw();

            // Stage 3 + Experiment 7: Exact Pre-Mixer Shortcut Routing + Zero-Sync GPU Fast Path!
            // - If ALL 512 experts of this layer are cached in RAM: run GPU-side `moe_router_topk_k`
            //   + single-launch indexed gather with ZERO GPU->CPU commit_and_wait()!
            // - Otherwise (partial RAM + SSD): commit router logits, pin cached HIT experts so they
            //   run on GPU via single-launch `mxfp4_gather_gemv_k` CONCURRENTLY with NVMe miss reads!
            enum PreRoutedDecode {
                GpuFullLayer,
                CpuSplit {
                    topk: usize,
                    hit_blobs: Vec<(u32, std::sync::Arc<crate::weights::ExpertBlob>)>,
                    miss_slots: Vec<(u32, usize)>,
                    misses: Vec<usize>,
                },
            }
            let mut pre_routed: Option<PreRoutedDecode> = None;

            if let FfnWeights::Moe { w, .. } = &block.ffn {
                let tr = Instant::now();
                let router_flags = (if self.params.router_bias_on_logits() {
                    1u32
                } else {
                    0u32
                }) | (if self.params.renorm_router_weights() {
                    2u32
                } else {
                    0u32
                });
                let topk_moe = self.params.moe.num_experts_per_tok;
                if has_residency_set() {
                    if let Some((all_blobs, addrs)) =
                        self.expert_store.snapshot_full_layer_gpu_ptrs(w.moe_idx)
                    {
                        // ZERO-SYNC FAST PATH: write this layer's disjoint 512-entry GPU pointer
                        // table slice & route 100% on GPU (safe across all MoE layers in 1 CB!).
                        let tbl_base = w.moe_idx * self.params.moe.num_experts * 4;
                        let tbl = m.sc.layer_exp_table.as_u64_mut();
                        for (eid, a) in addrs.iter().enumerate() {
                            tbl[tbl_base + eid * 4] = a[0];
                            tbl[tbl_base + eid * 4 + 1] = a[1];
                            tbl[tbl_base + eid * 4 + 2] = a[2];
                            tbl[tbl_base + eid * 4 + 3] = a[3];
                        }
                        unsafe {
                            mist_mtl_enc_wide_read(
                                streams,
                                w.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                                shortcut,
                                w.shortcut_read[0],
                                w.shortcut_read[1],
                                w.shortcut_read[2],
                                eps,
                                dim,
                            );
                            mist_mtl_enc_bf16_gemv(
                                w.gate.mtl().unwrap().raw(),
                                0,
                                shortcut,
                                0,
                                m.sc.router_logits.raw(),
                                0,
                                w.gate.rows as u32,
                                w.gate.cols as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeGate,
                                shortcut,
                                0,
                                lora_h.as_ref(),
                                m.sc.router_logits.raw(),
                                0,
                                1,
                                dim_us,
                                w.gate.rows,
                                0,
                            );
                            mist_mtl_enc_moe_router_topk(
                                m.sc.router_logits.raw(),
                                w.m_router_biases.as_ref().unwrap().raw(),
                                m.sc.exp_top_ids.raw(),
                                m.sc.exp_weights.raw(),
                                self.params.moe.num_experts as u32,
                                topk_moe as u32,
                                self.params.moe.routed_scale,
                                router_flags,
                            );
                        }
                        token_live_blobs.extend(all_blobs);
                        pre_routed = Some(PreRoutedDecode::GpuFullLayer);
                        if let Some(ref mut p) = prof {
                            p.moe_router_proj += tr.elapsed();
                        }
                    }
                }
                if pre_routed.is_none() {
                    // Use the exact same GPU `moe_router_topk_k` kernel as GpuFullLayer / verify / multi
                    // so router sigmoid, tie-breaking, and renorm weights are 100% bit-exact across all paths!
                    unsafe {
                        mist_mtl_enc_wide_read(
                            streams,
                            w.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                            shortcut,
                            w.shortcut_read[0],
                            w.shortcut_read[1],
                            w.shortcut_read[2],
                            eps,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            w.gate.mtl().unwrap().raw(),
                            0,
                            shortcut,
                            0,
                            m.sc.router_logits.raw(),
                            0,
                            w.gate.rows as u32,
                            w.gate.cols as u32,
                        );
                        encode_lora_block_slot(
                            lora,
                            bi,
                            LoraBlockSlot::MoeGate,
                            shortcut,
                            0,
                            lora_h.as_ref(),
                            m.sc.router_logits.raw(),
                            0,
                            1,
                            dim_us,
                            w.gate.rows,
                            0,
                        );
                        mist_mtl_enc_moe_router_topk(
                            m.sc.router_logits.raw(),
                            w.m_router_biases.as_ref().unwrap().raw(),
                            m.sc.exp_top_ids.raw(),
                            m.sc.exp_weights.raw(),
                            self.params.moe.num_experts as u32,
                            topk_moe as u32,
                            self.params.moe.routed_scale,
                            router_flags,
                        );
                        mist_mtl_commit_and_wait();
                    }
                    // Previous layers' GPU work is complete — recycle slabs immediately!
                    token_live_blobs.clear();

                    let top_ids_gpu = &m.sc.exp_top_ids.as_u32()[..topk_moe];
                    let mut hit_blobs =
                        memory::try_vec_with_capacity(topk_moe, "MoE verify hit blobs")?;
                    let mut miss_slots = Vec::new();
                    let mut misses = Vec::new();
                    for (k, &eid_u32) in top_ids_gpu.iter().enumerate() {
                        let eid = eid_u32 as usize;
                        if self.expert_store.is_cached(w.moe_idx, eid) {
                            let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                            if let Some(blob) = ew.blob() {
                                hit_blobs.push((k as u32, std::sync::Arc::clone(blob)));
                            }
                        } else {
                            miss_slots.push((k as u32, eid));
                            misses.push(eid);
                        }
                    }
                    pre_routed = Some(PreRoutedDecode::CpuSplit {
                        topk: topk_moe,
                        hit_blobs,
                        miss_slots,
                        misses,
                    });
                    if let Some(ref mut p) = prof {
                        p.moe_router_proj += tr.elapsed();
                    }

                    unsafe {
                        mist_mtl_begin_batch();
                    }
                    in_batch = true;
                }
            }

            // Read mixer input
            unsafe {
                mist_mtl_enc_wide_read(
                    streams,
                    block.m_attn_norm.as_ref().unwrap().raw(),
                    cur,
                    block.attn_conn.read[0],
                    block.attn_conn.read[1],
                    block.attn_conn.read[2],
                    eps,
                    dim,
                );
            }

            // Concurrent Mixer || Shortcut-MoE overlap (100% bit-exact, zero buffer aliasing):
            // Because Shortcut-MoE reads pre-mixer `shortcut`, GDP (`w_fused`, `conv1d`,
            // `gdp_recurrent`, `wo`) and Shortcut-MoE (`down_proj`, `moe_w1`, `moe_w2`, `moe_accum`)
            // execute concurrently in a single MTLDispatchTypeConcurrent encoder with explicit
            // buffer barriers on both `GpuFullLayer` (128+ GiB) and zero-miss warm `CpuSplit` layers!
            let mut moe_overlapped = false;
            if lora.is_none() {
                if let (MixerWeights::Gdp { gdp_idx, w: gw }, FfnWeights::Moe { w: mw, .. }) =
                    (&block.mixer, &block.ffn)
                {
                    let lat = self.params.moe.expert_latent_dim as u32;
                    let eh = self.params.moe.expert_hidden_dim as u32;
                    let topk_u32 = self.params.moe.num_experts_per_tok as u32;

                    enum OverlapMoE {
                        FullLayer { table_off: usize },
                        RawHits { n: u32 },
                    }
                    let mut w1_b = [std::ptr::null_mut(); 32];
                    let mut w1_o = [0u32; 32];
                    let mut s1_b = [std::ptr::null_mut(); 32];
                    let mut s1_o = [0u32; 32];
                    let mut w2_b = [std::ptr::null_mut(); 32];
                    let mut w2_o = [0u32; 32];
                    let mut s2_b = [std::ptr::null_mut(); 32];
                    let mut s2_o = [0u32; 32];
                    let mut slots = [0u32; 32];

                    let overlap_plan = match pre_routed.as_ref() {
                        Some(PreRoutedDecode::GpuFullLayer) => Some(OverlapMoE::FullLayer {
                            table_off: mw.moe_idx * self.params.moe.num_experts * 4 * 8,
                        }),
                        Some(PreRoutedDecode::CpuSplit {
                            hit_blobs, misses, ..
                        }) if misses.is_empty()
                            && !hit_blobs.is_empty()
                            && hit_blobs.len() <= 32 =>
                        {
                            let mut all_raw = true;
                            for (i, (slot, blob)) in hit_blobs.iter().enumerate() {
                                if let (Some((wb1, wo1, sb1, so1)), Some((wb2, wo2, sb2, so2))) =
                                    (blob.metal_raw_ptrs(true), blob.metal_raw_ptrs(false))
                                {
                                    w1_b[i] = wb1;
                                    w1_o[i] = wo1;
                                    s1_b[i] = sb1;
                                    s1_o[i] = so1;
                                    w2_b[i] = wb2;
                                    w2_o[i] = wo2;
                                    s2_b[i] = sb2;
                                    s2_o[i] = so2;
                                    slots[i] = *slot;
                                } else {
                                    all_raw = false;
                                    break;
                                }
                            }
                            if all_raw {
                                Some(OverlapMoE::RawHits {
                                    n: hit_blobs.len() as u32,
                                })
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };

                    if let Some(plan) = overlap_plan {
                        let tm = Instant::now();
                        let gst = &mut m.gdp[*gdp_idx];
                        let q_len = h * d;
                        let k_len = h * r * d;
                        let v_len = h * r * v;
                        let b_len = h * r;
                        let dec_len = h;
                        let q_off = 0usize;
                        let k_off = q_len * 4;
                        let v_off = (q_len + k_len) * 4;
                        let b_off = (q_len + k_len + v_len) * 4;
                        let dec_off = (q_len + k_len + v_len + b_len) * 4;
                        let gate_off = (q_len + k_len + v_len + b_len + dec_len) * 4;
                        unsafe {
                            mist_mtl_begin_concurrent();
                            // Wave 1: GDP w_fused || MoE down_proj
                            mist_mtl_enc_bf16_gemv(
                                gw.w_fused.mtl().unwrap().raw(),
                                0,
                                cur,
                                0,
                                m.sc.gdp_fused_out.raw(),
                                0,
                                gw.w_fused.rows as u32,
                                gw.w_fused.cols as u32,
                            );
                            mist_mtl_enc_bf16_gemv(
                                mw.down_proj.mtl().unwrap().raw(),
                                0,
                                shortcut,
                                0,
                                m.sc.latent_in.raw(),
                                0,
                                lat,
                                dim,
                            );
                            mist_mtl_concurrent_barrier();
                            // Wave 2: 3x GDP conv1d || MoE W1
                            mist_mtl_enc_gdp_conv1d(
                                m.sc.gdp_fused_out.raw(),
                                q_off,
                                gst.q_conv.raw(),
                                gw.m_q_conv_t.as_ref().unwrap().raw(),
                                m.sc.gdp_q_conv.raw(),
                                0,
                                q_len as u32,
                                gst.q_head,
                            );
                            mist_mtl_enc_gdp_conv1d(
                                m.sc.gdp_fused_out.raw(),
                                k_off,
                                gst.k_conv.raw(),
                                gw.m_k_conv_t.as_ref().unwrap().raw(),
                                m.sc.gdp_k_conv.raw(),
                                0,
                                k_len as u32,
                                gst.k_head,
                            );
                            mist_mtl_enc_gdp_conv1d(
                                m.sc.gdp_fused_out.raw(),
                                v_off,
                                gst.v_conv.raw(),
                                gw.m_v_conv_t.as_ref().unwrap().raw(),
                                m.sc.gdp_v_conv.raw(),
                                0,
                                v_len as u32,
                                gst.v_head,
                            );
                            gst.q_head = (gst.q_head + 1) % 3;
                            gst.k_head = (gst.k_head + 1) % 3;
                            gst.v_head = (gst.v_head + 1) % 3;
                            match &plan {
                                OverlapMoE::FullLayer { table_off } => {
                                    mist_mtl_enc_mxfp4_gather_indexed_gemv(
                                        m.sc.layer_exp_table.raw(),
                                        *table_off,
                                        m.sc.exp_top_ids.raw(),
                                        m.sc.latent_in.raw(),
                                        m.sc.exp_hidden.raw(),
                                        eh,
                                        lat,
                                        topk_u32,
                                        1,
                                        clamp,
                                    );
                                }
                                OverlapMoE::RawHits { n } => {
                                    mist_mtl_enc_mxfp4_gather_gemv(
                                        w1_b.as_ptr(),
                                        w1_o.as_ptr(),
                                        s1_b.as_ptr(),
                                        s1_o.as_ptr(),
                                        slots.as_ptr(),
                                        *n,
                                        m.sc.latent_in.raw(),
                                        m.sc.exp_hidden.raw(),
                                        eh,
                                        lat,
                                        1,
                                        clamp,
                                    );
                                }
                            }
                            mist_mtl_concurrent_barrier();
                            // Wave 3: GDP recurrent (24 TGs) || MoE W2
                            mist_mtl_enc_gdp_recurrent(
                                gst.ssm.raw(),
                                m.sc.gdp_q_conv.raw(),
                                0,
                                m.sc.gdp_k_conv.raw(),
                                0,
                                m.sc.gdp_v_conv.raw(),
                                0,
                                m.sc.gdp_fused_out.raw(),
                                b_off,
                                m.sc.gdp_fused_out.raw(),
                                dec_off,
                                gw.m_neg_exp_a.as_ref().unwrap().raw(),
                                gw.m_dt_bias.as_ref().unwrap().raw(),
                                m.sc.gdp_fused_out.raw(),
                                gate_off,
                                gw.m_o_norm.as_ref().unwrap().raw(),
                                m.sc.gdp_out.raw(),
                                eps,
                                lower_bnd,
                            );
                            match &plan {
                                OverlapMoE::FullLayer { table_off } => {
                                    mist_mtl_enc_mxfp4_gather_indexed_gemv(
                                        m.sc.layer_exp_table.raw(),
                                        *table_off,
                                        m.sc.exp_top_ids.raw(),
                                        m.sc.exp_hidden.raw(),
                                        m.sc.exp_out.raw(),
                                        lat,
                                        eh,
                                        topk_u32,
                                        0,
                                        0.0,
                                    );
                                }
                                OverlapMoE::RawHits { n } => {
                                    mist_mtl_enc_mxfp4_gather_gemv(
                                        w2_b.as_ptr(),
                                        w2_o.as_ptr(),
                                        s2_b.as_ptr(),
                                        s2_o.as_ptr(),
                                        slots.as_ptr(),
                                        *n,
                                        m.sc.exp_hidden.raw(),
                                        m.sc.exp_out.raw(),
                                        lat,
                                        eh,
                                        0,
                                        0.0,
                                    );
                                }
                            }
                            mist_mtl_concurrent_barrier();
                            // Wave 4: GDP wo || MoE accum
                            mist_mtl_enc_bf16_gemv(
                                gw.wo.mtl().unwrap().raw(),
                                0,
                                m.sc.gdp_out.raw(),
                                0,
                                update,
                                0,
                                gw.wo.rows as u32,
                                gw.wo.cols as u32,
                            );
                            mist_mtl_enc_moe_accum(
                                m.sc.exp_out.raw(),
                                m.sc.exp_weights.raw(),
                                m.sc.latent_acc.raw(),
                                lat,
                                topk_u32,
                            );
                            mist_mtl_end_concurrent();
                        }
                        if let Some(PreRoutedDecode::CpuSplit { hit_blobs, .. }) = pre_routed.take()
                        {
                            for (_, b) in hit_blobs {
                                token_live_blobs.push(b);
                            }
                        }
                        moe_overlapped = true;
                        if let Some(ref mut p) = prof {
                            p.gdp += tm.elapsed();
                        }
                    }
                }
            }

            // Mixer: GDP or DSA on Metal GPU
            if !moe_overlapped {
                match &block.mixer {
                    MixerWeights::Gdp { gdp_idx, w } => {
                        let tm = Instant::now();
                        let gst = &mut m.gdp[*gdp_idx];
                        let q_len = h * d;
                        let k_len = h * r * d;
                        let v_len = h * r * v;
                        let b_len = h * r;
                        let dec_len = h;

                        let q_off = 0usize;
                        let k_off = q_len * 4;
                        let v_off = (q_len + k_len) * 4;
                        let b_off = (q_len + k_len + v_len) * 4;
                        let dec_off = (q_len + k_len + v_len + b_len) * 4;
                        let gate_off = (q_len + k_len + v_len + b_len + dec_len) * 4;

                        unsafe {
                            // 1 single fused 6-way BF16 GEMV dispatch!
                            mist_mtl_enc_bf16_gemv(
                                w.w_fused.mtl().unwrap().raw(),
                                0,
                                cur,
                                0,
                                m.sc.gdp_fused_out.raw(),
                                0,
                                w.w_fused.rows as u32,
                                w.w_fused.cols as u32,
                            );
                            encode_lora_gdp_fused(
                                lora,
                                bi,
                                cur,
                                lora_h.as_ref(),
                                m.sc.gdp_fused_out.raw(),
                                1,
                                dim_us,
                                w.w_fused.rows,
                                0,
                                q_len,
                                q_len + k_len,
                                q_len + k_len + v_len,
                                q_len + k_len + v_len + b_len,
                                q_len + k_len + v_len + b_len + dec_len,
                            );
                            // 3 zero-shift ring-buffer conv1d + SiLU dispatches
                            mist_mtl_enc_gdp_conv1d(
                                m.sc.gdp_fused_out.raw(),
                                q_off,
                                gst.q_conv.raw(),
                                w.m_q_conv_t.as_ref().unwrap().raw(),
                                m.sc.gdp_q_conv.raw(),
                                0,
                                q_len as u32,
                                gst.q_head,
                            );
                            mist_mtl_enc_gdp_conv1d(
                                m.sc.gdp_fused_out.raw(),
                                k_off,
                                gst.k_conv.raw(),
                                w.m_k_conv_t.as_ref().unwrap().raw(),
                                m.sc.gdp_k_conv.raw(),
                                0,
                                k_len as u32,
                                gst.k_head,
                            );
                            mist_mtl_enc_gdp_conv1d(
                                m.sc.gdp_fused_out.raw(),
                                v_off,
                                gst.v_conv.raw(),
                                w.m_v_conv_t.as_ref().unwrap().raw(),
                                m.sc.gdp_v_conv.raw(),
                                0,
                                v_len as u32,
                                gst.v_head,
                            );
                            gst.q_head = (gst.q_head + 1) % 3;
                            gst.k_head = (gst.k_head + 1) % 3;
                            gst.v_head = (gst.v_head + 1) % 3;

                            // 1 single fused register-resident GDP recurrence + L2 norm + gate + RMSNorm dispatch!
                            mist_mtl_enc_gdp_recurrent(
                                gst.ssm.raw(),
                                m.sc.gdp_q_conv.raw(),
                                0,
                                m.sc.gdp_k_conv.raw(),
                                0,
                                m.sc.gdp_v_conv.raw(),
                                0,
                                m.sc.gdp_fused_out.raw(),
                                b_off,
                                m.sc.gdp_fused_out.raw(),
                                dec_off,
                                w.m_neg_exp_a.as_ref().unwrap().raw(),
                                w.m_dt_bias.as_ref().unwrap().raw(),
                                m.sc.gdp_fused_out.raw(),
                                gate_off,
                                w.m_o_norm.as_ref().unwrap().raw(),
                                m.sc.gdp_out.raw(),
                                eps,
                                lower_bnd,
                            );
                            // Output projection wo
                            mist_mtl_enc_bf16_gemv(
                                w.wo.mtl().unwrap().raw(),
                                0,
                                m.sc.gdp_out.raw(),
                                0,
                                update,
                                0,
                                w.wo.rows as u32,
                                w.wo.cols as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::GdpWo,
                                m.sc.gdp_out.raw(),
                                0,
                                lora_h.as_ref(),
                                update,
                                0,
                                1,
                                h * v,
                                dim_us,
                                0,
                            );
                        }
                        if let Some(ref mut p) = prof {
                            p.gdp += tm.elapsed();
                        }
                    }
                    MixerWeights::Dsa { dsa_idx, w } => {
                        let tm = Instant::now();
                        let hd = self.params.head_dim;
                        let id = self.params.dsa.head_dim;
                        let ih = self.params.dsa.n_heads;
                        let ieps = self.params.dsa.norm_eps;
                        let topk = self.params.dsa.topk;
                        let next_n_kv = m.dsa[*dsa_idx].len + 1;
                        if next_n_kv > topk && m.sc.dsa_scores.byte_len() < next_n_kv * 4 {
                            let step = 4096usize;
                            let n_alloc = next_n_kv.div_ceil(step) * step;
                            m.ensure_dsa_scores(n_alloc * 4)?;
                        }
                        let dst = &mut m.dsa[*dsa_idx];
                        dst.ensure_cap_for_write(dst.len + 1, dst.len)?;
                        let pos_idx = dst.len;
                        let (kv_raw, k_off, v_off, ik_raw, ik_off) = dst.write_targets(pos_idx);

                        unsafe {
                            if lora.is_none() {
                                mist_mtl_begin_concurrent();
                            }
                            mist_mtl_enc_bf16_gemv(
                                w.wq.mtl().unwrap().raw(),
                                0,
                                cur,
                                0,
                                m.sc.dsa_q.raw(),
                                0,
                                w.wq.rows as u32,
                                dim,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaWq,
                                cur,
                                0,
                                lora_h.as_ref(),
                                m.sc.dsa_q.raw(),
                                0,
                                1,
                                dim_us,
                                w.wq.rows,
                                0,
                            );
                            mist_mtl_enc_bf16_gemv(
                                w.wk.mtl().unwrap().raw(),
                                0,
                                cur,
                                0,
                                kv_raw,
                                k_off,
                                hd as u32,
                                dim,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaWk,
                                cur,
                                0,
                                lora_h.as_ref(),
                                kv_raw,
                                k_off,
                                1,
                                dim_us,
                                hd,
                                0,
                            );
                            mist_mtl_enc_bf16_gemv(
                                w.wv.mtl().unwrap().raw(),
                                0,
                                cur,
                                0,
                                kv_raw,
                                v_off,
                                hd as u32,
                                dim,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaWv,
                                cur,
                                0,
                                lora_h.as_ref(),
                                kv_raw,
                                v_off,
                                1,
                                dim_us,
                                hd,
                                0,
                            );
                            mist_mtl_enc_bf16_gemv(
                                w.idx_wk.mtl().unwrap().raw(),
                                0,
                                cur,
                                0,
                                m.sc.dsa_idx_k_raw.raw(),
                                0,
                                id as u32,
                                dim,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaIdxWk,
                                cur,
                                0,
                                lora_h.as_ref(),
                                m.sc.dsa_idx_k_raw.raw(),
                                0,
                                1,
                                dim_us,
                                id,
                                0,
                            );
                            if lora.is_none() {
                                mist_mtl_end_concurrent();
                            }
                            mist_mtl_enc_layer_norm(
                                m.sc.dsa_idx_k_raw.raw(),
                                w.m_idx_k_norm_w.as_ref().unwrap().raw(),
                                w.m_idx_k_norm_b.as_ref().unwrap().raw(),
                                ik_raw,
                                ik_off,
                                ieps,
                                id as u32,
                            );
                        }
                        dst.len += 1;
                        let n_kv = dst.len;

                        if n_kv <= topk {
                            unsafe {
                                if n_kv >= 256 {
                                    mist_mtl_enc_dsa_mqa_split(
                                        m.sc.dsa_q.raw(),
                                        dst.kv_page_table_raw(),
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
                                    mist_mtl_enc_dsa_mqa(
                                        m.sc.dsa_q.raw(),
                                        dst.kv_page_table_raw(),
                                        std::ptr::null_mut(),
                                        std::ptr::null_mut(),
                                        m.sc.dsa_attn_out.raw(),
                                        n_kv as u32,
                                        0,
                                    );
                                }
                                mist_mtl_enc_bf16_gemv(
                                    w.wo.mtl().unwrap().raw(),
                                    0,
                                    m.sc.dsa_attn_out.raw(),
                                    0,
                                    update,
                                    0,
                                    dim,
                                    (self.params.n_heads * hd) as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaWo,
                                    m.sc.dsa_attn_out.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    update,
                                    0,
                                    1,
                                    self.params.n_heads * hd,
                                    dim_us,
                                    0,
                                );
                            }
                        } else {
                            // Split-Tiered On-GPU Sparse DSA (deterministic radix Top-K + lossless F32 KV)
                            unsafe {
                                mist_mtl_enc_layer_norm(
                                    cur,
                                    w.m_idx_q_norm_w.as_ref().unwrap().raw(),
                                    w.m_idx_q_norm_b.as_ref().unwrap().raw(),
                                    m.sc.dsa_idx_q_in.raw(),
                                    0,
                                    ieps,
                                    dim,
                                );
                                mist_mtl_enc_bf16_gemv(
                                    w.idx_wq_b.mtl().unwrap().raw(),
                                    0,
                                    m.sc.dsa_idx_q_in.raw(),
                                    0,
                                    m.sc.dsa_idx_q.raw(),
                                    0,
                                    (ih * id) as u32,
                                    dim,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaIdxWqB,
                                    m.sc.dsa_idx_q_in.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    m.sc.dsa_idx_q.raw(),
                                    0,
                                    1,
                                    dim_us,
                                    ih * id,
                                    0,
                                );
                                mist_mtl_enc_bf16_gemv(
                                    w.idx_weights_proj.mtl().unwrap().raw(),
                                    0,
                                    cur,
                                    0,
                                    m.sc.dsa_idx_w.raw(),
                                    0,
                                    ih as u32,
                                    dim,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaIdxWeightsProj,
                                    cur,
                                    0,
                                    lora_h.as_ref(),
                                    m.sc.dsa_idx_w.raw(),
                                    0,
                                    1,
                                    dim_us,
                                    ih,
                                    0,
                                );
                                mist_mtl_enc_dsa_indexer(
                                    m.sc.dsa_idx_q.raw(),
                                    m.sc.dsa_idx_w.raw(),
                                    dst.ik_page_table_raw(),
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
                                    topk as u32,
                                );
                                let cold_kv = if dst.has_spilled() {
                                    mist_mtl_commit_and_wait();
                                    let ptr = dst
                                        .prepare_cold_kv_gather(
                                            &mut m.sc.dsa_sel_idx.as_u32_mut()[..topk],
                                            None,
                                        )?
                                        .unwrap_or(std::ptr::null_mut());
                                    mist_mtl_begin_batch();
                                    ptr
                                } else {
                                    std::ptr::null_mut()
                                };
                                mist_mtl_enc_dsa_mqa_split(
                                    m.sc.dsa_q.raw(),
                                    dst.kv_page_table_raw(),
                                    m.sc.dsa_sel_idx.raw(),
                                    cold_kv,
                                    m.sc.dsa_part_o.raw(),
                                    m.sc.dsa_part_m.raw(),
                                    m.sc.dsa_part_l.raw(),
                                    m.sc.dsa_attn_out.raw(),
                                    topk as u32,
                                    1,
                                    8,
                                );
                                mist_mtl_enc_bf16_gemv(
                                    w.wo.mtl().unwrap().raw(),
                                    0,
                                    m.sc.dsa_attn_out.raw(),
                                    0,
                                    update,
                                    0,
                                    dim,
                                    (self.params.n_heads * hd) as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaWo,
                                    m.sc.dsa_attn_out.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    update,
                                    0,
                                    1,
                                    self.params.n_heads * hd,
                                    dim_us,
                                    0,
                                );
                            }
                        }
                        if let Some(ref mut p) = prof {
                            p.dsa += tm.elapsed();
                        }
                    }
                }
            }

            // Write mixer update to wide residual streams
            unsafe {
                mist_mtl_enc_wide_write(
                    streams,
                    update,
                    block.attn_conn.retain[0],
                    block.attn_conn.retain[1],
                    block.attn_conn.retain[2],
                    block.attn_conn.write[0],
                    block.attn_conn.write[1],
                    block.attn_conn.write[2],
                    dim,
                );
            }

            // FFN: Dense or Shortcut MoE
            match &block.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense {
                    conn, m_norm, w, ..
                } => {
                    let tf = Instant::now();
                    unsafe {
                        mist_mtl_enc_wide_read(
                            streams,
                            m_norm.as_ref().unwrap().raw(),
                            cur,
                            conn.read[0],
                            conn.read[1],
                            conn.read[2],
                            eps,
                            dim,
                        );
                        mist_mtl_enc_bf16_gemv(
                            w.w1.mtl().unwrap().raw(),
                            0,
                            cur,
                            0,
                            m.sc.dense_hidden.raw(),
                            0,
                            w.w1.rows as u32,
                            dim,
                        );
                        encode_lora_block_slot(
                            lora,
                            bi,
                            LoraBlockSlot::DenseW1,
                            cur,
                            0,
                            lora_h.as_ref(),
                            m.sc.dense_hidden.raw(),
                            0,
                            1,
                            dim_us,
                            w.w1.rows,
                            0,
                        );
                        mist_mtl_enc_clamped_sq_relu(
                            m.sc.dense_hidden.raw(),
                            0,
                            w.w1.rows as u32,
                            clamp,
                        );
                        mist_mtl_enc_bf16_gemv(
                            w.w2.mtl().unwrap().raw(),
                            0,
                            m.sc.dense_hidden.raw(),
                            0,
                            update,
                            0,
                            dim,
                            w.w2.cols as u32,
                        );
                        encode_lora_block_slot(
                            lora,
                            bi,
                            LoraBlockSlot::DenseW2,
                            m.sc.dense_hidden.raw(),
                            0,
                            lora_h.as_ref(),
                            update,
                            0,
                            1,
                            w.w2.cols,
                            dim_us,
                            0,
                        );
                        mist_mtl_enc_wide_write(
                            streams,
                            update,
                            conn.retain[0],
                            conn.retain[1],
                            conn.retain[2],
                            conn.write[0],
                            conn.write[1],
                            conn.write[2],
                            dim,
                        );
                    }
                    if let Some(ref mut p) = prof {
                        p.dense_ffn += tf.elapsed();
                    }
                }
                FfnWeights::Moe {
                    conn, m_norm, w, ..
                } => {
                    let lat = self.params.moe.expert_latent_dim as u32;
                    let eh = self.params.moe.expert_hidden_dim as u32;
                    let topk_u32 = self.params.moe.num_experts_per_tok as u32;
                    let tm = Instant::now();
                    if moe_overlapped {
                        unsafe {
                            mist_mtl_enc_wide_read(
                                streams,
                                m_norm.as_ref().unwrap().raw(),
                                cur,
                                conn.read[0],
                                conn.read[1],
                                conn.read[2],
                                eps,
                                dim,
                            );
                            mist_mtl_begin_concurrent();
                            mist_mtl_enc_bf16_gemv(
                                w.shared_w1.mtl().unwrap().raw(),
                                0,
                                cur,
                                0,
                                m.sc.shared_hidden.raw(),
                                0,
                                eh,
                                dim,
                            );
                            mist_mtl_enc_rms_norm(
                                m.sc.latent_acc.raw(),
                                w.m_routed_norm.as_ref().unwrap().raw(),
                                m.sc.latent_norm.raw(),
                                eps,
                                lat,
                            );
                            mist_mtl_concurrent_barrier();
                            mist_mtl_enc_clamped_sq_relu(m.sc.shared_hidden.raw(), 0, eh, clamp);
                            mist_mtl_enc_bf16_gemv(
                                w.up_proj.mtl().unwrap().raw(),
                                0,
                                m.sc.latent_norm.raw(),
                                0,
                                m.sc.routed_out.raw(),
                                0,
                                dim,
                                lat,
                            );
                            mist_mtl_concurrent_barrier();
                            mist_mtl_enc_bf16_gemv(
                                w.shared_w2.mtl().unwrap().raw(),
                                0,
                                m.sc.shared_hidden.raw(),
                                0,
                                m.sc.shared_out.raw(),
                                0,
                                dim,
                                eh,
                            );
                            mist_mtl_end_concurrent();
                            mist_mtl_enc_vec_add(
                                m.sc.shared_out.raw(),
                                m.sc.routed_out.raw(),
                                update,
                                dim,
                            );
                            mist_mtl_enc_wide_write(
                                streams,
                                update,
                                conn.retain[0],
                                conn.retain[1],
                                conn.retain[2],
                                conn.write[0],
                                conn.write[1],
                                conn.write[2],
                                dim,
                            );
                        }
                        if let Some(ref mut p) = prof {
                            p.moe_routed_mxfp4 += tm.elapsed();
                        }
                    } else {
                        unsafe {
                            // FFN post-attention read + latent down-projection + shared expert
                            mist_mtl_enc_wide_read(
                                streams,
                                m_norm.as_ref().unwrap().raw(),
                                cur,
                                conn.read[0],
                                conn.read[1],
                                conn.read[2],
                                eps,
                                dim,
                            );
                            if lora.is_none() {
                                mist_mtl_begin_concurrent();
                            }
                            mist_mtl_enc_bf16_gemv(
                                w.down_proj.mtl().unwrap().raw(),
                                0,
                                shortcut,
                                0,
                                m.sc.latent_in.raw(),
                                0,
                                lat,
                                dim,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeDownProj,
                                shortcut,
                                0,
                                lora_h.as_ref(),
                                m.sc.latent_in.raw(),
                                0,
                                1,
                                dim_us,
                                lat as usize,
                                0,
                            );

                            // Shared expert (runs concurrently with down_proj when LoRA is inactive!)
                            mist_mtl_enc_bf16_gemv(
                                w.shared_w1.mtl().unwrap().raw(),
                                0,
                                cur,
                                0,
                                m.sc.shared_hidden.raw(),
                                0,
                                eh,
                                dim,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeSharedW1,
                                cur,
                                0,
                                lora_h.as_ref(),
                                m.sc.shared_hidden.raw(),
                                0,
                                1,
                                dim_us,
                                eh as usize,
                                0,
                            );
                            if lora.is_none() {
                                mist_mtl_end_concurrent();
                            }
                            mist_mtl_enc_clamped_sq_relu(m.sc.shared_hidden.raw(), 0, eh, clamp);
                            mist_mtl_enc_bf16_gemv(
                                w.shared_w2.mtl().unwrap().raw(),
                                0,
                                m.sc.shared_hidden.raw(),
                                0,
                                m.sc.shared_out.raw(),
                                0,
                                dim,
                                eh,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeSharedW2,
                                m.sc.shared_hidden.raw(),
                                0,
                                lora_h.as_ref(),
                                m.sc.shared_out.raw(),
                                0,
                                1,
                                eh as usize,
                                dim_us,
                                0,
                            );
                        }

                        // Helper: encode a batch of `(slot, Arc<ExpertBlob>)` via single-launch indirect
                        // `mxfp4_gather_gemv_k` (0 encoder switches, 2 dispatches total!), falling back
                        // cleanly to per-expert `encode_metal_gemv` for Pezzulli-3bit tight-RAM mode.
                        let encode_group =
                            |group: &[(u32, std::sync::Arc<crate::weights::ExpertBlob>)]| {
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
                                let mut all_raw = n <= 32;
                                if all_raw {
                                    for (i, (slot, blob)) in group.iter().enumerate() {
                                        if let (
                                            Some((wb1, wo1, sb1, so1)),
                                            Some((wb2, wo2, sb2, so2)),
                                        ) =
                                            (blob.metal_raw_ptrs(true), blob.metal_raw_ptrs(false))
                                        {
                                            w1_b[i] = wb1;
                                            w1_o[i] = wo1;
                                            s1_b[i] = sb1;
                                            s1_o[i] = so1;
                                            w2_b[i] = wb2;
                                            w2_o[i] = wo2;
                                            s2_b[i] = sb2;
                                            s2_o[i] = so2;
                                            slots[i] = *slot;
                                        } else {
                                            all_raw = false;
                                            break;
                                        }
                                    }
                                }
                                if all_raw {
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
                                } else {
                                    unsafe {
                                        mist_mtl_begin_concurrent();
                                    }
                                    for (slot, blob) in group {
                                        let h_off = (*slot as usize) * (eh as usize) * 4;
                                        let ok1 = blob.encode_metal_gemv(
                                            true,
                                            &m.sc.latent_in,
                                            0,
                                            &m.sc.exp_hidden,
                                            h_off,
                                            eh,
                                            lat,
                                            clamp,
                                        );
                                        debug_assert!(ok1);
                                    }
                                    unsafe {
                                        mist_mtl_concurrent_barrier();
                                    }
                                    for (slot, blob) in group {
                                        let h_off = (*slot as usize) * (eh as usize) * 4;
                                        let o_off = (*slot as usize) * (lat as usize) * 4;
                                        let ok2 = blob.encode_metal_gemv(
                                            false,
                                            &m.sc.exp_hidden,
                                            h_off,
                                            &m.sc.exp_out,
                                            o_off,
                                            lat,
                                            eh,
                                            0.0,
                                        );
                                        debug_assert!(ok2);
                                    }
                                    unsafe {
                                        mist_mtl_end_concurrent();
                                    }
                                }
                            };

                        let topk = match pre_routed.unwrap() {
                            PreRoutedDecode::GpuFullLayer => {
                                let table_off = w.moe_idx * self.params.moe.num_experts * 4 * 8;
                                unsafe {
                                    mist_mtl_enc_mxfp4_gather_indexed_gemv(
                                        m.sc.layer_exp_table.raw(),
                                        table_off,
                                        m.sc.exp_top_ids.raw(),
                                        m.sc.latent_in.raw(),
                                        m.sc.exp_hidden.raw(),
                                        eh,
                                        lat,
                                        topk_u32,
                                        1,
                                        clamp,
                                    );
                                    mist_mtl_enc_mxfp4_gather_indexed_gemv(
                                        m.sc.layer_exp_table.raw(),
                                        table_off,
                                        m.sc.exp_top_ids.raw(),
                                        m.sc.exp_hidden.raw(),
                                        m.sc.exp_out.raw(),
                                        lat,
                                        eh,
                                        topk_u32,
                                        0,
                                        0.0,
                                    );
                                }
                                topk_u32
                            }
                            PreRoutedDecode::CpuSplit {
                                topk,
                                hit_blobs,
                                miss_slots,
                                misses,
                            } => {
                                // True GPU+NVMe Overlap: launch ALL cached HIT experts via single-launch
                                // gather BEFORE flushing async so GPU crunches mixer + shared + hits
                                // concurrently with cold NVMe miss preads!
                                encode_group(&hit_blobs);
                                for (_, b) in hit_blobs {
                                    token_live_blobs.push(b);
                                }

                                if !misses.is_empty() {
                                    unsafe {
                                        mist_mtl_flush_async();
                                    }
                                    self.expert_store.prefetch_experts(w.moe_idx, &misses);
                                    let mut miss_blobs = memory::try_vec_with_capacity(
                                        miss_slots.len(),
                                        "MoE verify miss blobs",
                                    )?;
                                    for (slot, eid) in miss_slots {
                                        let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                                        if let Some(blob) = ew.blob() {
                                            miss_blobs.push((slot, std::sync::Arc::clone(blob)));
                                        }
                                    }
                                    encode_group(&miss_blobs);
                                    for (_, b) in miss_blobs {
                                        token_live_blobs.push(b);
                                    }
                                }
                                topk as u32
                            }
                        };

                        unsafe {
                            mist_mtl_enc_moe_accum(
                                m.sc.exp_out.raw(),
                                m.sc.exp_weights.raw(),
                                m.sc.latent_acc.raw(),
                                lat,
                                topk,
                            );
                            mist_mtl_enc_rms_norm(
                                m.sc.latent_acc.raw(),
                                w.m_routed_norm.as_ref().unwrap().raw(),
                                m.sc.latent_norm.raw(),
                                eps,
                                lat,
                            );
                            mist_mtl_enc_bf16_gemv(
                                w.up_proj.mtl().unwrap().raw(),
                                0,
                                m.sc.latent_norm.raw(),
                                0,
                                m.sc.routed_out.raw(),
                                0,
                                dim,
                                lat,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeUpProj,
                                m.sc.latent_norm.raw(),
                                0,
                                lora_h.as_ref(),
                                m.sc.routed_out.raw(),
                                0,
                                1,
                                lat as usize,
                                dim_us,
                                0,
                            );
                            mist_mtl_enc_vec_add(
                                m.sc.shared_out.raw(),
                                m.sc.routed_out.raw(),
                                update,
                                dim,
                            );
                            mist_mtl_enc_wide_write(
                                streams,
                                update,
                                conn.retain[0],
                                conn.retain[1],
                                conn.retain[2],
                                conn.write[0],
                                conn.write[1],
                                conn.write[2],
                                dim,
                            );
                        }

                        if let Some(ref mut p) = prof {
                            p.moe_routed_mxfp4 += tm.elapsed();
                        }
                    }
                }
            }
        }

        state.pos += 1;

        // Final wide-residual readout + Metal FlashSampling LM-Head (ZERO [262144] writeback for greedy!)
        let tl = Instant::now();
        let m = state.metal.as_mut().unwrap();
        let v_size = self.params.vocab_size as u32;
        let Some(sampler) = sampler else {
            if in_batch {
                unsafe {
                    mist_mtl_commit_and_wait();
                }
            }
            drop(token_live_blobs);
            let s_slice = m.sc.streams.as_f32();
            let d_us = self.params.dim;
            let mut pre_h = memory::try_vec(d_us, 0.0f32, "Metal token pre hidden")?;
            let mut post_h = memory::try_vec(d_us, 0.0f32, "Metal token post hidden")?;
            wide_read(
                &s_slice[..self.params.num_streams() * d_us],
                &self.readout_read,
                &self.output_norm,
                eps,
                d_us,
                &mut pre_h,
                &mut post_h,
            );
            if self.mtp_pre_norm {
                state.scratch.last_hidden_pre_norm.copy_from_slice(&pre_h);
            } else {
                state.scratch.last_hidden_pre_norm.copy_from_slice(&post_h);
            }
            return Ok(None);
        };

        unsafe {
            mist_mtl_enc_wide_read(
                m.sc.streams.raw(),
                self.m_output_norm.as_ref().unwrap().raw(),
                m.sc.cur.raw(),
                self.readout_read[0],
                self.readout_read[1],
                self.readout_read[2],
                eps,
                dim,
            );
        }

        let has_lm_lora = lora.is_some_and(LoraAdapter::has_lm_head);
        let tok = if sampler.can_use_fast_greedy_argmax() && !has_lm_lora {
            // Stage 7: Metal FlashSampling Fused Greedy Argmax (4.63 ms, ZERO [262144] logit write!)
            unsafe {
                mist_mtl_enc_flash_lm(
                    self.output.mtl().unwrap().raw(),
                    m.sc.cur.raw(),
                    m.sc.flash_blk_max.raw(),
                    m.sc.flash_blk_idx.raw(),
                    v_size,
                    dim,
                    0.0,
                    0,
                );
                mist_mtl_commit_and_wait();
            }
            let n_tg = v_size.div_ceil(32) as usize;
            let mv = m.sc.flash_blk_max.as_f32();
            let mi = m.sc.flash_blk_idx.as_u32();
            let mut bv = f32::NEG_INFINITY;
            let mut bi = 0u32;
            for g in 0..n_tg {
                if mv[g] > bv {
                    bv = mv[g];
                    bi = mi[g];
                }
            }
            bi
        } else {
            // Exact min_p / top_p / top_k sampling from full GPU BF16 logits (+ optional LM-head LoRA)
            unsafe {
                mist_mtl_enc_bf16_gemv(
                    self.output.mtl().unwrap().raw(),
                    0,
                    m.sc.cur.raw(),
                    0,
                    m.sc.logits.raw(),
                    0,
                    v_size,
                    dim,
                );
                encode_lora_linear(
                    lora.and_then(|l| l.output.as_ref()),
                    m.sc.cur.raw(),
                    0,
                    lora_h.as_ref(),
                    m.sc.logits.raw(),
                    0,
                    1,
                    dim_us,
                    self.params.vocab_size,
                    0,
                );
                mist_mtl_commit_and_wait();
            }
            sampler.sample(&m.sc.logits.as_f32()[..self.params.vocab_size])
        };

        // Safe to drop pinned ExpertBlobs now that the final Metal CB has completed!
        drop(token_live_blobs);
        // Save post-output-norm hidden state for native MTP-3! (Matches Megatron/vLLM MTP contract.)
        if !self.mtp_pre_norm {
            state
                .scratch
                .last_hidden_pre_norm
                .copy_from_slice(&m.sc.cur.as_f32()[..self.params.dim]);
        } else {
            let s_slice = m.sc.streams.as_f32();
            let d_us = self.params.dim;
            for i in 0..d_us {
                state.scratch.last_hidden_pre_norm[i] = self.readout_read[0] * s_slice[i]
                    + self.readout_read[1] * s_slice[d_us + i]
                    + self.readout_read[2] * s_slice[2 * d_us + i];
            }
        }

        if let Some(ref mut p) = prof {
            p.lm_head += tl.elapsed();
        }
        Ok(Some(tok))
    }

    #[cfg(target_os = "macos")]
    pub(super) fn forward_token_metal_logits(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        lora: Option<&LoraAdapter>,
        state: &mut ModelState,
        compute_logits: bool,
        mut prof: Option<&mut ProfileStats>,
    ) -> Result<()> {
        if !compute_logits {
            let _ = self.forward_token_metal(token_id, emb_override, lora, state, None, prof)?;
            return Ok(());
        }
        let _ = self.forward_token_metal(
            token_id,
            emb_override,
            lora,
            state,
            None,
            prof.as_deref_mut(),
        )?;
        let tl = Instant::now();
        let m = state.metal.as_mut().unwrap();
        let dim = self.params.dim as u32;
        let v_size = self.params.vocab_size as u32;
        let lm_lora = lora.and_then(|l| l.output.as_ref());
        let lora_h = match lm_lora {
            Some(lin) if lin.rank > 0 => Some(
                crate::metal::MtlBuf::alloc_cached(lin.rank * 4)
                    .context("MTL logits LoRA scratch")?,
            ),
            _ => None,
        };
        unsafe {
            crate::metal::mist_mtl_begin_batch();
            crate::metal::mist_mtl_enc_wide_read(
                m.sc.streams.raw(),
                self.m_output_norm.as_ref().unwrap().raw(),
                m.sc.cur.raw(),
                self.readout_read[0],
                self.readout_read[1],
                self.readout_read[2],
                self.params.norm_eps,
                dim,
            );
            crate::metal::mist_mtl_enc_bf16_gemv(
                self.output.mtl().unwrap().raw(),
                0,
                m.sc.cur.raw(),
                0,
                m.sc.logits.raw(),
                0,
                v_size,
                dim,
            );
            encode_lora_linear(
                lm_lora,
                m.sc.cur.raw(),
                0,
                lora_h.as_ref(),
                m.sc.logits.raw(),
                0,
                1,
                self.params.dim,
                self.params.vocab_size,
                0,
            );
            crate::metal::mist_mtl_commit_and_wait();
        }
        state
            .scratch
            .logits
            .copy_from_slice(&m.sc.logits.as_f32()[..self.params.vocab_size]);
        if let Some(ref mut p) = prof {
            p.lm_head += tl.elapsed();
        }
        Ok(())
    }
}
