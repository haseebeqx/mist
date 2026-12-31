//! Multi-token Metal GPU verification of speculative drafts (`T = 2..=4`).

use std::time::Instant;

use anyhow::{Context, Result};

use crate::lora::{LoraAdapter, LoraBlockSlot};
use crate::memory;
use crate::state::ModelState;
use crate::weights::ExpertStore;

use super::helpers::*;
use super::{FfnWeights, MixerWeights, NemoChonkModel, VerifyOutput};

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    pub fn verify_draft_batch(
        &self,
        tokens: &[u32],
        state: &mut ModelState,
        greedy: bool,
        out_hidden_pre_norm: &mut Vec<Vec<f32>>,
    ) -> Result<VerifyOutput> {
        self.verify_draft_batch_with_lora(tokens, None, state, greedy, out_hidden_pre_norm)
    }

    pub fn verify_draft_batch_with_lora(
        &self,
        tokens: &[u32],
        lora: Option<&LoraAdapter>,
        state: &mut ModelState,
        greedy: bool,
        out_hidden_pre_norm: &mut Vec<Vec<f32>>,
    ) -> Result<VerifyOutput> {
        #[cfg(target_os = "macos")]
        {
            anyhow::ensure!(
                state.metal.is_some(),
                "Metal GPU state not initialized on ModelState"
            );
            anyhow::ensure!(
                tokens.len() >= 2 && tokens.len() <= crate::state::MetalVerifyScratch::MAX_T,
                "verify_draft_batch expects 2..={} tokens, got {}",
                crate::state::MetalVerifyScratch::MAX_T,
                tokens.len()
            );
            self.forward_verify_metal(tokens, lora, state, greedy, out_hidden_pre_norm)
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (tokens, lora, state, greedy, out_hidden_pre_norm);
            anyhow::bail!("Direct Metal 3/4 inference requires macOS on Apple Silicon")
        }
    }

    #[cfg(target_os = "macos")]
    pub(super) fn forward_verify_metal(
        &self,
        tokens: &[u32],
        lora: Option<&LoraAdapter>,
        state: &mut ModelState,
        greedy: bool,
        out_hidden_pre_norm: &mut Vec<Vec<f32>>,
    ) -> Result<VerifyOutput> {
        use crate::metal::*;
        let t_len = tokens.len();
        debug_assert!((2..=crate::state::MetalVerifyScratch::MAX_T).contains(&t_len));

        let dim = self.params.dim;
        let dim_u32 = dim as u32;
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

        let m = state.metal.as_mut().unwrap();
        m.ensure_verify_buffers(&self.params)?;
        let lora_h = match lora {
            Some(a) if a.max_rank > 0 => Some(
                MtlBuf::alloc_cached(t_len * a.max_rank * 4).context("MTL verify LoRA scratch")?,
            ),
            _ => None,
        };

        // Embed T tokens straight into pre-allocated zero-copy UMA `vsc.streams` [T, 3, dim]!
        {
            let vsc = m.verify.as_mut().unwrap();
            let s_slice = vsc.streams.as_f32_mut();
            let mut emb_tmp = memory::try_vec(dim, 0.0f32, "Metal verify emb")?;
            let emb_lora = lora.and_then(|l| l.tok_embeddings.as_ref());
            for (ti, &tok) in tokens.iter().enumerate() {
                self.tok_embeddings.lookup_f32(tok as usize, &mut emb_tmp)?;
                if let Some(el) = emb_lora {
                    el.add_to_row(tok as usize, &mut emb_tmp);
                }
                for s in 0..n_streams {
                    let off = (ti * n_streams + s) * dim;
                    s_slice[off..off + dim].copy_from_slice(&emb_tmp);
                }
            }
        }

        let mut step_live_blobs = memory::try_vec_with_capacity(64, "Metal verify live blobs")?;
        let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); ne];
        let prof_vf = self.prof_verify;
        let (mut dt_router, mut dt_pf, mut dt_enc, mut dt_lm) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut total_misses = 0usize;
        let mut total_hits = 0usize;

        unsafe {
            mist_mtl_begin_batch();
        }

        for (bi, block) in self.blocks.iter().enumerate() {
            // Stage 3 Exact Pre-Mixer Shortcut Routing:
            // - When ALL 512 experts of this layer are resident in RAM (+ residency set active),
            //   run routing + deterministic GPU bucketing (`moe_verify_bucket_k`) with ZERO CPU sync!
            // - Otherwise, commit router results so NVMe expert reads overlap mixer + shared + hits.
            enum PreRouted {
                GpuFullLayer {
                    total_slots: usize,
                    moe_idx: usize,
                },
                CpuSplit {
                    total_slots: usize,
                    hit_blobs: Vec<(std::sync::Arc<crate::weights::ExpertBlob>, usize, usize)>,
                    miss_active: Vec<(usize, usize, usize)>,
                    misses: Vec<usize>,
                },
            }
            let mut pre_routed: Option<PreRouted> = None;

            if let FfnWeights::Moe { w, .. } = &block.ffn {
                let tr0 = Instant::now();
                let vsc = m.verify.as_mut().unwrap();
                if has_residency_set() && ne <= 512 {
                    if let Some((all_blobs, addrs)) =
                        self.expert_store.snapshot_full_layer_gpu_ptrs(w.moe_idx)
                    {
                        let tbl_base = w.moe_idx * ne * 4;
                        let tbl = vsc.layer_exp_table.as_u64_mut();
                        for (eid, a) in addrs.iter().enumerate() {
                            tbl[tbl_base + eid * 4] = a[0];
                            tbl[tbl_base + eid * 4 + 1] = a[1];
                            tbl[tbl_base + eid * 4 + 2] = a[2];
                            tbl[tbl_base + eid * 4 + 3] = a[3];
                        }
                        unsafe {
                            mist_mtl_enc_wide_read_batch(
                                vsc.streams.raw(),
                                w.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                                vsc.shortcut.raw(),
                                std::ptr::null_mut(),
                                w.shortcut_read[0],
                                w.shortcut_read[1],
                                w.shortcut_read[2],
                                eps,
                                dim_u32,
                                0,
                                t_len as u32,
                            );
                            mist_mtl_enc_bf16_gemm_off(
                                w.gate.mtl().unwrap().raw(),
                                vsc.shortcut.raw(),
                                0,
                                vsc.rlogits.raw(),
                                0,
                                ne as u32,
                                dim_u32,
                                t_len as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeGate,
                                vsc.shortcut.raw(),
                                0,
                                lora_h.as_ref(),
                                vsc.rlogits.raw(),
                                0,
                                t_len,
                                dim,
                                ne,
                                0,
                            );
                            mist_mtl_enc_moe_router_topk_batch(
                                vsc.rlogits.raw(),
                                w.m_router_biases.as_ref().unwrap().raw(),
                                vsc.router_top_ids.raw(),
                                vsc.router_top_wts.raw(),
                                ne as u32,
                                topk_moe as u32,
                                self.params.moe.routed_scale,
                                router_flags,
                                t_len as u32,
                            );
                            mist_mtl_enc_moe_verify_bucket(
                                vsc.router_top_ids.raw(),
                                vsc.router_top_wts.raw(),
                                vsc.slot_tok.raw(),
                                vsc.tok_slots.raw(),
                                vsc.tok_wts.raw(),
                                vsc.verify_entries.raw(),
                                vsc.verify_meta.raw(),
                                t_len as u32,
                                topk_moe as u32,
                                ne as u32,
                            );
                        }
                        step_live_blobs.extend(all_blobs);
                        total_hits += t_len * topk_moe;
                        pre_routed = Some(PreRouted::GpuFullLayer {
                            total_slots: t_len * topk_moe,
                            moe_idx: w.moe_idx,
                        });
                        dt_router += tr0.elapsed().as_secs_f64() * 1000.0;
                    }
                }
                if pre_routed.is_none() {
                    unsafe {
                        mist_mtl_enc_wide_read_batch(
                            vsc.streams.raw(),
                            w.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                            vsc.shortcut.raw(),
                            std::ptr::null_mut(),
                            w.shortcut_read[0],
                            w.shortcut_read[1],
                            w.shortcut_read[2],
                            eps,
                            dim_u32,
                            0,
                            t_len as u32,
                        );
                        mist_mtl_enc_bf16_gemm_off(
                            w.gate.mtl().unwrap().raw(),
                            vsc.shortcut.raw(),
                            0,
                            vsc.rlogits.raw(),
                            0,
                            ne as u32,
                            dim_u32,
                            t_len as u32,
                        );
                        encode_lora_block_slot(
                            lora,
                            bi,
                            LoraBlockSlot::MoeGate,
                            vsc.shortcut.raw(),
                            0,
                            lora_h.as_ref(),
                            vsc.rlogits.raw(),
                            0,
                            t_len,
                            dim,
                            ne,
                            0,
                        );
                        mist_mtl_enc_moe_router_topk_batch(
                            vsc.rlogits.raw(),
                            w.m_router_biases.as_ref().unwrap().raw(),
                            vsc.router_top_ids.raw(),
                            vsc.router_top_wts.raw(),
                            ne as u32,
                            topk_moe as u32,
                            self.params.moe.routed_scale,
                            router_flags,
                            t_len as u32,
                        );
                        mist_mtl_commit_and_wait();
                    }
                    dt_router += tr0.elapsed().as_secs_f64() * 1000.0;
                    // Previous blocks' GPU expert dispatches are now complete — release slabs immediately!
                    step_live_blobs.clear();

                    // Bucket T * topk router choices by expert_id while preserving router-rank `k` order!
                    for b in &mut buckets {
                        b.clear();
                    }
                    {
                        let ids_s = vsc.router_top_ids.as_u32();
                        let wts_s = vsc.router_top_wts.as_f32();
                        for ti in 0..t_len {
                            for k in 0..topk_moe {
                                let eid = ids_s[ti * topk_moe + k] as usize;
                                let wt = wts_s[ti * topk_moe + k];
                                let bucket = &mut buckets[eid];
                                bucket.try_reserve(1).map_err(|e| {
                                    anyhow::anyhow!("failed to reserve MoE bucket entry: {e}")
                                })?;
                                bucket.push((ti, k, wt));
                            }
                        }
                    }

                    let mut hit_active: Vec<(usize, usize, usize)> = Vec::new();
                    let mut miss_active: Vec<(usize, usize, usize)> = Vec::new();
                    let mut misses: Vec<usize> = Vec::new();
                    let mut slot_cursor = 0usize;
                    {
                        let st_u32 = vsc.slot_tok.as_u32_mut();
                        let ts_u32 = vsc.tok_slots.as_u32_mut();
                        let tw_f32 = vsc.tok_wts.as_f32_mut();
                        for (eid, items) in buckets.iter().enumerate() {
                            if items.is_empty() {
                                continue;
                            }
                            let start_slot = slot_cursor;
                            for &(ti, k, wt) in items {
                                st_u32[slot_cursor] = ti as u32;
                                ts_u32[ti * topk_moe + k] = slot_cursor as u32;
                                tw_f32[ti * topk_moe + k] = wt;
                                slot_cursor += 1;
                            }
                            let entry = (eid, start_slot, items.len());
                            if self.expert_store.is_cached(w.moe_idx, eid) {
                                hit_active.push(entry);
                            } else {
                                misses.push(eid);
                                miss_active.push(entry);
                            }
                        }
                    }

                    // Pin all cached hit experts BEFORE launching async GPU work!
                    let mut hit_blobs = memory::try_vec_with_capacity(
                        hit_active.len(),
                        "Metal verify active hit blobs",
                    )?;
                    for &(eid, start_slot, cnt) in &hit_active {
                        let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                        if let Some(blob) = ew.blob() {
                            hit_blobs.push((std::sync::Arc::clone(blob), start_slot, cnt));
                        }
                    }
                    total_hits += hit_active.len();
                    total_misses += misses.len();
                    pre_routed = Some(PreRouted::CpuSplit {
                        total_slots: slot_cursor,
                        hit_blobs,
                        miss_active,
                        misses,
                    });

                    unsafe {
                        mist_mtl_begin_batch();
                    }
                }
            }

            // Read mixer input for all T tokens on GPU
            {
                let vsc = m.verify.as_ref().unwrap();
                unsafe {
                    mist_mtl_enc_wide_read_batch(
                        vsc.streams.raw(),
                        block.m_attn_norm.as_ref().unwrap().raw(),
                        vsc.cur.raw(),
                        std::ptr::null_mut(),
                        block.attn_conn.read[0],
                        block.attn_conn.read[1],
                        block.attn_conn.read[2],
                        eps,
                        dim_u32,
                        0,
                        t_len as u32,
                    );
                }
            }

            // Concurrent Mixer || Shortcut-MoE overlap for zero-CPU-sync `GpuFullLayer` verify!
            // Overlaps batched GDP (`w_fused`, `conv1d_batch`, `gdp_recurrent_batch`, `wo`) with
            // Shortcut-MoE (`down_proj`, `moe_gather`, `mxfp4_gather_indexed_verify` W1 & W2).
            let mut moe_overlapped = false;
            if lora.is_none() {
                if let (
                    Some(PreRouted::GpuFullLayer {
                        total_slots,
                        moe_idx,
                    }),
                    MixerWeights::Gdp { gdp_idx, w: gw },
                    FfnWeights::Moe { w: mw, .. },
                ) = (pre_routed.as_ref(), &block.mixer, &block.ffn)
                {
                    let total_slots = *total_slots;
                    let table_off = *moe_idx * ne * 4 * 8;
                    let vsc = m.verify.as_ref().unwrap();
                    let gst = &mut m.gdp[*gdp_idx];
                    let snap = &m.gdp_snaps.as_ref().unwrap()[*gdp_idx];
                    let q_off = 0u32;
                    let k_off = q_len as u32;
                    let v_off = (q_len + k_len) as u32;
                    let b_off = (q_len + k_len + v_len) as u32;
                    let dec_off = (q_len + k_len + v_len + b_len) as u32;
                    let gate_off = (q_len + k_len + v_len + b_len + dec_len) as u32;

                    unsafe {
                        mist_mtl_begin_concurrent();
                        // Wave 1: GDP w_fused || MoE down_proj
                        mist_mtl_enc_bf16_gemm_off(
                            gw.w_fused.mtl().unwrap().raw(),
                            vsc.cur.raw(),
                            0,
                            vsc.gdp_fused.raw(),
                            0,
                            gdp_fused_rows as u32,
                            dim_u32,
                            t_len as u32,
                        );
                        mist_mtl_enc_bf16_gemm_off(
                            mw.down_proj.mtl().unwrap().raw(),
                            vsc.shortcut.raw(),
                            0,
                            vsc.lat_in.raw(),
                            0,
                            lat as u32,
                            dim_u32,
                            t_len as u32,
                        );
                        mist_mtl_concurrent_barrier();
                        // Wave 2: 3x GDP conv1d_batch || moe_gather (lat_in -> x_pack)
                        mist_mtl_enc_gdp_conv1d_batch(
                            vsc.gdp_fused.raw(),
                            gst.q_conv.raw(),
                            gw.m_q_conv_t.as_ref().unwrap().raw(),
                            vsc.gdp_q_conv.raw(),
                            snap.q_conv.raw(),
                            q_len as u32,
                            gst.q_head,
                            t_len as u32,
                            gdp_fused_rows as u32,
                            q_off,
                            1,
                        );
                        mist_mtl_enc_gdp_conv1d_batch(
                            vsc.gdp_fused.raw(),
                            gst.k_conv.raw(),
                            gw.m_k_conv_t.as_ref().unwrap().raw(),
                            vsc.gdp_k_conv.raw(),
                            snap.k_conv.raw(),
                            k_len as u32,
                            gst.k_head,
                            t_len as u32,
                            gdp_fused_rows as u32,
                            k_off,
                            1,
                        );
                        mist_mtl_enc_gdp_conv1d_batch(
                            vsc.gdp_fused.raw(),
                            gst.v_conv.raw(),
                            gw.m_v_conv_t.as_ref().unwrap().raw(),
                            vsc.gdp_v_conv.raw(),
                            snap.v_conv.raw(),
                            v_len as u32,
                            gst.v_head,
                            t_len as u32,
                            gdp_fused_rows as u32,
                            v_off,
                            1,
                        );
                        gst.q_head = 0;
                        gst.k_head = 0;
                        gst.v_head = 0;
                        mist_mtl_enc_moe_gather(
                            vsc.lat_in.raw(),
                            vsc.slot_tok.raw(),
                            vsc.x_pack.raw(),
                            lat as u32,
                            total_slots as u32,
                        );
                        mist_mtl_concurrent_barrier();
                        // Wave 3: GDP recurrent_batch || MoE W1 (indexed verify)
                        mist_mtl_enc_gdp_recurrent_batch(
                            gst.ssm.raw(),
                            vsc.gdp_q_conv.raw(),
                            vsc.gdp_k_conv.raw(),
                            vsc.gdp_v_conv.raw(),
                            vsc.gdp_fused.raw(),
                            gw.m_neg_exp_a.as_ref().unwrap().raw(),
                            gw.m_dt_bias.as_ref().unwrap().raw(),
                            gw.m_o_norm.as_ref().unwrap().raw(),
                            vsc.gdp_out.raw(),
                            snap.ssm.raw(),
                            t_len as u32,
                            gdp_fused_rows as u32,
                            b_off,
                            dec_off,
                            gate_off,
                            eps,
                            lower_bnd,
                            1,
                        );
                        mist_mtl_enc_mxfp4_gather_indexed_verify(
                            vsc.layer_exp_table.raw(),
                            table_off,
                            vsc.verify_entries.raw(),
                            vsc.verify_meta.raw(),
                            vsc.x_pack.raw(),
                            vsc.hid_pack.raw(),
                            eh as u32,
                            lat as u32,
                            total_slots as u32,
                            1,
                            clamp,
                        );
                        mist_mtl_concurrent_barrier();
                        // Wave 4: GDP wo || MoE W2 (indexed verify)
                        mist_mtl_enc_bf16_gemm_off(
                            gw.wo.mtl().unwrap().raw(),
                            vsc.gdp_out.raw(),
                            0,
                            vsc.update.raw(),
                            0,
                            dim_u32,
                            (h * v) as u32,
                            t_len as u32,
                        );
                        mist_mtl_enc_mxfp4_gather_indexed_verify(
                            vsc.layer_exp_table.raw(),
                            table_off,
                            vsc.verify_entries.raw(),
                            vsc.verify_meta.raw(),
                            vsc.hid_pack.raw(),
                            vsc.out_pack.raw(),
                            lat as u32,
                            eh as u32,
                            total_slots as u32,
                            0,
                            0.0,
                        );
                        mist_mtl_end_concurrent();
                    }
                    moe_overlapped = true;
                }
            }

            // Mixer: 100% GPU-Resident Batched GDP (with in-flight GPU snapshots!) OR Batched DSA!
            if !moe_overlapped {
                match &block.mixer {
                    MixerWeights::Gdp { gdp_idx, w } => {
                        let vsc = m.verify.as_ref().unwrap();
                        let gst = &mut m.gdp[*gdp_idx];
                        let snap = &m.gdp_snaps.as_ref().unwrap()[*gdp_idx];
                        let q_off = 0u32;
                        let k_off = q_len as u32;
                        let v_off = (q_len + k_len) as u32;
                        let b_off = (q_len + k_len + v_len) as u32;
                        let dec_off = (q_len + k_len + v_len + b_len) as u32;
                        let gate_off = (q_len + k_len + v_len + b_len + dec_len) as u32;

                        unsafe {
                            mist_mtl_enc_bf16_gemm_off(
                                w.w_fused.mtl().unwrap().raw(),
                                vsc.cur.raw(),
                                0,
                                vsc.gdp_fused.raw(),
                                0,
                                gdp_fused_rows as u32,
                                dim_u32,
                                t_len as u32,
                            );
                            encode_lora_gdp_fused(
                                lora,
                                bi,
                                vsc.cur.raw(),
                                lora_h.as_ref(),
                                vsc.gdp_fused.raw(),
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
                            mist_mtl_enc_gdp_conv1d_batch(
                                vsc.gdp_fused.raw(),
                                gst.q_conv.raw(),
                                w.m_q_conv_t.as_ref().unwrap().raw(),
                                vsc.gdp_q_conv.raw(),
                                snap.q_conv.raw(),
                                q_len as u32,
                                gst.q_head,
                                t_len as u32,
                                gdp_fused_rows as u32,
                                q_off,
                                1,
                            );
                            mist_mtl_enc_gdp_conv1d_batch(
                                vsc.gdp_fused.raw(),
                                gst.k_conv.raw(),
                                w.m_k_conv_t.as_ref().unwrap().raw(),
                                vsc.gdp_k_conv.raw(),
                                snap.k_conv.raw(),
                                k_len as u32,
                                gst.k_head,
                                t_len as u32,
                                gdp_fused_rows as u32,
                                k_off,
                                1,
                            );
                            mist_mtl_enc_gdp_conv1d_batch(
                                vsc.gdp_fused.raw(),
                                gst.v_conv.raw(),
                                w.m_v_conv_t.as_ref().unwrap().raw(),
                                vsc.gdp_v_conv.raw(),
                                snap.v_conv.raw(),
                                v_len as u32,
                                gst.v_head,
                                t_len as u32,
                                gdp_fused_rows as u32,
                                v_off,
                                1,
                            );
                            // `gdp_conv1d_batch_k` normalizes ring & snapshots to head=0!
                            gst.q_head = 0;
                            gst.k_head = 0;
                            gst.v_head = 0;

                            mist_mtl_enc_gdp_recurrent_batch(
                                gst.ssm.raw(),
                                vsc.gdp_q_conv.raw(),
                                vsc.gdp_k_conv.raw(),
                                vsc.gdp_v_conv.raw(),
                                vsc.gdp_fused.raw(),
                                w.m_neg_exp_a.as_ref().unwrap().raw(),
                                w.m_dt_bias.as_ref().unwrap().raw(),
                                w.m_o_norm.as_ref().unwrap().raw(),
                                vsc.gdp_out.raw(),
                                snap.ssm.raw(),
                                t_len as u32,
                                gdp_fused_rows as u32,
                                b_off,
                                dec_off,
                                gate_off,
                                eps,
                                lower_bnd,
                                1,
                            );
                            mist_mtl_enc_bf16_gemm_off(
                                w.wo.mtl().unwrap().raw(),
                                vsc.gdp_out.raw(),
                                0,
                                vsc.update.raw(),
                                0,
                                dim_u32,
                                (h * v) as u32,
                                t_len as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::GdpWo,
                                vsc.gdp_out.raw(),
                                0,
                                lora_h.as_ref(),
                                vsc.update.raw(),
                                0,
                                t_len,
                                h * v,
                                dim,
                                0,
                            );
                        }
                    }
                    MixerWeights::Dsa { dsa_idx, w } => {
                        let dst = &mut m.dsa[*dsa_idx];
                        let base_pos = dst.len;
                        dst.ensure_cap_for_write(base_pos + t_len, base_pos)?;
                        let vsc = m.verify.as_ref().unwrap();
                        unsafe {
                            if lora.is_none() {
                                mist_mtl_begin_concurrent();
                            }
                            mist_mtl_enc_bf16_gemm_off(
                                w.wq.mtl().unwrap().raw(),
                                vsc.cur.raw(),
                                0,
                                vsc.dsa_q.raw(),
                                0,
                                (nh * hd) as u32,
                                dim_u32,
                                t_len as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaWq,
                                vsc.cur.raw(),
                                0,
                                lora_h.as_ref(),
                                vsc.dsa_q.raw(),
                                0,
                                t_len,
                                dim,
                                nh * hd,
                                0,
                            );
                            mist_mtl_enc_bf16_gemm_off(
                                w.idx_wk.mtl().unwrap().raw(),
                                vsc.cur.raw(),
                                0,
                                vsc.dsa_ik_raw.raw(),
                                0,
                                id as u32,
                                dim_u32,
                                t_len as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::DsaIdxWk,
                                vsc.cur.raw(),
                                0,
                                lora_h.as_ref(),
                                vsc.dsa_ik_raw.raw(),
                                0,
                                t_len,
                                dim,
                                id,
                                0,
                            );
                            let mut done = 0usize;
                            while done < t_len {
                                let pos = base_pos + done;
                                let sub = (t_len - done).min(
                                    crate::state::MetalDsaState::PAGE_TOKENS
                                        - (pos & crate::state::MetalDsaState::PAGE_MASK),
                                );
                                let (kv_raw, k_off, v_off, _, _) = dst.write_targets(pos);
                                mist_mtl_enc_bf16_gemm_off(
                                    w.wk.mtl().unwrap().raw(),
                                    vsc.cur.raw(),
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
                                    vsc.cur.raw(),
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
                                    vsc.cur.raw(),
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
                                    vsc.cur.raw(),
                                    done * dim * 4,
                                    lora_h.as_ref(),
                                    kv_raw,
                                    v_off,
                                    sub,
                                    dim,
                                    hd,
                                    0,
                                );
                                done += sub;
                            }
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
                                let (_, _, _, ik_raw, ik_off) = dst.write_targets(pos);
                                mist_mtl_enc_layer_norm_batch(
                                    vsc.dsa_ik_raw.raw(),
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
                        dst.len += t_len;

                        if base_pos + t_len <= topk_dsa {
                            unsafe {
                                if base_pos + 1 >= 256 {
                                    // Fixed n_splits=8 matches single-token metal_decode bit-for-bit!
                                    mist_mtl_enc_dsa_mqa_split_batch(
                                        vsc.dsa_q.raw(),
                                        dst.kv_page_table_raw(),
                                        std::ptr::null_mut(),
                                        std::ptr::null_mut(),
                                        vsc.dsa_part_o.raw(),
                                        vsc.dsa_part_m.raw(),
                                        vsc.dsa_part_l.raw(),
                                        vsc.dsa_attn.raw(),
                                        t_len as u32,
                                        base_pos as u32,
                                        topk_dsa as u32,
                                        8,
                                    );
                                } else if base_pos + t_len < 256 {
                                    mist_mtl_enc_dsa_mqa_batch(
                                        vsc.dsa_q.raw(),
                                        dst.kv_page_table_raw(),
                                        std::ptr::null_mut(),
                                        std::ptr::null_mut(),
                                        vsc.dsa_attn.raw(),
                                        t_len as u32,
                                        base_pos as u32,
                                        topk_dsa as u32,
                                    );
                                } else {
                                    // Rare straddle across n_kv=256: dispatch per-token to match decode bit-for-bit!
                                    for ti in 0..t_len {
                                        let n_kv = base_pos + ti + 1;
                                        if n_kv >= 256 {
                                            mist_mtl_enc_dsa_mqa_split_off(
                                                vsc.dsa_q.raw(),
                                                ti * nh * hd * 4,
                                                dst.kv_page_table_raw(),
                                                std::ptr::null_mut(),
                                                0,
                                                std::ptr::null_mut(),
                                                vsc.dsa_part_o.raw(),
                                                0,
                                                vsc.dsa_part_m.raw(),
                                                0,
                                                vsc.dsa_part_l.raw(),
                                                0,
                                                vsc.dsa_attn.raw(),
                                                ti * nh * hd * 4,
                                                n_kv as u32,
                                                0,
                                                8,
                                            );
                                        } else {
                                            mist_mtl_enc_dsa_mqa_off(
                                                vsc.dsa_q.raw(),
                                                ti * nh * hd * 4,
                                                dst.kv_page_table_raw(),
                                                std::ptr::null_mut(),
                                                0,
                                                std::ptr::null_mut(),
                                                vsc.dsa_attn.raw(),
                                                ti * nh * hd * 4,
                                                n_kv as u32,
                                                0,
                                            );
                                        }
                                    }
                                }
                                mist_mtl_enc_bf16_gemm_off(
                                    w.wo.mtl().unwrap().raw(),
                                    vsc.dsa_attn.raw(),
                                    0,
                                    vsc.update.raw(),
                                    0,
                                    dim_u32,
                                    (nh * hd) as u32,
                                    t_len as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaWo,
                                    vsc.dsa_attn.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    vsc.update.raw(),
                                    0,
                                    t_len,
                                    nh * hd,
                                    dim,
                                    0,
                                );
                            }
                        } else {
                            let max_n_kv = base_pos + t_len;
                            {
                                let need_bytes = t_len * max_n_kv * 4;
                                let cur_bytes =
                                    m.verify.as_ref().map_or(0, |v| v.dsa_scores_b.byte_len());
                                if cur_bytes < need_bytes {
                                    let step_sz = 4096usize;
                                    let alloc_n = max_n_kv.div_ceil(step_sz) * step_sz;
                                    m.ensure_verify_dsa_scores(t_len * alloc_n * 4)?;
                                }
                            }
                            let vsc = m.verify.as_mut().unwrap();
                            let dst = &mut m.dsa[*dsa_idx];
                            unsafe {
                                mist_mtl_enc_layer_norm_batch(
                                    vsc.cur.raw(),
                                    0,
                                    w.m_idx_q_norm_w.as_ref().unwrap().raw(),
                                    w.m_idx_q_norm_b.as_ref().unwrap().raw(),
                                    vsc.dsa_iq_in.raw(),
                                    0,
                                    ieps,
                                    dim_u32,
                                    t_len as u32,
                                );
                                mist_mtl_enc_bf16_gemm_off(
                                    w.idx_wq_b.mtl().unwrap().raw(),
                                    vsc.dsa_iq_in.raw(),
                                    0,
                                    vsc.dsa_iq.raw(),
                                    0,
                                    (ih * id) as u32,
                                    dim_u32,
                                    t_len as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaIdxWqB,
                                    vsc.dsa_iq_in.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    vsc.dsa_iq.raw(),
                                    0,
                                    t_len,
                                    dim,
                                    ih * id,
                                    0,
                                );
                                mist_mtl_enc_bf16_gemm_off(
                                    w.idx_weights_proj.mtl().unwrap().raw(),
                                    vsc.cur.raw(),
                                    0,
                                    vsc.dsa_iw.raw(),
                                    0,
                                    ih as u32,
                                    dim_u32,
                                    t_len as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaIdxWeightsProj,
                                    vsc.cur.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    vsc.dsa_iw.raw(),
                                    0,
                                    t_len,
                                    dim,
                                    ih,
                                    0,
                                );
                                mist_mtl_enc_dsa_indexer_batch(
                                    vsc.dsa_iq.raw(),
                                    vsc.dsa_iw.raw(),
                                    dst.ik_page_table_raw(),
                                    vsc.dsa_scores_b.raw(),
                                    t_len as u32,
                                    base_pos as u32,
                                    max_n_kv as u32,
                                );
                                // Deterministic zero-atomic 3-pass radix Top-K:
                                // At large contexts (N >= 4K) with small T <= 4, use multi-TG batched
                                // radix Top-K across all GPU cores instead of 4 single-TG workers!
                                if max_n_kv >= 4096 {
                                    mist_mtl_enc_dsa_topk_multi_batch(
                                        vsc.dsa_scores_b.raw(),
                                        vsc.dsa_topk_scratch_b.raw(),
                                        vsc.dsa_sel.raw(),
                                        0,
                                        t_len as u32,
                                        base_pos as u32,
                                        max_n_kv as u32,
                                        topk_dsa as u32,
                                    );
                                } else {
                                    mist_mtl_enc_dsa_topk_batch_tg(
                                        vsc.dsa_scores_b.raw(),
                                        vsc.dsa_sel.raw(),
                                        0,
                                        t_len as u32,
                                        base_pos as u32,
                                        max_n_kv as u32,
                                        topk_dsa as u32,
                                    );
                                }
                                let cold_kv = if dst.has_spilled() {
                                    mist_mtl_commit_and_wait();
                                    let ptr = dst
                                        .prepare_cold_kv_gather(
                                            &mut vsc.dsa_sel.as_u32_mut()[..t_len * topk_dsa],
                                            Some((base_pos, topk_dsa, t_len)),
                                        )?
                                        .unwrap_or(std::ptr::null_mut());
                                    mist_mtl_begin_batch();
                                    ptr
                                } else {
                                    std::ptr::null_mut()
                                };
                                // Fixed n_splits=8 matches single-token metal_decode bit-for-bit!
                                if base_pos + 1 >= 256 {
                                    mist_mtl_enc_dsa_mqa_split_batch(
                                        vsc.dsa_q.raw(),
                                        dst.kv_page_table_raw(),
                                        vsc.dsa_sel.raw(),
                                        cold_kv,
                                        vsc.dsa_part_o.raw(),
                                        vsc.dsa_part_m.raw(),
                                        vsc.dsa_part_l.raw(),
                                        vsc.dsa_attn.raw(),
                                        t_len as u32,
                                        base_pos as u32,
                                        topk_dsa as u32,
                                        8,
                                    );
                                } else {
                                    for ti in 0..t_len {
                                        let n_kv = base_pos + ti + 1;
                                        let use_sel = u32::from(n_kv > topk_dsa);
                                        let n_act = if n_kv > topk_dsa { topk_dsa } else { n_kv };
                                        if n_act >= 256 || use_sel != 0 {
                                            mist_mtl_enc_dsa_mqa_split_off(
                                                vsc.dsa_q.raw(),
                                                ti * nh * hd * 4,
                                                dst.kv_page_table_raw(),
                                                vsc.dsa_sel.raw(),
                                                ti * topk_dsa * 4,
                                                cold_kv,
                                                vsc.dsa_part_o.raw(),
                                                0,
                                                vsc.dsa_part_m.raw(),
                                                0,
                                                vsc.dsa_part_l.raw(),
                                                0,
                                                vsc.dsa_attn.raw(),
                                                ti * nh * hd * 4,
                                                n_act as u32,
                                                use_sel,
                                                8,
                                            );
                                        } else {
                                            mist_mtl_enc_dsa_mqa_off(
                                                vsc.dsa_q.raw(),
                                                ti * nh * hd * 4,
                                                dst.kv_page_table_raw(),
                                                std::ptr::null_mut(),
                                                0,
                                                std::ptr::null_mut(),
                                                vsc.dsa_attn.raw(),
                                                ti * nh * hd * 4,
                                                n_act as u32,
                                                0,
                                            );
                                        }
                                    }
                                }
                                mist_mtl_enc_bf16_gemm_off(
                                    w.wo.mtl().unwrap().raw(),
                                    vsc.dsa_attn.raw(),
                                    0,
                                    vsc.update.raw(),
                                    0,
                                    dim_u32,
                                    (nh * hd) as u32,
                                    t_len as u32,
                                );
                                encode_lora_block_slot(
                                    lora,
                                    bi,
                                    LoraBlockSlot::DsaWo,
                                    vsc.dsa_attn.raw(),
                                    0,
                                    lora_h.as_ref(),
                                    vsc.update.raw(),
                                    0,
                                    t_len,
                                    nh * hd,
                                    dim,
                                    0,
                                );
                            }
                        }
                    }
                }
            }

            // Write mixer update to wide residual streams on GPU
            {
                let vsc = m.verify.as_ref().unwrap();
                unsafe {
                    mist_mtl_enc_wide_write_batch(
                        vsc.streams.raw(),
                        vsc.update.raw(),
                        block.attn_conn.retain[0],
                        block.attn_conn.retain[1],
                        block.attn_conn.retain[2],
                        block.attn_conn.write[0],
                        block.attn_conn.write[1],
                        block.attn_conn.write[2],
                        dim_u32,
                        t_len as u32,
                    );
                }
            }

            // FFN: 100% GPU Dense or Pre-Routed Concurrent Metal MXFP4 Shortcut MoE!
            match &block.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense {
                    conn, m_norm, w, ..
                } => {
                    let vsc = m.verify.as_ref().unwrap();
                    unsafe {
                        mist_mtl_enc_wide_read_batch(
                            vsc.streams.raw(),
                            m_norm.as_ref().unwrap().raw(),
                            vsc.cur.raw(),
                            std::ptr::null_mut(),
                            conn.read[0],
                            conn.read[1],
                            conn.read[2],
                            eps,
                            dim_u32,
                            0,
                            t_len as u32,
                        );
                        mist_mtl_enc_bf16_gemm_off(
                            w.w1.mtl().unwrap().raw(),
                            vsc.cur.raw(),
                            0,
                            vsc.dense_h.raw(),
                            0,
                            w.w1.rows as u32,
                            dim_u32,
                            t_len as u32,
                        );
                        encode_lora_block_slot(
                            lora,
                            bi,
                            LoraBlockSlot::DenseW1,
                            vsc.cur.raw(),
                            0,
                            lora_h.as_ref(),
                            vsc.dense_h.raw(),
                            0,
                            t_len,
                            dim,
                            w.w1.rows,
                            0,
                        );
                        mist_mtl_enc_clamped_sq_relu(
                            vsc.dense_h.raw(),
                            0,
                            (t_len * w.w1.rows) as u32,
                            clamp,
                        );
                        mist_mtl_enc_bf16_gemm_off(
                            w.w2.mtl().unwrap().raw(),
                            vsc.dense_h.raw(),
                            0,
                            vsc.update.raw(),
                            0,
                            dim_u32,
                            w.w2.cols as u32,
                            t_len as u32,
                        );
                        encode_lora_block_slot(
                            lora,
                            bi,
                            LoraBlockSlot::DenseW2,
                            vsc.dense_h.raw(),
                            0,
                            lora_h.as_ref(),
                            vsc.update.raw(),
                            0,
                            t_len,
                            w.w2.cols,
                            dim,
                            0,
                        );
                        mist_mtl_enc_wide_write_batch(
                            vsc.streams.raw(),
                            vsc.update.raw(),
                            conn.retain[0],
                            conn.retain[1],
                            conn.retain[2],
                            conn.write[0],
                            conn.write[1],
                            conn.write[2],
                            dim_u32,
                            t_len as u32,
                        );
                    }
                }
                FfnWeights::Moe {
                    conn, m_norm, w, ..
                } => {
                    if moe_overlapped {
                        let vsc = m.verify.as_ref().unwrap();
                        unsafe {
                            mist_mtl_enc_wide_read_batch(
                                vsc.streams.raw(),
                                m_norm.as_ref().unwrap().raw(),
                                vsc.cur.raw(),
                                std::ptr::null_mut(),
                                conn.read[0],
                                conn.read[1],
                                conn.read[2],
                                eps,
                                dim_u32,
                                0,
                                t_len as u32,
                            );
                            mist_mtl_begin_concurrent();
                            mist_mtl_enc_bf16_gemm_off(
                                w.shared_w1.mtl().unwrap().raw(),
                                vsc.cur.raw(),
                                0,
                                vsc.sh_h.raw(),
                                0,
                                eh as u32,
                                dim_u32,
                                t_len as u32,
                            );
                            mist_mtl_enc_moe_gather_accum_topk(
                                vsc.out_pack.raw(),
                                vsc.tok_slots.raw(),
                                vsc.tok_wts.raw(),
                                vsc.lat_acc.raw(),
                                lat as u32,
                                topk_moe as u32,
                                t_len as u32,
                            );
                            mist_mtl_concurrent_barrier();
                            mist_mtl_enc_clamped_sq_relu(
                                vsc.sh_h.raw(),
                                0,
                                (t_len * eh) as u32,
                                clamp,
                            );
                            mist_mtl_enc_rms_norm_batch(
                                vsc.lat_acc.raw(),
                                w.m_routed_norm.as_ref().unwrap().raw(),
                                vsc.lat_norm.raw(),
                                eps,
                                lat as u32,
                                t_len as u32,
                            );
                            mist_mtl_concurrent_barrier();
                            mist_mtl_enc_bf16_gemm_off(
                                w.shared_w2.mtl().unwrap().raw(),
                                vsc.sh_h.raw(),
                                0,
                                vsc.sh_out.raw(),
                                0,
                                dim_u32,
                                eh as u32,
                                t_len as u32,
                            );
                            mist_mtl_enc_bf16_gemm_off(
                                w.up_proj.mtl().unwrap().raw(),
                                vsc.lat_norm.raw(),
                                0,
                                vsc.routed_out.raw(),
                                0,
                                dim_u32,
                                lat as u32,
                                t_len as u32,
                            );
                            mist_mtl_end_concurrent();
                            mist_mtl_enc_vec_add(
                                vsc.sh_out.raw(),
                                vsc.routed_out.raw(),
                                vsc.update.raw(),
                                (t_len * dim) as u32,
                            );
                            mist_mtl_enc_wide_write_batch(
                                vsc.streams.raw(),
                                vsc.update.raw(),
                                conn.retain[0],
                                conn.retain[1],
                                conn.retain[2],
                                conn.write[0],
                                conn.write[1],
                                conn.write[2],
                                dim_u32,
                                t_len as u32,
                            );
                        }
                    } else {
                        let pr = pre_routed.unwrap();
                        let total_slots = match &pr {
                            PreRouted::GpuFullLayer { total_slots, .. } => *total_slots,
                            PreRouted::CpuSplit { total_slots, .. } => *total_slots,
                        };
                        let vsc = m.verify.as_ref().unwrap();
                        unsafe {
                            mist_mtl_enc_wide_read_batch(
                                vsc.streams.raw(),
                                m_norm.as_ref().unwrap().raw(),
                                vsc.cur.raw(),
                                std::ptr::null_mut(),
                                conn.read[0],
                                conn.read[1],
                                conn.read[2],
                                eps,
                                dim_u32,
                                0,
                                t_len as u32,
                            );
                            if lora.is_none() {
                                mist_mtl_begin_concurrent();
                            }
                            mist_mtl_enc_bf16_gemm_off(
                                w.down_proj.mtl().unwrap().raw(),
                                vsc.shortcut.raw(),
                                0,
                                vsc.lat_in.raw(),
                                0,
                                lat as u32,
                                dim_u32,
                                t_len as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeDownProj,
                                vsc.shortcut.raw(),
                                0,
                                lora_h.as_ref(),
                                vsc.lat_in.raw(),
                                0,
                                t_len,
                                dim,
                                lat,
                                0,
                            );
                            mist_mtl_enc_bf16_gemm_off(
                                w.shared_w1.mtl().unwrap().raw(),
                                vsc.cur.raw(),
                                0,
                                vsc.sh_h.raw(),
                                0,
                                eh as u32,
                                dim_u32,
                                t_len as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeSharedW1,
                                vsc.cur.raw(),
                                0,
                                lora_h.as_ref(),
                                vsc.sh_h.raw(),
                                0,
                                t_len,
                                dim,
                                eh,
                                0,
                            );
                            if lora.is_none() {
                                mist_mtl_end_concurrent();
                            }
                            mist_mtl_enc_moe_gather(
                                vsc.lat_in.raw(),
                                vsc.slot_tok.raw(),
                                vsc.x_pack.raw(),
                                lat as u32,
                                total_slots as u32,
                            );
                            mist_mtl_enc_clamped_sq_relu(
                                vsc.sh_h.raw(),
                                0,
                                (t_len * eh) as u32,
                                clamp,
                            );
                            mist_mtl_enc_bf16_gemm_off(
                                w.shared_w2.mtl().unwrap().raw(),
                                vsc.sh_h.raw(),
                                0,
                                vsc.sh_out.raw(),
                                0,
                                dim_u32,
                                eh as u32,
                                t_len as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeSharedW2,
                                vsc.sh_h.raw(),
                                0,
                                lora_h.as_ref(),
                                vsc.sh_out.raw(),
                                0,
                                t_len,
                                eh,
                                dim,
                                0,
                            );
                        }

                        match pr {
                            PreRouted::GpuFullLayer {
                                total_slots,
                                moe_idx,
                            } => {
                                let table_off = moe_idx * ne * 4 * 8;
                                let vsc = m.verify.as_ref().unwrap();
                                unsafe {
                                    mist_mtl_enc_mxfp4_gather_indexed_verify(
                                        vsc.layer_exp_table.raw(),
                                        table_off,
                                        vsc.verify_entries.raw(),
                                        vsc.verify_meta.raw(),
                                        vsc.x_pack.raw(),
                                        vsc.hid_pack.raw(),
                                        eh as u32,
                                        lat as u32,
                                        total_slots as u32,
                                        1,
                                        clamp,
                                    );
                                    mist_mtl_enc_mxfp4_gather_indexed_verify(
                                        vsc.layer_exp_table.raw(),
                                        table_off,
                                        vsc.verify_entries.raw(),
                                        vsc.verify_meta.raw(),
                                        vsc.hid_pack.raw(),
                                        vsc.out_pack.raw(),
                                        lat as u32,
                                        eh as u32,
                                        total_slots as u32,
                                        0,
                                        0.0,
                                    );
                                }
                            }
                            PreRouted::CpuSplit {
                                hit_blobs,
                                miss_active,
                                misses,
                                ..
                            } => {
                                let vsc = m.verify.as_ref().unwrap();
                                unsafe {
                                    // Helper: split `cnt == 1` (~80% of verify experts -> 8-row/TG 2-row-shared
                                    // `mxfp4_gather_gemv_k`!) vs `cnt >= 2` (2-row-shared `mxfp4_gather_gemm_batch_k`)
                                    // and overlap W1 / W2 concurrently when both groups are non-empty!
                                    let encode_verify_group =
                                        |vsc_ref: &crate::state::MetalVerifyScratch,
                                         group: &[(
                                            std::sync::Arc<crate::weights::ExpertBlob>,
                                            usize,
                                            usize,
                                        )]| {
                                            if group.is_empty() {
                                                return;
                                            }
                                            let mut g1_w1b = [std::ptr::null_mut(); 64];
                                            let mut g1_w1o = [0u32; 64];
                                            let mut g1_s1b = [std::ptr::null_mut(); 64];
                                            let mut g1_s1o = [0u32; 64];
                                            let mut g1_w2b = [std::ptr::null_mut(); 64];
                                            let mut g1_w2o = [0u32; 64];
                                            let mut g1_s2b = [std::ptr::null_mut(); 64];
                                            let mut g1_s2o = [0u32; 64];
                                            let mut g1_sl = [0u32; 64];
                                            let mut n1 = 0usize;

                                            let mut gb_w1b = [std::ptr::null_mut(); 64];
                                            let mut gb_w1o = [0u32; 64];
                                            let mut gb_s1b = [std::ptr::null_mut(); 64];
                                            let mut gb_s1o = [0u32; 64];
                                            let mut gb_w2b = [std::ptr::null_mut(); 64];
                                            let mut gb_w2o = [0u32; 64];
                                            let mut gb_s2b = [std::ptr::null_mut(); 64];
                                            let mut gb_s2o = [0u32; 64];
                                            let mut gb_st = [0u32; 64];
                                            let mut gb_cn = [0u32; 64];
                                            let mut nb = 0usize;

                                            let mut all_raw = group.len() <= 64;
                                            if all_raw {
                                                for (blob, start_slot, cnt) in group.iter() {
                                                    if *cnt <= 4 {
                                                        if let (
                                                            Some((wb1, wo1, sb1, so1)),
                                                            Some((wb2, wo2, sb2, so2)),
                                                        ) = (
                                                            blob.metal_raw_ptrs(true),
                                                            blob.metal_raw_ptrs(false),
                                                        ) {
                                                            if *cnt == 1 {
                                                                g1_w1b[n1] = wb1;
                                                                g1_w1o[n1] = wo1;
                                                                g1_s1b[n1] = sb1;
                                                                g1_s1o[n1] = so1;
                                                                g1_w2b[n1] = wb2;
                                                                g1_w2o[n1] = wo2;
                                                                g1_s2b[n1] = sb2;
                                                                g1_s2o[n1] = so2;
                                                                g1_sl[n1] = *start_slot as u32;
                                                                n1 += 1;
                                                            } else {
                                                                gb_w1b[nb] = wb1;
                                                                gb_w1o[nb] = wo1;
                                                                gb_s1b[nb] = sb1;
                                                                gb_s1o[nb] = so1;
                                                                gb_w2b[nb] = wb2;
                                                                gb_w2o[nb] = wo2;
                                                                gb_s2b[nb] = sb2;
                                                                gb_s2o[nb] = so2;
                                                                gb_st[nb] = *start_slot as u32;
                                                                gb_cn[nb] = *cnt as u32;
                                                                nb += 1;
                                                            }
                                                            continue;
                                                        }
                                                    }
                                                    all_raw = false;
                                                    break;
                                                }
                                            }
                                            if all_raw {
                                                let both = n1 > 0 && nb > 0;
                                                if both {
                                                    mist_mtl_begin_concurrent();
                                                }
                                                if n1 > 0 {
                                                    mist_mtl_enc_mxfp4_gather_gemv(
                                                        g1_w1b.as_ptr(),
                                                        g1_w1o.as_ptr(),
                                                        g1_s1b.as_ptr(),
                                                        g1_s1o.as_ptr(),
                                                        g1_sl.as_ptr(),
                                                        n1 as u32,
                                                        vsc_ref.x_pack.raw(),
                                                        vsc_ref.hid_pack.raw(),
                                                        eh as u32,
                                                        lat as u32,
                                                        0,
                                                        clamp,
                                                    );
                                                }
                                                if nb > 0 {
                                                    mist_mtl_enc_mxfp4_gather_gemm_batch(
                                                        gb_w1b.as_ptr(),
                                                        gb_w1o.as_ptr(),
                                                        gb_s1b.as_ptr(),
                                                        gb_s1o.as_ptr(),
                                                        gb_st.as_ptr(),
                                                        gb_cn.as_ptr(),
                                                        nb as u32,
                                                        vsc_ref.x_pack.raw(),
                                                        vsc_ref.hid_pack.raw(),
                                                        eh as u32,
                                                        lat as u32,
                                                        clamp,
                                                    );
                                                }
                                                if both {
                                                    mist_mtl_concurrent_barrier();
                                                }
                                                if n1 > 0 {
                                                    mist_mtl_enc_mxfp4_gather_gemv(
                                                        g1_w2b.as_ptr(),
                                                        g1_w2o.as_ptr(),
                                                        g1_s2b.as_ptr(),
                                                        g1_s2o.as_ptr(),
                                                        g1_sl.as_ptr(),
                                                        n1 as u32,
                                                        vsc_ref.hid_pack.raw(),
                                                        vsc_ref.out_pack.raw(),
                                                        lat as u32,
                                                        eh as u32,
                                                        0,
                                                        0.0,
                                                    );
                                                }
                                                if nb > 0 {
                                                    mist_mtl_enc_mxfp4_gather_gemm_batch(
                                                        gb_w2b.as_ptr(),
                                                        gb_w2o.as_ptr(),
                                                        gb_s2b.as_ptr(),
                                                        gb_s2o.as_ptr(),
                                                        gb_st.as_ptr(),
                                                        gb_cn.as_ptr(),
                                                        nb as u32,
                                                        vsc_ref.hid_pack.raw(),
                                                        vsc_ref.out_pack.raw(),
                                                        lat as u32,
                                                        eh as u32,
                                                        0.0,
                                                    );
                                                }
                                                if both {
                                                    mist_mtl_end_concurrent();
                                                }
                                            } else {
                                                mist_mtl_begin_concurrent();
                                                for (blob, start_slot, cnt) in group {
                                                    let ok1 = blob.encode_metal_gemm_batch(
                                                        true,
                                                        &vsc_ref.x_pack,
                                                        *start_slot * lat * 4,
                                                        &vsc_ref.hid_pack,
                                                        *start_slot * eh * 4,
                                                        eh as u32,
                                                        lat as u32,
                                                        *cnt as u32,
                                                        clamp,
                                                    );
                                                    debug_assert!(ok1);
                                                }
                                                mist_mtl_concurrent_barrier();
                                                for (blob, start_slot, cnt) in group {
                                                    let ok2 = blob.encode_metal_gemm_batch(
                                                        false,
                                                        &vsc_ref.hid_pack,
                                                        *start_slot * eh * 4,
                                                        &vsc_ref.out_pack,
                                                        *start_slot * lat * 4,
                                                        lat as u32,
                                                        eh as u32,
                                                        *cnt as u32,
                                                        0.0,
                                                    );
                                                    debug_assert!(ok2);
                                                }
                                                mist_mtl_end_concurrent();
                                            }
                                        };

                                    // Launch ALL cached hit experts BEFORE async NVMe prefetch!
                                    encode_verify_group(vsc, &hit_blobs);
                                }
                                for (blob, _, _) in hit_blobs {
                                    step_live_blobs.push(blob);
                                }

                                // True GPU+NVMe Overlap: flush mixer + shared + hits asynchronously to GPU
                                // while CPU prefetches cold misses from NVMe in parallel!
                                if !misses.is_empty() {
                                    let tpf = Instant::now();
                                    unsafe {
                                        mist_mtl_flush_async();
                                    }
                                    self.expert_store.prefetch_experts(w.moe_idx, &misses);
                                    dt_pf += tpf.elapsed().as_secs_f64() * 1000.0;

                                    let te0 = Instant::now();
                                    let mut miss_blobs = memory::try_vec_with_capacity(
                                        miss_active.len(),
                                        "Metal verify miss blobs",
                                    )?;
                                    for &(eid, start_slot, cnt) in &miss_active {
                                        let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                                        if let Some(blob) = ew.blob() {
                                            miss_blobs.push((
                                                std::sync::Arc::clone(blob),
                                                start_slot,
                                                cnt,
                                            ));
                                        }
                                    }
                                    let vsc = m.verify.as_ref().unwrap();
                                    unsafe {
                                        let mut g1_w1b = [std::ptr::null_mut(); 64];
                                        let mut g1_w1o = [0u32; 64];
                                        let mut g1_s1b = [std::ptr::null_mut(); 64];
                                        let mut g1_s1o = [0u32; 64];
                                        let mut g1_w2b = [std::ptr::null_mut(); 64];
                                        let mut g1_w2o = [0u32; 64];
                                        let mut g1_s2b = [std::ptr::null_mut(); 64];
                                        let mut g1_s2o = [0u32; 64];
                                        let mut g1_sl = [0u32; 64];
                                        let mut n1 = 0usize;

                                        let mut gb_w1b = [std::ptr::null_mut(); 64];
                                        let mut gb_w1o = [0u32; 64];
                                        let mut gb_s1b = [std::ptr::null_mut(); 64];
                                        let mut gb_s1o = [0u32; 64];
                                        let mut gb_w2b = [std::ptr::null_mut(); 64];
                                        let mut gb_w2o = [0u32; 64];
                                        let mut gb_s2b = [std::ptr::null_mut(); 64];
                                        let mut gb_s2o = [0u32; 64];
                                        let mut gb_st = [0u32; 64];
                                        let mut gb_cn = [0u32; 64];
                                        let mut nb = 0usize;

                                        let mut all_raw = miss_blobs.len() <= 64;
                                        if all_raw {
                                            for (blob, start_slot, cnt) in miss_blobs.iter() {
                                                if *cnt <= 4 {
                                                    if let (
                                                        Some((wb1, wo1, sb1, so1)),
                                                        Some((wb2, wo2, sb2, so2)),
                                                    ) = (
                                                        blob.metal_raw_ptrs(true),
                                                        blob.metal_raw_ptrs(false),
                                                    ) {
                                                        if *cnt == 1 {
                                                            g1_w1b[n1] = wb1;
                                                            g1_w1o[n1] = wo1;
                                                            g1_s1b[n1] = sb1;
                                                            g1_s1o[n1] = so1;
                                                            g1_w2b[n1] = wb2;
                                                            g1_w2o[n1] = wo2;
                                                            g1_s2b[n1] = sb2;
                                                            g1_s2o[n1] = so2;
                                                            g1_sl[n1] = *start_slot as u32;
                                                            n1 += 1;
                                                        } else {
                                                            gb_w1b[nb] = wb1;
                                                            gb_w1o[nb] = wo1;
                                                            gb_s1b[nb] = sb1;
                                                            gb_s1o[nb] = so1;
                                                            gb_w2b[nb] = wb2;
                                                            gb_w2o[nb] = wo2;
                                                            gb_s2b[nb] = sb2;
                                                            gb_s2o[nb] = so2;
                                                            gb_st[nb] = *start_slot as u32;
                                                            gb_cn[nb] = *cnt as u32;
                                                            nb += 1;
                                                        }
                                                        continue;
                                                    }
                                                }
                                                all_raw = false;
                                                break;
                                            }
                                        }
                                        if all_raw {
                                            let both = n1 > 0 && nb > 0;
                                            if both {
                                                mist_mtl_begin_concurrent();
                                            }
                                            if n1 > 0 {
                                                mist_mtl_enc_mxfp4_gather_gemv(
                                                    g1_w1b.as_ptr(),
                                                    g1_w1o.as_ptr(),
                                                    g1_s1b.as_ptr(),
                                                    g1_s1o.as_ptr(),
                                                    g1_sl.as_ptr(),
                                                    n1 as u32,
                                                    vsc.x_pack.raw(),
                                                    vsc.hid_pack.raw(),
                                                    eh as u32,
                                                    lat as u32,
                                                    0,
                                                    clamp,
                                                );
                                            }
                                            if nb > 0 {
                                                mist_mtl_enc_mxfp4_gather_gemm_batch(
                                                    gb_w1b.as_ptr(),
                                                    gb_w1o.as_ptr(),
                                                    gb_s1b.as_ptr(),
                                                    gb_s1o.as_ptr(),
                                                    gb_st.as_ptr(),
                                                    gb_cn.as_ptr(),
                                                    nb as u32,
                                                    vsc.x_pack.raw(),
                                                    vsc.hid_pack.raw(),
                                                    eh as u32,
                                                    lat as u32,
                                                    clamp,
                                                );
                                            }
                                            if both {
                                                mist_mtl_concurrent_barrier();
                                            }
                                            if n1 > 0 {
                                                mist_mtl_enc_mxfp4_gather_gemv(
                                                    g1_w2b.as_ptr(),
                                                    g1_w2o.as_ptr(),
                                                    g1_s2b.as_ptr(),
                                                    g1_s2o.as_ptr(),
                                                    g1_sl.as_ptr(),
                                                    n1 as u32,
                                                    vsc.hid_pack.raw(),
                                                    vsc.out_pack.raw(),
                                                    lat as u32,
                                                    eh as u32,
                                                    0,
                                                    0.0,
                                                );
                                            }
                                            if nb > 0 {
                                                mist_mtl_enc_mxfp4_gather_gemm_batch(
                                                    gb_w2b.as_ptr(),
                                                    gb_w2o.as_ptr(),
                                                    gb_s2b.as_ptr(),
                                                    gb_s2o.as_ptr(),
                                                    gb_st.as_ptr(),
                                                    gb_cn.as_ptr(),
                                                    nb as u32,
                                                    vsc.hid_pack.raw(),
                                                    vsc.out_pack.raw(),
                                                    lat as u32,
                                                    eh as u32,
                                                    0.0,
                                                );
                                            }
                                            if both {
                                                mist_mtl_end_concurrent();
                                            }
                                        } else {
                                            mist_mtl_begin_concurrent();
                                            for (blob, start_slot, cnt) in &miss_blobs {
                                                let ok1 = blob.encode_metal_gemm_batch(
                                                    true,
                                                    &vsc.x_pack,
                                                    *start_slot * lat * 4,
                                                    &vsc.hid_pack,
                                                    *start_slot * eh * 4,
                                                    eh as u32,
                                                    lat as u32,
                                                    *cnt as u32,
                                                    clamp,
                                                );
                                                debug_assert!(ok1);
                                            }
                                            mist_mtl_concurrent_barrier();
                                            for (blob, start_slot, cnt) in &miss_blobs {
                                                let ok2 = blob.encode_metal_gemm_batch(
                                                    false,
                                                    &vsc.hid_pack,
                                                    *start_slot * eh * 4,
                                                    &vsc.out_pack,
                                                    *start_slot * lat * 4,
                                                    lat as u32,
                                                    eh as u32,
                                                    *cnt as u32,
                                                    0.0,
                                                );
                                                debug_assert!(ok2);
                                            }
                                            mist_mtl_end_concurrent();
                                        }
                                    }
                                    for (blob, _, _) in miss_blobs {
                                        step_live_blobs.push(blob);
                                    }
                                    dt_enc += te0.elapsed().as_secs_f64() * 1000.0;
                                }
                            }
                        }

                        // Gather-accumulate in exact router-rank order + routed RMSNorm + up_proj + residual add + wide_write!
                        let vsc = m.verify.as_ref().unwrap();
                        unsafe {
                            mist_mtl_enc_moe_gather_accum_topk(
                                vsc.out_pack.raw(),
                                vsc.tok_slots.raw(),
                                vsc.tok_wts.raw(),
                                vsc.lat_acc.raw(),
                                lat as u32,
                                topk_moe as u32,
                                t_len as u32,
                            );
                            mist_mtl_enc_rms_norm_batch(
                                vsc.lat_acc.raw(),
                                w.m_routed_norm.as_ref().unwrap().raw(),
                                vsc.lat_norm.raw(),
                                eps,
                                lat as u32,
                                t_len as u32,
                            );
                            mist_mtl_enc_bf16_gemm_off(
                                w.up_proj.mtl().unwrap().raw(),
                                vsc.lat_norm.raw(),
                                0,
                                vsc.routed_out.raw(),
                                0,
                                dim_u32,
                                lat as u32,
                                t_len as u32,
                            );
                            encode_lora_block_slot(
                                lora,
                                bi,
                                LoraBlockSlot::MoeUpProj,
                                vsc.lat_norm.raw(),
                                0,
                                lora_h.as_ref(),
                                vsc.routed_out.raw(),
                                0,
                                t_len,
                                lat,
                                dim,
                                0,
                            );
                            mist_mtl_enc_vec_add(
                                vsc.sh_out.raw(),
                                vsc.routed_out.raw(),
                                vsc.update.raw(),
                                (t_len * dim) as u32,
                            );
                            mist_mtl_enc_wide_write_batch(
                                vsc.streams.raw(),
                                vsc.update.raw(),
                                conn.retain[0],
                                conn.retain[1],
                                conn.retain[2],
                                conn.write[0],
                                conn.write[1],
                                conn.write[2],
                                dim_u32,
                                t_len as u32,
                            );
                        }
                    }
                }
            }
        }

        state.pos += t_len;
        self.expert_store.trim_slab_pool(32);

        // Final wide-residual readout (capturing `pre_hidden[0..T]` for MTP!) + Batched LM Head!
        let tlm0 = Instant::now();
        let vsc = m.verify.as_mut().unwrap();
        unsafe {
            mist_mtl_enc_wide_read_batch(
                vsc.streams.raw(),
                self.m_output_norm.as_ref().unwrap().raw(),
                vsc.cur.raw(),
                vsc.pre_hidden.raw(),
                self.readout_read[0],
                self.readout_read[1],
                self.readout_read[2],
                eps,
                dim_u32,
                1,
                t_len as u32,
            );
        }

        let has_lm_lora = lora.is_some_and(LoraAdapter::has_lm_head);
        let result = if greedy && !has_lm_lora {
            unsafe {
                mist_mtl_enc_flash_lm_batch(
                    self.output.mtl().unwrap().raw(),
                    vsc.cur.raw(),
                    vsc.flash_blk_max.raw(),
                    vsc.flash_blk_idx.raw(),
                    v_sz as u32,
                    dim_u32,
                    t_len as u32,
                );
                mist_mtl_commit_and_wait();
            }
            let n_tg = v_sz.div_ceil(32);
            let mv = vsc.flash_blk_max.as_f32();
            let mi = vsc.flash_blk_idx.as_u32();
            let mut toks = memory::try_vec_with_capacity(t_len, "Metal verify greedy tokens")?;
            for ti in 0..t_len {
                let off = ti * n_tg;
                let mut bv = f32::NEG_INFINITY;
                let mut bi = 0u32;
                for g in 0..n_tg {
                    if mv[off + g] > bv {
                        bv = mv[off + g];
                        bi = mi[off + g];
                    }
                }
                toks.push(bi);
            }
            VerifyOutput::GreedyTokens(toks)
        } else {
            let cur_raw = vsc.cur.raw();
            let logits_raw = m.ensure_logits_buf(v_sz)?.raw();
            unsafe {
                mist_mtl_enc_bf16_gemm_off(
                    self.output.mtl().unwrap().raw(),
                    cur_raw,
                    0,
                    logits_raw,
                    0,
                    v_sz as u32,
                    dim_u32,
                    t_len as u32,
                );
                encode_lora_linear(
                    lora.and_then(|l| l.output.as_ref()),
                    cur_raw,
                    0,
                    lora_h.as_ref(),
                    logits_raw,
                    0,
                    t_len,
                    dim,
                    v_sz,
                    0,
                );
                mist_mtl_commit_and_wait();
            }
            let flat = m
                .verify
                .as_ref()
                .unwrap()
                .logits_b
                .as_ref()
                .unwrap()
                .as_f32();
            if greedy {
                let mut toks = memory::try_vec_with_capacity(t_len, "Metal verify greedy tokens")?;
                for ti in 0..t_len {
                    let row = &flat[ti * v_sz..(ti + 1) * v_sz];
                    let mut bv = f32::NEG_INFINITY;
                    let mut best = 0u32;
                    for (idx, &val) in row.iter().enumerate() {
                        if val > bv {
                            bv = val;
                            best = idx as u32;
                        }
                    }
                    toks.push(best);
                }
                VerifyOutput::GreedyTokens(toks)
            } else {
                let mut all_logits =
                    memory::try_vec_with_capacity(t_len, "Metal verify logits rows")?;
                for ti in 0..t_len {
                    all_logits.push(memory::try_vec(v_sz, 0.0f32, "Metal verify logits row")?);
                    all_logits[ti].copy_from_slice(&flat[ti * v_sz..(ti + 1) * v_sz]);
                }
                state.scratch.logits.copy_from_slice(&all_logits[t_len - 1]);
                VerifyOutput::FullLogits(all_logits)
            }
        };

        drop(step_live_blobs);
        dt_lm += tlm0.elapsed().as_secs_f64() * 1000.0;
        if prof_vf {
            eprintln!(
                "[verify-metal T={}] gpu_wait={:.1}ms | nvme_pf={:.1}ms (hits={}, misses={}) | enc_miss={:.1}ms | tail+lm={:.1}ms",
                t_len, dt_router, dt_pf, total_hits, total_misses, dt_enc, dt_lm
            );
        }

        // Export post-output-norm hidden[0..T] for MTP drafting / KV sync!
        let use_pre_norm = self.mtp_pre_norm;
        out_hidden_pre_norm.clear();
        let vsc_ref = m.verify.as_ref().unwrap();
        let src_s = if !use_pre_norm {
            vsc_ref.cur.as_f32()
        } else {
            vsc_ref.pre_hidden.as_f32()
        };
        for ti in 0..t_len {
            memory::try_push_f32_slice(
                out_hidden_pre_norm,
                &src_s[ti * dim..(ti + 1) * dim],
                "Metal verify hidden pre_norm",
            )?;
        }
        state
            .scratch
            .last_hidden_pre_norm
            .copy_from_slice(&src_s[(t_len - 1) * dim..t_len * dim]);

        Ok(result)
    }
}
