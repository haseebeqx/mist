//! Batched CPU prefill and speculative verification kernels.

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::kernels::{
    axpy_f32, clamped_squared_relu_inplace, dot_f32, gemm_bf16_amx, gemm_mxfp4_amx_serial,
    l2_norm_inplace, layer_norm, matvec_bf16, rms_norm, rms_norm_inplace, select_topk_exact,
    sigmoid, silu, softplus, wide_write_fused,
};
use crate::memory;
use crate::metal::MtlBuf;
use crate::pool::global_pool;
use crate::state::{DsaLayerState, GdpLayerState, ModelState};
use crate::weights::ExpertStore;

use super::helpers::*;
use super::{
    DsaWeights, EmbeddingOverrides, FfnWeights, GdpWeights, MixerWeights, MoeWeights,
    NemoChonkModel,
};

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    pub fn forward_batch_tokens(
        &self,
        tokens: &[u32],
        state: &mut ModelState,
        return_last_logits: bool,
        return_all_logits: bool,
        out_hidden_pre_norm: Option<&mut Vec<Vec<f32>>>,
        out_gdp_snaps: Option<&mut Vec<Vec<GdpLayerState>>>,
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_batch_tokens_with_emb(
            tokens,
            None,
            state,
            return_last_logits,
            return_all_logits,
            out_hidden_pre_norm,
            out_gdp_snaps,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_batch_tokens_with_emb(
        &self,
        tokens: &[u32],
        emb_overrides: Option<EmbeddingOverrides<'_>>,
        state: &mut ModelState,
        return_last_logits: bool,
        return_all_logits: bool,
        mut out_hidden_pre_norm: Option<&mut Vec<Vec<f32>>>,
        mut out_gdp_snaps: Option<&mut Vec<Vec<GdpLayerState>>>,
    ) -> Result<Vec<Vec<f32>>> {
        let t_len = tokens.len();
        assert!(t_len >= 1);
        if t_len == 1 {
            let need = return_last_logits || return_all_logits;
            let ov = emb_overrides.and_then(|o| o.get(0));
            self.forward_token_with_emb(tokens[0], ov, state, need, None)?;
            if let Some(ref mut h_out) = out_hidden_pre_norm {
                memory::try_push_f32_slice(
                    h_out,
                    &state.scratch.last_hidden_pre_norm,
                    "batch hidden pre_norm",
                )?;
            }
            return Ok(if return_all_logits {
                let mut out = memory::try_vec_with_capacity(1, "batch logits rows")?;
                out.push(memory::try_vec(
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

        // Dispatch directly to Metal 3 GPU Batched Prefill & Verification Engine!
        // (Hardware simdgroup_float8x8 BF16 GEMM + Concurrent Batched Metal MXFP4 + Zero-Copy UMA WY!)
        #[cfg(target_os = "macos")]
        if self.metal_enabled && state.metal.is_some() {
            return self.forward_batch_tokens_metal(
                tokens,
                emb_overrides,
                state,
                return_last_logits,
                return_all_logits,
                out_hidden_pre_norm,
                out_gdp_snaps,
            );
        }

        // Ensure CPU state is up to date if Metal was previously running.
        state.sync_metal_to_cpu()?;
        // Keep SpinPool NOT hot-spinning during batched prefill (AMX GCD + Rayon use P-cores!)
        global_pool().set_hot(false);

        if let Some(ref mut snaps) = out_gdp_snaps {
            snaps.clear();
            for _ in 0..t_len.saturating_sub(1) {
                let mut layer_snaps =
                    memory::try_vec_with_capacity(self.n_gdp, "GDP batch snapshot layers")?;
                for _ in 0..self.n_gdp {
                    layer_snaps.push(GdpLayerState::new(&self.params)?);
                }
                snaps.push(layer_snaps);
            }
        }

        let dim = self.params.dim;
        let n_streams = self.params.num_streams();
        let eps = self.params.norm_eps;
        let clamp = self.params.squared_relu_tanh_clamp_scale;

        // Reserve transient budget for the whole CPU batch working set (including mixer
        // intermediates and long-context indexer scores) before any vector allocation.
        let _batch_transient_guard = {
            let p = &self.params;
            let ne = p.moe.num_experts;
            let topk_moe = p.moe.num_experts_per_tok;
            let lat = p.moe.expert_latent_dim;
            let eh = p.moe.expert_hidden_dim;
            let nh = p.n_heads;
            let hd = p.head_dim;
            let ih = p.dsa.n_heads;
            let id = p.dsa.head_dim;
            let topk = p.dsa.topk;
            let h = p.gdp.n_qk_heads;
            let d = p.gdp.qk_head_dim;
            let v = p.gdp.v_head_dim;
            let r = p.gdp.num_householder;
            let q_len = h * d;
            let k_len = h * r * d;
            let v_len = h * r * v;
            let gdp_rows = q_len + k_len + v_len + h * r + h + h * v;
            let ctx = state.pos.saturating_add(t_len);
            let mut elem_est = t_len
                .saturating_mul(n_streams * dim + dim * 4)
                .saturating_add(t_len.saturating_mul(ne.max(id)))
                .saturating_add(t_len.saturating_mul(lat.max(ih)))
                .saturating_add(t_len.saturating_mul(dim.max(ih * id)))
                .saturating_add(t_len.saturating_mul(eh.max(gdp_rows).max(dim)))
                .saturating_add(t_len.saturating_mul(dim.max(h * v).max(topk)))
                .saturating_add(t_len.saturating_mul((topk_moe * lat).max(k_len).max(nh * hd)))
                .saturating_add(
                    t_len.saturating_mul((topk_moe * eh).max(gdp_rows).max(p.hidden_dim)),
                )
                .saturating_add(t_len.saturating_mul((topk_moe * lat).max(v_len).max(nh * hd)))
                .saturating_add(t_len.saturating_mul(gdp_rows * 2 + h * v * 2 + h * v * d))
                .saturating_add(t_len.saturating_mul(nh * hd + hd * 3 + id * 3 + ih * id + ih))
                .saturating_add(t_len.saturating_mul(ctx))
                .saturating_add(t_len.saturating_mul(ne + topk_moe * (eh + lat * 2)));
            if out_hidden_pre_norm.is_some() {
                elem_est = elem_est.saturating_add(t_len.saturating_mul(dim));
            }
            if return_all_logits {
                // `flat_logits` + copied `all_logits` rows (both live during readout).
                elem_est =
                    elem_est.saturating_add(t_len.saturating_mul(p.vocab_size).saturating_mul(2));
            }
            let bytes = (elem_est as u64).saturating_mul(4);
            memory::reserve_transient(bytes, "CPU batch scratch")?
        };

        // `streams_b` has shape [T, n_streams, dim]
        let mut streams_b = memory::try_vec(t_len * n_streams * dim, 0.0f32, "CPU batch streams")?;
        let mut emb_tmp = memory::try_vec(dim, 0.0f32, "CPU batch emb")?;
        for (ti, &tok) in tokens.iter().enumerate() {
            if let Some(ov) = emb_overrides.and_then(|o| o.get(ti)) {
                emb_tmp.copy_from_slice(ov);
            } else {
                self.tok_embeddings.lookup_f32(tok as usize, &mut emb_tmp)?;
            }
            for s in 0..n_streams {
                streams_b[(ti * n_streams + s) * dim..(ti * n_streams + s + 1) * dim]
                    .copy_from_slice(&emb_tmp);
            }
        }

        let mut cur_b = memory::try_vec(t_len * dim, 0.0f32, "CPU batch cur")?;
        let mut shortcut_b = memory::try_vec(t_len * dim, 0.0f32, "CPU batch shortcut")?;
        let mut update_b = memory::try_vec(t_len * dim, 0.0f32, "CPU batch update")?;
        let mut tmp_dim = memory::try_vec(dim, 0.0f32, "CPU batch tmp")?;
        let mut w_f32_scratch = Vec::new();

        for block in &self.blocks {
            // Wide read for all T tokens
            for ti in 0..t_len {
                wide_read(
                    &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                    &block.attn_conn.read,
                    &block.attn_norm,
                    eps,
                    dim,
                    &mut tmp_dim,
                    &mut cur_b[ti * dim..(ti + 1) * dim],
                );
            }
            if let FfnWeights::Moe { w, .. } = &block.ffn {
                for ti in 0..t_len {
                    wide_read(
                        &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                        &w.shortcut_read,
                        &w.shortcut_pre_norm,
                        eps,
                        dim,
                        &mut tmp_dim,
                        &mut shortcut_b[ti * dim..(ti + 1) * dim],
                    );
                }
            }

            // Mixer: Batched Chunked-WY GDP or Batched DSA
            match &block.mixer {
                MixerWeights::Gdp { gdp_idx, w } => {
                    let layer_snaps = out_gdp_snaps.as_deref_mut().map(|all| (all, *gdp_idx));
                    self.run_gdp_batch_wy(
                        w,
                        &mut state.gdp[*gdp_idx],
                        &cur_b,
                        t_len,
                        &mut update_b,
                        &mut w_f32_scratch,
                        layer_snaps,
                    )?;
                }
                MixerWeights::Dsa { dsa_idx, w } => {
                    self.run_dsa_batch(
                        w,
                        &mut state.dsa[*dsa_idx],
                        &cur_b,
                        t_len,
                        &mut update_b,
                        &mut w_f32_scratch,
                    )?;
                }
            }

            for ti in 0..t_len {
                wide_write_fused(
                    &mut streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                    &block.attn_conn.retain,
                    &block.attn_conn.write,
                    &update_b[ti * dim..(ti + 1) * dim],
                    dim,
                );
            }

            match &block.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense { conn, norm, w, .. } => {
                    for ti in 0..t_len {
                        wide_read(
                            &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                            &conn.read,
                            norm,
                            eps,
                            dim,
                            &mut tmp_dim,
                            &mut cur_b[ti * dim..(ti + 1) * dim],
                        );
                    }
                    let mut dense_h = memory::try_vec(
                        t_len * self.params.hidden_dim,
                        0.0f32,
                        "CPU batch dense hidden",
                    )?;
                    gemm_bf16_amx(
                        w.w1.as_view(),
                        &cur_b,
                        t_len,
                        &mut dense_h,
                        &mut w_f32_scratch,
                    )?;
                    clamped_squared_relu_inplace(&mut dense_h, clamp);
                    gemm_bf16_amx(
                        w.w2.as_view(),
                        &dense_h,
                        t_len,
                        &mut update_b,
                        &mut w_f32_scratch,
                    )?;
                    for ti in 0..t_len {
                        wide_write_fused(
                            &mut streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                            &conn.retain,
                            &conn.write,
                            &update_b[ti * dim..(ti + 1) * dim],
                            dim,
                        );
                    }
                }
                FfnWeights::Moe { conn, norm, w, .. } => {
                    for ti in 0..t_len {
                        wide_read(
                            &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                            &conn.read,
                            norm,
                            eps,
                            dim,
                            &mut tmp_dim,
                            &mut cur_b[ti * dim..(ti + 1) * dim],
                        );
                    }
                    self.run_moe_batch_grouped(
                        w,
                        &shortcut_b,
                        &cur_b,
                        t_len,
                        &mut update_b,
                        &mut w_f32_scratch,
                    )?;
                    for ti in 0..t_len {
                        wide_write_fused(
                            &mut streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                            &conn.retain,
                            &conn.write,
                            &update_b[ti * dim..(ti + 1) * dim],
                            dim,
                        );
                    }
                }
            }
        }

        state.pos += t_len;
        self.expert_store.trim_slab_pool(32);
        // Copy last token's streams into state.scratch.streams
        state
            .scratch
            .streams
            .copy_from_slice(&streams_b[(t_len - 1) * n_streams * dim..t_len * n_streams * dim]);

        let mut all_logits = Vec::new();
        let use_pre_norm = self.mtp_pre_norm;
        if return_all_logits {
            let mut cur_all = memory::try_vec(t_len * dim, 0.0f32, "CPU batch logits cur")?;
            for ti in 0..t_len {
                let mut pre_h = memory::try_vec(dim, 0.0f32, "CPU batch pre hidden")?;
                wide_read(
                    &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                    &self.readout_read,
                    &self.output_norm,
                    eps,
                    dim,
                    &mut pre_h,
                    &mut cur_all[ti * dim..(ti + 1) * dim],
                );
                let mut mtp_h = if use_pre_norm {
                    pre_h
                } else {
                    memory::try_vec(dim, 0.0f32, "CPU batch post hidden")?
                };
                if !use_pre_norm {
                    mtp_h.copy_from_slice(&cur_all[ti * dim..(ti + 1) * dim]);
                }
                if ti == t_len - 1 {
                    state.scratch.last_hidden_pre_norm.copy_from_slice(&mtp_h);
                }
                if let Some(ref mut h_out) = out_hidden_pre_norm {
                    h_out.try_reserve(1).map_err(|e| {
                        anyhow::anyhow!("failed to reserve CPU batch hidden row: {e}")
                    })?;
                    h_out.push(mtp_h);
                }
            }
            let v = self.params.vocab_size;
            let mut flat_logits = memory::try_vec(t_len * v, 0.0f32, "CPU batch logits")?;
            // Batched AMX or Metal GEMM over output.weight (reads 1.50 GiB ONCE for all B tokens!)
            #[cfg(target_os = "macos")]
            if self.metal_enabled {
                if let Some(w_mtl) = self.output.mtl() {
                    let scratch_bytes = ((t_len * dim + t_len * v) * 4) as u64;
                    let _transient =
                        crate::memory::reserve_transient(scratch_bytes, "Metal prefill logits")?;
                    let x_mtl =
                        MtlBuf::from_f32(&cur_all).context("alloc Metal prefill cur_all")?;
                    let o_mtl =
                        MtlBuf::alloc(t_len * v * 4).context("alloc Metal prefill logits")?;
                    unsafe {
                        crate::metal::mist_mtl_begin_batch();
                        crate::metal::mist_mtl_enc_bf16_gemm(
                            w_mtl.raw(),
                            x_mtl.raw(),
                            o_mtl.raw(),
                            v as u32,
                            dim as u32,
                            t_len as u32,
                        );
                        crate::metal::mist_mtl_commit_and_wait();
                    }
                    flat_logits.copy_from_slice(&o_mtl.as_f32()[..t_len * v]);
                } else {
                    gemm_bf16_amx(
                        self.output.as_view(),
                        &cur_all,
                        t_len,
                        &mut flat_logits,
                        &mut w_f32_scratch,
                    )?;
                }
            } else {
                gemm_bf16_amx(
                    self.output.as_view(),
                    &cur_all,
                    t_len,
                    &mut flat_logits,
                    &mut w_f32_scratch,
                )?;
            }
            #[cfg(not(target_os = "macos"))]
            gemm_bf16_amx(
                self.output.as_view(),
                &cur_all,
                t_len,
                &mut flat_logits,
                &mut w_f32_scratch,
            )?;
            all_logits = memory::try_vec_with_capacity(t_len, "CPU batch logits rows")?;
            for ti in 0..t_len {
                let mut row = memory::try_vec(v, 0.0f32, "CPU batch logits row")?;
                row.copy_from_slice(&flat_logits[ti * v..(ti + 1) * v]);
                all_logits.push(row);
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
                    let mut pre_h = memory::try_vec(dim, 0.0f32, "CPU batch pre hidden")?;
                    let mut post_h = memory::try_vec(dim, 0.0f32, "CPU batch post hidden")?;
                    wide_read(
                        &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                        &self.readout_read,
                        &self.output_norm,
                        eps,
                        dim,
                        &mut pre_h,
                        &mut post_h,
                    );
                    h_out.push(if use_pre_norm { pre_h } else { post_h });
                }
            }
            matvec_bf16(
                self.output.as_view(),
                &state.scratch.cur,
                &mut state.scratch.logits,
            );
        } else if let Some(ref mut h_out) = out_hidden_pre_norm {
            for ti in 0..t_len {
                let mut pre_h = memory::try_vec(dim, 0.0f32, "CPU batch pre hidden")?;
                let mut post_h = memory::try_vec(dim, 0.0f32, "CPU batch post hidden")?;
                wide_read(
                    &streams_b[ti * n_streams * dim..(ti + 1) * n_streams * dim],
                    &self.readout_read,
                    &self.output_norm,
                    eps,
                    dim,
                    &mut pre_h,
                    &mut post_h,
                );
                h_out.push(if use_pre_norm { pre_h } else { post_h });
            }
        }

        state.sync_cpu_to_metal()?;
        Ok(all_logits)
    }

    // =========================================================================
    // Stage 6: Fast Speculative Multi-Token Verification (`T = 2..=4`)
    // - 100% GPU-resident pipeline (ZERO CPU wide_read/wide_write/GDP/MoE round-trips!)
    // - Pre-Mixer Shortcut Routing + Async NVMe Overlap (matches single-token decode!)
    // - Register-resident GPU Batched GDP Recurrence + Zero-Alloc GPU Snapshots!
    // - Batched Greedy FlashSampling (reads 1.50 GiB output.weight ONCE, zero logit writeback!)
    // =========================================================================

    /// Core exact Log-Space Chunked Parallel WY GDP operating directly on mutable state slices
    /// (shared by CPU batched prefill AND zero-copy UMA Metal batched prefill!).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gdp_batch_wy_core(
        &self,
        w: &GdpWeights<'_>,
        q_head: &mut usize,
        k_head: &mut usize,
        v_head: &mut usize,
        q_conv: &mut [f32],
        k_conv: &mut [f32],
        v_conv: &mut [f32],
        ssm: &mut [f32],
        fused_all: &[f32], // [T, fused_rows]
        t_len: usize,
        gdp_out_b: &mut [f32], // [T, h * v]
        mut out_snaps: Option<(&mut Vec<Vec<GdpLayerState>>, usize)>,
    ) -> Result<()> {
        let h = self.params.gdp.n_qk_heads;
        let d = self.params.gdp.qk_head_dim;
        let v = self.params.gdp.v_head_dim;
        let r = self.params.gdp.num_householder;
        let eps = self.params.norm_eps;
        let lower_bound = self.params.gdp.decay.lower_bound;
        let capture = out_snaps.is_some();

        let q_len = h * d;
        let k_len = h * r * d;
        let v_len = h * r * v;
        let b_len = h * r;
        let dec_len = h;
        let fused_rows = w.w_fused.rows;

        let mut q_by_h = memory::try_vec(h * t_len * d, 0.0f32, "GDP core q")?;
        let mut k_by_h = memory::try_vec(h * t_len * r * d, 0.0f32, "GDP core k")?;
        let mut v_by_h = memory::try_vec(h * t_len * r * v, 0.0f32, "GDP core v")?;
        let mut beta_by_h = memory::try_vec(h * t_len * r, 0.0f32, "GDP core beta")?;
        let mut log_decay_by_h = memory::try_vec(h * t_len, 0.0f32, "GDP core log decay")?;
        let mut decay_by_h = memory::try_vec(h * t_len, 0.0f32, "GDP core decay")?;
        let mut gate_by_h = memory::try_vec(h * t_len * v, 0.0f32, "GDP core gate")?;

        let mut qc = memory::try_vec(q_len, 0.0f32, "GDP core q conv")?;
        let mut kc = memory::try_vec(k_len, 0.0f32, "GDP core k conv")?;
        let mut vc = memory::try_vec(v_len, 0.0f32, "GDP core v conv")?;
        for ti in 0..t_len {
            let row = &fused_all[ti * fused_rows..(ti + 1) * fused_rows];
            let q_in = &row[0..q_len];
            let k_in = &row[q_len..q_len + k_len];
            let v_in = &row[q_len + k_len..q_len + k_len + v_len];
            let b_in = &row[q_len + k_len + v_len..q_len + k_len + v_len + b_len];
            let dec_in =
                &row[q_len + k_len + v_len + b_len..q_len + k_len + v_len + b_len + dec_len];
            let g_in = &row[q_len + k_len + v_len + b_len + dec_len..];

            causal_conv1d_silu_ring(q_in, q_conv, q_head, &w.q_conv1d_t, &mut qc);
            causal_conv1d_silu_ring(k_in, k_conv, k_head, &w.k_conv1d_t, &mut kc);
            causal_conv1d_silu_ring(v_in, v_conv, v_head, &w.v_conv1d_t, &mut vc);

            if ti + 1 < t_len {
                if let Some((ref mut all_snaps, gidx)) = out_snaps {
                    let s = &mut all_snaps[ti][gidx];
                    s.q_head = *q_head;
                    s.k_head = *k_head;
                    s.v_head = *v_head;
                    s.q_conv.copy_from_slice(q_conv);
                    s.k_conv.copy_from_slice(k_conv);
                    s.v_conv.copy_from_slice(v_conv);
                }
            }

            for head in 0..h {
                let qdst = &mut q_by_h[(head * t_len + ti) * d..(head * t_len + ti + 1) * d];
                qdst.copy_from_slice(&qc[head * d..(head + 1) * d]);
                l2_norm_inplace(qdst, 1e-6);

                for step in 0..r {
                    let si = ti * r + step;
                    let kdst =
                        &mut k_by_h[(head * t_len * r + si) * d..(head * t_len * r + si + 1) * d];
                    kdst.copy_from_slice(&kc[(head * r + step) * d..(head * r + step + 1) * d]);
                    l2_norm_inplace(kdst, 1e-6);

                    let vdst =
                        &mut v_by_h[(head * t_len * r + si) * v..(head * t_len * r + si + 1) * v];
                    vdst.copy_from_slice(&vc[(head * r + step) * v..(head * r + step + 1) * v]);
                    beta_by_h[head * t_len * r + si] = sigmoid(b_in[head * r + step]);
                }

                let mut g = w.neg_exp_a[head] * softplus(dec_in[head] + w.dt_bias[head]);
                if let Some(lb) = lower_bound {
                    if lb < 0.0 {
                        g = g.clamp(lb, 0.0);
                    }
                }
                log_decay_by_h[head * t_len + ti] = g;
                decay_by_h[head * t_len + ti] = g.exp();
                gate_by_h[(head * t_len + ti) * v..(head * t_len + ti + 1) * v]
                    .copy_from_slice(&g_in[head * v..(head + 1) * v]);
            }
        }

        let mut out_by_h = memory::try_vec(h * t_len * v, 0.0f32, "GDP core out")?;
        let o_norm = &w.o_norm;
        let head_ssm_snaps: Vec<Vec<f32>> = ssm
            .par_chunks_mut(v * d)
            .zip(out_by_h.par_chunks_mut(t_len * v))
            .enumerate()
            .map(|(head, (state_h, out_h))| -> Result<Vec<f32>> {
                let qh = &q_by_h[head * t_len * d..(head + 1) * t_len * d];
                let kh = &k_by_h[head * t_len * r * d..(head + 1) * t_len * r * d];
                let vh = &v_by_h[head * t_len * r * v..(head + 1) * t_len * r * v];
                let bh = &beta_by_h[head * t_len * r..(head + 1) * t_len * r];
                let ldh = &log_decay_by_h[head * t_len..(head + 1) * t_len];
                let dh = &decay_by_h[head * t_len..(head + 1) * t_len];
                let gh = &gate_by_h[head * t_len * v..(head + 1) * t_len * v];

                let mut h_snaps = if capture {
                    memory::try_vec((t_len - 1) * v * d, 0.0f32, "GDP core snapshots")?
                } else {
                    Vec::new()
                };

                if capture {
                    gdp_serial_head_snaps(
                        t_len,
                        d,
                        v,
                        r,
                        qh,
                        kh,
                        vh,
                        bh,
                        dh,
                        state_h,
                        out_h,
                        &mut h_snaps,
                    );
                } else {
                    #[cfg(target_os = "macos")]
                    if t_len >= 8 && r == 3 {
                        gdp_chunked_wy_head_amx(
                            t_len, 16, d, v, qh, kh, vh, bh, ldh, state_h, out_h,
                        )?;
                    } else {
                        gdp_serial_head(t_len, d, v, r, qh, kh, vh, bh, dh, state_h, out_h);
                    }
                    #[cfg(not(target_os = "macos"))]
                    gdp_serial_head(t_len, d, v, r, qh, kh, vh, bh, dh, state_h, out_h);
                }

                let on_h = &o_norm[head * v..(head + 1) * v];
                for ti in 0..t_len {
                    let oh_t = &mut out_h[ti * v..(ti + 1) * v];
                    let gh_t = &gh[ti * v..(ti + 1) * v];
                    for j in 0..v {
                        oh_t[j] *= silu(gh_t[j]);
                    }
                    rms_norm_inplace(oh_t, eps);
                    for j in 0..v {
                        oh_t[j] *= on_h[j];
                    }
                }
                Ok(h_snaps)
            })
            .collect::<Result<Vec<_>>>()?;

        if let Some((all_snaps, gidx)) = out_snaps {
            for ti in 0..(t_len - 1) {
                let ssm_dst = &mut all_snaps[ti][gidx].ssm;
                for head in 0..h {
                    let src = &head_ssm_snaps[head][ti * v * d..(ti + 1) * v * d];
                    ssm_dst[head * v * d..(head + 1) * v * d].copy_from_slice(src);
                }
            }
        }

        for ti in 0..t_len {
            for head in 0..h {
                gdp_out_b[ti * h * v + head * v..ti * h * v + (head + 1) * v].copy_from_slice(
                    &out_by_h[(head * t_len + ti) * v..(head * t_len + ti + 1) * v],
                );
            }
        }
        Ok(())
    }

    /// Stage 2: Exact Chunked Parallel WY Gated DeltaProduct (DeltaProduct arXiv:2502.10297, C=16t).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_gdp_batch_wy(
        &self,
        w: &GdpWeights<'_>,
        gst: &mut GdpLayerState,
        cur_b: &[f32], // [T, dim]
        t_len: usize,
        update_b: &mut [f32], // [T, dim]
        w_f32_scratch: &mut Vec<f32>,
        mut out_snaps: Option<(&mut Vec<Vec<GdpLayerState>>, usize)>,
    ) -> Result<()> {
        let h = self.params.gdp.n_qk_heads;
        let d = self.params.gdp.qk_head_dim;
        let v = self.params.gdp.v_head_dim;
        let r = self.params.gdp.num_householder;
        let eps = self.params.norm_eps;
        let lower_bound = self.params.gdp.decay.lower_bound;
        let capture = out_snaps.is_some();

        let q_len = h * d;
        let k_len = h * r * d;
        let v_len = h * r * v;
        let b_len = h * r;
        let dec_len = h;
        let fused_rows = w.w_fused.rows;

        // 1 Batched AMX GEMM for ALL 6 input projections across ALL T tokens!
        let mut fused_all = memory::try_vec(t_len * fused_rows, 0.0f32, "GDP batch fused")?;
        gemm_bf16_amx(
            w.w_fused.as_view(),
            cur_b,
            t_len,
            &mut fused_all,
            w_f32_scratch,
        )?;

        // Per-head layout for parallel Chunked-WY:
        // q_h[h, T, d], k_h[h, T*3, d], v_h[h, T*3, v], beta_h[h, T*3], decay_h[h, T], gate_h[h, T, v]
        let mut q_by_h = memory::try_vec(h * t_len * d, 0.0f32, "GDP batch q")?;
        let mut k_by_h = memory::try_vec(h * t_len * r * d, 0.0f32, "GDP batch k")?;
        let mut v_by_h = memory::try_vec(h * t_len * r * v, 0.0f32, "GDP batch v")?;
        let mut beta_by_h = memory::try_vec(h * t_len * r, 0.0f32, "GDP batch beta")?;
        let mut log_decay_by_h = memory::try_vec(h * t_len, 0.0f32, "GDP batch log decay")?;
        let mut decay_by_h = memory::try_vec(h * t_len, 0.0f32, "GDP batch decay")?;
        let mut gate_by_h = memory::try_vec(h * t_len * v, 0.0f32, "GDP batch gate")?;

        let mut qc = memory::try_vec(q_len, 0.0f32, "GDP batch q conv")?;
        let mut kc = memory::try_vec(k_len, 0.0f32, "GDP batch k conv")?;
        let mut vc = memory::try_vec(v_len, 0.0f32, "GDP batch v conv")?;
        for ti in 0..t_len {
            let row = &fused_all[ti * fused_rows..(ti + 1) * fused_rows];
            let q_in = &row[0..q_len];
            let k_in = &row[q_len..q_len + k_len];
            let v_in = &row[q_len + k_len..q_len + k_len + v_len];
            let b_in = &row[q_len + k_len + v_len..q_len + k_len + v_len + b_len];
            let dec_in =
                &row[q_len + k_len + v_len + b_len..q_len + k_len + v_len + b_len + dec_len];
            let g_in = &row[q_len + k_len + v_len + b_len + dec_len..];

            causal_conv1d_silu_ring(
                q_in,
                &mut gst.q_conv,
                &mut gst.q_head,
                &w.q_conv1d_t,
                &mut qc,
            );
            causal_conv1d_silu_ring(
                k_in,
                &mut gst.k_conv,
                &mut gst.k_head,
                &w.k_conv1d_t,
                &mut kc,
            );
            causal_conv1d_silu_ring(
                v_in,
                &mut gst.v_conv,
                &mut gst.v_head,
                &w.v_conv1d_t,
                &mut vc,
            );

            if ti + 1 < t_len {
                if let Some((ref mut all_snaps, gidx)) = out_snaps {
                    let s = &mut all_snaps[ti][gidx];
                    s.q_head = gst.q_head;
                    s.k_head = gst.k_head;
                    s.v_head = gst.v_head;
                    s.q_conv.copy_from_slice(&gst.q_conv);
                    s.k_conv.copy_from_slice(&gst.k_conv);
                    s.v_conv.copy_from_slice(&gst.v_conv);
                }
            }

            for head in 0..h {
                let qdst = &mut q_by_h[(head * t_len + ti) * d..(head * t_len + ti + 1) * d];
                qdst.copy_from_slice(&qc[head * d..(head + 1) * d]);
                l2_norm_inplace(qdst, 1e-6);

                for step in 0..r {
                    let si = ti * r + step;
                    let kdst =
                        &mut k_by_h[(head * t_len * r + si) * d..(head * t_len * r + si + 1) * d];
                    kdst.copy_from_slice(&kc[(head * r + step) * d..(head * r + step + 1) * d]);
                    l2_norm_inplace(kdst, 1e-6);

                    let vdst =
                        &mut v_by_h[(head * t_len * r + si) * v..(head * t_len * r + si + 1) * v];
                    vdst.copy_from_slice(&vc[(head * r + step) * v..(head * r + step + 1) * v]);
                    beta_by_h[head * t_len * r + si] = sigmoid(b_in[head * r + step]);
                }

                let mut g = w.neg_exp_a[head] * softplus(dec_in[head] + w.dt_bias[head]);
                if let Some(lb) = lower_bound {
                    if lb < 0.0 {
                        g = g.clamp(lb, 0.0);
                    }
                }
                log_decay_by_h[head * t_len + ti] = g;
                decay_by_h[head * t_len + ti] = g.exp();
                gate_by_h[(head * t_len + ti) * v..(head * t_len + ti + 1) * v]
                    .copy_from_slice(&g_in[head * v..(head + 1) * v]);
            }
        }

        // Exact Chunked Parallel WY across all 24 heads in parallel!
        let mut out_by_h = memory::try_vec(h * t_len * v, 0.0f32, "GDP batch out")?;
        let o_norm = &w.o_norm;
        let head_ssm_snaps: Vec<Vec<f32>> = gst
            .ssm
            .par_chunks_mut(v * d)
            .zip(out_by_h.par_chunks_mut(t_len * v))
            .enumerate()
            .map(|(head, (state_h, out_h))| -> Result<Vec<f32>> {
                let qh = &q_by_h[head * t_len * d..(head + 1) * t_len * d];
                let kh = &k_by_h[head * t_len * r * d..(head + 1) * t_len * r * d];
                let vh = &v_by_h[head * t_len * r * v..(head + 1) * t_len * r * v];
                let bh = &beta_by_h[head * t_len * r..(head + 1) * t_len * r];
                let ldh = &log_decay_by_h[head * t_len..(head + 1) * t_len];
                let dh = &decay_by_h[head * t_len..(head + 1) * t_len];
                let gh = &gate_by_h[head * t_len * v..(head + 1) * t_len * v];

                let mut h_snaps = if capture {
                    memory::try_vec((t_len - 1) * v * d, 0.0f32, "GDP batch snapshots")?
                } else {
                    Vec::new()
                };

                if capture {
                    gdp_serial_head_snaps(
                        t_len,
                        d,
                        v,
                        r,
                        qh,
                        kh,
                        vh,
                        bh,
                        dh,
                        state_h,
                        out_h,
                        &mut h_snaps,
                    );
                } else {
                    #[cfg(target_os = "macos")]
                    if t_len >= 8 && r == 3 {
                        gdp_chunked_wy_head_amx(
                            t_len, 16, d, v, qh, kh, vh, bh, ldh, state_h, out_h,
                        )?;
                    } else {
                        gdp_serial_head(t_len, d, v, r, qh, kh, vh, bh, dh, state_h, out_h);
                    }
                    #[cfg(not(target_os = "macos"))]
                    gdp_serial_head(t_len, d, v, r, qh, kh, vh, bh, dh, state_h, out_h);
                }

                // Apply Mamba-2 SiLU output gate + per-head RMSNorm + o_norm
                let on_h = &o_norm[head * v..(head + 1) * v];
                for ti in 0..t_len {
                    let oh_t = &mut out_h[ti * v..(ti + 1) * v];
                    let gh_t = &gh[ti * v..(ti + 1) * v];
                    for j in 0..v {
                        oh_t[j] *= silu(gh_t[j]);
                    }
                    rms_norm_inplace(oh_t, eps);
                    for j in 0..v {
                        oh_t[j] *= on_h[j];
                    }
                }
                Ok(h_snaps)
            })
            .collect::<Result<Vec<_>>>()?;

        if let Some((all_snaps, gidx)) = out_snaps {
            for ti in 0..(t_len - 1) {
                let ssm_dst = &mut all_snaps[ti][gidx].ssm;
                for head in 0..h {
                    let src = &head_ssm_snaps[head][ti * v * d..(ti + 1) * v * d];
                    ssm_dst[head * v * d..(head + 1) * v * d].copy_from_slice(src);
                }
            }
        }

        // Transpose out_by_h [h, T, v] -> gdp_out_b [T, h*v] and run batched AMX wo!
        let mut gdp_out_b = memory::try_vec(t_len * h * v, 0.0f32, "GDP batch out proj")?;
        for ti in 0..t_len {
            for head in 0..h {
                gdp_out_b[ti * h * v + head * v..ti * h * v + (head + 1) * v].copy_from_slice(
                    &out_by_h[(head * t_len + ti) * v..(head * t_len + ti + 1) * v],
                );
            }
        }
        gemm_bf16_amx(w.wo.as_view(), &gdp_out_b, t_len, update_b, w_f32_scratch)?;
        Ok(())
    }

    pub(super) fn run_dsa_batch(
        &self,
        w: &DsaWeights<'_>,
        dst: &mut DsaLayerState,
        cur_b: &[f32],
        t_len: usize,
        update_b: &mut [f32],
        w_f32_scratch: &mut Vec<f32>,
    ) -> Result<()> {
        let nh = self.params.n_heads;
        let hd = self.params.head_dim;
        let topk = self.params.dsa.topk;
        let ih = self.params.dsa.n_heads;
        let id = self.params.dsa.head_dim;
        let ieps = self.params.dsa.norm_eps;
        let dim = self.params.dim;

        let mut q_b = memory::try_vec(t_len * nh * hd, 0.0f32, "DSA batch q")?;
        let mut k_b = memory::try_vec(t_len * hd, 0.0f32, "DSA batch k")?;
        let mut v_b = memory::try_vec(t_len * hd, 0.0f32, "DSA batch v")?;
        let mut ik_raw_b = memory::try_vec(t_len * id, 0.0f32, "DSA batch idx k raw")?;
        gemm_bf16_amx(w.wq.as_view(), cur_b, t_len, &mut q_b, w_f32_scratch)?;
        gemm_bf16_amx(w.wk.as_view(), cur_b, t_len, &mut k_b, w_f32_scratch)?;
        gemm_bf16_amx(w.wv.as_view(), cur_b, t_len, &mut v_b, w_f32_scratch)?;
        gemm_bf16_amx(
            w.idx_wk.as_view(),
            cur_b,
            t_len,
            &mut ik_raw_b,
            w_f32_scratch,
        )?;

        let base_pos = dst.len;
        let mut ik_norm = memory::try_vec(id, 0.0f32, "DSA batch idx norm")?;
        for ti in 0..t_len {
            layer_norm(
                &ik_raw_b[ti * id..(ti + 1) * id],
                &w.idx_k_norm_w,
                &w.idx_k_norm_b,
                ieps,
                &mut ik_norm,
            );
            dst.push(
                &k_b[ti * hd..(ti + 1) * hd],
                &v_b[ti * hd..(ti + 1) * hd],
                &ik_norm,
            )?;
        }

        // Precompute indexer queries if any token exceeds topk
        let need_sparse = base_pos + t_len > topk;
        let (idx_q_b, idx_w_b) = if need_sparse {
            let mut iq_in_b = memory::try_vec(t_len * dim, 0.0f32, "DSA batch idx q in")?;
            for ti in 0..t_len {
                layer_norm(
                    &cur_b[ti * dim..(ti + 1) * dim],
                    &w.idx_q_norm_w,
                    &w.idx_q_norm_b,
                    ieps,
                    &mut iq_in_b[ti * dim..(ti + 1) * dim],
                );
            }
            let mut iqb = memory::try_vec(t_len * ih * id, 0.0f32, "DSA batch idx q")?;
            let mut iwb = memory::try_vec(t_len * ih, 0.0f32, "DSA batch idx w")?;
            gemm_bf16_amx(
                w.idx_wq_b.as_view(),
                &iq_in_b,
                t_len,
                &mut iqb,
                w_f32_scratch,
            )?;
            gemm_bf16_amx(
                w.idx_weights_proj.as_view(),
                cur_b,
                t_len,
                &mut iwb,
                w_f32_scratch,
            )?;
            let ws = 1.0 / ((ih * id) as f32).sqrt();
            for x in &mut iwb {
                *x *= ws;
            }
            (iqb, iwb)
        } else {
            (Vec::new(), Vec::new())
        };

        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn_out_b = memory::try_vec(t_len * nh * hd, 0.0f32, "DSA batch attn out")?;

        // Parallel causal MQA attention across all T query positions!
        attn_out_b
            .par_chunks_mut(nh * hd)
            .enumerate()
            .try_for_each(|(ti, out_t)| -> Result<()> {
                let n_kv = base_pos + ti + 1;
                let qt = &q_b[ti * nh * hd..(ti + 1) * nh * hd];
                let sel: Option<Vec<usize>> = if n_kv > topk {
                    let iq = &idx_q_b[ti * ih * id..(ti + 1) * ih * id];
                    let iw = &idx_w_b[ti * ih..(ti + 1) * ih];
                    let mut sc = memory::try_vec(n_kv, 0.0f32, "DSA batch indexer scores")?;
                    for p in 0..n_kv {
                        let ik = &dst.idx_k_cache[p * id..(p + 1) * id];
                        let mut s = 0.0f32;
                        for h in 0..ih {
                            s += iw[h] * dot_f32(&iq[h * id..(h + 1) * id], ik).max(0.0);
                        }
                        sc[p] = s;
                    }
                    let mut topk_buf = Vec::new();
                    select_topk_exact(&sc, topk, &mut topk_buf)?;
                    let mut sel = memory::try_vec_with_capacity(topk_buf.len(), "DSA batch topk")?;
                    for (i, _) in topk_buf {
                        sel.push(i);
                    }
                    Some(sel)
                } else {
                    None
                };
                let n_act = sel.as_ref().map(|v| v.len()).unwrap_or(n_kv);
                let mut scores = memory::try_vec(n_act, 0.0f32, "DSA batch attn scores")?;
                let mut kt_tmp = memory::try_vec(hd, 0.0f32, "DSA batch attn k temp")?;
                let mut vt_tmp = memory::try_vec(hd, 0.0f32, "DSA batch attn v temp")?;
                for h in 0..nh {
                    let qh = &qt[h * hd..(h + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for i in 0..n_act {
                        let p = sel.as_ref().map(|s| s[i]).unwrap_or(i);
                        let kt = if dst.kv_bf16 {
                            for d in 0..hd {
                                kt_tmp[d] =
                                    f32::from_bits((dst.k_cache_bf16[p * hd + d] as u32) << 16);
                            }
                            &kt_tmp[..]
                        } else {
                            &dst.k_cache[p * hd..(p + 1) * hd]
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
                    let oh = &mut out_t[h * hd..(h + 1) * hd];
                    oh.fill(0.0);
                    for i in 0..n_act {
                        let p = sel.as_ref().map(|s| s[i]).unwrap_or(i);
                        let vt = if dst.kv_bf16 {
                            for d in 0..hd {
                                vt_tmp[d] =
                                    f32::from_bits((dst.v_cache_bf16[p * hd + d] as u32) << 16);
                            }
                            &vt_tmp[..]
                        } else {
                            &dst.v_cache[p * hd..(p + 1) * hd]
                        };
                        axpy_f32(oh, vt, scores[i] * inv);
                    }
                }
                Ok(())
            })?;

        gemm_bf16_amx(w.wo.as_view(), &attn_out_b, t_len, update_b, w_f32_scratch)?;
        Ok(())
    }

    /// Stage 2 & Stage 6 (BigMoMo): Token-Grouped MoE Prefill & Verification!
    /// Groups all `T * 10` expert invocations by `expert_id` -> fetches each unique expert ONCE!
    pub(super) fn run_moe_batch_grouped(
        &self,
        w: &MoeWeights<'_>,
        shortcut_b: &[f32], // [T, dim]
        cur_b: &[f32],      // [T, dim]
        t_len: usize,
        update_b: &mut [f32], // [T, dim]
        w_f32_scratch: &mut Vec<f32>,
    ) -> Result<()> {
        let ne = self.params.moe.num_experts;
        let lat = self.params.moe.expert_latent_dim;
        let eh = self.params.moe.expert_hidden_dim;
        let dim = self.params.dim;
        let eps = self.params.norm_eps;
        let clamp = self.params.squared_relu_tanh_clamp_scale;

        let mut rlogits_b = memory::try_vec(t_len * ne, 0.0f32, "MoE batch router")?;
        let mut latent_in_b = memory::try_vec(t_len * lat, 0.0f32, "MoE batch latent")?;
        gemm_bf16_amx(
            w.gate.as_view(),
            shortcut_b,
            t_len,
            &mut rlogits_b,
            w_f32_scratch,
        )?;
        gemm_bf16_amx(
            w.down_proj.as_view(),
            shortcut_b,
            t_len,
            &mut latent_in_b,
            w_f32_scratch,
        )?;

        // Bucket tokens by expert_id (`0..512`)!
        let mut buckets: Vec<Vec<(usize, f32)>> =
            memory::try_vec_with_capacity(ne, "MoE batch buckets")?;
        buckets.resize_with(ne, Vec::new);
        for ti in 0..t_len {
            let (top_ids, weights, topk) =
                self.select_moe_topk(&rlogits_b[ti * ne..(ti + 1) * ne], &w.router_biases);
            for k in 0..topk {
                let bucket = &mut buckets[top_ids[k]];
                bucket
                    .try_reserve(1)
                    .map_err(|e| anyhow::anyhow!("failed to reserve MoE bucket entry: {e}"))?;
                bucket.push((ti, weights[k]));
            }
        }

        // Execute each UNIQUE active expert AT MOST ONCE in parallel using batched AMX MXFP4 GEMM!
        let active: Vec<(usize, &[(usize, f32)])> = buckets
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.is_empty())
            .map(|(eid, b)| (eid, b.as_slice()))
            .collect();

        let moe_idx = w.moe_idx;
        let expert_store = &self.expert_store;
        let partials: Vec<Vec<(usize, f32, Vec<f32>)>> = active
            .par_iter()
            .map(|&(eid, items)| -> Result<Vec<(usize, f32, Vec<f32>)>> {
                let b_len = items.len();
                let exp = expert_store.get_expert(moe_idx, eid)?;
                let mut scale_buf = Vec::new();
                let mut x_pack = memory::try_vec(b_len * lat, 0.0f32, "MoE batch expert x")?;
                for (bi, &(ti, _)) in items.iter().enumerate() {
                    x_pack[bi * lat..(bi + 1) * lat]
                        .copy_from_slice(&latent_in_b[ti * lat..(ti + 1) * lat]);
                }
                let mut w_scr = Vec::new();
                let mut hid = memory::try_vec(b_len * eh, 0.0f32, "MoE batch expert hidden")?;
                gemm_mxfp4_amx_serial(
                    &exp.w1_with_scratch(&mut scale_buf),
                    &x_pack,
                    b_len,
                    &mut hid,
                    &mut w_scr,
                )?;
                clamped_squared_relu_inplace(&mut hid, clamp);
                let mut eout = memory::try_vec(b_len * lat, 0.0f32, "MoE batch expert out")?;
                gemm_mxfp4_amx_serial(
                    &exp.w2_with_scratch(&mut scale_buf),
                    &hid,
                    b_len,
                    &mut eout,
                    &mut w_scr,
                )?;

                let mut res = memory::try_vec_with_capacity(b_len, "MoE batch expert results")?;
                for (bi, &(ti, wt)) in items.iter().enumerate() {
                    let mut row = memory::try_vec(lat, 0.0f32, "MoE batch expert row")?;
                    row.copy_from_slice(&eout[bi * lat..(bi + 1) * lat]);
                    res.push((ti, wt, row));
                }
                Ok(res)
            })
            .collect::<Result<Vec<_>>>()?;

        let mut latent_acc_b = memory::try_vec(t_len * lat, 0.0f32, "MoE batch latent acc")?;
        for list in partials {
            for (ti, wt, vec_out) in list {
                axpy_f32(&mut latent_acc_b[ti * lat..(ti + 1) * lat], &vec_out, wt);
            }
        }
        let mut latent_norm_b = memory::try_vec(t_len * lat, 0.0f32, "MoE batch latent norm")?;
        for ti in 0..t_len {
            rms_norm(
                &latent_acc_b[ti * lat..(ti + 1) * lat],
                &w.routed_norm,
                eps,
                &mut latent_norm_b[ti * lat..(ti + 1) * lat],
            );
        }
        let mut routed_out_b = memory::try_vec(t_len * dim, 0.0f32, "MoE batch routed out")?;
        gemm_bf16_amx(
            w.up_proj.as_view(),
            &latent_norm_b,
            t_len,
            &mut routed_out_b,
            w_f32_scratch,
        )?;

        // Batched shared expert on all T tokens!
        let mut sh_hid_b = memory::try_vec(t_len * eh, 0.0f32, "MoE batch shared hidden")?;
        let mut sh_out_b = memory::try_vec(t_len * dim, 0.0f32, "MoE batch shared out")?;
        gemm_bf16_amx(
            w.shared_w1.as_view(),
            cur_b,
            t_len,
            &mut sh_hid_b,
            w_f32_scratch,
        )?;
        clamped_squared_relu_inplace(&mut sh_hid_b, clamp);
        gemm_bf16_amx(
            w.shared_w2.as_view(),
            &sh_hid_b,
            t_len,
            &mut sh_out_b,
            w_f32_scratch,
        )?;

        for i in 0..t_len * dim {
            update_b[i] = sh_out_b[i] + routed_out_b[i];
        }
        Ok(())
    }
}
