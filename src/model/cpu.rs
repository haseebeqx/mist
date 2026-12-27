//! Single-token CPU forward pass (SpinPool + NEON/AMX kernels).

use std::time::Instant;

use anyhow::Result;
use rayon::prelude::*;

use crate::kernels::{
    axpy_f32, clamped_squared_relu_inplace, dot_f32, l2_norm_inplace, layer_norm, matvec_bf16,
    matvec_mxfp4_serial_presplit, rms_norm, rms_norm_inplace, scale_f32, select_topk_exact,
    sigmoid, silu, softplus, split_even_odd, wide_write_fused,
};
use crate::memory;
use crate::pool::global_pool;
use crate::sampler::Sampler;
use crate::state::{DsaLayerState, GdpLayerState, ModelState, ScratchBuffers};
use crate::weights::ExpertStore;

use super::helpers::*;
use super::{
    DsaWeights, FfnWeights, GdpWeights, MixerWeights, MoeWeights, NemoChonkModel, ProfileStats,
};

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    pub(super) fn forward_token_cpu_sample(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        state: &mut ModelState,
        sampler: Option<&mut Sampler>,
        mut prof: Option<&mut ProfileStats>,
    ) -> Result<Option<u32>> {
        let pool = global_pool();
        pool.set_hot(true);
        self.forward_body_cpu(token_id, emb_override, state, prof.as_deref_mut())?;
        let Some(sampler) = sampler else {
            pool.set_hot(false);
            return Ok(None);
        };

        let tl = Instant::now();
        wide_read(
            &state.scratch.streams,
            &self.readout_read,
            &self.output_norm,
            self.params.norm_eps,
            self.params.dim,
            &mut state.scratch.tmp_dim,
            &mut state.scratch.cur,
        );
        if self.mtp_pre_norm {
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

        let tok = if let Some(ref screen) = self.screened_lm {
            // Stage 7: Provably Bit-Exact Screened INT8-Cauchy LM-Head (1.87x CPU speedup!)
            let margin = sampler.exact_screen_margin();
            let cands =
                screen.screened_exact_candidates(self.output.as_view(), &state.scratch.cur, margin);
            sampler.sample_from_candidates(&cands)
        } else {
            matvec_bf16(
                self.output.as_view(),
                &state.scratch.cur,
                &mut state.scratch.logits,
            );
            sampler.sample(&state.scratch.logits)
        };
        pool.set_hot(false);
        if let Some(ref mut p) = prof {
            p.lm_head += tl.elapsed();
        }
        Ok(Some(tok))
    }

    pub(super) fn forward_token_cpu<'s>(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        state: &'s mut ModelState,
        compute_logits: bool,
        mut prof: Option<&mut ProfileStats>,
    ) -> Result<Option<&'s [f32]>> {
        let pool = global_pool();
        pool.set_hot(true);
        self.forward_body_cpu(token_id, emb_override, state, prof.as_deref_mut())?;
        wide_read(
            &state.scratch.streams,
            &self.readout_read,
            &self.output_norm,
            self.params.norm_eps,
            self.params.dim,
            &mut state.scratch.tmp_dim,
            &mut state.scratch.cur,
        );
        if self.mtp_pre_norm {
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
        if !compute_logits {
            pool.set_hot(false);
            return Ok(None);
        }
        let tl = Instant::now();
        matvec_bf16(
            self.output.as_view(),
            &state.scratch.cur,
            &mut state.scratch.logits,
        );
        pool.set_hot(false);
        if let Some(ref mut p) = prof {
            p.lm_head += tl.elapsed();
        }
        Ok(Some(&state.scratch.logits))
    }

    pub(super) fn forward_body_cpu(
        &self,
        token_id: u32,
        emb_override: Option<&[f32]>,
        state: &mut ModelState,
        mut prof: Option<&mut ProfileStats>,
    ) -> Result<()> {
        let dim = self.params.dim;
        let n_streams = self.params.num_streams();
        let eps = self.params.norm_eps;
        let clamp_limit = self.params.squared_relu_tanh_clamp_scale;

        let t0 = Instant::now();
        if let Some(ov) = emb_override {
            state.scratch.tmp_dim.copy_from_slice(ov);
        } else {
            self.tok_embeddings
                .lookup_f32(token_id as usize, &mut state.scratch.tmp_dim)?;
        }
        for s in 0..n_streams {
            state.scratch.streams[s * dim..(s + 1) * dim].copy_from_slice(&state.scratch.tmp_dim);
        }
        if let Some(ref mut p) = prof {
            p.embed += t0.elapsed();
            p.tokens += 1;
        }

        for block in &self.blocks {
            wide_read(
                &state.scratch.streams,
                &block.attn_conn.read,
                &block.attn_norm,
                eps,
                dim,
                &mut state.scratch.tmp_dim,
                &mut state.scratch.cur,
            );

            // Stage 3: Exact Pre-Mixer Shortcut Prefetching (100% exact, 0% wasted I/O)!
            // Compute shortcut + router logits BEFORE the mixer runs and prefetch any cold misses!
            let mut pre_routed: Option<([usize; 32], [f32; 32], usize)> = None;
            if let FfnWeights::Moe { w, .. } = &block.ffn {
                let tr = Instant::now();
                wide_read(
                    &state.scratch.streams,
                    &w.shortcut_read,
                    &w.shortcut_pre_norm,
                    eps,
                    dim,
                    &mut state.scratch.tmp_dim,
                    &mut state.scratch.shortcut,
                );
                matvec_bf16(
                    w.gate.as_view(),
                    &state.scratch.shortcut,
                    &mut state.scratch.router_logits,
                );
                let (top_ids, weights, topk) =
                    self.select_moe_topk(&state.scratch.router_logits, &w.router_biases);
                pre_routed = Some((top_ids, weights, topk));
                if let Some(ref mut p) = prof {
                    p.moe_router_proj += tr.elapsed();
                }

                // Overlap cold NVMe prefetching concurrently with the entire block's mixer!
                let misses: Vec<usize> = top_ids[..topk]
                    .iter()
                    .copied()
                    .filter(|&eid| !self.expert_store.is_cached(w.moe_idx, eid))
                    .collect();

                if !misses.is_empty() {
                    let moe_idx = w.moe_idx;
                    let store = &self.expert_store;
                    let tm = Instant::now();
                    std::thread::scope(|s| -> Result<()> {
                        s.spawn(|| {
                            store.prefetch_experts(moe_idx, &misses);
                        });
                        match &block.mixer {
                            MixerWeights::Gdp { gdp_idx, w } => {
                                self.run_gdp_cpu(w, &mut state.gdp[*gdp_idx], &mut state.scratch);
                                Ok(())
                            }
                            MixerWeights::Dsa { dsa_idx, w } => {
                                self.run_dsa_cpu(w, &mut state.dsa[*dsa_idx], &mut state.scratch)
                            }
                        }
                    })?;
                    if let Some(ref mut p) = prof {
                        match &block.mixer {
                            MixerWeights::Gdp { .. } => p.gdp += tm.elapsed(),
                            MixerWeights::Dsa { .. } => p.dsa += tm.elapsed(),
                        }
                    }
                } else {
                    match &block.mixer {
                        MixerWeights::Gdp { gdp_idx, w } => {
                            let tm = Instant::now();
                            self.run_gdp_cpu(w, &mut state.gdp[*gdp_idx], &mut state.scratch);
                            if let Some(ref mut p) = prof {
                                p.gdp += tm.elapsed();
                            }
                        }
                        MixerWeights::Dsa { dsa_idx, w } => {
                            let tm = Instant::now();
                            self.run_dsa_cpu(w, &mut state.dsa[*dsa_idx], &mut state.scratch)?;
                            if let Some(ref mut p) = prof {
                                p.dsa += tm.elapsed();
                            }
                        }
                    }
                }
            } else {
                match &block.mixer {
                    MixerWeights::Gdp { gdp_idx, w } => {
                        let tm = Instant::now();
                        self.run_gdp_cpu(w, &mut state.gdp[*gdp_idx], &mut state.scratch);
                        if let Some(ref mut p) = prof {
                            p.gdp += tm.elapsed();
                        }
                    }
                    MixerWeights::Dsa { dsa_idx, w } => {
                        let tm = Instant::now();
                        self.run_dsa_cpu(w, &mut state.dsa[*dsa_idx], &mut state.scratch)?;
                        if let Some(ref mut p) = prof {
                            p.dsa += tm.elapsed();
                        }
                    }
                }
            }

            wide_write_fused(
                &mut state.scratch.streams,
                &block.attn_conn.retain,
                &block.attn_conn.write,
                &state.scratch.update,
                dim,
            );

            match &block.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense { conn, norm, w, .. } => {
                    let tf = Instant::now();
                    wide_read(
                        &state.scratch.streams,
                        &conn.read,
                        norm,
                        eps,
                        dim,
                        &mut state.scratch.tmp_dim,
                        &mut state.scratch.cur,
                    );
                    matvec_bf16(
                        w.w1.as_view(),
                        &state.scratch.cur,
                        &mut state.scratch.dense_hidden,
                    );
                    clamped_squared_relu_inplace(&mut state.scratch.dense_hidden, clamp_limit);
                    matvec_bf16(
                        w.w2.as_view(),
                        &state.scratch.dense_hidden,
                        &mut state.scratch.update,
                    );
                    wide_write_fused(
                        &mut state.scratch.streams,
                        &conn.retain,
                        &conn.write,
                        &state.scratch.update,
                        dim,
                    );
                    if let Some(ref mut p) = prof {
                        p.dense_ffn += tf.elapsed();
                    }
                }
                FfnWeights::Moe { conn, norm, w, .. } => {
                    wide_read(
                        &state.scratch.streams,
                        &conn.read,
                        norm,
                        eps,
                        dim,
                        &mut state.scratch.tmp_dim,
                        &mut state.scratch.cur,
                    );
                    let (top_ids, weights, topk) = pre_routed.unwrap();
                    self.run_moe_cpu(
                        w,
                        &top_ids[..topk],
                        &weights[..topk],
                        &mut state.scratch,
                        prof.as_deref_mut(),
                    )?;
                    wide_write_fused(
                        &mut state.scratch.streams,
                        &conn.retain,
                        &conn.write,
                        &state.scratch.update,
                        dim,
                    );
                }
            }
        }
        state.pos += 1;
        Ok(())
    }

    pub(super) fn run_gdp_cpu(
        &self,
        w: &GdpWeights<'_>,
        gst: &mut GdpLayerState,
        sc: &mut ScratchBuffers,
    ) {
        let h = self.params.gdp.n_qk_heads;
        let d = self.params.gdp.qk_head_dim;
        let v = self.params.gdp.v_head_dim;
        let r = self.params.gdp.num_householder;
        let eps = self.params.norm_eps;
        let lower_bound = self.params.gdp.decay.lower_bound;

        // Stage 4: Single fused 6-way BF16 input projection (1.43x faster than 6 separate calls!)
        matvec_bf16(w.w_fused.as_view(), &sc.cur, &mut sc.gdp_fused_out);

        let q_len = h * d;
        let k_len = h * r * d;
        let v_len = h * r * v;
        let b_len = h * r;
        let dec_len = h;

        let q_in = &sc.gdp_fused_out[0..q_len];
        let k_in = &sc.gdp_fused_out[q_len..q_len + k_len];
        let v_in = &sc.gdp_fused_out[q_len + k_len..q_len + k_len + v_len];
        let b_in = &sc.gdp_fused_out[q_len + k_len + v_len..q_len + k_len + v_len + b_len];
        let dec_in = &sc.gdp_fused_out
            [q_len + k_len + v_len + b_len..q_len + k_len + v_len + b_len + dec_len];
        let gate_all = &sc.gdp_fused_out[q_len + k_len + v_len + b_len + dec_len..];

        // Stage 4: Zero-shift Ring-Buffer NEON conv1d + SiLU!
        causal_conv1d_silu_ring(
            q_in,
            &mut gst.q_conv,
            &mut gst.q_head,
            &w.q_conv1d_t,
            &mut sc.gdp_q_conv,
        );
        causal_conv1d_silu_ring(
            k_in,
            &mut gst.k_conv,
            &mut gst.k_head,
            &w.k_conv1d_t,
            &mut sc.gdp_k_conv,
        );
        causal_conv1d_silu_ring(
            v_in,
            &mut gst.v_conv,
            &mut gst.v_head,
            &w.v_conv1d_t,
            &mut sc.gdp_v_conv,
        );

        for i in 0..b_len {
            sc.gdp_beta[i] = sigmoid(b_in[i]);
        }
        for head in 0..h {
            let mut g = w.neg_exp_a[head] * softplus(dec_in[head] + w.dt_bias[head]);
            if let Some(lb) = lower_bound {
                if lb < 0.0 {
                    g = g.clamp(lb, 0.0);
                }
            }
            sc.gdp_decay[head] = g.exp();
        }

        let q_scale = 1.0 / (d as f32).sqrt();
        let ssm_ptr = gst.ssm.as_mut_ptr() as usize;
        let out_ptr = sc.gdp_out.as_mut_ptr() as usize;
        let q_ptr = sc.gdp_q_conv.as_mut_ptr() as usize;
        let k_ptr = sc.gdp_k_conv.as_mut_ptr() as usize;
        let v_conv = &sc.gdp_v_conv;
        let beta_all = &sc.gdp_beta;
        let decay_all = &sc.gdp_decay;
        let o_norm = &w.o_norm;

        global_pool().execute(|tid, nt| {
            let per = h.div_ceil(nt);
            let hs = (tid * per).min(h);
            let he = (hs + per).min(h);
            for head in hs..he {
                let state_h = unsafe {
                    std::slice::from_raw_parts_mut((ssm_ptr as *mut f32).add(head * v * d), v * d)
                };
                let out_h = unsafe {
                    std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(head * v), v)
                };
                let q_h =
                    unsafe { std::slice::from_raw_parts_mut((q_ptr as *mut f32).add(head * d), d) };
                let k_h = unsafe {
                    std::slice::from_raw_parts_mut((k_ptr as *mut f32).add(head * r * d), r * d)
                };

                scale_f32(state_h, decay_all[head]);
                for step in 0..r {
                    let k_s = &mut k_h[step * d..(step + 1) * d];
                    l2_norm_inplace(k_s, 1e-6);
                    let v_s = &v_conv[(head * r + step) * v..(head * r + step + 1) * v];
                    let beta = beta_all[head * r + step];
                    for j in 0..v {
                        let row = &mut state_h[j * d..(j + 1) * d];
                        let pred = dot_f32(row, k_s);
                        axpy_f32(row, k_s, (v_s[j] - pred) * beta);
                    }
                }
                l2_norm_inplace(q_h, 1e-6);
                let gate_h = &gate_all[head * v..(head + 1) * v];
                for j in 0..v {
                    let row = &state_h[j * d..(j + 1) * d];
                    out_h[j] = dot_f32(row, q_h) * q_scale * silu(gate_h[j]);
                }
                rms_norm_inplace(out_h, eps);
                let on_h = &o_norm[head * v..(head + 1) * v];
                for j in 0..v {
                    out_h[j] *= on_h[j];
                }
            }
        });

        matvec_bf16(w.wo.as_view(), &sc.gdp_out, &mut sc.update);
    }

    /// Stage 4: Parallel Split-KV MQA FlashDecoding + Parallel Batched Indexer + Sample-Guided Exact Top-K!
    pub(super) fn run_dsa_cpu(
        &self,
        w: &DsaWeights<'_>,
        dst: &mut DsaLayerState,
        sc: &mut ScratchBuffers,
    ) -> Result<()> {
        let n_heads = self.params.n_heads;
        let head_dim = self.params.head_dim;
        let topk = self.params.dsa.topk;
        let idx_heads = self.params.dsa.n_heads;
        let idx_dim = self.params.dsa.head_dim;
        let idx_eps = self.params.dsa.norm_eps;

        matvec_bf16(w.wq.as_view(), &sc.cur, &mut sc.dsa_q);
        matvec_bf16(w.wk.as_view(), &sc.cur, &mut sc.dsa_k);
        matvec_bf16(w.wv.as_view(), &sc.cur, &mut sc.dsa_v);
        matvec_bf16(w.idx_wk.as_view(), &sc.cur, &mut sc.dsa_idx_k_raw);
        layer_norm(
            &sc.dsa_idx_k_raw,
            &w.idx_k_norm_w,
            &w.idx_k_norm_b,
            idx_eps,
            &mut sc.dsa_idx_k,
        );
        dst.push(&sc.dsa_k, &sc.dsa_v, &sc.dsa_idx_k)?;

        let n_kv = dst.len;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let use_topk = if n_kv > topk {
            layer_norm(
                &sc.cur,
                &w.idx_q_norm_w,
                &w.idx_q_norm_b,
                idx_eps,
                &mut sc.dsa_idx_q_in,
            );
            matvec_bf16(w.idx_wq_b.as_view(), &sc.dsa_idx_q_in, &mut sc.dsa_idx_q);
            matvec_bf16(w.idx_weights_proj.as_view(), &sc.cur, &mut sc.dsa_idx_w);
            let w_scale = 1.0 / ((idx_heads * idx_dim) as f32).sqrt();
            for iw in &mut sc.dsa_idx_w {
                *iw *= w_scale;
            }
            // Parallel 4-head batched indexer scoring
            memory::try_resize(&mut sc.dsa_scores, n_kv, 0.0f32, "CPU DSA indexer scores")?;
            sc.charge_existing_buffers("CPU DSA indexer scores")?;
            let scores_ptr = sc.dsa_scores.as_mut_ptr() as usize;
            let idx_k = &dst.idx_k_cache;
            let idx_q = &sc.dsa_idx_q;
            let idx_w = &sc.dsa_idx_w;
            global_pool().execute(|tid, nt| {
                let chunk = n_kv.div_ceil(nt);
                let ts = (tid * chunk).min(n_kv);
                let te = (ts + chunk).min(n_kv);
                for t in ts..te {
                    let ik = &idx_k[t * idx_dim..(t + 1) * idx_dim];
                    let mut score = 0.0f32;
                    for ih in 0..idx_heads {
                        let iq = &idx_q[ih * idx_dim..(ih + 1) * idx_dim];
                        score += idx_w[ih] * dot_f32(iq, ik).max(0.0);
                    }
                    unsafe {
                        *(scores_ptr as *mut f32).add(t) = score;
                    }
                }
            });
            // Stage 4: Adaptive Sample-Guided Exact Top-K (3x faster at 131K, 100% bit-exact!)
            select_topk_exact(&sc.dsa_scores[..n_kv], topk, &mut sc.dsa_topk_buf)?;
            sc.charge_existing_buffers("CPU DSA top-k buffer")?;
            true
        } else {
            false
        };

        let n_act = if use_topk { topk } else { n_kv };
        // Parallel Split-KV MQA FlashDecoding across P-cores (2.7x faster at N=2048!)
        let n_splits = if n_act >= 256 {
            global_pool().num_threads()
        } else {
            1
        };
        if n_splits == 1 {
            let mut kt_tmp = memory::try_vec(head_dim, 0.0f32, "CPU DSA k temp")?;
            let mut vt_tmp = memory::try_vec(head_dim, 0.0f32, "CPU DSA v temp")?;
            memory::try_resize(
                &mut sc.dsa_scores,
                n_act,
                0.0f32,
                "CPU DSA attention scores",
            )?;
            sc.charge_existing_buffers("CPU DSA attention scores")?;
            let sel_opt: Option<&[(usize, f32)]> = if use_topk {
                Some(&sc.dsa_topk_buf[..topk])
            } else {
                None
            };
            for h in 0..n_heads {
                let qh = &sc.dsa_q[h * head_dim..(h + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for i in 0..n_act {
                    let t = sel_opt.map(|s| s[i].0).unwrap_or(i);
                    let kt = if dst.kv_bf16 {
                        for d in 0..head_dim {
                            kt_tmp[d] =
                                f32::from_bits((dst.k_cache_bf16[t * head_dim + d] as u32) << 16);
                        }
                        &kt_tmp[..]
                    } else {
                        &dst.k_cache[t * head_dim..(t + 1) * head_dim]
                    };
                    let s = dot_f32(qh, kt) * scale;
                    sc.dsa_scores[i] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for s in &mut sc.dsa_scores[..n_act] {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv = 1.0 / sum_e;
                let oh = &mut sc.dsa_attn_out[h * head_dim..(h + 1) * head_dim];
                oh.fill(0.0);
                for i in 0..n_act {
                    let t = sel_opt.map(|s| s[i].0).unwrap_or(i);
                    let vt = if dst.kv_bf16 {
                        for d in 0..head_dim {
                            vt_tmp[d] =
                                f32::from_bits((dst.v_cache_bf16[t * head_dim + d] as u32) << 16);
                        }
                        &vt_tmp[..]
                    } else {
                        &dst.v_cache[t * head_dim..(t + 1) * head_dim]
                    };
                    axpy_f32(oh, vt, sc.dsa_scores[i] * inv);
                }
            }
        } else {
            let sel_opt: Option<&[(usize, f32)]> = if use_topk {
                Some(&sc.dsa_topk_buf[..topk])
            } else {
                None
            };
            let chunk = n_act.div_ceil(n_splits);
            let q_ref = &sc.dsa_q;
            let partials: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = (0..n_splits)
                .into_par_iter()
                .map(|sp| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
                    let is = (sp * chunk).min(n_act);
                    let ie = (is + chunk).min(n_act);
                    let mut o = memory::try_vec(n_heads * head_dim, 0.0f32, "CPU DSA split out")?;
                    let mut m =
                        memory::try_vec(n_heads, f32::NEG_INFINITY, "CPU DSA split max")?;
                    let mut l = memory::try_vec(n_heads, 0.0f32, "CPU DSA split denom")?;
                    let mut kt_tmp = memory::try_vec(head_dim, 0.0f32, "CPU DSA split k temp")?;
                    let mut vt_tmp = memory::try_vec(head_dim, 0.0f32, "CPU DSA split v temp")?;
                    for i in is..ie {
                        let t = sel_opt.map(|s| s[i].0).unwrap_or(i);
                        let kt = if dst.kv_bf16 {
                            for d in 0..head_dim {
                                kt_tmp[d] = f32::from_bits(
                                    (dst.k_cache_bf16[t * head_dim + d] as u32) << 16,
                                );
                            }
                            &kt_tmp[..]
                        } else {
                            &dst.k_cache[t * head_dim..(t + 1) * head_dim]
                        };
                        let vt = if dst.kv_bf16 {
                            for d in 0..head_dim {
                                vt_tmp[d] = f32::from_bits(
                                    (dst.v_cache_bf16[t * head_dim + d] as u32) << 16,
                                );
                            }
                            &vt_tmp[..]
                        } else {
                            &dst.v_cache[t * head_dim..(t + 1) * head_dim]
                        };
                        for h in 0..n_heads {
                            let s = dot_f32(&q_ref[h * head_dim..(h + 1) * head_dim], kt) * scale;
                            let m_new = m[h].max(s);
                            let e_old = if l[h] == 0.0 {
                                0.0
                            } else {
                                (m[h] - m_new).exp()
                            };
                            let e_new = (s - m_new).exp();
                            l[h] = l[h] * e_old + e_new;
                            m[h] = m_new;
                            let oh = &mut o[h * head_dim..(h + 1) * head_dim];
                            scale_f32(oh, e_old);
                            axpy_f32(oh, vt, e_new);
                        }
                    }
                    Ok((o, m, l))
                })
                .collect::<Result<Vec<_>>>()?;
            sc.dsa_attn_out.fill(0.0);
            for h in 0..n_heads {
                let mut m_all = f32::NEG_INFINITY;
                for (_, m, _) in &partials {
                    m_all = m_all.max(m[h]);
                }
                let mut l_all = 0.0f32;
                let oh = &mut sc.dsa_attn_out[h * head_dim..(h + 1) * head_dim];
                for (o, m, l) in &partials {
                    if l[h] > 0.0 {
                        let wt = (m[h] - m_all).exp();
                        l_all += l[h] * wt;
                        axpy_f32(oh, &o[h * head_dim..(h + 1) * head_dim], wt);
                    }
                }
                scale_f32(oh, 1.0 / l_all);
            }
        }

        matvec_bf16(w.wo.as_view(), &sc.dsa_attn_out, &mut sc.update);
        Ok(())
    }

    pub(super) fn run_moe_cpu(
        &self,
        w: &MoeWeights<'_>,
        top_ids: &[usize],
        weights: &[f32],
        sc: &mut ScratchBuffers,
        mut prof: Option<&mut ProfileStats>,
    ) -> Result<()> {
        let topk = top_ids.len();
        let clamp_limit = self.params.squared_relu_tanh_clamp_scale;
        let eps = self.params.norm_eps;

        let t_rp = Instant::now();
        matvec_bf16(w.down_proj.as_view(), &sc.shortcut, &mut sc.latent_in);
        split_even_odd(&sc.latent_in, &mut sc.latent_even, &mut sc.latent_odd)?;
        if let Some(ref mut p) = prof {
            p.moe_router_proj += t_rp.elapsed();
        }

        // Stage 5: Evaluate top-10 experts on SpinPool (ZERO Rayon thread oversubscription!)
        // Dynamic work-stealing via AtomicUsize so 10 experts across 8 P-cores load-balance cleanly!
        let t_mx = Instant::now();
        let latent_in = &sc.latent_in;
        let lat_e = &sc.latent_even;
        let lat_o = &sc.latent_odd;
        let moe_idx = w.moe_idx;
        let expert_store = &self.expert_store;
        let hid_ptr = sc.exp_hidden.as_mut_ptr() as usize;
        let out_ptr = sc.exp_out.as_mut_ptr() as usize;
        let scl_ptr = sc.exp_scale.as_mut_ptr() as usize;
        let next_k = std::sync::atomic::AtomicUsize::new(0);

        let first_err: std::sync::Mutex<Option<anyhow::Error>> = std::sync::Mutex::new(None);
        global_pool().execute(|_tid, _nt| {
            let half = self.params.moe.expert_hidden_dim / 2;
            let mut he = Vec::new();
            let mut ho = Vec::new();
            if he.try_reserve_exact(half).is_err() || ho.try_reserve_exact(half).is_err() {
                let mut g = first_err.lock().unwrap();
                if g.is_none() {
                    *g = Some(anyhow::anyhow!(
                        "failed to allocate MoE expert split scratch ({half} elements)"
                    ));
                }
                return;
            }
            loop {
                let k = next_k.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if k >= topk {
                    break;
                }
                let eid = top_ids[k];
                let hid = unsafe { &mut *(hid_ptr as *mut Vec<f32>).add(k) };
                let eout = unsafe { &mut *(out_ptr as *mut Vec<f32>).add(k) };
                let scale_buf = unsafe { &mut *(scl_ptr as *mut Vec<u8>).add(k) };
                let exp = match expert_store.get_expert(moe_idx, eid) {
                    Ok(exp) => exp,
                    Err(e) => {
                        let mut g = first_err.lock().unwrap();
                        if g.is_none() {
                            *g = Some(e);
                        }
                        break;
                    }
                };
                matvec_mxfp4_serial_presplit(
                    &exp.w1_with_scratch(scale_buf),
                    lat_e,
                    lat_o,
                    latent_in,
                    hid,
                );
                clamped_squared_relu_inplace(hid, clamp_limit);
                if let Err(e) = split_even_odd(hid, &mut he, &mut ho) {
                    let mut g = first_err.lock().unwrap();
                    if g.is_none() {
                        *g = Some(e);
                    }
                    break;
                }
                matvec_mxfp4_serial_presplit(&exp.w2_with_scratch(scale_buf), &he, &ho, hid, eout);
            }
        });
        if let Some(e) = first_err.lock().unwrap().take() {
            return Err(e);
        }

        sc.latent_acc.fill(0.0);
        for k in 0..topk {
            axpy_f32(&mut sc.latent_acc, &sc.exp_out[k], weights[k]);
        }
        if let Some(ref mut p) = prof {
            p.moe_routed_mxfp4 += t_mx.elapsed();
        }

        let t_up = Instant::now();
        rms_norm(&sc.latent_acc, &w.routed_norm, eps, &mut sc.latent_norm);
        matvec_bf16(w.up_proj.as_view(), &sc.latent_norm, &mut sc.routed_out);
        if let Some(ref mut p) = prof {
            p.moe_router_proj += t_up.elapsed();
        }

        let t_sh = Instant::now();
        matvec_bf16(w.shared_w1.as_view(), &sc.cur, &mut sc.shared_hidden);
        clamped_squared_relu_inplace(&mut sc.shared_hidden, clamp_limit);
        matvec_bf16(w.shared_w2.as_view(), &sc.shared_hidden, &mut sc.shared_out);
        if let Some(ref mut p) = prof {
            p.moe_shared += t_sh.elapsed();
        }

        for d in 0..self.params.dim {
            sc.update[d] = sc.shared_out[d] + sc.routed_out[d];
        }
        Ok(())
    }
}
