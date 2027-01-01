//! Production multi-session continuous batched decode & speculative verify engine on Direct Metal 3/4.
//!
//! Executes `B >= 2` independent sessions in a single strictly-lossless (`fastMathEnabled = NO`)
//! forward pass, supporting both:
//! - Standard continuous batched decode (`t_i == 1` token per session), and
//! - Batched speculative verification (`mtp_batch`, `t_i = 1 + k_i ∈ 1..=4` tokens per session).
//!
//! Optimizations (all strictly bit-exact with single-token `T = 1` decode):
//! - Zero-CPU-sync `GpuFullLayer` GPU-bucketed MoE dispatch (`moe_verify_bucket_k` +
//!   `mxfp4_gather_indexed_verify_k` with automatic `<= 4` slot chunking) when all 512 experts of a
//!   layer are resident in unified memory and `MTLResidencySet` is active.
//! - Full Mixer ‖ Shortcut-MoE concurrent overlap (`MTLDispatchTypeConcurrent`) on `GpuFullLayer`
//!   and zero-miss warm `CpuSplit` GDP+MoE layers.
//! - Concurrent same-input projection fan-out (`wq ‖ idx_wk ‖ idx_weights_proj`, `down_proj ‖
//!   shared_w1`, `cnt=1 ‖ cnt>=2` hit experts) and concurrent per-session GDP/DSA execution.

use std::sync::Arc;

use anyhow::{Context, Result};

use crate::lora::{LoraAdapter, LoraBlockSlot};
use crate::memory;
use crate::sampler::Sampler;
use crate::state::{MetalBatchDecodeScratch, ModelState};
use crate::weights::{ExpertBlob, ExpertStore};

use super::helpers::*;
use super::{FfnWeights, MixerWeights, NemoChonkModel, VerifyOutput};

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

    let both_raw = !singles.is_empty() && !smalls.is_empty();
    if both_raw {
        mist_mtl_begin_concurrent();
    }

    // Wave 1: W1 for all `cnt == 1` and `cnt ∈ 2..=4` experts concurrently.
    for chunk in singles.chunks(64) {
        let mut w1b = [std::ptr::null_mut(); 64];
        let mut w1o = [0u32; 64];
        let mut s1b = [std::ptr::null_mut(); 64];
        let mut s1o = [0u32; 64];
        let mut sl = [0u32; 64];
        for (i, e) in chunk.iter().enumerate() {
            w1b[i] = e.0;
            w1o[i] = e.1;
            s1b[i] = e.2;
            s1o[i] = e.3;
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
    }
    for chunk in smalls.chunks(64) {
        let mut w1b = [std::ptr::null_mut(); 64];
        let mut w1o = [0u32; 64];
        let mut s1b = [std::ptr::null_mut(); 64];
        let mut s1o = [0u32; 64];
        let mut st = [0u32; 64];
        let mut cn = [0u32; 64];
        for (i, e) in chunk.iter().enumerate() {
            w1b[i] = e.0;
            w1o[i] = e.1;
            s1b[i] = e.2;
            s1o[i] = e.3;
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
    }

    if both_raw {
        mist_mtl_concurrent_barrier();
    }

    // Wave 2: W2 for all `cnt == 1` and `cnt ∈ 2..=4` experts concurrently.
    for chunk in singles.chunks(64) {
        let mut w2b = [std::ptr::null_mut(); 64];
        let mut w2o = [0u32; 64];
        let mut s2b = [std::ptr::null_mut(); 64];
        let mut s2o = [0u32; 64];
        let mut sl = [0u32; 64];
        for (i, e) in chunk.iter().enumerate() {
            w2b[i] = e.4;
            w2o[i] = e.5;
            s2b[i] = e.6;
            s2o[i] = e.7;
            sl[i] = e.8;
        }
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
        let mut w2b = [std::ptr::null_mut(); 64];
        let mut w2o = [0u32; 64];
        let mut s2b = [std::ptr::null_mut(); 64];
        let mut s2o = [0u32; 64];
        let mut st = [0u32; 64];
        let mut cn = [0u32; 64];
        for (i, e) in chunk.iter().enumerate() {
            w2b[i] = e.4;
            w2o[i] = e.5;
            s2b[i] = e.6;
            s2o[i] = e.7;
            st[i] = e.8;
            cn[i] = e.9;
        }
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

    if both_raw {
        mist_mtl_end_concurrent();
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

/// Encode ONLY W1 or ONLY W2 of a raw/Pezzulli MoE expert group (used inside Mixer ‖ Shortcut-MoE
/// concurrent overlap waves).
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
unsafe fn encode_moe_group_batch_half(
    in_pack: &crate::metal::MtlBuf,
    out_pack: &crate::metal::MtlBuf,
    group: &[(Arc<ExpertBlob>, usize, usize)],
    is_w1: bool,
    m_rows: usize,
    k_cols: usize,
    clamp: f32,
) {
    use crate::metal::*;
    if group.is_empty() {
        return;
    }

    type SingleHalf = (*mut std::ffi::c_void, u32, *mut std::ffi::c_void, u32, u32);
    type SmallHalf = (
        *mut std::ffi::c_void,
        u32,
        *mut std::ffi::c_void,
        u32,
        u32,
        u32,
    );

    let mut singles: Vec<SingleHalf> = Vec::new();
    let mut smalls: Vec<SmallHalf> = Vec::new();
    let mut pezzulli_slices: Vec<(usize, usize, usize)> = Vec::new();

    for (gi, (blob, start_slot, cnt)) in group.iter().enumerate() {
        if let Some((wb, wo, sb, so)) = blob.metal_raw_ptrs(is_w1) {
            let mut off = 0usize;
            while off < *cnt {
                let take = (*cnt - off).min(4);
                let sl = (*start_slot + off) as u32;
                if take == 1 {
                    singles.push((wb, wo, sb, so, sl));
                } else {
                    smalls.push((wb, wo, sb, so, sl, take as u32));
                }
                off += take;
            }
        } else {
            let mut off = 0usize;
            while off < *cnt {
                let take = (*cnt - off).min(4);
                pezzulli_slices.push((gi, *start_slot + off, take));
                off += take;
            }
        }
    }

    let relu = if is_w1 { clamp } else { 0.0 };
    for chunk in singles.chunks(64) {
        let mut wb = [std::ptr::null_mut(); 64];
        let mut wo = [0u32; 64];
        let mut sb = [std::ptr::null_mut(); 64];
        let mut so = [0u32; 64];
        let mut sl = [0u32; 64];
        for (i, e) in chunk.iter().enumerate() {
            wb[i] = e.0;
            wo[i] = e.1;
            sb[i] = e.2;
            so[i] = e.3;
            sl[i] = e.4;
        }
        mist_mtl_enc_mxfp4_gather_gemv(
            wb.as_ptr(),
            wo.as_ptr(),
            sb.as_ptr(),
            so.as_ptr(),
            sl.as_ptr(),
            chunk.len() as u32,
            in_pack.raw(),
            out_pack.raw(),
            m_rows as u32,
            k_cols as u32,
            0,
            relu,
        );
    }
    for chunk in smalls.chunks(64) {
        let mut wb = [std::ptr::null_mut(); 64];
        let mut wo = [0u32; 64];
        let mut sb = [std::ptr::null_mut(); 64];
        let mut so = [0u32; 64];
        let mut st = [0u32; 64];
        let mut cn = [0u32; 64];
        for (i, e) in chunk.iter().enumerate() {
            wb[i] = e.0;
            wo[i] = e.1;
            sb[i] = e.2;
            so[i] = e.3;
            st[i] = e.4;
            cn[i] = e.5;
        }
        mist_mtl_enc_mxfp4_gather_gemm_batch(
            wb.as_ptr(),
            wo.as_ptr(),
            sb.as_ptr(),
            so.as_ptr(),
            st.as_ptr(),
            cn.as_ptr(),
            chunk.len() as u32,
            in_pack.raw(),
            out_pack.raw(),
            m_rows as u32,
            k_cols as u32,
            relu,
        );
    }
    for &(gi, start_slot, cnt) in &pezzulli_slices {
        let blob = &group[gi].0;
        let ok = if cnt == 1 {
            blob.encode_metal_gemv(
                is_w1,
                in_pack,
                start_slot * k_cols * 4,
                out_pack,
                start_slot * m_rows * 4,
                m_rows as u32,
                k_cols as u32,
                relu,
            )
        } else {
            blob.encode_metal_gemm_batch(
                is_w1,
                in_pack,
                start_slot * k_cols * 4,
                out_pack,
                start_slot * m_rows * 4,
                m_rows as u32,
                k_cols as u32,
                cnt as u32,
                relu,
            )
        };
        debug_assert!(ok);
    }
}

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    /// Advance `B` concurrent sessions by 1 decode token each and sample each session's next token.
    ///
    /// - On Metal with `B >= 2`, executes a unified batched GPU step with shared BF16 trunk GEMMs,
    ///   zero-CPU-sync `GpuFullLayer` MoE dispatch, Mixer ‖ Shortcut-MoE overlap, concurrent
    ///   GDP/DSA execution, and FlashSampling (all-greedy) or single-pass batched logits.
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
                let any_lm_lora = loras
                    .iter()
                    .any(|l| l.is_some_and(LoraAdapter::has_lm_head));
                let all_greedy =
                    samplers.iter().all(|s| s.can_use_fast_greedy_argmax()) && !any_lm_lora;
                let single_slices: Vec<&[u32]> = (0..b).map(|i| &tokens[i..i + 1]).collect();
                let out = self.forward_multi_step_metal(
                    states,
                    &single_slices,
                    loras,
                    batch_sc,
                    all_greedy,
                    None,
                )?;
                return match out {
                    VerifyOutput::GreedyTokens(toks) => Ok(toks),
                    VerifyOutput::FullLogits(all_logits) => {
                        let mut toks = Vec::with_capacity(b);
                        for (bi, sampler) in samplers.iter_mut().enumerate() {
                            toks.push(sampler.sample(&all_logits[bi]));
                        }
                        Ok(toks)
                    }
                };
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

    /// Execute ONE unified batched Metal speculative verification step across `B >= 2` concurrent
    /// sessions (`mtp_batch`), where session `bi` supplies `token_groups[bi]` of length
    /// `t_i = 1 + k_i ∈ 1..=4` and `sum(t_i) <= batch_sc.max_batch`.
    ///
    /// - Sessions with `t_i >= 2` capture in-flight GPU `MetalGdpSnap` rollback buffers so rejected
    ///   drafts roll back in `< 0.2 ms` with zero CPU state copies.
    /// - Output rows in `VerifyOutput` are concatenated in session order (`row_off[bi]..row_off[bi]+t_i`),
    ///   and per-session pre-norm hidden vectors are stored in `out_hiddens_pre_norm[bi]` (length `t_i`).
    /// - Strictly bit-exact with single-session `T = 1` decode and `B == 1` `verify_draft_batch`.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn verify_multi_draft_batch_with_lora(
        &self,
        states: &mut [&mut ModelState],
        token_groups: &[&[u32]],
        loras: &[Option<&LoraAdapter>],
        all_greedy: bool,
        batch_sc: &mut MetalBatchDecodeScratch,
        out_hiddens_pre_norm: &mut [Vec<Vec<f32>>],
    ) -> Result<VerifyOutput> {
        let b = states.len();
        anyhow::ensure!(
            b >= 2
                && b == token_groups.len()
                && b == loras.len()
                && b == out_hiddens_pre_norm.len(),
            "verify_multi_draft_batch_with_lora mismatched slice lengths"
        );
        self.forward_multi_step_metal(
            states,
            token_groups,
            loras,
            batch_sc,
            all_greedy,
            Some(out_hiddens_pre_norm),
        )
    }

    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn forward_multi_step_metal(
        &self,
        states: &mut [&mut ModelState],
        token_groups: &[&[u32]],
        loras: &[Option<&LoraAdapter>],
        sc: &mut MetalBatchDecodeScratch,
        all_greedy: bool,
        mut out_hiddens_pre_norm: Option<&mut [Vec<Vec<f32>>]>,
    ) -> Result<VerifyOutput> {
        use crate::metal::*;
        let b = states.len();
        let mut row_off: Vec<usize> = Vec::with_capacity(b);
        let mut t_total = 0usize;
        for (bi, grp) in token_groups.iter().enumerate() {
            anyhow::ensure!(
                !grp.is_empty() && grp.len() <= crate::state::MetalVerifyScratch::MAX_T,
                "session {bi} token group len {} out of bounds 1..={}",
                grp.len(),
                crate::state::MetalVerifyScratch::MAX_T
            );
            row_off.push(t_total);
            t_total += grp.len();
            if grp.len() >= 2 {
                states[bi]
                    .metal
                    .as_mut()
                    .context("Metal GPU state missing on concurrent session")?
                    .ensure_gdp_snaps(&self.params)?;
            }
        }
        anyhow::ensure!(
            t_total >= 2 && t_total <= sc.max_batch,
            "total multi-step rows {t_total} out of bounds for MetalBatchDecodeScratch (max={})",
            sc.max_batch
        );

        let dim = self.params.dim;
        let dim_u32 = dim as u32;
        let t_u32 = t_total as u32;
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

        // Expand per-session LoRA references to per-row LoRA references (`len == t_total`).
        let mut row_loras: Vec<Option<&LoraAdapter>> = Vec::with_capacity(t_total);
        for (bi, grp) in token_groups.iter().enumerate() {
            for _ in 0..grp.len() {
                row_loras.push(loras[bi]);
            }
        }
        let any_lora = row_loras.iter().any(Option::is_some);
        let max_lora_rank: usize = loras
            .iter()
            .filter_map(|opt| opt.map(|a| a.max_rank))
            .max()
            .unwrap_or(0);
        let lora_h = if max_lora_rank > 0 {
            Some(
                MtlBuf::alloc_cached(t_total * max_lora_rank * 4)
                    .context("MTL multi-LoRA intermediate scratch")?,
            )
        } else {
            None
        };

        // 1. Embed all `t_total` tokens into contiguous zero-copy `sc.streams` [t_total, 3, dim]
        {
            let s_slice = sc.streams.as_f32_mut();
            let mut emb_tmp = memory::try_vec(dim, 0.0f32, "Metal multi-step emb")?;
            let mut row = 0usize;
            for (bi, grp) in token_groups.iter().enumerate() {
                let emb_lora = loras[bi].and_then(|l| l.tok_embeddings.as_ref());
                for &tok in *grp {
                    self.tok_embeddings.lookup_f32(tok as usize, &mut emb_tmp)?;
                    if let Some(el) = emb_lora {
                        el.add_to_row(tok as usize, &mut emb_tmp);
                    }
                    for s in 0..n_streams {
                        let off = (row * n_streams + s) * dim;
                        s_slice[off..off + dim].copy_from_slice(&emb_tmp);
                    }
                    row += 1;
                }
            }
        }

        let mut step_live_blobs: Vec<Arc<ExpertBlob>> =
            memory::try_vec_with_capacity(t_total * topk_moe * 2, "Metal multi-step live blobs")?;
        let mut batch_open = false;

        for (block_idx, block) in self.blocks.iter().enumerate() {
            // Stage 3 Exact Pre-Mixer Shortcut Routing (unified across all `t_total` rows!):
            // - `GpuFullLayer`: when all 512 experts of this layer are RAM-resident (+ residency
            //   set active), bucket deterministically on GPU with ZERO CPU-GPU sync stalls!
            // - `CpuSplit`: commit router results so NVMe prefetch overlaps mixer + shared + hits.
            enum PreRoutedMulti {
                GpuFullLayer {
                    total_slots: usize,
                    moe_idx: usize,
                },
                CpuSplit {
                    total_slots: usize,
                    hit_blobs: Vec<(Arc<ExpertBlob>, usize, usize)>,
                    miss_active: Vec<(usize, usize, usize)>,
                    misses: Vec<usize>,
                },
            }
            let mut pre_routed: Option<PreRoutedMulti> = None;

            if let FfnWeights::Moe { w, .. } = &block.ffn {
                if has_residency_set() && ne <= 512 {
                    if let Some((all_blobs, addrs)) =
                        self.expert_store.snapshot_full_layer_gpu_ptrs(w.moe_idx)
                    {
                        let tbl_base = w.moe_idx * ne * 4;
                        let tbl = sc.layer_exp_table.as_u64_mut();
                        for (eid, a) in addrs.iter().enumerate() {
                            tbl[tbl_base + eid * 4] = a[0];
                            tbl[tbl_base + eid * 4 + 1] = a[1];
                            tbl[tbl_base + eid * 4 + 2] = a[2];
                            tbl[tbl_base + eid * 4 + 3] = a[3];
                        }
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
                                t_u32,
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
                                t_u32,
                            );
                            mist_mtl_enc_bf16_gemm_decode_off(
                                w.gate.mtl().unwrap().raw(),
                                sc.shortcut.raw(),
                                0,
                                sc.rlogits.raw(),
                                0,
                                ne as u32,
                                dim_u32,
                                t_u32,
                            );
                            encode_lora_multi_block_slot(
                                &row_loras,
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
                                t_u32,
                            );
                            mist_mtl_enc_moe_verify_bucket(
                                sc.router_top_ids.raw(),
                                sc.router_top_wts.raw(),
                                sc.slot_tok.raw(),
                                sc.tok_slots.raw(),
                                sc.tok_wts.raw(),
                                sc.verify_entries.raw(),
                                sc.verify_meta.raw(),
                                t_u32,
                                topk_moe as u32,
                                ne as u32,
                            );
                        }
                        step_live_blobs.extend(all_blobs);
                        pre_routed = Some(PreRoutedMulti::GpuFullLayer {
                            total_slots: t_total * topk_moe,
                            moe_idx: w.moe_idx,
                        });
                    }
                }

                if pre_routed.is_none() {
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
                            t_u32,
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
                            t_u32,
                        );
                        mist_mtl_enc_bf16_gemm_decode_off(
                            w.gate.mtl().unwrap().raw(),
                            sc.shortcut.raw(),
                            0,
                            sc.rlogits.raw(),
                            0,
                            ne as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_lora_multi_block_slot(
                            &row_loras,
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
                            t_u32,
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
                        for ti in 0..t_total {
                            for k in 0..topk_moe {
                                let eid = ids_s[ti * topk_moe + k] as usize;
                                let wt = wts_s[ti * topk_moe + k];
                                let bucket = &mut sc.buckets[eid];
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
                        let st_u32 = sc.slot_tok.as_u32_mut();
                        let ts_u32 = sc.tok_slots.as_u32_mut();
                        let tw_f32 = sc.tok_wts.as_f32_mut();
                        for (eid, items_b) in sc.buckets.iter().enumerate() {
                            if items_b.is_empty() {
                                continue;
                            }
                            let start_slot = slot_cursor;
                            for &(ti, k, wt) in items_b {
                                st_u32[slot_cursor] = ti as u32;
                                // Write in exact router-rank `k` order (bit-exact to T=1 decode!)
                                ts_u32[ti * topk_moe + k] = slot_cursor as u32;
                                tw_f32[ti * topk_moe + k] = wt;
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
                        "Metal multi-step hit blobs",
                    )?;
                    for &(eid, start_slot, cnt) in &hit_active {
                        let ew = self.expert_store.get_expert(w.moe_idx, eid)?;
                        if let Some(blob) = ew.blob() {
                            hit_blobs.push((Arc::clone(blob), start_slot, cnt));
                        }
                    }

                    pre_routed = Some(PreRoutedMulti::CpuSplit {
                        total_slots: slot_cursor,
                        hit_blobs,
                        miss_active,
                        misses,
                    });

                    unsafe {
                        mist_mtl_begin_batch();
                        batch_open = true;
                    }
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
                        t_u32,
                    );
                }
            }

            let moe_idx_opt = match &block.ffn {
                FfnWeights::Moe { w, .. } => Some(w.moe_idx),
                _ => None,
            };

            // Full Mixer || Shortcut-MoE concurrent overlap on GDP+MoE blocks when no LoRA is
            // active and all routed experts for this layer are RAM-resident (either `GpuFullLayer`
            // zero-sync OR warm zero-miss `CpuSplit`).
            let mut moe_overlapped = false;
            if !any_lora {
                if let (
                    MixerWeights::Gdp { gdp_idx, w: gw },
                    FfnWeights::Moe { w: mw, .. },
                    Some(pr),
                ) = (&block.mixer, &block.ffn, pre_routed.as_ref())
                {
                    let can_overlap = match pr {
                        PreRoutedMulti::GpuFullLayer { .. } => true,
                        PreRoutedMulti::CpuSplit { misses, .. } => misses.is_empty(),
                    };
                    if can_overlap {
                        unsafe {
                            mist_mtl_begin_concurrent();
                            // Wave 1: GDP w_fused || MoE down_proj
                            mist_mtl_enc_bf16_gemm_decode_off(
                                gw.w_fused.mtl().unwrap().raw(),
                                sc.cur.raw(),
                                0,
                                sc.gdp_fused.raw(),
                                0,
                                gdp_fused_rows as u32,
                                dim_u32,
                                t_u32,
                            );
                            mist_mtl_enc_bf16_gemm_decode_off(
                                mw.down_proj.mtl().unwrap().raw(),
                                sc.shortcut.raw(),
                                0,
                                sc.lat_in.raw(),
                                0,
                                lat as u32,
                                dim_u32,
                                t_u32,
                            );
                            mist_mtl_concurrent_barrier();

                            // Wave 2: All B sessions' 3x GDP conv1d || moe_gather (lat_in -> x_pack)
                            for (bi, st) in states.iter_mut().enumerate() {
                                let r0 = row_off[bi];
                                let ti_len = token_groups[bi].len();
                                let m_st = st.metal.as_mut().unwrap();
                                if ti_len == 1 {
                                    let base_f = r0 * gdp_fused_rows;
                                    let gst = &mut m_st.gdp[*gdp_idx];
                                    mist_mtl_enc_gdp_conv1d(
                                        sc.gdp_fused.raw(),
                                        (base_f + q_off_f) * 4,
                                        gst.q_conv.raw(),
                                        gw.m_q_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_q.raw(),
                                        r0 * q_len * 4,
                                        q_len as u32,
                                        gst.q_head,
                                    );
                                    mist_mtl_enc_gdp_conv1d(
                                        sc.gdp_fused.raw(),
                                        (base_f + k_off_f) * 4,
                                        gst.k_conv.raw(),
                                        gw.m_k_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_k.raw(),
                                        r0 * k_len * 4,
                                        k_len as u32,
                                        gst.k_head,
                                    );
                                    mist_mtl_enc_gdp_conv1d(
                                        sc.gdp_fused.raw(),
                                        (base_f + v_off_f) * 4,
                                        gst.v_conv.raw(),
                                        gw.m_v_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_v.raw(),
                                        r0 * v_len * 4,
                                        v_len as u32,
                                        gst.v_head,
                                    );
                                    gst.q_head = (gst.q_head + 1) % 3;
                                    gst.k_head = (gst.k_head + 1) % 3;
                                    gst.v_head = (gst.v_head + 1) % 3;
                                } else {
                                    let fused_byte_off = r0 * gdp_fused_rows * 4;
                                    let gst = &mut m_st.gdp[*gdp_idx];
                                    let snap = &m_st.gdp_snaps.as_ref().unwrap()[*gdp_idx];
                                    mist_mtl_enc_gdp_conv1d_batch_off(
                                        sc.gdp_fused.raw(),
                                        fused_byte_off,
                                        gst.q_conv.raw(),
                                        gw.m_q_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_q.raw(),
                                        r0 * q_len * 4,
                                        snap.q_conv.raw(),
                                        q_len as u32,
                                        gst.q_head,
                                        ti_len as u32,
                                        gdp_fused_rows as u32,
                                        q_off_f as u32,
                                        1,
                                    );
                                    mist_mtl_enc_gdp_conv1d_batch_off(
                                        sc.gdp_fused.raw(),
                                        fused_byte_off,
                                        gst.k_conv.raw(),
                                        gw.m_k_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_k.raw(),
                                        r0 * k_len * 4,
                                        snap.k_conv.raw(),
                                        k_len as u32,
                                        gst.k_head,
                                        ti_len as u32,
                                        gdp_fused_rows as u32,
                                        k_off_f as u32,
                                        1,
                                    );
                                    mist_mtl_enc_gdp_conv1d_batch_off(
                                        sc.gdp_fused.raw(),
                                        fused_byte_off,
                                        gst.v_conv.raw(),
                                        gw.m_v_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_v.raw(),
                                        r0 * v_len * 4,
                                        snap.v_conv.raw(),
                                        v_len as u32,
                                        gst.v_head,
                                        ti_len as u32,
                                        gdp_fused_rows as u32,
                                        v_off_f as u32,
                                        1,
                                    );
                                    gst.q_head = 0;
                                    gst.k_head = 0;
                                    gst.v_head = 0;
                                }
                            }
                            let total_slots = match pr {
                                PreRoutedMulti::GpuFullLayer { total_slots, .. }
                                | PreRoutedMulti::CpuSplit { total_slots, .. } => *total_slots,
                            };
                            mist_mtl_enc_moe_gather(
                                sc.lat_in.raw(),
                                sc.slot_tok.raw(),
                                sc.x_pack.raw(),
                                lat as u32,
                                total_slots as u32,
                            );
                            mist_mtl_concurrent_barrier();

                            // Wave 3: All B sessions' GDP recurrence || routed MXFP4 W1
                            for (bi, st) in states.iter_mut().enumerate() {
                                let r0 = row_off[bi];
                                let ti_len = token_groups[bi].len();
                                let m_st = st.metal.as_mut().unwrap();
                                if ti_len == 1 {
                                    let base_f = r0 * gdp_fused_rows;
                                    let gst = &mut m_st.gdp[*gdp_idx];
                                    mist_mtl_enc_gdp_recurrent_off(
                                        gst.ssm.raw(),
                                        sc.gdp_q.raw(),
                                        r0 * q_len * 4,
                                        sc.gdp_k.raw(),
                                        r0 * k_len * 4,
                                        sc.gdp_v.raw(),
                                        r0 * v_len * 4,
                                        sc.gdp_fused.raw(),
                                        (base_f + b_off_f) * 4,
                                        sc.gdp_fused.raw(),
                                        (base_f + dec_off_f) * 4,
                                        gw.m_neg_exp_a.as_ref().unwrap().raw(),
                                        gw.m_dt_bias.as_ref().unwrap().raw(),
                                        sc.gdp_fused.raw(),
                                        (base_f + gate_off_f) * 4,
                                        gw.m_o_norm.as_ref().unwrap().raw(),
                                        sc.gdp_out.raw(),
                                        r0 * h * v * 4,
                                        eps,
                                        lower_bnd,
                                    );
                                } else {
                                    let gst = &mut m_st.gdp[*gdp_idx];
                                    let snap = &m_st.gdp_snaps.as_ref().unwrap()[*gdp_idx];
                                    mist_mtl_enc_gdp_recurrent_batch_off(
                                        gst.ssm.raw(),
                                        sc.gdp_q.raw(),
                                        r0 * q_len * 4,
                                        sc.gdp_k.raw(),
                                        r0 * k_len * 4,
                                        sc.gdp_v.raw(),
                                        r0 * v_len * 4,
                                        sc.gdp_fused.raw(),
                                        r0 * gdp_fused_rows * 4,
                                        gw.m_neg_exp_a.as_ref().unwrap().raw(),
                                        gw.m_dt_bias.as_ref().unwrap().raw(),
                                        gw.m_o_norm.as_ref().unwrap().raw(),
                                        sc.gdp_out.raw(),
                                        r0 * h * v * 4,
                                        snap.ssm.raw(),
                                        ti_len as u32,
                                        gdp_fused_rows as u32,
                                        b_off_f as u32,
                                        dec_off_f as u32,
                                        gate_off_f as u32,
                                        eps,
                                        lower_bnd,
                                        1,
                                    );
                                }
                            }
                            match pr {
                                PreRoutedMulti::GpuFullLayer {
                                    total_slots,
                                    moe_idx,
                                } => {
                                    let table_off = *moe_idx * ne * 4 * 8;
                                    mist_mtl_enc_mxfp4_gather_indexed_verify(
                                        sc.layer_exp_table.raw(),
                                        table_off,
                                        sc.verify_entries.raw(),
                                        sc.verify_meta.raw(),
                                        sc.x_pack.raw(),
                                        sc.hid_pack.raw(),
                                        eh as u32,
                                        lat as u32,
                                        *total_slots as u32,
                                        1,
                                        clamp,
                                    );
                                }
                                PreRoutedMulti::CpuSplit { hit_blobs, .. } => {
                                    encode_moe_group_batch_half(
                                        &sc.x_pack,
                                        &sc.hid_pack,
                                        hit_blobs,
                                        true,
                                        eh,
                                        lat,
                                        clamp,
                                    );
                                }
                            }
                            mist_mtl_concurrent_barrier();

                            // Wave 4: GDP wo || routed MXFP4 W2
                            mist_mtl_enc_bf16_gemm_decode_off(
                                gw.wo.mtl().unwrap().raw(),
                                sc.gdp_out.raw(),
                                0,
                                sc.update.raw(),
                                0,
                                dim_u32,
                                (h * v) as u32,
                                t_u32,
                            );
                            match pr {
                                PreRoutedMulti::GpuFullLayer {
                                    total_slots,
                                    moe_idx,
                                } => {
                                    let table_off = *moe_idx * ne * 4 * 8;
                                    mist_mtl_enc_mxfp4_gather_indexed_verify(
                                        sc.layer_exp_table.raw(),
                                        table_off,
                                        sc.verify_entries.raw(),
                                        sc.verify_meta.raw(),
                                        sc.hid_pack.raw(),
                                        sc.out_pack.raw(),
                                        lat as u32,
                                        eh as u32,
                                        *total_slots as u32,
                                        0,
                                        0.0,
                                    );
                                }
                                PreRoutedMulti::CpuSplit { hit_blobs, .. } => {
                                    encode_moe_group_batch_half(
                                        &sc.hid_pack,
                                        &sc.out_pack,
                                        hit_blobs,
                                        false,
                                        lat,
                                        eh,
                                        0.0,
                                    );
                                }
                            }
                            mist_mtl_end_concurrent();
                        }
                        if let Some(PreRoutedMulti::CpuSplit { hit_blobs, .. }) = pre_routed.take()
                        {
                            for (blob, _, _) in hit_blobs {
                                step_live_blobs.push(blob);
                            }
                        } else {
                            pre_routed = None;
                        }
                        moe_overlapped = true;
                    }
                }
            }

            // Overlap background NVMe prefetch of miss experts with mixers + shared + cached hits!
            std::thread::scope(|scope| -> Result<()> {
                let bg_misses = match (moe_idx_opt, &pre_routed) {
                    (Some(moe_idx), Some(PreRoutedMulti::CpuSplit { misses, .. }))
                        if !misses.is_empty() =>
                    {
                        let miss_ids = misses.clone();
                        let es = &self.expert_store;
                        Some(scope.spawn(move || {
                            es.prefetch_experts(moe_idx, &miss_ids);
                        }))
                    }
                    _ => None,
                };

                // -----------------------------------------------------------------
                // 1. MIXER (GDP or DSA) across all B sessions (skipped if overlapped above)
                // -----------------------------------------------------------------
                if !moe_overlapped {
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
                                t_u32,
                            );
                            encode_lora_multi_gdp_fused(
                                &row_loras,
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
                                let r0 = row_off[bi];
                                let ti_len = token_groups[bi].len();
                                let m_st = st.metal.as_mut().unwrap();
                                if ti_len == 1 {
                                    let base_f = r0 * gdp_fused_rows;
                                    let gst = &mut m_st.gdp[*gdp_idx];
                                    mist_mtl_enc_gdp_conv1d(
                                        sc.gdp_fused.raw(),
                                        (base_f + q_off_f) * 4,
                                        gst.q_conv.raw(),
                                        w.m_q_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_q.raw(),
                                        r0 * q_len * 4,
                                        q_len as u32,
                                        gst.q_head,
                                    );
                                    mist_mtl_enc_gdp_conv1d(
                                        sc.gdp_fused.raw(),
                                        (base_f + k_off_f) * 4,
                                        gst.k_conv.raw(),
                                        w.m_k_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_k.raw(),
                                        r0 * k_len * 4,
                                        k_len as u32,
                                        gst.k_head,
                                    );
                                    mist_mtl_enc_gdp_conv1d(
                                        sc.gdp_fused.raw(),
                                        (base_f + v_off_f) * 4,
                                        gst.v_conv.raw(),
                                        w.m_v_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_v.raw(),
                                        r0 * v_len * 4,
                                        v_len as u32,
                                        gst.v_head,
                                    );
                                    gst.q_head = (gst.q_head + 1) % 3;
                                    gst.k_head = (gst.k_head + 1) % 3;
                                    gst.v_head = (gst.v_head + 1) % 3;
                                } else {
                                    let fused_byte_off = r0 * gdp_fused_rows * 4;
                                    let gst = &mut m_st.gdp[*gdp_idx];
                                    let snap = &m_st.gdp_snaps.as_ref().unwrap()[*gdp_idx];
                                    mist_mtl_enc_gdp_conv1d_batch_off(
                                        sc.gdp_fused.raw(),
                                        fused_byte_off,
                                        gst.q_conv.raw(),
                                        w.m_q_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_q.raw(),
                                        r0 * q_len * 4,
                                        snap.q_conv.raw(),
                                        q_len as u32,
                                        gst.q_head,
                                        ti_len as u32,
                                        gdp_fused_rows as u32,
                                        q_off_f as u32,
                                        1,
                                    );
                                    mist_mtl_enc_gdp_conv1d_batch_off(
                                        sc.gdp_fused.raw(),
                                        fused_byte_off,
                                        gst.k_conv.raw(),
                                        w.m_k_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_k.raw(),
                                        r0 * k_len * 4,
                                        snap.k_conv.raw(),
                                        k_len as u32,
                                        gst.k_head,
                                        ti_len as u32,
                                        gdp_fused_rows as u32,
                                        k_off_f as u32,
                                        1,
                                    );
                                    mist_mtl_enc_gdp_conv1d_batch_off(
                                        sc.gdp_fused.raw(),
                                        fused_byte_off,
                                        gst.v_conv.raw(),
                                        w.m_v_conv_t.as_ref().unwrap().raw(),
                                        sc.gdp_v.raw(),
                                        r0 * v_len * 4,
                                        snap.v_conv.raw(),
                                        v_len as u32,
                                        gst.v_head,
                                        ti_len as u32,
                                        gdp_fused_rows as u32,
                                        v_off_f as u32,
                                        1,
                                    );
                                    gst.q_head = 0;
                                    gst.k_head = 0;
                                    gst.v_head = 0;
                                }
                            }
                            mist_mtl_concurrent_barrier();
                            for (bi, st) in states.iter_mut().enumerate() {
                                let r0 = row_off[bi];
                                let ti_len = token_groups[bi].len();
                                let m_st = st.metal.as_mut().unwrap();
                                if ti_len == 1 {
                                    let base_f = r0 * gdp_fused_rows;
                                    let gst = &mut m_st.gdp[*gdp_idx];
                                    mist_mtl_enc_gdp_recurrent_off(
                                        gst.ssm.raw(),
                                        sc.gdp_q.raw(),
                                        r0 * q_len * 4,
                                        sc.gdp_k.raw(),
                                        r0 * k_len * 4,
                                        sc.gdp_v.raw(),
                                        r0 * v_len * 4,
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
                                        r0 * h * v * 4,
                                        eps,
                                        lower_bnd,
                                    );
                                } else {
                                    let gst = &mut m_st.gdp[*gdp_idx];
                                    let snap = &m_st.gdp_snaps.as_ref().unwrap()[*gdp_idx];
                                    mist_mtl_enc_gdp_recurrent_batch_off(
                                        gst.ssm.raw(),
                                        sc.gdp_q.raw(),
                                        r0 * q_len * 4,
                                        sc.gdp_k.raw(),
                                        r0 * k_len * 4,
                                        sc.gdp_v.raw(),
                                        r0 * v_len * 4,
                                        sc.gdp_fused.raw(),
                                        r0 * gdp_fused_rows * 4,
                                        w.m_neg_exp_a.as_ref().unwrap().raw(),
                                        w.m_dt_bias.as_ref().unwrap().raw(),
                                        w.m_o_norm.as_ref().unwrap().raw(),
                                        sc.gdp_out.raw(),
                                        r0 * h * v * 4,
                                        snap.ssm.raw(),
                                        ti_len as u32,
                                        gdp_fused_rows as u32,
                                        b_off_f as u32,
                                        dec_off_f as u32,
                                        gate_off_f as u32,
                                        eps,
                                        lower_bnd,
                                        1,
                                    );
                                }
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
                                t_u32,
                            );
                            encode_lora_multi_block_slot(
                                &row_loras,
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
                            let any_sparse = states.iter().enumerate().any(|(bi, st)| {
                                st.metal.as_ref().unwrap().dsa[*dsa_idx].len
                                    + token_groups[bi].len()
                                    > topk_dsa
                            });

                            let mut base_positions: Vec<usize> = Vec::with_capacity(b);
                            for (bi, st) in states.iter_mut().enumerate() {
                                let ti_len = token_groups[bi].len();
                                let dst = &mut st.metal.as_mut().unwrap().dsa[*dsa_idx];
                                let base_pos = dst.len;
                                base_positions.push(base_pos);
                                dst.ensure_cap_for_write(base_pos + ti_len, base_pos)?;
                            }
                            let all_short_dense = states.iter().enumerate().all(|(bi, st)| {
                                let n_kv = st.metal.as_ref().unwrap().dsa[*dsa_idx].len
                                    + token_groups[bi].len();
                                n_kv < 256 && n_kv <= topk_dsa
                            });

                            // Single concurrent encoder across Wave 1 (wq || idx_wk || idx_q_norm
                            // || idx_weights_proj || wk || wv), barrier, Wave 2 (idx_wq_b ||
                            // idx_k_norm), and (when all_short_dense) barrier + Wave 3 (dsa_mqa)!
                            // Keeps indirect `kv_page_table`/`ik_page_table` writes 100% hazard-free.
                            unsafe {
                                if !any_lora {
                                    mist_mtl_begin_concurrent();
                                }
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.wq.mtl().unwrap().raw(),
                                    sc.cur.raw(),
                                    0,
                                    sc.dsa_q.raw(),
                                    0,
                                    (nh * hd) as u32,
                                    dim_u32,
                                    t_u32,
                                );
                                encode_lora_multi_block_slot(
                                    &row_loras,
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
                                    t_u32,
                                );
                                encode_lora_multi_block_slot(
                                    &row_loras,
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
                                        t_u32,
                                    );
                                    mist_mtl_enc_bf16_gemm_decode_off(
                                        w.idx_weights_proj.mtl().unwrap().raw(),
                                        sc.cur.raw(),
                                        0,
                                        sc.dsa_iw.raw(),
                                        0,
                                        ih as u32,
                                        dim_u32,
                                        t_u32,
                                    );
                                    encode_lora_multi_block_slot(
                                        &row_loras,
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
                                for (bi, st) in states.iter().enumerate() {
                                    let r0 = row_off[bi];
                                    let ti_len = token_groups[bi].len();
                                    let base_pos = base_positions[bi];
                                    let dst = &st.metal.as_ref().unwrap().dsa[*dsa_idx];
                                    for ti in 0..ti_len {
                                        let row = r0 + ti;
                                        let (kv_raw, k_off, v_off, _, _) =
                                            dst.write_targets(base_pos + ti);
                                        mist_mtl_enc_bf16_gemv(
                                            w.wk.mtl().unwrap().raw(),
                                            0,
                                            sc.cur.raw(),
                                            row * dim * 4,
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
                                            row * dim * 4,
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
                                            row * dim * 4,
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
                                            row * dim * 4,
                                            lora_h.as_ref(),
                                            kv_raw,
                                            v_off,
                                            1,
                                            dim,
                                            hd,
                                            0,
                                        );
                                    }
                                }
                                if !any_lora {
                                    mist_mtl_concurrent_barrier();
                                }
                                if any_sparse {
                                    mist_mtl_enc_bf16_gemm_decode_off(
                                        w.idx_wq_b.mtl().unwrap().raw(),
                                        sc.dsa_iq_in.raw(),
                                        0,
                                        sc.dsa_iq.raw(),
                                        0,
                                        (ih * id) as u32,
                                        dim_u32,
                                        t_u32,
                                    );
                                    encode_lora_multi_block_slot(
                                        &row_loras,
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
                                }
                                for (bi, st) in states.iter_mut().enumerate() {
                                    let r0 = row_off[bi];
                                    let ti_len = token_groups[bi].len();
                                    let base_pos = base_positions[bi];
                                    let dst = &mut st.metal.as_mut().unwrap().dsa[*dsa_idx];
                                    for ti in 0..ti_len {
                                        let row = r0 + ti;
                                        let (_, _, _, ik_raw, ik_off) =
                                            dst.write_targets(base_pos + ti);
                                        mist_mtl_enc_layer_norm_batch(
                                            sc.dsa_ik_raw.raw(),
                                            row * id * 4,
                                            w.m_idx_k_norm_w.as_ref().unwrap().raw(),
                                            w.m_idx_k_norm_b.as_ref().unwrap().raw(),
                                            ik_raw,
                                            ik_off,
                                            ieps,
                                            id as u32,
                                            1,
                                        );
                                    }
                                    dst.len = base_pos + ti_len;
                                }
                                if all_short_dense {
                                    if !any_lora {
                                        mist_mtl_concurrent_barrier();
                                    }
                                    for (bi, st) in states.iter().enumerate() {
                                        let r0 = row_off[bi];
                                        let ti_len = token_groups[bi].len();
                                        let base_pos = base_positions[bi];
                                        let dst = &st.metal.as_ref().unwrap().dsa[*dsa_idx];
                                        if ti_len == 1 {
                                            mist_mtl_enc_dsa_mqa_off(
                                                sc.dsa_q.raw(),
                                                r0 * nh * hd * 4,
                                                dst.kv_page_table_raw(),
                                                std::ptr::null_mut(),
                                                0,
                                                std::ptr::null_mut(),
                                                sc.dsa_attn.raw(),
                                                r0 * nh * hd * 4,
                                                (base_pos + 1) as u32,
                                                0,
                                            );
                                        } else {
                                            mist_mtl_enc_dsa_mqa_batch_off(
                                                sc.dsa_q.raw(),
                                                r0 * nh * hd * 4,
                                                dst.kv_page_table_raw(),
                                                std::ptr::null_mut(),
                                                0,
                                                std::ptr::null_mut(),
                                                sc.dsa_attn.raw(),
                                                r0 * nh * hd * 4,
                                                ti_len as u32,
                                                base_pos as u32,
                                                topk_dsa as u32,
                                            );
                                        }
                                    }
                                }
                                if !any_lora {
                                    if all_short_dense {
                                        mist_mtl_end_concurrent();
                                    } else {
                                        mist_mtl_end_concurrent_fenced();
                                    }
                                }
                            }

                            // Stage 2 (when any session has n_kv >= 256 or sparse > topk_dsa):
                            if !all_short_dense {
                                for (bi, st) in states.iter_mut().enumerate() {
                                    let r0 = row_off[bi];
                                    let ti_len = token_groups[bi].len();
                                    let base_pos = base_positions[bi];
                                    let dst = &mut st.metal.as_mut().unwrap().dsa[*dsa_idx];
                                    let max_n_kv = dst.len;
                                    let part_o_off = r0 * 8 * nh * hd * 4;
                                    let part_m_off = r0 * 8 * nh * 4;
                                    let part_l_off = r0 * 8 * nh * 4;

                                    if max_n_kv <= topk_dsa {
                                        unsafe {
                                            if ti_len == 1 {
                                                if max_n_kv >= 256 {
                                                    mist_mtl_enc_dsa_mqa_split_off(
                                                        sc.dsa_q.raw(),
                                                        r0 * nh * hd * 4,
                                                        dst.kv_page_table_raw(),
                                                        std::ptr::null_mut(),
                                                        0,
                                                        std::ptr::null_mut(),
                                                        sc.dsa_part_o.raw(),
                                                        part_o_off,
                                                        sc.dsa_part_m.raw(),
                                                        part_m_off,
                                                        sc.dsa_part_l.raw(),
                                                        part_l_off,
                                                        sc.dsa_attn.raw(),
                                                        r0 * nh * hd * 4,
                                                        max_n_kv as u32,
                                                        0,
                                                        8,
                                                    );
                                                } else {
                                                    mist_mtl_enc_dsa_mqa_off(
                                                        sc.dsa_q.raw(),
                                                        r0 * nh * hd * 4,
                                                        dst.kv_page_table_raw(),
                                                        std::ptr::null_mut(),
                                                        0,
                                                        std::ptr::null_mut(),
                                                        sc.dsa_attn.raw(),
                                                        r0 * nh * hd * 4,
                                                        max_n_kv as u32,
                                                        0,
                                                    );
                                                }
                                            } else if base_pos + 1 >= 256 {
                                                mist_mtl_enc_dsa_mqa_split_batch_off(
                                                    sc.dsa_q.raw(),
                                                    r0 * nh * hd * 4,
                                                    dst.kv_page_table_raw(),
                                                    std::ptr::null_mut(),
                                                    0,
                                                    std::ptr::null_mut(),
                                                    sc.dsa_part_o.raw(),
                                                    part_o_off,
                                                    sc.dsa_part_m.raw(),
                                                    part_m_off,
                                                    sc.dsa_part_l.raw(),
                                                    part_l_off,
                                                    sc.dsa_attn.raw(),
                                                    r0 * nh * hd * 4,
                                                    ti_len as u32,
                                                    base_pos as u32,
                                                    topk_dsa as u32,
                                                    8,
                                                );
                                            } else if max_n_kv < 256 {
                                                mist_mtl_enc_dsa_mqa_batch_off(
                                                    sc.dsa_q.raw(),
                                                    r0 * nh * hd * 4,
                                                    dst.kv_page_table_raw(),
                                                    std::ptr::null_mut(),
                                                    0,
                                                    std::ptr::null_mut(),
                                                    sc.dsa_attn.raw(),
                                                    r0 * nh * hd * 4,
                                                    ti_len as u32,
                                                    base_pos as u32,
                                                    topk_dsa as u32,
                                                );
                                            } else {
                                                for ti in 0..ti_len {
                                                    let n_kv = base_pos + ti + 1;
                                                    let row = r0 + ti;
                                                    if n_kv >= 256 {
                                                        mist_mtl_enc_dsa_mqa_split_off(
                                                            sc.dsa_q.raw(),
                                                            row * nh * hd * 4,
                                                            dst.kv_page_table_raw(),
                                                            std::ptr::null_mut(),
                                                            0,
                                                            std::ptr::null_mut(),
                                                            sc.dsa_part_o.raw(),
                                                            row * 8 * nh * hd * 4,
                                                            sc.dsa_part_m.raw(),
                                                            row * 8 * nh * 4,
                                                            sc.dsa_part_l.raw(),
                                                            row * 8 * nh * 4,
                                                            sc.dsa_attn.raw(),
                                                            row * nh * hd * 4,
                                                            n_kv as u32,
                                                            0,
                                                            8,
                                                        );
                                                    } else {
                                                        mist_mtl_enc_dsa_mqa_off(
                                                            sc.dsa_q.raw(),
                                                            row * nh * hd * 4,
                                                            dst.kv_page_table_raw(),
                                                            std::ptr::null_mut(),
                                                            0,
                                                            std::ptr::null_mut(),
                                                            sc.dsa_attn.raw(),
                                                            row * nh * hd * 4,
                                                            n_kv as u32,
                                                            0,
                                                        );
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        sc.ensure_dsa_scores(ti_len * max_n_kv * 4)?;
                                        unsafe {
                                            if ti_len == 1 {
                                                mist_mtl_enc_dsa_indexer_off(
                                                    sc.dsa_iq.raw(),
                                                    r0 * ih * id * 4,
                                                    sc.dsa_iw.raw(),
                                                    r0 * ih * 4,
                                                    dst.ik_page_table_raw(),
                                                    sc.dsa_scores.raw(),
                                                    0,
                                                    max_n_kv as u32,
                                                );
                                                mist_mtl_enc_dsa_topk(
                                                    sc.dsa_scores.raw(),
                                                    0,
                                                    sc.dsa_topk_scratch.raw(),
                                                    sc.dsa_sel.raw(),
                                                    r0 * topk_dsa * 4,
                                                    max_n_kv as u32,
                                                    topk_dsa as u32,
                                                );
                                            } else {
                                                mist_mtl_enc_dsa_indexer_batch_off(
                                                    sc.dsa_iq.raw(),
                                                    r0 * ih * id * 4,
                                                    sc.dsa_iw.raw(),
                                                    r0 * ih * 4,
                                                    dst.ik_page_table_raw(),
                                                    sc.dsa_scores.raw(),
                                                    ti_len as u32,
                                                    base_pos as u32,
                                                    max_n_kv as u32,
                                                );
                                                if max_n_kv >= 4096 {
                                                    mist_mtl_enc_dsa_topk_multi_batch(
                                                        sc.dsa_scores.raw(),
                                                        sc.dsa_topk_scratch.raw(),
                                                        sc.dsa_sel.raw(),
                                                        r0 * topk_dsa * 4,
                                                        ti_len as u32,
                                                        base_pos as u32,
                                                        max_n_kv as u32,
                                                        topk_dsa as u32,
                                                    );
                                                } else {
                                                    mist_mtl_enc_dsa_topk_batch_tg(
                                                        sc.dsa_scores.raw(),
                                                        sc.dsa_sel.raw(),
                                                        r0 * topk_dsa * 4,
                                                        ti_len as u32,
                                                        base_pos as u32,
                                                        max_n_kv as u32,
                                                        topk_dsa as u32,
                                                    );
                                                }
                                            }
                                            let cold_kv = if dst.has_spilled() {
                                                mist_mtl_commit_and_wait();
                                                let sel_slice = &mut sc.dsa_sel.as_u32_mut()
                                                    [r0 * topk_dsa..(r0 + ti_len) * topk_dsa];
                                                let spec = if ti_len > 1 {
                                                    Some((base_pos, topk_dsa, ti_len))
                                                } else {
                                                    None
                                                };
                                                let ptr = dst
                                                    .prepare_cold_kv_gather(sel_slice, spec)?
                                                    .unwrap_or(std::ptr::null_mut());
                                                mist_mtl_begin_batch();
                                                ptr
                                            } else {
                                                std::ptr::null_mut()
                                            };
                                            if ti_len == 1 {
                                                mist_mtl_enc_dsa_mqa_split_off(
                                                    sc.dsa_q.raw(),
                                                    r0 * nh * hd * 4,
                                                    dst.kv_page_table_raw(),
                                                    sc.dsa_sel.raw(),
                                                    r0 * topk_dsa * 4,
                                                    cold_kv,
                                                    sc.dsa_part_o.raw(),
                                                    part_o_off,
                                                    sc.dsa_part_m.raw(),
                                                    part_m_off,
                                                    sc.dsa_part_l.raw(),
                                                    part_l_off,
                                                    sc.dsa_attn.raw(),
                                                    r0 * nh * hd * 4,
                                                    topk_dsa as u32,
                                                    1,
                                                    8,
                                                );
                                            } else if base_pos + 1 >= 256 {
                                                mist_mtl_enc_dsa_mqa_split_batch_off(
                                                    sc.dsa_q.raw(),
                                                    r0 * nh * hd * 4,
                                                    dst.kv_page_table_raw(),
                                                    sc.dsa_sel.raw(),
                                                    r0 * topk_dsa * 4,
                                                    cold_kv,
                                                    sc.dsa_part_o.raw(),
                                                    part_o_off,
                                                    sc.dsa_part_m.raw(),
                                                    part_m_off,
                                                    sc.dsa_part_l.raw(),
                                                    part_l_off,
                                                    sc.dsa_attn.raw(),
                                                    r0 * nh * hd * 4,
                                                    ti_len as u32,
                                                    base_pos as u32,
                                                    topk_dsa as u32,
                                                    8,
                                                );
                                            } else {
                                                for ti in 0..ti_len {
                                                    let n_kv = base_pos + ti + 1;
                                                    let use_sel = u32::from(n_kv > topk_dsa);
                                                    let n_act = if n_kv > topk_dsa {
                                                        topk_dsa
                                                    } else {
                                                        n_kv
                                                    };
                                                    let row = r0 + ti;
                                                    if n_act >= 256 || use_sel != 0 {
                                                        mist_mtl_enc_dsa_mqa_split_off(
                                                            sc.dsa_q.raw(),
                                                            row * nh * hd * 4,
                                                            dst.kv_page_table_raw(),
                                                            sc.dsa_sel.raw(),
                                                            row * topk_dsa * 4,
                                                            cold_kv,
                                                            sc.dsa_part_o.raw(),
                                                            row * 8 * nh * hd * 4,
                                                            sc.dsa_part_m.raw(),
                                                            row * 8 * nh * 4,
                                                            sc.dsa_part_l.raw(),
                                                            row * 8 * nh * 4,
                                                            sc.dsa_attn.raw(),
                                                            row * nh * hd * 4,
                                                            n_act as u32,
                                                            use_sel,
                                                            8,
                                                        );
                                                    } else {
                                                        mist_mtl_enc_dsa_mqa_off(
                                                            sc.dsa_q.raw(),
                                                            row * nh * hd * 4,
                                                            dst.kv_page_table_raw(),
                                                            std::ptr::null_mut(),
                                                            0,
                                                            std::ptr::null_mut(),
                                                            sc.dsa_attn.raw(),
                                                            row * nh * hd * 4,
                                                            n_act as u32,
                                                            0,
                                                        );
                                                    }
                                                }
                                            }
                                        }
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
                                    t_u32,
                                );
                                encode_lora_multi_block_slot(
                                    &row_loras,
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
                        t_u32,
                    );
                }

                // -----------------------------------------------------------------
                // 2. FFN (Dense or Unified Shortcut MoE across all `t_total` rows!)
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
                            t_u32,
                        );
                        mist_mtl_enc_bf16_gemm_decode_off(
                            w.w1.mtl().unwrap().raw(),
                            sc.cur.raw(),
                            0,
                            sc.dense_h.raw(),
                            0,
                            w.w1.rows as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_lora_multi_block_slot(
                            &row_loras,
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
                            (t_total * w.w1.rows) as u32,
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
                            t_u32,
                        );
                        encode_lora_multi_block_slot(
                            &row_loras,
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
                            t_u32,
                        );
                    },
                    FfnWeights::Moe {
                        conn, m_norm, w, ..
                    } => {
                        if moe_overlapped {
                            // Routed W1/W2 already completed concurrently with GDP mixer!
                            // Overlap shared-expert FFN with routed accum + norm + up_proj!
                            unsafe {
                                mist_mtl_begin_concurrent();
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
                                    t_u32,
                                );
                                mist_mtl_enc_moe_gather_accum_topk(
                                    sc.out_pack.raw(),
                                    sc.tok_slots.raw(),
                                    sc.tok_wts.raw(),
                                    sc.lat_acc.raw(),
                                    lat as u32,
                                    topk_moe as u32,
                                    t_u32,
                                );
                                mist_mtl_concurrent_barrier();
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.shared_w1.mtl().unwrap().raw(),
                                    sc.cur.raw(),
                                    0,
                                    sc.sh_h.raw(),
                                    0,
                                    eh as u32,
                                    dim_u32,
                                    t_u32,
                                );
                                mist_mtl_enc_rms_norm_batch(
                                    sc.lat_acc.raw(),
                                    w.m_routed_norm.as_ref().unwrap().raw(),
                                    sc.lat_norm.raw(),
                                    eps,
                                    lat as u32,
                                    t_u32,
                                );
                                mist_mtl_concurrent_barrier();
                                mist_mtl_enc_clamped_sq_relu(
                                    sc.sh_h.raw(),
                                    0,
                                    (t_total * eh) as u32,
                                    clamp,
                                );
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.up_proj.mtl().unwrap().raw(),
                                    sc.lat_norm.raw(),
                                    0,
                                    sc.routed_out.raw(),
                                    0,
                                    dim_u32,
                                    lat as u32,
                                    t_u32,
                                );
                                mist_mtl_end_concurrent();

                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.shared_w2.mtl().unwrap().raw(),
                                    sc.sh_h.raw(),
                                    0,
                                    sc.sh_out.raw(),
                                    0,
                                    dim_u32,
                                    eh as u32,
                                    t_u32,
                                );
                                mist_mtl_enc_vec_add(
                                    sc.sh_out.raw(),
                                    sc.routed_out.raw(),
                                    sc.update.raw(),
                                    (t_total * dim) as u32,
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
                                    t_u32,
                                );
                            }
                        } else {
                            let pr = pre_routed.take().unwrap();
                            let total_slots = match &pr {
                                PreRoutedMulti::GpuFullLayer { total_slots, .. }
                                | PreRoutedMulti::CpuSplit { total_slots, .. } => *total_slots,
                            };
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
                                    t_u32,
                                );
                                if !any_lora {
                                    mist_mtl_begin_concurrent();
                                }
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.down_proj.mtl().unwrap().raw(),
                                    sc.shortcut.raw(),
                                    0,
                                    sc.lat_in.raw(),
                                    0,
                                    lat as u32,
                                    dim_u32,
                                    t_u32,
                                );
                                encode_lora_multi_block_slot(
                                    &row_loras,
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
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.shared_w1.mtl().unwrap().raw(),
                                    sc.cur.raw(),
                                    0,
                                    sc.sh_h.raw(),
                                    0,
                                    eh as u32,
                                    dim_u32,
                                    t_u32,
                                );
                                encode_lora_multi_block_slot(
                                    &row_loras,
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
                                if !any_lora {
                                    mist_mtl_concurrent_barrier();
                                }
                                mist_mtl_enc_moe_gather(
                                    sc.lat_in.raw(),
                                    sc.slot_tok.raw(),
                                    sc.x_pack.raw(),
                                    lat as u32,
                                    total_slots as u32,
                                );
                                mist_mtl_enc_clamped_sq_relu(
                                    sc.sh_h.raw(),
                                    0,
                                    (t_total * eh) as u32,
                                    clamp,
                                );
                                if !any_lora {
                                    mist_mtl_end_concurrent();
                                }
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.shared_w2.mtl().unwrap().raw(),
                                    sc.sh_h.raw(),
                                    0,
                                    sc.sh_out.raw(),
                                    0,
                                    dim_u32,
                                    eh as u32,
                                    t_u32,
                                );
                                encode_lora_multi_block_slot(
                                    &row_loras,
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
                            }

                            match pr {
                                PreRoutedMulti::GpuFullLayer {
                                    total_slots,
                                    moe_idx,
                                } => unsafe {
                                    let table_off = moe_idx * ne * 4 * 8;
                                    mist_mtl_enc_mxfp4_gather_indexed_verify(
                                        sc.layer_exp_table.raw(),
                                        table_off,
                                        sc.verify_entries.raw(),
                                        sc.verify_meta.raw(),
                                        sc.x_pack.raw(),
                                        sc.hid_pack.raw(),
                                        eh as u32,
                                        lat as u32,
                                        total_slots as u32,
                                        1,
                                        clamp,
                                    );
                                    mist_mtl_enc_mxfp4_gather_indexed_verify(
                                        sc.layer_exp_table.raw(),
                                        table_off,
                                        sc.verify_entries.raw(),
                                        sc.verify_meta.raw(),
                                        sc.hid_pack.raw(),
                                        sc.out_pack.raw(),
                                        lat as u32,
                                        eh as u32,
                                        total_slots as u32,
                                        0,
                                        0.0,
                                    );
                                },
                                PreRoutedMulti::CpuSplit {
                                    hit_blobs,
                                    miss_active,
                                    ..
                                } => {
                                    if !hit_blobs.is_empty() {
                                        unsafe {
                                            encode_moe_group_batch(
                                                &sc.x_pack,
                                                &sc.hid_pack,
                                                &sc.out_pack,
                                                &hit_blobs,
                                                lat,
                                                eh,
                                                clamp,
                                            );
                                        }
                                        for (blob, _, _) in hit_blobs {
                                            step_live_blobs.push(blob);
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
                                            miss_active.len(),
                                            "Metal multi-step miss blobs",
                                        )?;
                                        for &(eid, start_slot, cnt) in &miss_active {
                                            let ew =
                                                self.expert_store.get_expert(w.moe_idx, eid)?;
                                            if let Some(blob) = ew.blob() {
                                                miss_blobs.push((
                                                    Arc::clone(blob),
                                                    start_slot,
                                                    cnt,
                                                ));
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
                                    t_u32,
                                );
                                mist_mtl_enc_rms_norm_batch(
                                    sc.lat_acc.raw(),
                                    w.m_routed_norm.as_ref().unwrap().raw(),
                                    sc.lat_norm.raw(),
                                    eps,
                                    lat as u32,
                                    t_u32,
                                );
                                mist_mtl_enc_bf16_gemm_decode_off(
                                    w.up_proj.mtl().unwrap().raw(),
                                    sc.lat_norm.raw(),
                                    0,
                                    sc.routed_out.raw(),
                                    0,
                                    dim_u32,
                                    lat as u32,
                                    t_u32,
                                );
                                encode_lora_multi_block_slot(
                                    &row_loras,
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
                                    (t_total * dim) as u32,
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
                                    t_u32,
                                );
                            }
                        }
                    }
                }
                Ok(())
            })?;
        }

        for (bi, st) in states.iter_mut().enumerate() {
            st.pos += token_groups[bi].len();
        }
        self.expert_store.trim_slab_pool(32);

        // 3. Final Readout + LM-Head (FlashSampling when all-greedy & no LM-head LoRA;
        //    single-pass batched logits + multi-LoRA otherwise)
        let any_lm_lora = row_loras
            .iter()
            .any(|l| l.is_some_and(LoraAdapter::has_lm_head));
        let use_flash_greedy = all_greedy && !any_lm_lora;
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
                t_u32,
            );
        }

        let out = if use_flash_greedy {
            let n_tg = v_sz.div_ceil(32);
            let mut off = 0usize;
            while off < t_total {
                let take = (t_total - off).min(4);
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
            let mut toks = Vec::with_capacity(t_total);
            for row in 0..t_total {
                let base = row * n_tg;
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
            VerifyOutput::GreedyTokens(toks)
        } else {
            let logits_raw = sc.ensure_logits_buf(t_total, v_sz)?.raw();
            unsafe {
                mist_mtl_enc_bf16_gemm_decode_off(
                    lm_w_raw,
                    cur_raw,
                    0,
                    logits_raw,
                    0,
                    v_sz as u32,
                    dim_u32,
                    t_u32,
                );
                if any_lm_lora {
                    encode_lora_multi(
                        &row_loras,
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
            let mut all_logits = memory::try_vec_with_capacity(t_total, "Metal multi-step logits")?;
            for row in 0..t_total {
                all_logits.push(memory::try_clone_slice(
                    &flat[row * v_sz..(row + 1) * v_sz],
                    "Metal multi-step logit row",
                )?);
            }
            VerifyOutput::FullLogits(all_logits)
        };

        drop(step_live_blobs);

        let src_h = if !self.mtp_pre_norm {
            sc.cur.as_f32()
        } else {
            sc.pre_hidden.as_f32()
        };
        for (bi, st) in states.iter_mut().enumerate() {
            let r0 = row_off[bi];
            let ti_len = token_groups[bi].len();
            let last_row = r0 + ti_len - 1;
            st.scratch
                .last_hidden_pre_norm
                .copy_from_slice(&src_h[last_row * dim..(last_row + 1) * dim]);
            if let Some(ref mut h_out) = out_hiddens_pre_norm {
                h_out[bi].clear();
                for ti in 0..ti_len {
                    let row = r0 + ti;
                    memory::try_push_f32_slice(
                        &mut h_out[bi],
                        &src_h[row * dim..(row + 1) * dim],
                        "multi-verify hidden row",
                    )?;
                }
            }
        }

        Ok(out)
    }
}
