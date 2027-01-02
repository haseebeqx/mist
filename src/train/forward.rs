//! Checkpointed Direct Metal 3/4 batched forward pass for native LoRA training.
//!
//! Saves only:
//! - Per-block input 3-stream residuals `S_in[bi]` (`F32` exact or `BF16` half-memory)
//! - Final 3-stream residual `S_final` entering the readout norm + Cut Cross-Entropy
//! - Per-MoE-block `lat_acc[T, lat]` + routing tables (`slot_tok`, `slot_wt`, `tok_slots`, `active_experts`)
//!   so backward touches every MXFP4 expert at most ONCE (and skips `W2` forward entirely!)
//! - Per-DSA-block `LSE[T, nh]` for atomic-free FlashAttention-2 backward

use anyhow::{bail, ensure, Context, Result};
#[cfg(target_os = "macos")]
use rayon::prelude::*;

use crate::lora::LoraBlockSlot;
use crate::memory;
use crate::metal::MtlBuf;
use crate::model::{FfnWeights, MixerWeights, NemoChonkModel};
use crate::weights::ExpertStore;

use super::lora_state::{TrainableLora, TrainableLoraLinear};

/// Precision used to store checkpointed block-input residuals `S_in[bi]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationDtype {
    /// Strict F32 (bit-exact with forward pass; ~2.8 GiB across 40 Nano blocks at T=2048).
    F32,
    /// BF16 (~1.4 GiB across 40 Nano blocks at T=2048; saves ~1.4 GiB for extra MoE experts).
    Bf16,
}

/// Checkpointed routing & `lat_acc` for one MoE block (enables single-pass MXFP4 backward).
pub struct SavedMoeBlock {
    pub lat_acc: MtlBuf,                            // [T, lat] F32
    pub slot_tok: MtlBuf,                           // [total_slots] u32
    pub slot_wt: MtlBuf,                            // [total_slots] f32
    pub tok_slots: MtlBuf,                          // [T, topk] u32
    pub active_experts: Vec<(usize, usize, usize)>, // (eid, start_tok, cnt)
    pub total_slots: usize,
}

/// Saved per-microbatch activations passed from `forward_train` into `backward_train`.
pub struct ForwardCheckpoint {
    pub t_len: usize,
    pub act_dtype: ActivationDtype,
    pub doc_id_m: MtlBuf,          // [T] u32
    pub block_inputs: Vec<MtlBuf>, // [n_blocks], each [T, 3, dim] in F32 or BF16
    pub final_streams: MtlBuf,     // [T, 3, dim] F32
    pub moe_saved: Vec<Option<SavedMoeBlock>>,
    pub dsa_lse: Vec<Option<MtlBuf>>, // [T, nh] F32 per DSA block
    pub _transient_guard: memory::TransientGuard,
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_trainable_lora_fwd(
    lin: Option<&TrainableLoraLinear>,
    x_raw: *mut std::ffi::c_void,
    x_off: usize,
    h_scratch: &MtlBuf,
    y_raw: *mut std::ffi::c_void,
    y_off: usize,
    t_len: usize,
    k: usize,
    m: usize,
    y_stride: usize,
    y_col_off: usize,
) {
    let Some(l) = lin else { return };
    if l.rank == 0 || t_len == 0 {
        return;
    }
    let eff_y_stride = if y_stride == 0 { m } else { y_stride };
    crate::metal::mist_mtl_enc_lora_add(
        l.a.raw(),
        l.bt.raw(),
        x_raw,
        x_off,
        h_scratch.raw(),
        y_raw,
        y_off,
        m as u32,
        k as u32,
        l.rank as u32,
        t_len as u32,
        k as u32,
        eff_y_stride as u32,
        y_col_off as u32,
        l.scale,
    );
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn encode_trainable_lora_gdp_fused_fwd(
    lora: &TrainableLora,
    bi: usize,
    x_raw: *mut std::ffi::c_void,
    h_scratch: &MtlBuf,
    y_raw: *mut std::ffi::c_void,
    t_len: usize,
    dim: usize,
    fused_stride: usize,
    q_off: usize,
    k_off: usize,
    v_off: usize,
    b_off: usize,
    dec_off: usize,
    gate_off: usize,
) {
    let slices = [
        (LoraBlockSlot::GdpWq, q_off),
        (LoraBlockSlot::GdpWk, k_off),
        (LoraBlockSlot::GdpWv, v_off),
        (LoraBlockSlot::GdpWBeta, b_off),
        (LoraBlockSlot::GdpWDecay, dec_off),
        (LoraBlockSlot::GdpWoGate, gate_off),
    ];
    for (slot, col_off) in slices {
        if let Some(l) = lora.block_slot(bi, slot) {
            encode_trainable_lora_fwd(
                Some(l),
                x_raw,
                0,
                h_scratch,
                y_raw,
                0,
                t_len,
                dim,
                l.out_features,
                fused_stride,
                col_off,
            );
        }
    }
}

/// Reusable indirect grouped-MXFP4 forward scratch.
#[cfg(target_os = "macos")]
pub(crate) struct TrainMoeGroupedBuf {
    w_bufs: Vec<*mut std::ffi::c_void>,
    w_offs: Vec<u32>,
    s_bufs: Vec<*mut std::ffi::c_void>,
    s_offs: Vec<u32>,
    starts: Vec<u32>,
    cnts: Vec<u32>,
}

#[cfg(target_os = "macos")]
impl TrainMoeGroupedBuf {
    pub(crate) fn new(cap: usize) -> Self {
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
    pub(crate) unsafe fn encode_fwd<'b, I>(
        &mut self,
        items: I,
        is_w1: bool,
        x_buf: &MtlBuf,
        out_buf: &MtlBuf,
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn encode_nt_bwd<'b, I>(
        &mut self,
        items: I,
        is_w1: bool,
        dy_buf: &MtlBuf,
        dx_buf: &MtlBuf,
        m: usize,
        k: usize,
    ) -> Result<()>
    where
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
            let Some((wb, wo, sb, so)) = blob.metal_raw_ptrs(is_w1) else {
                bail!("training requires raw MXFP4 scales (Pezzulli3 scale compression must be disabled in train mode)");
            };
            self.w_bufs.push(wb);
            self.w_offs.push(wo);
            self.s_bufs.push(sb);
            self.s_offs.push(so);
            self.starts.push(start_tok as u32);
            self.cnts.push(cnt as u32);
        }
        if !self.w_bufs.is_empty() {
            crate::metal::mist_mtl_enc_train_mxfp4_grouped_nt(
                self.w_bufs.as_ptr(),
                self.w_offs.as_ptr(),
                self.s_bufs.as_ptr(),
                self.s_offs.as_ptr(),
                self.starts.as_ptr(),
                self.cnts.as_ptr(),
                self.w_bufs.len() as u32,
                dy_buf.raw(),
                dx_buf.raw(),
                m as u32,
                k as u32,
            );
        }
        Ok(())
    }
}

/// Run the checkpointed forward pass over a packed sequence `(tokens, doc_ids)`.
///
/// Requires `tokens.len() <= model.params.dsa.topk` (`2048` for Nano-95B and Flash-422B)
/// so DSA attends exactly to all causal tokens within each packed document.
pub fn forward_train<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    lora: &TrainableLora,
    tokens: &[u32],
    doc_ids: &[u32],
    act_dtype: ActivationDtype,
) -> Result<ForwardCheckpoint> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (model, lora, tokens, doc_ids, act_dtype);
        bail!("Direct Metal 3/4 training requires macOS on Apple Silicon");
    }

    #[cfg(target_os = "macos")]
    {
        use crate::metal::*;
        let t_len = tokens.len();
        ensure!(t_len >= 1, "training batch must contain at least 1 token");
        ensure!(
            doc_ids.len() == t_len,
            "doc_ids len ({}) != tokens len ({t_len})",
            doc_ids.len()
        );
        ensure!(
            t_len <= model.params.dsa.topk,
            "seq_len ({t_len}) exceeds DSA topk ({}); v1 training supports seq_len <= {}",
            model.params.dsa.topk,
            model.params.dsa.topk
        );

        let dim = model.params.dim;
        let n_streams = model.params.num_streams();
        let eps = model.params.norm_eps;
        let clamp = model.params.squared_relu_tanh_clamp_scale;
        let h = model.params.gdp.n_qk_heads;
        let d = model.params.gdp.qk_head_dim;
        let v = model.params.gdp.v_head_dim;
        let r = model.params.gdp.num_householder;
        let q_len = h * d;
        let k_len = h * r * d;
        let v_len = h * r * v;
        let b_len = h * r;
        let dec_len = h;
        let gdp_fused_rows = q_len + k_len + v_len + b_len + dec_len + h * v;
        let q_off = 0u32;
        let k_off = q_len as u32;
        let v_off = (q_len + k_len) as u32;
        let b_off = (q_len + k_len + v_len) as u32;
        let dec_off = (q_len + k_len + v_len + b_len) as u32;
        let gate_off = (q_len + k_len + v_len + b_len + dec_len) as u32;
        let lower_bnd = model.params.gdp.decay.lower_bound.unwrap_or(1.0);
        let nh = model.params.n_heads;
        let hd = model.params.head_dim;
        let ne = model.params.moe.num_experts;
        let topk_moe = model.params.moe.num_experts_per_tok;
        let lat = model.params.moe.expert_latent_dim;
        let eh = model.params.moe.expert_hidden_dim;
        let total_routed = t_len * topk_moe;

        // Reserve checkpoint + transient scratch bytes up front with MemoryManager.
        let ckpt_elem_bytes = match act_dtype {
            ActivationDtype::F32 => 4usize,
            ActivationDtype::Bf16 => 2usize,
        };
        let n_blocks = model.blocks.len();
        let ckpt_bytes = (n_blocks * t_len * n_streams * dim * ckpt_elem_bytes) as u64
            + (t_len * n_streams * dim * 4) as u64
            + (model.n_moe * (t_len * lat * 4 + total_routed * 12)) as u64
            + (model.n_dsa * t_len * nh * 4) as u64;
        let transient_guard = memory::reserve_transient(ckpt_bytes, "Train forward checkpoints")?;

        let doc_id_m = MtlBuf::from_u32(doc_ids).context("MTL train doc_id")?;
        let lora_h =
            MtlBuf::alloc_cached(t_len * lora.rank.max(1) * 4).context("MTL train LoRA scratch")?;

        // Build initial 3-stream embedding residual [T, 3, dim].
        let mut streams_m =
            MtlBuf::alloc_cached(t_len * n_streams * dim * 4).context("MTL train streams")?;
        {
            let streams_b = streams_m.as_f32_mut();
            let mut emb_tmp = vec![0.0f32; dim];
            for (ti, &tok) in tokens.iter().enumerate() {
                model
                    .tok_embeddings
                    .lookup_f32(tok as usize, &mut emb_tmp)?;
                for s in 0..n_streams {
                    streams_b[(ti * n_streams + s) * dim..(ti * n_streams + s + 1) * dim]
                        .copy_from_slice(&emb_tmp);
                }
            }
        }

        // Reusable active-block working buffers (aliased across Mixer & FFN phases).
        let cur_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL train cur")?;
        let shortcut_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL train shortcut")?;
        let update_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL train update")?;
        let rlogits_m =
            MtlBuf::alloc_cached(t_len * ne.max(hd) * 4).context("MTL train rlogits")?;
        let lat_in_m = MtlBuf::alloc_cached(t_len * lat.max(hd) * 4).context("MTL train lat_in")?;
        let lat_norm_m = MtlBuf::alloc_cached(t_len * lat * 4).context("MTL train lat_norm")?;
        let routed_out_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL train routed_out")?;
        let sh_h_m =
            MtlBuf::alloc_cached(t_len * eh.max(q_len).max(dim) * 4).context("MTL train sh_h")?;
        let sh_out_m =
            MtlBuf::alloc_cached(t_len * dim.max(h * v) * 4).context("MTL train sh_out")?;
        let x_pack_m =
            MtlBuf::alloc_cached((total_routed * lat).max(t_len * k_len).max(t_len * nh * hd) * 4)
                .context("MTL train x_pack")?;
        let hid_pack_m = MtlBuf::alloc_cached(
            (total_routed * eh)
                .max(t_len * gdp_fused_rows)
                .max(t_len * model.params.hidden_dim)
                * 4,
        )
        .context("MTL train hid_pack")?;
        let out_pack_m =
            MtlBuf::alloc_cached((total_routed * lat).max(t_len * v_len).max(t_len * nh * hd) * 4)
                .context("MTL train out_pack")?;
        let gdp_qn_m = MtlBuf::alloc_cached(t_len * q_len.max(1) * 4).context("MTL train qn")?;
        let gdp_kn_m = MtlBuf::alloc_cached(t_len * k_len.max(1) * 4).context("MTL train kn")?;
        let gdp_inv_m = MtlBuf::alloc_cached(t_len * h.max(1) * 4 * 4).context("MTL train inv")?;
        let gdp_gb_m = MtlBuf::alloc_cached(t_len * h.max(1) * 4 * 4).context("MTL train gb")?;
        let gdp_oraw_m =
            MtlBuf::alloc_cached(t_len * (h * v).max(1) * 4).context("MTL train oraw")?;

        let mut block_inputs = Vec::with_capacity(n_blocks);
        let mut moe_saved = Vec::with_capacity(n_blocks);
        let mut dsa_lse = Vec::with_capacity(n_blocks);
        let mut buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); ne];
        let mut grp = TrainMoeGroupedBuf::new(ne);

        let dim_u32 = dim as u32;
        let t_u32 = t_len as u32;
        let stream_elems = (t_len * n_streams * dim) as u32;
        let is_small_expert = lat * eh <= 6_000_000;
        let wave_sz = if is_small_expert { 128usize } else { 64usize };

        for (bi, block) in model.blocks.iter().enumerate() {
            // 0. Save checkpointed block input S_in[bi] (F32 or BF16).
            let ckpt_buf = MtlBuf::alloc(t_len * n_streams * dim * ckpt_elem_bytes)
                .with_context(|| format!("MTL train block {bi} checkpoint"))?;
            unsafe {
                mist_mtl_begin_batch();
                match act_dtype {
                    ActivationDtype::F32 => {
                        mist_mtl_enc_copy_f32(streams_m.raw(), 0, ckpt_buf.raw(), 0, stream_elems);
                    }
                    ActivationDtype::Bf16 => {
                        mist_mtl_enc_train_f32_to_bf16(
                            streams_m.raw(),
                            ckpt_buf.raw(),
                            stream_elems,
                        );
                    }
                }
                // Read attention pre-norm input cur_m from S_in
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
            block_inputs.push(ckpt_buf);

            // 1. Pre-mixer Shortcut MoE routing (reads S_in BEFORE mixer modifies streams_m!).
            struct MoeRouteInfo {
                slot_tok_m: MtlBuf,
                slot_wt_m: MtlBuf,
                tok_slots_m: MtlBuf,
                tok_wts_m: MtlBuf,
                active_all: Vec<(usize, usize, usize)>,
                hit_active: Vec<(usize, usize, usize)>,
                miss_active: Vec<(usize, usize, usize)>,
                total_slots: usize,
            }
            let mut moe_route_info: Option<MoeRouteInfo> = None;

            if let FfnWeights::Moe { w, .. } = &block.ffn {
                unsafe {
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
                    mist_mtl_commit_and_wait();
                }

                for b in &mut buckets {
                    b.clear();
                }
                let rl_s = rlogits_m.as_f32();
                if t_len >= 16 {
                    let routed: Vec<_> = (0..t_len)
                        .into_par_iter()
                        .map(|ti| {
                            model.select_moe_topk(&rl_s[ti * ne..(ti + 1) * ne], &w.router_biases)
                        })
                        .collect();
                    for (ti, (top_ids, weights, tk)) in routed.into_iter().enumerate() {
                        for k in 0..tk {
                            buckets[top_ids[k]].push((ti, k, weights[k]));
                        }
                    }
                } else {
                    for ti in 0..t_len {
                        let (top_ids, weights, tk) =
                            model.select_moe_topk(&rl_s[ti * ne..(ti + 1) * ne], &w.router_biases);
                        for k in 0..tk {
                            buckets[top_ids[k]].push((ti, k, weights[k]));
                        }
                    }
                }

                let mut slot_tok_m =
                    MtlBuf::alloc(total_routed * 4).context("MTL train slot_tok")?;
                let mut slot_wt_m = MtlBuf::alloc(total_routed * 4).context("MTL train slot_wt")?;
                let mut tok_slots_m =
                    MtlBuf::alloc(total_routed * 4).context("MTL train tok_slots")?;
                let mut tok_wts_m =
                    MtlBuf::alloc_cached(total_routed * 4).context("MTL train tok_wts")?;
                let mut active_all = Vec::new();
                let mut hit_active = Vec::new();
                let mut miss_active = Vec::new();
                let mut cursor = 0usize;
                {
                    let st_u32 = slot_tok_m.as_u32_mut();
                    let sw_f32 = slot_wt_m.as_f32_mut();
                    let ts_u32 = tok_slots_m.as_u32_mut();
                    let tw_f32 = tok_wts_m.as_f32_mut();
                    for (eid, items) in buckets.iter().enumerate() {
                        if items.is_empty() {
                            continue;
                        }
                        let start_tok = cursor;
                        for &(ti, k, wt) in items {
                            st_u32[cursor] = ti as u32;
                            sw_f32[cursor] = wt;
                            ts_u32[ti * topk_moe + k] = cursor as u32;
                            tw_f32[ti * topk_moe + k] = wt;
                            cursor += 1;
                        }
                        let entry = (eid, start_tok, items.len());
                        active_all.push(entry);
                        if model.expert_store.is_cached(w.moe_idx, eid) {
                            hit_active.push(entry);
                        } else {
                            miss_active.push(entry);
                        }
                    }
                }
                moe_route_info = Some(MoeRouteInfo {
                    slot_tok_m,
                    slot_wt_m,
                    tok_slots_m,
                    tok_wts_m,
                    active_all,
                    hit_active,
                    miss_active,
                    total_slots: cursor,
                });
                unsafe {
                    mist_mtl_begin_batch();
                }
            }

            // 2. Mixer forward (GDP or DSA with doc_id packing!)
            match &block.mixer {
                MixerWeights::Gdp { w, .. } => {
                    dsa_lse.push(None);
                    let gdp_fused_m = &hid_pack_m;
                    let gdp_q_conv_m = &sh_h_m;
                    let gdp_k_conv_m = &x_pack_m;
                    let gdp_v_conv_m = &out_pack_m;
                    let gdp_out_m = &sh_out_m;
                    unsafe {
                        mist_mtl_enc_bf16_gemm(
                            w.w_fused.mtl().unwrap().raw(),
                            cur_m.raw(),
                            gdp_fused_m.raw(),
                            w.w_fused.rows as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_gdp_fused_fwd(
                            lora,
                            bi,
                            cur_m.raw(),
                            &lora_h,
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
                        mist_mtl_enc_train_gdp_conv1d_fwd(
                            gdp_fused_m.raw(),
                            w.m_q_conv_t.as_ref().unwrap().raw(),
                            doc_id_m.raw(),
                            gdp_q_conv_m.raw(),
                            q_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            q_off,
                        );
                        mist_mtl_enc_train_gdp_conv1d_fwd(
                            gdp_fused_m.raw(),
                            w.m_k_conv_t.as_ref().unwrap().raw(),
                            doc_id_m.raw(),
                            gdp_k_conv_m.raw(),
                            k_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            k_off,
                        );
                        mist_mtl_enc_train_gdp_conv1d_fwd(
                            gdp_fused_m.raw(),
                            w.m_v_conv_t.as_ref().unwrap().raw(),
                            doc_id_m.raw(),
                            gdp_v_conv_m.raw(),
                            v_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            v_off,
                        );
                        mist_mtl_enc_train_gdp_prep_fwd(
                            gdp_q_conv_m.raw(),
                            gdp_k_conv_m.raw(),
                            gdp_fused_m.raw(),
                            w.m_neg_exp_a.as_ref().unwrap().raw(),
                            w.m_dt_bias.as_ref().unwrap().raw(),
                            gdp_qn_m.raw(),
                            gdp_kn_m.raw(),
                            gdp_inv_m.raw(),
                            gdp_gb_m.raw(),
                            h as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            b_off,
                            dec_off,
                            lower_bnd,
                        );
                        mist_mtl_enc_train_gdp_rec_fwd_ckpt(
                            gdp_qn_m.raw(),
                            gdp_kn_m.raw(),
                            gdp_v_conv_m.raw(),
                            gdp_gb_m.raw(),
                            doc_id_m.raw(),
                            gdp_oraw_m.raw(),
                            std::ptr::null_mut(),
                            h as u32,
                            t_u32,
                            64,
                            0,
                        );
                        mist_mtl_enc_train_gdp_gate_norm_fwd(
                            gdp_oraw_m.raw(),
                            gdp_fused_m.raw(),
                            w.m_o_norm.as_ref().unwrap().raw(),
                            gdp_out_m.raw(),
                            h as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            gate_off,
                            eps,
                        );
                        mist_mtl_enc_bf16_gemm(
                            w.wo.mtl().unwrap().raw(),
                            gdp_out_m.raw(),
                            update_m.raw(),
                            dim_u32,
                            (h * v) as u32,
                            t_u32,
                        );
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::GdpWo),
                            gdp_out_m.raw(),
                            0,
                            &lora_h,
                            update_m.raw(),
                            0,
                            t_len,
                            h * v,
                            dim,
                            0,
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
                }
                MixerWeights::Dsa { w, .. } => {
                    let dsa_q_m = &x_pack_m;
                    let dsa_k_m = &rlogits_m;
                    let dsa_v_m = &lat_in_m;
                    let dsa_o_m = &out_pack_m;
                    let lse_m = MtlBuf::alloc(t_len * nh * 4).context("MTL train dsa lse")?;
                    unsafe {
                        mist_mtl_enc_bf16_gemm(
                            w.wq.mtl().unwrap().raw(),
                            cur_m.raw(),
                            dsa_q_m.raw(),
                            (nh * hd) as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::DsaWq),
                            cur_m.raw(),
                            0,
                            &lora_h,
                            dsa_q_m.raw(),
                            0,
                            t_len,
                            dim,
                            nh * hd,
                            0,
                            0,
                        );
                        mist_mtl_enc_bf16_gemm(
                            w.wk.mtl().unwrap().raw(),
                            cur_m.raw(),
                            dsa_k_m.raw(),
                            hd as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::DsaWk),
                            cur_m.raw(),
                            0,
                            &lora_h,
                            dsa_k_m.raw(),
                            0,
                            t_len,
                            dim,
                            hd,
                            0,
                            0,
                        );
                        mist_mtl_enc_bf16_gemm(
                            w.wv.mtl().unwrap().raw(),
                            cur_m.raw(),
                            dsa_v_m.raw(),
                            hd as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::DsaWv),
                            cur_m.raw(),
                            0,
                            &lora_h,
                            dsa_v_m.raw(),
                            0,
                            t_len,
                            dim,
                            hd,
                            0,
                            0,
                        );
                        mist_mtl_enc_train_dsa_mqa_fwd_lse(
                            dsa_q_m.raw(),
                            dsa_k_m.raw(),
                            dsa_v_m.raw(),
                            doc_id_m.raw(),
                            dsa_o_m.raw(),
                            lse_m.raw(),
                            t_u32,
                            nh as u32,
                        );
                        mist_mtl_enc_bf16_gemm(
                            w.wo.mtl().unwrap().raw(),
                            dsa_o_m.raw(),
                            update_m.raw(),
                            dim_u32,
                            (nh * hd) as u32,
                            t_u32,
                        );
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::DsaWo),
                            dsa_o_m.raw(),
                            0,
                            &lora_h,
                            update_m.raw(),
                            0,
                            t_len,
                            nh * hd,
                            dim,
                            0,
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
                    dsa_lse.push(Some(lse_m));
                }
            }

            // 3. FFN forward (None, Dense, or Shortcut MoE saving `lat_acc`!)
            match &block.ffn {
                FfnWeights::None => {
                    moe_saved.push(None);
                    unsafe {
                        mist_mtl_commit_and_wait();
                    }
                }
                FfnWeights::Dense {
                    conn, m_norm, w, ..
                } => {
                    moe_saved.push(None);
                    let dense_h_m = &hid_pack_m;
                    unsafe {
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
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::DenseW1),
                            cur_m.raw(),
                            0,
                            &lora_h,
                            dense_h_m.raw(),
                            0,
                            t_len,
                            dim,
                            w.w1.rows,
                            0,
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
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::DenseW2),
                            dense_h_m.raw(),
                            0,
                            &lora_h,
                            update_m.raw(),
                            0,
                            t_len,
                            w.w2.cols,
                            dim,
                            0,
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
                        mist_mtl_commit_and_wait();
                    }
                }
                FfnWeights::Moe {
                    conn, m_norm, w, ..
                } => {
                    let MoeRouteInfo {
                        slot_tok_m,
                        slot_wt_m,
                        tok_slots_m,
                        tok_wts_m,
                        active_all,
                        hit_active,
                        mut miss_active,
                        total_slots,
                    } = moe_route_info.take().unwrap();

                    // Pin cached hit blobs before encoding GPU pass.
                    let mut hit_blobs = Vec::with_capacity(hit_active.len());
                    for &(eid, start_tok, cnt) in &hit_active {
                        let ew = model.expert_store.get_expert(w.moe_idx, eid)?;
                        if let Some(blob) = ew.blob() {
                            hit_blobs.push((std::sync::Arc::clone(blob), start_tok, cnt));
                        }
                    }

                    unsafe {
                        // Shared expert (reads S_mid) + down_proj (reads pre-mixer shortcut_m)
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
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::MoeDownProj),
                            shortcut_m.raw(),
                            0,
                            &lora_h,
                            lat_in_m.raw(),
                            0,
                            t_len,
                            dim,
                            lat,
                            0,
                            0,
                        );
                        mist_mtl_enc_moe_gather(
                            lat_in_m.raw(),
                            slot_tok_m.raw(),
                            x_pack_m.raw(),
                            lat as u32,
                            total_slots as u32,
                        );
                        mist_mtl_enc_bf16_gemm(
                            w.shared_w1.mtl().unwrap().raw(),
                            cur_m.raw(),
                            sh_h_m.raw(),
                            eh as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::MoeSharedW1),
                            cur_m.raw(),
                            0,
                            &lora_h,
                            sh_h_m.raw(),
                            0,
                            t_len,
                            dim,
                            eh,
                            0,
                            0,
                        );
                        mist_mtl_enc_clamped_sq_relu(sh_h_m.raw(), 0, (t_len * eh) as u32, clamp);
                        mist_mtl_enc_bf16_gemm(
                            w.shared_w2.mtl().unwrap().raw(),
                            sh_h_m.raw(),
                            sh_out_m.raw(),
                            dim_u32,
                            eh as u32,
                            t_u32,
                        );
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::MoeSharedW2),
                            sh_h_m.raw(),
                            0,
                            &lora_h,
                            sh_out_m.raw(),
                            0,
                            t_len,
                            eh,
                            dim,
                            0,
                            0,
                        );
                        if !hit_blobs.is_empty() {
                            grp.encode_fwd(
                                hit_blobs.iter().map(|(b, st, cnt)| (b.as_ref(), *st, *cnt)),
                                true,
                                &x_pack_m,
                                &hid_pack_m,
                                eh,
                                lat,
                                clamp,
                            );
                            grp.encode_fwd(
                                hit_blobs.iter().map(|(b, st, cnt)| (b.as_ref(), *st, *cnt)),
                                false,
                                &hid_pack_m,
                                &out_pack_m,
                                lat,
                                eh,
                                0.0,
                            );
                        }
                        mist_mtl_commit_and_wait();
                    }
                    drop(hit_blobs);

                    // Stream any uncached experts in bounded scan-resistant waves.
                    if !miss_active.is_empty() {
                        miss_active.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));
                        for chunk in miss_active.chunks(wave_sz) {
                            let req: Vec<(usize, usize)> =
                                chunk.iter().map(|&(eid, _, cnt)| (eid, cnt)).collect();
                            let blobs = model
                                .expert_store
                                .fetch_prefill_misses_scan_resistant(w.moe_idx, &req)?;
                            unsafe {
                                mist_mtl_begin_batch();
                                grp.encode_fwd(
                                    blobs
                                        .iter()
                                        .zip(chunk.iter())
                                        .map(|(b, &(_, st, cnt))| (b.as_ref(), st, cnt)),
                                    true,
                                    &x_pack_m,
                                    &hid_pack_m,
                                    eh,
                                    lat,
                                    clamp,
                                );
                                grp.encode_fwd(
                                    blobs
                                        .iter()
                                        .zip(chunk.iter())
                                        .map(|(b, &(_, st, cnt))| (b.as_ref(), st, cnt)),
                                    false,
                                    &hid_pack_m,
                                    &out_pack_m,
                                    lat,
                                    eh,
                                    0.0,
                                );
                                mist_mtl_commit_and_wait();
                            }
                            drop(blobs);
                        }
                    }

                    // Save `lat_acc` for single-pass MXFP4 backward, then finish RMSNorm + up_proj + wide_write!
                    let lat_acc_m = MtlBuf::alloc(t_len * lat * 4).context("MTL train lat_acc")?;
                    unsafe {
                        mist_mtl_begin_batch();
                        mist_mtl_enc_moe_gather_accum_topk(
                            out_pack_m.raw(),
                            tok_slots_m.raw(),
                            tok_wts_m.raw(),
                            lat_acc_m.raw(),
                            lat as u32,
                            topk_moe as u32,
                            t_u32,
                        );
                        mist_mtl_enc_rms_norm_batch(
                            lat_acc_m.raw(),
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
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::MoeUpProj),
                            lat_norm_m.raw(),
                            0,
                            &lora_h,
                            routed_out_m.raw(),
                            0,
                            t_len,
                            lat,
                            dim,
                            0,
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
                        mist_mtl_commit_and_wait();
                    }

                    moe_saved.push(Some(SavedMoeBlock {
                        lat_acc: lat_acc_m,
                        slot_tok: slot_tok_m,
                        slot_wt: slot_wt_m,
                        tok_slots: tok_slots_m,
                        active_experts: active_all,
                        total_slots,
                    }));
                }
            }
        }

        // Copy final 3-stream residual out of cached scratch into dedicated checkpoint buffer.
        let final_streams =
            MtlBuf::alloc(t_len * n_streams * dim * 4).context("MTL train final_streams")?;
        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_copy_f32(streams_m.raw(), 0, final_streams.raw(), 0, stream_elems);
            mist_mtl_commit_and_wait();
        }

        Ok(ForwardCheckpoint {
            t_len,
            act_dtype,
            doc_id_m,
            block_inputs,
            final_streams,
            moe_saved,
            dsa_lse,
            _transient_guard: transient_guard,
        })
    }
}
