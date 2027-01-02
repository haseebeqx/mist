//! Exact manual backward pass (Cut Cross-Entropy + block-reverse recompute & BPTT)
//! accumulating gradients into `TrainableLora` with strict IEEE-754 F32 math and zero global atomics.

#[cfg(not(target_os = "macos"))]
use anyhow::bail;
use anyhow::{ensure, Context, Result};

use crate::lora::LoraBlockSlot;
use crate::metal::MtlBuf;
use crate::model::{FfnWeights, MixerWeights, NemoChonkModel};
use crate::weights::ExpertStore;

use super::forward::{
    encode_trainable_lora_fwd, encode_trainable_lora_gdp_fused_fwd, ActivationDtype,
    ForwardCheckpoint, TrainMoeGroupedBuf,
};
use super::lora_state::{TrainableLora, TrainableLoraLinear};

/// Cut Cross-Entropy token chunk size (64 MiB logit tile for V=262,144 vs 4.0 GiB full-sequence).
const CCE_CHUNK_TOKENS: usize = 64;
/// GDP chunk checkpoint stride for reverse-time BPTT (balances 24–40 MiB ckpt vs 72 MiB replay).
const GDP_BWD_CHUNK: usize = 32;

/// Scalar loss & token statistics returned by a forward+backward (or eval-only) step.
#[derive(Debug, Clone, Copy)]
pub struct LossResult {
    pub mean_loss: f64,
    pub valid_tokens: usize,
    pub cce_secs: f64,
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
unsafe fn encode_trainable_lora_bwd(
    lin: Option<&TrainableLoraLinear>,
    x_raw: *mut std::ffi::c_void,
    x_off: usize,
    dy_raw: *mut std::ffi::c_void,
    dy_off: usize,
    dx_raw: *mut std::ffi::c_void,
    dx_off: usize,
    h_scratch: &MtlBuf,
    dh_scratch: &MtlBuf,
    t_len: usize,
    k: usize,
    m: usize,
    dy_stride: usize,
    dy_col_off: usize,
) {
    let Some(l) = lin else { return };
    if l.rank == 0 || t_len == 0 {
        return;
    }
    let eff_stride = if dy_stride == 0 { m } else { dy_stride };
    crate::metal::mist_mtl_enc_train_lora_bwd(
        l.a.raw(),
        l.bt.raw(),
        l.da.raw(),
        l.dbt.raw(),
        x_raw,
        x_off,
        dy_raw,
        dy_off,
        dx_raw,
        dx_off,
        h_scratch.raw(),
        dh_scratch.raw(),
        m as u32,
        k as u32,
        l.rank as u32,
        t_len as u32,
        eff_stride as u32,
        dy_col_off as u32,
        l.scale,
    );
}

/// Evaluate mean cross-entropy loss over `targets` using Chunked Cut Cross-Entropy (`64 MiB` peak
/// logit tile for 262K vocab), optionally computing `d_final_streams[T, 3, dim]` and `output` LoRA
/// gradients when `backward = true`.
#[cfg(target_os = "macos")]
pub fn compute_cut_cross_entropy<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    lora: &TrainableLora,
    ckpt: &ForwardCheckpoint,
    targets: &[i32],
    backward: bool,
) -> Result<(LossResult, Option<MtlBuf>)> {
    compute_cut_cross_entropy_scaled(model, lora, ckpt, targets, backward, None)
}

/// Same as `compute_cut_cross_entropy`, with an optional explicit per-token gradient scale
/// (`grad_scale = Some(1.0 / step_valid_tokens)` for token-weighted gradient accumulation;
/// `None` defaults to `1.0 / microbatch_valid_tokens`).
#[cfg(target_os = "macos")]
pub fn compute_cut_cross_entropy_scaled<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    lora: &TrainableLora,
    ckpt: &ForwardCheckpoint,
    targets: &[i32],
    backward: bool,
    grad_scale: Option<f32>,
) -> Result<(LossResult, Option<MtlBuf>)> {
    use crate::metal::*;

    let cce_t0 = std::time::Instant::now();
    let t_len = ckpt.t_len;
    ensure!(
        targets.len() == t_len,
        "targets len ({}) != checkpoint len ({t_len})",
        targets.len()
    );

    let dim = model.params.dim;
    let n_streams = model.params.num_streams();
    let v_sz = model.params.vocab_size;
    let eps = model.params.norm_eps;

    // Compact only non-ignored tokens (`target >= 0`) so SFT assistant-only masking skips prompt tokens!
    let valid_positions: Vec<usize> = targets
        .iter()
        .enumerate()
        .filter_map(|(i, &y)| (y >= 0 && (y as usize) < v_sz).then_some(i))
        .collect();
    let n_valid = valid_positions.len();
    if n_valid == 0 {
        let ds = if backward {
            let mut buf = MtlBuf::alloc_cached(t_len * n_streams * dim * 4)
                .context("MTL train zero d_streams")?;
            buf.as_f32_mut().fill(0.0);
            Some(buf)
        } else {
            None
        };
        return Ok((
            LossResult {
                mean_loss: 0.0,
                valid_tokens: 0,
                cce_secs: cce_t0.elapsed().as_secs_f64(),
            },
            ds,
        ));
    }

    // 1. Readout wide_read_rmsnorm: final_streams[T, 3, dim] -> h_all[T, dim]
    let h_all_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL CCE h_all")?;
    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_wide_read_batch(
            ckpt.final_streams.raw(),
            model.m_output_norm.as_ref().unwrap().raw(),
            h_all_m.raw(),
            std::ptr::null_mut(),
            model.readout_read[0],
            model.readout_read[1],
            model.readout_read[2],
            eps,
            dim as u32,
            0,
            t_len as u32,
        );
        mist_mtl_commit_and_wait();
    }

    let b_max = CCE_CHUNK_TOKENS.min(n_valid);
    let mut h_chunk_m = MtlBuf::alloc_cached(b_max * dim * 4).context("MTL CCE h_chunk")?;
    let dh_chunk_m = MtlBuf::alloc_cached(b_max * dim * 4).context("MTL CCE dh_chunk")?;
    let logits_chunk_m = MtlBuf::alloc_cached(b_max * v_sz * 4).context("MTL CCE logits_chunk")?;
    let mut tgts_chunk_m = MtlBuf::alloc_cached(b_max * 4).context("MTL CCE targets_chunk")?;
    let losses_chunk_m = MtlBuf::alloc_cached(b_max * 4).context("MTL CCE losses_chunk")?;
    let lora_h = MtlBuf::alloc_cached(b_max * lora.rank.max(1) * 4).context("MTL CCE lora_h")?;
    let lora_dh = MtlBuf::alloc_cached(b_max * lora.rank.max(1) * 4).context("MTL CCE lora_dh")?;

    let mut dh_all_m = if backward {
        let mut buf = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL CCE dh_all")?;
        buf.as_f32_mut().fill(0.0);
        Some(buf)
    } else {
        None
    };

    let inv_n_valid = grad_scale.unwrap_or_else(|| 1.0f32 / (n_valid as f32));
    let h_all_slice = h_all_m.as_f32();
    let mut loss_sum = 0.0f64;

    for pos_chunk in valid_positions.chunks(b_max) {
        let b_cnt = pos_chunk.len();
        {
            let hc = h_chunk_m.as_f32_mut();
            let tc = tgts_chunk_m.as_u32_mut();
            for (ci, &pos) in pos_chunk.iter().enumerate() {
                hc[ci * dim..(ci + 1) * dim]
                    .copy_from_slice(&h_all_slice[pos * dim..(pos + 1) * dim]);
                tc[ci] = targets[pos] as u32;
            }
        }

        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_bf16_gemm(
                model.output.mtl().unwrap().raw(),
                h_chunk_m.raw(),
                logits_chunk_m.raw(),
                v_sz as u32,
                dim as u32,
                b_cnt as u32,
            );
            encode_trainable_lora_fwd(
                lora.output.as_ref(),
                h_chunk_m.raw(),
                0,
                &lora_h,
                logits_chunk_m.raw(),
                0,
                b_cnt,
                dim,
                v_sz,
                0,
                0,
            );
            mist_mtl_enc_train_ce_loss_grad(
                logits_chunk_m.raw(),
                tgts_chunk_m.raw(),
                0,
                losses_chunk_m.raw(),
                0,
                b_cnt as u32,
                v_sz as u32,
                inv_n_valid,
            );
            if backward {
                mist_mtl_enc_train_bf16_gemm_nt_off(
                    model.output.mtl().unwrap().raw(),
                    logits_chunk_m.raw(),
                    0,
                    dh_chunk_m.raw(),
                    0,
                    v_sz as u32,
                    dim as u32,
                    b_cnt as u32,
                );
                encode_trainable_lora_bwd(
                    lora.output.as_ref(),
                    h_chunk_m.raw(),
                    0,
                    logits_chunk_m.raw(),
                    0,
                    dh_chunk_m.raw(),
                    0,
                    &lora_h,
                    &lora_dh,
                    b_cnt,
                    dim,
                    v_sz,
                    0,
                    0,
                );
            }
            mist_mtl_commit_and_wait();
        }

        let ls = losses_chunk_m.as_f32();
        for &lv in &ls[..b_cnt] {
            loss_sum += lv as f64;
        }
        if let Some(ref mut dh_all) = dh_all_m {
            let src = dh_chunk_m.as_f32();
            let dst = dh_all.as_f32_mut();
            for (ci, &pos) in pos_chunk.iter().enumerate() {
                dst[pos * dim..(pos + 1) * dim].copy_from_slice(&src[ci * dim..(ci + 1) * dim]);
            }
        }
    }

    let d_final_streams = if let Some(ref dh_all) = dh_all_m {
        let mut d_streams =
            MtlBuf::alloc_cached(t_len * n_streams * dim * 4).context("MTL CCE d_final_streams")?;
        d_streams.as_f32_mut().fill(0.0);
        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_train_wide_read_bwd(
                ckpt.final_streams.raw(),
                model.m_output_norm.as_ref().unwrap().raw(),
                dh_all.raw(),
                d_streams.raw(),
                model.readout_read[0],
                model.readout_read[1],
                model.readout_read[2],
                eps,
                dim as u32,
                t_len as u32,
            );
            mist_mtl_commit_and_wait();
        }
        Some(d_streams)
    } else {
        None
    };

    Ok((
        LossResult {
            mean_loss: loss_sum / (n_valid as f64),
            valid_tokens: n_valid,
            cce_secs: cce_t0.elapsed().as_secs_f64(),
        },
        d_final_streams,
    ))
}

/// Run Chunked Cut Cross-Entropy + full reverse-block manual backward pass, accumulating
/// gradients into `lora.{da, dbt}`. Returns mean NLL loss and count of active loss tokens.
pub fn backward_train<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    lora: &TrainableLora,
    ckpt: &ForwardCheckpoint,
    targets: &[i32],
) -> Result<LossResult> {
    backward_train_with_scale(model, lora, ckpt, targets, None)
}

/// Same as `backward_train`, allowing an explicit per-token gradient scale
/// (`Some(1.0 / step_valid_tokens)`) for exact valid-token-weighted gradient accumulation.
pub fn backward_train_with_scale<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    lora: &TrainableLora,
    ckpt: &ForwardCheckpoint,
    targets: &[i32],
    grad_scale: Option<f32>,
) -> Result<LossResult> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (model, lora, ckpt, targets, grad_scale);
        bail!("Direct Metal 3/4 training requires macOS on Apple Silicon");
    }

    #[cfg(target_os = "macos")]
    {
        use crate::metal::*;

        let (loss_res, d_streams_opt) =
            compute_cut_cross_entropy_scaled(model, lora, ckpt, targets, true, grad_scale)?;
        let Some(d_streams_m) = d_streams_opt else {
            return Ok(loss_res);
        };
        if loss_res.valid_tokens == 0 {
            return Ok(loss_res);
        }

        let t_len = ckpt.t_len;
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
        let dim_u32 = dim as u32;
        let t_u32 = t_len as u32;
        let stream_elems = (t_len * n_streams * dim) as u32;

        // Reusable active-block backward buffers.
        let s_in_m = MtlBuf::alloc_cached(t_len * n_streams * dim * 4).context("MTL bwd s_in")?;
        let s_mid_m = MtlBuf::alloc_cached(t_len * n_streams * dim * 4).context("MTL bwd s_mid")?;
        let mut ds_shortcut_m =
            MtlBuf::alloc_cached(t_len * n_streams * dim * 4).context("MTL bwd ds_shortcut")?;
        let cur_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL bwd cur")?;
        let d_cur_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL bwd d_cur")?;
        let d_cur_tmp_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL bwd d_cur_tmp")?;
        let d_upd_ffn_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL bwd d_upd_ffn")?;
        let d_upd_attn_m = MtlBuf::alloc_cached(t_len * dim * 4).context("MTL bwd d_upd_attn")?;
        let lora_h =
            MtlBuf::alloc_cached(t_len * lora.rank.max(1) * 4).context("MTL bwd lora_h")?;
        let lora_dh =
            MtlBuf::alloc_cached(t_len * lora.rank.max(1) * 4).context("MTL bwd lora_dh")?;

        // Dense / Shared FFN scratch
        let ffn_max_h = model.params.hidden_dim.max(eh);
        let ffn_z1_m = MtlBuf::alloc_cached(t_len * ffn_max_h * 4).context("MTL bwd ffn_z1")?;
        let ffn_h1_m = MtlBuf::alloc_cached(t_len * ffn_max_h * 4).context("MTL bwd ffn_h1")?;
        let ffn_dh1_m = MtlBuf::alloc_cached(t_len * ffn_max_h * 4).context("MTL bwd ffn_dh1")?;

        // MoE routed backward scratch (wave-compacted for eh so peak eh scratch is bounded!)
        let lat_in_m = MtlBuf::alloc_cached(t_len * lat * 4).context("MTL bwd lat_in")?;
        let lat_norm_m = MtlBuf::alloc_cached(t_len * lat * 4).context("MTL bwd lat_norm")?;
        let d_lat_norm_m = MtlBuf::alloc_cached(t_len * lat * 4).context("MTL bwd d_lat_norm")?;
        let d_lat_acc_m = MtlBuf::alloc_cached(t_len * lat * 4).context("MTL bwd d_lat_acc")?;
        let d_lat_in_m = MtlBuf::alloc_cached(t_len * lat * 4).context("MTL bwd d_lat_in")?;
        let x_pack_m = MtlBuf::alloc_cached(total_routed * lat * 4).context("MTL bwd x_pack")?;
        let d_out_pack_m =
            MtlBuf::alloc_cached(total_routed * lat * 4).context("MTL bwd d_out_pack")?;
        let d_x_pack_m =
            MtlBuf::alloc_cached(total_routed * lat * 4).context("MTL bwd d_x_pack")?;

        // Wave-local compacted MoE buffers: cap per-wave slots to keep peak `eh` scratch <= 128 MiB!
        let max_wave_slots = total_routed.clamp(1, 4096);
        let w_x_m = MtlBuf::alloc_cached(max_wave_slots * lat * 4).context("MTL bwd w_x")?;
        let w_dout_m = MtlBuf::alloc_cached(max_wave_slots * lat * 4).context("MTL bwd w_dout")?;
        let w_dx_m = MtlBuf::alloc_cached(max_wave_slots * lat * 4).context("MTL bwd w_dx")?;
        let mut w_slot_src_m =
            MtlBuf::alloc_cached(max_wave_slots * 4).context("MTL bwd w_slot_src")?;
        let w_z1_m = MtlBuf::alloc_cached(max_wave_slots * eh * 4).context("MTL bwd w_z1")?;
        let w_dh1_m = MtlBuf::alloc_cached(max_wave_slots * eh * 4).context("MTL bwd w_dh1")?;
        let mut grp = TrainMoeGroupedBuf::new(ne);

        // GDP backward scratch
        let n_gdp_chunks = t_len.div_ceil(GDP_BWD_CHUNK);
        let gdp_fused_m =
            MtlBuf::alloc_cached(t_len * gdp_fused_rows.max(1) * 4).context("MTL bwd gdp_fused")?;
        let gdp_dfused_m = MtlBuf::alloc_cached(t_len * gdp_fused_rows.max(1) * 4)
            .context("MTL bwd gdp_dfused")?;
        let gdp_qc_m = MtlBuf::alloc_cached(t_len * q_len.max(1) * 4).context("MTL bwd gdp_qc")?;
        let gdp_kc_m = MtlBuf::alloc_cached(t_len * k_len.max(1) * 4).context("MTL bwd gdp_kc")?;
        let gdp_vc_m = MtlBuf::alloc_cached(t_len * v_len.max(1) * 4).context("MTL bwd gdp_vc")?;
        let gdp_qn_m = MtlBuf::alloc_cached(t_len * q_len.max(1) * 4).context("MTL bwd gdp_qn")?;
        let gdp_kn_m = MtlBuf::alloc_cached(t_len * k_len.max(1) * 4).context("MTL bwd gdp_kn")?;
        let gdp_inv_m =
            MtlBuf::alloc_cached(t_len * h.max(1) * 4 * 4).context("MTL bwd gdp_inv")?;
        let gdp_gb_m = MtlBuf::alloc_cached(t_len * h.max(1) * 4 * 4).context("MTL bwd gdp_gb")?;
        let gdp_oraw_m =
            MtlBuf::alloc_cached(t_len * (h * v).max(1) * 4).context("MTL bwd gdp_oraw")?;
        let gdp_out_m =
            MtlBuf::alloc_cached(t_len * (h * v).max(1) * 4).context("MTL bwd gdp_out")?;
        let gdp_dout_m =
            MtlBuf::alloc_cached(t_len * (h * v).max(1) * 4).context("MTL bwd gdp_dout")?;
        let gdp_doraw_m =
            MtlBuf::alloc_cached(t_len * (h * v).max(1) * 4).context("MTL bwd gdp_doraw")?;
        let gdp_dqn_m =
            MtlBuf::alloc_cached(t_len * q_len.max(1) * 4).context("MTL bwd gdp_dqn")?;
        let gdp_dkn_m =
            MtlBuf::alloc_cached(t_len * k_len.max(1) * 4).context("MTL bwd gdp_dkn")?;
        let gdp_dvc_m =
            MtlBuf::alloc_cached(t_len * v_len.max(1) * 4).context("MTL bwd gdp_dvc")?;
        let gdp_dgb_m =
            MtlBuf::alloc_cached(t_len * h.max(1) * 4 * 4).context("MTL bwd gdp_dgb")?;
        let gdp_dqc_m =
            MtlBuf::alloc_cached(t_len * q_len.max(1) * 4).context("MTL bwd gdp_dqc")?;
        let gdp_dkc_m =
            MtlBuf::alloc_cached(t_len * k_len.max(1) * 4).context("MTL bwd gdp_dkc")?;
        let gdp_sckpt_m = MtlBuf::alloc_cached(n_gdp_chunks * h.max(1) * 64 * 128 * 4)
            .context("MTL bwd gdp_sckpt")?;
        let gdp_schunk_m = MtlBuf::alloc_cached(GDP_BWD_CHUNK * 3 * h.max(1) * 64 * 128 * 4)
            .context("MTL bwd gdp_schunk")?;
        let mut gdp_ds_carry_m =
            MtlBuf::alloc_cached(h.max(1) * 64 * 128 * 4).context("MTL bwd gdp_ds_carry")?;

        // DSA backward scratch
        let dsa_q_m = MtlBuf::alloc_cached(t_len * nh * hd * 4).context("MTL bwd dsa_q")?;
        let dsa_k_m = MtlBuf::alloc_cached(t_len * hd * 4).context("MTL bwd dsa_k")?;
        let dsa_v_m = MtlBuf::alloc_cached(t_len * hd * 4).context("MTL bwd dsa_v")?;
        let dsa_o_m = MtlBuf::alloc_cached(t_len * nh * hd * 4).context("MTL bwd dsa_o")?;
        let dsa_do_m = MtlBuf::alloc_cached(t_len * nh * hd * 4).context("MTL bwd dsa_do")?;
        let dsa_dq_m = MtlBuf::alloc_cached(t_len * nh * hd * 4).context("MTL bwd dsa_dq")?;
        let dsa_dk_m = MtlBuf::alloc_cached(t_len * hd * 4).context("MTL bwd dsa_dk")?;
        let dsa_dv_m = MtlBuf::alloc_cached(t_len * hd * 4).context("MTL bwd dsa_dv")?;
        let dsa_d_m = MtlBuf::alloc_cached(t_len * nh * 4).context("MTL bwd dsa_D")?;

        for bi in (0..model.blocks.len()).rev() {
            let block = &model.blocks[bi];

            // 0. Materialize checkpointed S_in[bi] into F32 `s_in_m`.
            unsafe {
                mist_mtl_begin_batch();
                match ckpt.act_dtype {
                    ActivationDtype::F32 => {
                        mist_mtl_enc_copy_f32(
                            ckpt.block_inputs[bi].raw(),
                            0,
                            s_in_m.raw(),
                            0,
                            stream_elems,
                        );
                    }
                    ActivationDtype::Bf16 => {
                        mist_mtl_enc_train_bf16_to_f32(
                            ckpt.block_inputs[bi].raw(),
                            s_in_m.raw(),
                            stream_elems,
                        );
                    }
                }
                mist_mtl_commit_and_wait();
            }

            // 1. If block has FFN (Dense or MoE), undo FFN wide_write on d_streams_m -> (dS_mid, d_upd_ffn).
            let mut has_shortcut_grad = false;
            match &block.ffn {
                FfnWeights::None => {}
                FfnWeights::Dense { conn, .. } => unsafe {
                    mist_mtl_begin_batch();
                    mist_mtl_enc_train_wide_write_bwd(
                        d_streams_m.raw(),
                        d_upd_ffn_m.raw(),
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
                },
                FfnWeights::Moe { conn, w, .. } => {
                    has_shortcut_grad = true;
                    let saved = ckpt.moe_saved[bi]
                        .as_ref()
                        .context("missing SavedMoeBlock in backward")?;

                    // 1a. Undo FFN wide_write AND run up_proj + routed_norm + gather_accum backward + shortcut recompute.
                    unsafe {
                        mist_mtl_begin_batch();
                        mist_mtl_enc_train_wide_write_bwd(
                            d_streams_m.raw(),
                            d_upd_ffn_m.raw(),
                            conn.retain[0],
                            conn.retain[1],
                            conn.retain[2],
                            conn.write[0],
                            conn.write[1],
                            conn.write[2],
                            dim_u32,
                            t_u32,
                        );
                        // Recompute lat_norm = rms_norm(saved.lat_acc, routed_norm)
                        mist_mtl_enc_rms_norm_batch(
                            saved.lat_acc.raw(),
                            w.m_routed_norm.as_ref().unwrap().raw(),
                            lat_norm_m.raw(),
                            eps,
                            lat as u32,
                            t_u32,
                        );
                        // up_proj backward -> d_lat_norm (+ LoRA MoeUpProj)
                        mist_mtl_enc_train_bf16_gemm_nt_off(
                            w.up_proj.mtl().unwrap().raw(),
                            d_upd_ffn_m.raw(),
                            0,
                            d_lat_norm_m.raw(),
                            0,
                            dim_u32,
                            lat as u32,
                            t_u32,
                        );
                        encode_trainable_lora_bwd(
                            lora.block_slot(bi, LoraBlockSlot::MoeUpProj),
                            lat_norm_m.raw(),
                            0,
                            d_upd_ffn_m.raw(),
                            0,
                            d_lat_norm_m.raw(),
                            0,
                            &lora_h,
                            &lora_dh,
                            t_len,
                            lat,
                            dim,
                            0,
                            0,
                        );
                        // rms_norm_bwd -> d_lat_acc -> moe_gather_accum_bwd -> d_out_pack
                        mist_mtl_enc_train_rms_norm_bwd(
                            saved.lat_acc.raw(),
                            w.m_routed_norm.as_ref().unwrap().raw(),
                            d_lat_norm_m.raw(),
                            d_lat_acc_m.raw(),
                            eps,
                            lat as u32,
                            t_u32,
                        );
                        mist_mtl_enc_train_moe_gather_accum_bwd(
                            d_lat_acc_m.raw(),
                            saved.slot_tok.raw(),
                            saved.slot_wt.raw(),
                            d_out_pack_m.raw(),
                            lat as u32,
                            saved.total_slots as u32,
                        );
                        // Recompute shortcut_m = wide_read(S_in) & lat_in = down_proj @ shortcut & x_pack
                        mist_mtl_enc_wide_read_batch(
                            s_in_m.raw(),
                            w.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                            cur_m.raw(),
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
                            w.down_proj.mtl().unwrap().raw(),
                            cur_m.raw(),
                            lat_in_m.raw(),
                            lat as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_fwd(
                            lora.block_slot(bi, LoraBlockSlot::MoeDownProj),
                            cur_m.raw(),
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
                            saved.slot_tok.raw(),
                            x_pack_m.raw(),
                            lat as u32,
                            saved.total_slots as u32,
                        );
                        mist_mtl_commit_and_wait();
                    }

                    // 1b. Single-Pass Wave-Scheduled MXFP4 Expert Backward (hits first, then scan-resistant miss waves)!
                    //     Each expert blob is pinned ONCE for (W1_fwd -> W2_nt -> sq_relu_bwd -> W1_nt)!
                    let mut hit_list = Vec::new();
                    let mut miss_list = Vec::new();
                    for &(eid, st, cnt) in &saved.active_experts {
                        if model.expert_store.is_cached(w.moe_idx, eid) {
                            hit_list.push((eid, st, cnt));
                        } else {
                            miss_list.push((eid, st, cnt));
                        }
                    }
                    miss_list.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));

                    let process_wave = |wave_items: &[(usize, usize, usize)],
                                        blobs: &[std::sync::Arc<crate::weights::ExpertBlob>],
                                        grp: &mut TrainMoeGroupedBuf,
                                        w_slot_src_m: &mut MtlBuf|
                     -> Result<()> {
                        // Sub-batch into `<= max_wave_slots` so `eh` buffers stay <= 128 MiB!
                        let mut idx = 0usize;
                        while idx < wave_items.len() {
                            let mut sub_slots = 0usize;
                            let mut end = idx;
                            while end < wave_items.len() {
                                let cnt = wave_items[end].2;
                                if sub_slots > 0 && sub_slots + cnt > max_wave_slots {
                                    break;
                                }
                                sub_slots += cnt;
                                end += 1;
                            }
                            if sub_slots == 0 {
                                break;
                            }
                            // Build tiny u32 slot index map (<= 16 KiB) and let GPU gather/scatter
                            // at full UMA bandwidth inside the wave command buffer (zero CPU memcpy!).
                            let mut local_ranges = Vec::with_capacity(end - idx);
                            {
                                let slot_src = w_slot_src_m.as_u32_mut();
                                let mut loc = 0usize;
                                for &(_, st, cnt) in &wave_items[idx..end] {
                                    for k in 0..cnt {
                                        slot_src[loc + k] = (st + k) as u32;
                                    }
                                    local_ranges.push((loc, cnt));
                                    loc += cnt;
                                }
                            }

                            unsafe {
                                mist_mtl_begin_batch();
                                mist_mtl_enc_train_wave_gather_pair(
                                    x_pack_m.raw(),
                                    d_out_pack_m.raw(),
                                    w_slot_src_m.raw(),
                                    w_x_m.raw(),
                                    w_dout_m.raw(),
                                    lat as u32,
                                    sub_slots as u32,
                                );
                                // W1 forward (pre-activation z1, relu_limit = 0.0!)
                                grp.encode_fwd(
                                    blobs[idx..end]
                                        .iter()
                                        .zip(local_ranges.iter())
                                        .map(|(b, &(loc, cnt))| (b.as_ref(), loc, cnt)),
                                    true,
                                    &w_x_m,
                                    &w_z1_m,
                                    eh,
                                    lat,
                                    0.0,
                                );
                                // W2 transposed backward: d_h1 = d_out_pack @ W2
                                grp.encode_nt_bwd(
                                    blobs[idx..end]
                                        .iter()
                                        .zip(local_ranges.iter())
                                        .map(|(b, &(loc, cnt))| (b.as_ref(), loc, cnt)),
                                    false,
                                    &w_dout_m,
                                    &w_dh1_m,
                                    lat,
                                    eh,
                                )?;
                                // Clamped squared ReLU backward (in-place onto w_dh1_m -> d_z1!)
                                mist_mtl_enc_train_clamped_sq_relu_bwd(
                                    w_z1_m.raw(),
                                    w_dh1_m.raw(),
                                    w_dh1_m.raw(),
                                    (sub_slots * eh) as u32,
                                    clamp,
                                );
                                // W1 transposed backward: d_x = d_z1 @ W1
                                grp.encode_nt_bwd(
                                    blobs[idx..end]
                                        .iter()
                                        .zip(local_ranges.iter())
                                        .map(|(b, &(loc, cnt))| (b.as_ref(), loc, cnt)),
                                    true,
                                    &w_dh1_m,
                                    &w_dx_m,
                                    eh,
                                    lat,
                                )?;
                                mist_mtl_enc_train_wave_scatter(
                                    w_dx_m.raw(),
                                    w_slot_src_m.raw(),
                                    d_x_pack_m.raw(),
                                    lat as u32,
                                    sub_slots as u32,
                                );
                                mist_mtl_commit_and_wait();
                            }
                            idx = end;
                        }
                        Ok(())
                    };

                    if !hit_list.is_empty() {
                        let mut hit_blobs = Vec::with_capacity(hit_list.len());
                        for &(eid, _, _) in &hit_list {
                            let ew = model.expert_store.get_expert(w.moe_idx, eid)?;
                            hit_blobs.push(std::sync::Arc::clone(
                                ew.blob().context("expected Metal ExpertBlob in training")?,
                            ));
                        }
                        process_wave(&hit_list, &hit_blobs, &mut grp, &mut w_slot_src_m)?;
                    }
                    let wave_sz = if lat * eh <= 6_000_000 { 128 } else { 64 };
                    for chunk in miss_list.chunks(wave_sz) {
                        let req: Vec<(usize, usize)> =
                            chunk.iter().map(|&(eid, _, cnt)| (eid, cnt)).collect();
                        let blobs = model
                            .expert_store
                            .fetch_prefill_misses_scan_resistant(w.moe_idx, &req)?;
                        process_wave(chunk, &blobs, &mut grp, &mut w_slot_src_m)?;
                    }

                    // 1c. Gather-reduce d_x_pack -> d_lat_in -> down_proj backward -> dS_in_shortcut!
                    ds_shortcut_m.as_f32_mut().fill(0.0);
                    unsafe {
                        mist_mtl_begin_batch();
                        mist_mtl_enc_train_moe_gather_bwd(
                            d_x_pack_m.raw(),
                            saved.tok_slots.raw(),
                            d_lat_in_m.raw(),
                            lat as u32,
                            topk_moe as u32,
                            t_u32,
                        );
                        mist_mtl_enc_train_bf16_gemm_nt_off(
                            w.down_proj.mtl().unwrap().raw(),
                            d_lat_in_m.raw(),
                            0,
                            d_cur_m.raw(),
                            0,
                            lat as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_bwd(
                            lora.block_slot(bi, LoraBlockSlot::MoeDownProj),
                            cur_m.raw(),
                            0,
                            d_lat_in_m.raw(),
                            0,
                            d_cur_m.raw(),
                            0,
                            &lora_h,
                            &lora_dh,
                            t_len,
                            dim,
                            lat,
                            0,
                            0,
                        );
                        mist_mtl_enc_train_wide_read_bwd(
                            s_in_m.raw(),
                            w.m_shortcut_pre_norm.as_ref().unwrap().raw(),
                            d_cur_m.raw(),
                            ds_shortcut_m.raw(),
                            w.shortcut_read[0],
                            w.shortcut_read[1],
                            w.shortcut_read[2],
                            eps,
                            dim_u32,
                            t_u32,
                        );
                        mist_mtl_commit_and_wait();
                    }
                }
            }

            // 2. Recompute Mixer forward (`S_in -> S_mid`), saving Mixer intermediates for step 4!
            unsafe {
                mist_mtl_begin_batch();
                mist_mtl_enc_copy_f32(s_in_m.raw(), 0, s_mid_m.raw(), 0, stream_elems);
                mist_mtl_enc_wide_read_batch(
                    s_in_m.raw(),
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
                match &block.mixer {
                    MixerWeights::Gdp { w, .. } => {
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
                            ckpt.doc_id_m.raw(),
                            gdp_qc_m.raw(),
                            q_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            q_off,
                        );
                        mist_mtl_enc_train_gdp_conv1d_fwd(
                            gdp_fused_m.raw(),
                            w.m_k_conv_t.as_ref().unwrap().raw(),
                            ckpt.doc_id_m.raw(),
                            gdp_kc_m.raw(),
                            k_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            k_off,
                        );
                        mist_mtl_enc_train_gdp_conv1d_fwd(
                            gdp_fused_m.raw(),
                            w.m_v_conv_t.as_ref().unwrap().raw(),
                            ckpt.doc_id_m.raw(),
                            gdp_vc_m.raw(),
                            v_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            v_off,
                        );
                        mist_mtl_enc_train_gdp_prep_fwd(
                            gdp_qc_m.raw(),
                            gdp_kc_m.raw(),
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
                            gdp_vc_m.raw(),
                            gdp_gb_m.raw(),
                            ckpt.doc_id_m.raw(),
                            gdp_oraw_m.raw(),
                            gdp_sckpt_m.raw(),
                            h as u32,
                            t_u32,
                            GDP_BWD_CHUNK as u32,
                            1,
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
                        if !matches!(block.ffn, FfnWeights::None) {
                            // Need S_mid for Dense / Shared FFN recompute!
                            mist_mtl_enc_bf16_gemm(
                                w.wo.mtl().unwrap().raw(),
                                gdp_out_m.raw(),
                                d_upd_attn_m.raw(),
                                dim_u32,
                                (h * v) as u32,
                                t_u32,
                            );
                            encode_trainable_lora_fwd(
                                lora.block_slot(bi, LoraBlockSlot::GdpWo),
                                gdp_out_m.raw(),
                                0,
                                &lora_h,
                                d_upd_attn_m.raw(),
                                0,
                                t_len,
                                h * v,
                                dim,
                                0,
                                0,
                            );
                            mist_mtl_enc_wide_write_batch(
                                s_mid_m.raw(),
                                d_upd_attn_m.raw(),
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
                        let lse_m = ckpt.dsa_lse[bi]
                            .as_ref()
                            .context("missing saved DSA LSE in backward")?;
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
                            ckpt.doc_id_m.raw(),
                            dsa_o_m.raw(),
                            lse_m.raw(),
                            t_u32,
                            nh as u32,
                        );
                        if !matches!(block.ffn, FfnWeights::None) {
                            mist_mtl_enc_bf16_gemm(
                                w.wo.mtl().unwrap().raw(),
                                dsa_o_m.raw(),
                                d_upd_attn_m.raw(),
                                dim_u32,
                                (nh * hd) as u32,
                                t_u32,
                            );
                            encode_trainable_lora_fwd(
                                lora.block_slot(bi, LoraBlockSlot::DsaWo),
                                dsa_o_m.raw(),
                                0,
                                &lora_h,
                                d_upd_attn_m.raw(),
                                0,
                                t_len,
                                nh * hd,
                                dim,
                                0,
                                0,
                            );
                            mist_mtl_enc_wide_write_batch(
                                s_mid_m.raw(),
                                d_upd_attn_m.raw(),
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
                }

                // 3. Dense FFN or MoE Shared Expert backward (reads S_mid, accumulates into d_streams_m = dS_mid!).
                let dense_or_shared = match &block.ffn {
                    FfnWeights::None => None,
                    FfnWeights::Dense { conn, m_norm, w } => Some((
                        conn,
                        m_norm.as_ref().unwrap(),
                        &w.w1,
                        &w.w2,
                        LoraBlockSlot::DenseW1,
                        LoraBlockSlot::DenseW2,
                        w.w1.rows,
                    )),
                    FfnWeights::Moe { conn, m_norm, w } => Some((
                        conn,
                        m_norm.as_ref().unwrap(),
                        &w.shared_w1,
                        &w.shared_w2,
                        LoraBlockSlot::MoeSharedW1,
                        LoraBlockSlot::MoeSharedW2,
                        eh,
                    )),
                };
                if let Some((conn, m_norm, w1, w2, s1, s2, h_dim)) = dense_or_shared {
                    // Use d_cur_tmp_m for cur_ffn so cur_m (attn input!) stays intact for Mixer backward!
                    mist_mtl_enc_wide_read_batch(
                        s_mid_m.raw(),
                        m_norm.raw(),
                        d_cur_tmp_m.raw(),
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
                        w1.mtl().unwrap().raw(),
                        d_cur_tmp_m.raw(),
                        ffn_z1_m.raw(),
                        h_dim as u32,
                        dim_u32,
                        t_u32,
                    );
                    encode_trainable_lora_fwd(
                        lora.block_slot(bi, s1),
                        d_cur_tmp_m.raw(),
                        0,
                        &lora_h,
                        ffn_z1_m.raw(),
                        0,
                        t_len,
                        dim,
                        h_dim,
                        0,
                        0,
                    );
                    mist_mtl_enc_copy_f32(
                        ffn_z1_m.raw(),
                        0,
                        ffn_h1_m.raw(),
                        0,
                        (t_len * h_dim) as u32,
                    );
                    mist_mtl_enc_clamped_sq_relu(ffn_h1_m.raw(), 0, (t_len * h_dim) as u32, clamp);
                    // W2 backward -> ffn_dh1_m (+ LoRA s2)
                    mist_mtl_enc_train_bf16_gemm_nt_off(
                        w2.mtl().unwrap().raw(),
                        d_upd_ffn_m.raw(),
                        0,
                        ffn_dh1_m.raw(),
                        0,
                        dim_u32,
                        h_dim as u32,
                        t_u32,
                    );
                    encode_trainable_lora_bwd(
                        lora.block_slot(bi, s2),
                        ffn_h1_m.raw(),
                        0,
                        d_upd_ffn_m.raw(),
                        0,
                        ffn_dh1_m.raw(),
                        0,
                        &lora_h,
                        &lora_dh,
                        t_len,
                        h_dim,
                        dim,
                        0,
                        0,
                    );
                    // sq_relu_bwd(z1, dh1 -> dh1)
                    mist_mtl_enc_train_clamped_sq_relu_bwd(
                        ffn_z1_m.raw(),
                        ffn_dh1_m.raw(),
                        ffn_dh1_m.raw(),
                        (t_len * h_dim) as u32,
                        clamp,
                    );
                    // W1 backward -> d_cur_m (+ LoRA s1) -> wide_read_bwd(S_mid) += d_streams_m
                    mist_mtl_enc_train_bf16_gemm_nt_off(
                        w1.mtl().unwrap().raw(),
                        ffn_dh1_m.raw(),
                        0,
                        d_cur_m.raw(),
                        0,
                        h_dim as u32,
                        dim_u32,
                        t_u32,
                    );
                    encode_trainable_lora_bwd(
                        lora.block_slot(bi, s1),
                        d_cur_tmp_m.raw(),
                        0,
                        ffn_dh1_m.raw(),
                        0,
                        d_cur_m.raw(),
                        0,
                        &lora_h,
                        &lora_dh,
                        t_len,
                        dim,
                        h_dim,
                        0,
                        0,
                    );
                    mist_mtl_enc_train_wide_read_bwd(
                        s_mid_m.raw(),
                        m_norm.raw(),
                        d_cur_m.raw(),
                        d_streams_m.raw(),
                        conn.read[0],
                        conn.read[1],
                        conn.read[2],
                        eps,
                        dim_u32,
                        t_u32,
                    );
                }

                // 4. Mixer backward (`d_streams_m` is now exact `dS_mid`!).
                mist_mtl_enc_train_wide_write_bwd(
                    d_streams_m.raw(),
                    d_upd_attn_m.raw(),
                    block.attn_conn.retain[0],
                    block.attn_conn.retain[1],
                    block.attn_conn.retain[2],
                    block.attn_conn.write[0],
                    block.attn_conn.write[1],
                    block.attn_conn.write[2],
                    dim_u32,
                    t_u32,
                );
                mist_mtl_commit_and_wait();
            }

            match &block.mixer {
                MixerWeights::Gdp { w, .. } => {
                    gdp_ds_carry_m.as_f32_mut().fill(0.0);
                    unsafe {
                        mist_mtl_begin_batch();
                        // wo backward -> gdp_dout_m (+ LoRA GdpWo)
                        mist_mtl_enc_train_bf16_gemm_nt_off(
                            w.wo.mtl().unwrap().raw(),
                            d_upd_attn_m.raw(),
                            0,
                            gdp_dout_m.raw(),
                            0,
                            dim_u32,
                            (h * v) as u32,
                            t_u32,
                        );
                        encode_trainable_lora_bwd(
                            lora.block_slot(bi, LoraBlockSlot::GdpWo),
                            gdp_out_m.raw(),
                            0,
                            d_upd_attn_m.raw(),
                            0,
                            gdp_dout_m.raw(),
                            0,
                            &lora_h,
                            &lora_dh,
                            t_len,
                            h * v,
                            dim,
                            0,
                            0,
                        );
                        // gate + output RMSNorm backward
                        mist_mtl_enc_train_gdp_gate_norm_bwd(
                            gdp_oraw_m.raw(),
                            gdp_fused_m.raw(),
                            w.m_o_norm.as_ref().unwrap().raw(),
                            gdp_dout_m.raw(),
                            gdp_doraw_m.raw(),
                            gdp_dfused_m.raw(),
                            h as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            gate_off,
                            eps,
                        );
                        // Reverse-chunk BPTT (exact IEEE-754, zero atomics, doc_id resets!)
                        for ci in (0..n_gdp_chunks).rev() {
                            let ts = (ci * GDP_BWD_CHUNK) as u32;
                            let te = ((ci + 1) * GDP_BWD_CHUNK).min(t_len) as u32;
                            mist_mtl_enc_train_gdp_chunk_replay(
                                gdp_sckpt_m.raw(),
                                gdp_kn_m.raw(),
                                gdp_vc_m.raw(),
                                gdp_gb_m.raw(),
                                ckpt.doc_id_m.raw(),
                                gdp_schunk_m.raw(),
                                h as u32,
                                ci as u32,
                                ts,
                                te,
                            );
                            mist_mtl_enc_train_gdp_chunk_bwd(
                                gdp_ds_carry_m.raw(),
                                gdp_schunk_m.raw(),
                                gdp_qn_m.raw(),
                                gdp_kn_m.raw(),
                                gdp_vc_m.raw(),
                                gdp_gb_m.raw(),
                                ckpt.doc_id_m.raw(),
                                gdp_doraw_m.raw(),
                                gdp_dqn_m.raw(),
                                gdp_dkn_m.raw(),
                                gdp_dvc_m.raw(),
                                gdp_dgb_m.raw(),
                                h as u32,
                                ts,
                                te,
                            );
                        }
                        // Prep backward + 3x Conv1D backward -> gdp_dfused_m
                        mist_mtl_enc_train_gdp_prep_bwd(
                            gdp_qn_m.raw(),
                            gdp_kn_m.raw(),
                            gdp_inv_m.raw(),
                            gdp_gb_m.raw(),
                            gdp_fused_m.raw(),
                            w.m_neg_exp_a.as_ref().unwrap().raw(),
                            w.m_dt_bias.as_ref().unwrap().raw(),
                            gdp_dqn_m.raw(),
                            gdp_dkn_m.raw(),
                            gdp_dgb_m.raw(),
                            gdp_dqc_m.raw(),
                            gdp_dkc_m.raw(),
                            gdp_dfused_m.raw(),
                            h as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            b_off,
                            dec_off,
                            lower_bnd,
                        );
                        mist_mtl_enc_train_gdp_conv1d_bwd(
                            gdp_fused_m.raw(),
                            w.m_q_conv_t.as_ref().unwrap().raw(),
                            ckpt.doc_id_m.raw(),
                            gdp_dqc_m.raw(),
                            gdp_dfused_m.raw(),
                            q_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            q_off,
                        );
                        mist_mtl_enc_train_gdp_conv1d_bwd(
                            gdp_fused_m.raw(),
                            w.m_k_conv_t.as_ref().unwrap().raw(),
                            ckpt.doc_id_m.raw(),
                            gdp_dkc_m.raw(),
                            gdp_dfused_m.raw(),
                            k_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            k_off,
                        );
                        mist_mtl_enc_train_gdp_conv1d_bwd(
                            gdp_fused_m.raw(),
                            w.m_v_conv_t.as_ref().unwrap().raw(),
                            ckpt.doc_id_m.raw(),
                            gdp_dvc_m.raw(),
                            gdp_dfused_m.raw(),
                            v_len as u32,
                            t_u32,
                            gdp_fused_rows as u32,
                            v_off,
                        );
                        // Fused input projection backward -> d_cur_m (+ all 6 GDP input LoRA slots!)
                        mist_mtl_enc_train_bf16_gemm_nt_off(
                            w.w_fused.mtl().unwrap().raw(),
                            gdp_dfused_m.raw(),
                            0,
                            d_cur_m.raw(),
                            0,
                            w.w_fused.rows as u32,
                            dim_u32,
                            t_u32,
                        );
                        for (slot, col_off) in [
                            (LoraBlockSlot::GdpWq, q_off as usize),
                            (LoraBlockSlot::GdpWk, k_off as usize),
                            (LoraBlockSlot::GdpWv, v_off as usize),
                            (LoraBlockSlot::GdpWBeta, b_off as usize),
                            (LoraBlockSlot::GdpWDecay, dec_off as usize),
                            (LoraBlockSlot::GdpWoGate, gate_off as usize),
                        ] {
                            if let Some(l) = lora.block_slot(bi, slot) {
                                encode_trainable_lora_bwd(
                                    Some(l),
                                    cur_m.raw(),
                                    0,
                                    gdp_dfused_m.raw(),
                                    0,
                                    d_cur_m.raw(),
                                    0,
                                    &lora_h,
                                    &lora_dh,
                                    t_len,
                                    dim,
                                    l.out_features,
                                    gdp_fused_rows,
                                    col_off,
                                );
                            }
                        }
                        // wide_read_bwd(S_in) += d_streams_m
                        mist_mtl_enc_train_wide_read_bwd(
                            s_in_m.raw(),
                            block.m_attn_norm.as_ref().unwrap().raw(),
                            d_cur_m.raw(),
                            d_streams_m.raw(),
                            block.attn_conn.read[0],
                            block.attn_conn.read[1],
                            block.attn_conn.read[2],
                            eps,
                            dim_u32,
                            t_u32,
                        );
                        if has_shortcut_grad {
                            mist_mtl_enc_train_vec_add_inplace(
                                d_streams_m.raw(),
                                ds_shortcut_m.raw(),
                                stream_elems,
                            );
                        }
                        mist_mtl_commit_and_wait();
                    }
                }
                MixerWeights::Dsa { w, .. } => {
                    let lse_m = ckpt.dsa_lse[bi]
                        .as_ref()
                        .context("missing saved DSA LSE in backward")?;
                    unsafe {
                        mist_mtl_begin_batch();
                        // wo backward -> dsa_do_m (+ LoRA DsaWo)
                        mist_mtl_enc_train_bf16_gemm_nt_off(
                            w.wo.mtl().unwrap().raw(),
                            d_upd_attn_m.raw(),
                            0,
                            dsa_do_m.raw(),
                            0,
                            dim_u32,
                            (nh * hd) as u32,
                            t_u32,
                        );
                        encode_trainable_lora_bwd(
                            lora.block_slot(bi, LoraBlockSlot::DsaWo),
                            dsa_o_m.raw(),
                            0,
                            d_upd_attn_m.raw(),
                            0,
                            dsa_do_m.raw(),
                            0,
                            &lora_h,
                            &lora_dh,
                            t_len,
                            nh * hd,
                            dim,
                            0,
                            0,
                        );
                        // Atomic-free MQA FlashAttention-2 backward -> dQ, dK, dV
                        mist_mtl_enc_train_dsa_mqa_bwd(
                            dsa_q_m.raw(),
                            dsa_k_m.raw(),
                            dsa_v_m.raw(),
                            dsa_o_m.raw(),
                            dsa_do_m.raw(),
                            lse_m.raw(),
                            dsa_d_m.raw(),
                            ckpt.doc_id_m.raw(),
                            dsa_dq_m.raw(),
                            dsa_dk_m.raw(),
                            dsa_dv_m.raw(),
                            t_u32,
                            nh as u32,
                        );
                        // wq backward -> d_cur_m (+ LoRA DsaWq)
                        mist_mtl_enc_train_bf16_gemm_nt_off(
                            w.wq.mtl().unwrap().raw(),
                            dsa_dq_m.raw(),
                            0,
                            d_cur_m.raw(),
                            0,
                            (nh * hd) as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_bwd(
                            lora.block_slot(bi, LoraBlockSlot::DsaWq),
                            cur_m.raw(),
                            0,
                            dsa_dq_m.raw(),
                            0,
                            d_cur_m.raw(),
                            0,
                            &lora_h,
                            &lora_dh,
                            t_len,
                            dim,
                            nh * hd,
                            0,
                            0,
                        );
                        // wk backward -> d_cur_tmp_m (+ LoRA DsaWk), add into d_cur_m
                        mist_mtl_enc_train_bf16_gemm_nt_off(
                            w.wk.mtl().unwrap().raw(),
                            dsa_dk_m.raw(),
                            0,
                            d_cur_tmp_m.raw(),
                            0,
                            hd as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_bwd(
                            lora.block_slot(bi, LoraBlockSlot::DsaWk),
                            cur_m.raw(),
                            0,
                            dsa_dk_m.raw(),
                            0,
                            d_cur_tmp_m.raw(),
                            0,
                            &lora_h,
                            &lora_dh,
                            t_len,
                            dim,
                            hd,
                            0,
                            0,
                        );
                        mist_mtl_enc_train_vec_add_inplace(
                            d_cur_m.raw(),
                            d_cur_tmp_m.raw(),
                            (t_len * dim) as u32,
                        );
                        // wv backward -> d_cur_tmp_m (+ LoRA DsaWv), add into d_cur_m
                        mist_mtl_enc_train_bf16_gemm_nt_off(
                            w.wv.mtl().unwrap().raw(),
                            dsa_dv_m.raw(),
                            0,
                            d_cur_tmp_m.raw(),
                            0,
                            hd as u32,
                            dim_u32,
                            t_u32,
                        );
                        encode_trainable_lora_bwd(
                            lora.block_slot(bi, LoraBlockSlot::DsaWv),
                            cur_m.raw(),
                            0,
                            dsa_dv_m.raw(),
                            0,
                            d_cur_tmp_m.raw(),
                            0,
                            &lora_h,
                            &lora_dh,
                            t_len,
                            dim,
                            hd,
                            0,
                            0,
                        );
                        mist_mtl_enc_train_vec_add_inplace(
                            d_cur_m.raw(),
                            d_cur_tmp_m.raw(),
                            (t_len * dim) as u32,
                        );
                        // wide_read_bwd(S_in) += d_streams_m
                        mist_mtl_enc_train_wide_read_bwd(
                            s_in_m.raw(),
                            block.m_attn_norm.as_ref().unwrap().raw(),
                            d_cur_m.raw(),
                            d_streams_m.raw(),
                            block.attn_conn.read[0],
                            block.attn_conn.read[1],
                            block.attn_conn.read[2],
                            eps,
                            dim_u32,
                            t_u32,
                        );
                        if has_shortcut_grad {
                            mist_mtl_enc_train_vec_add_inplace(
                                d_streams_m.raw(),
                                ds_shortcut_m.raw(),
                                stream_elems,
                            );
                        }
                        mist_mtl_commit_and_wait();
                    }
                }
            }
        }

        Ok(loss_res)
    }
}
