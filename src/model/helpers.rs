//! Shared wide-residual readout and Metal LoRA dispatch helpers.

use crate::kernels::{axpy_f32, rms_norm};

#[inline]
pub(super) fn wide_read(
    streams: &[f32],
    read_w: &[f32],
    norm_w: &[f32],
    eps: f32,
    dim: usize,
    tmp: &mut [f32],
    out: &mut [f32],
) {
    let w0 = read_w[0];
    let s0 = &streams[0..dim];
    for d in 0..dim {
        tmp[d] = w0 * s0[d];
    }
    for (s, &ws) in read_w.iter().enumerate().skip(1) {
        axpy_f32(tmp, &streams[s * dim..(s + 1) * dim], ws);
    }
    rms_norm(tmp, norm_w, eps, out);
}

#[cfg(target_os = "macos")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_lora_linear(
    lin: Option<&crate::lora::LoraLinear>,
    x: *mut std::ffi::c_void,
    x_off: usize,
    h_buf: Option<&crate::metal::MtlBuf>,
    y: *mut std::ffi::c_void,
    y_off: usize,
    t: usize,
    x_stride: usize,
    y_stride: usize,
    y_col_off: usize,
) {
    let (Some(lin), Some(h)) = (lin, h_buf) else {
        return;
    };
    let (Some(a), Some(bt)) = (lin.a.mtl(), lin.bt.mtl()) else {
        return;
    };
    crate::metal::mist_mtl_enc_lora_add(
        a.raw(),
        bt.raw(),
        x,
        x_off,
        h.raw(),
        y,
        y_off,
        lin.out_features as u32,
        lin.in_features as u32,
        lin.rank as u32,
        t as u32,
        x_stride as u32,
        y_stride as u32,
        y_col_off as u32,
        lin.scale,
    );
}

#[cfg(target_os = "macos")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_lora_block_slot(
    lora: Option<&crate::lora::LoraAdapter>,
    block_idx: usize,
    slot: crate::lora::LoraBlockSlot,
    x: *mut std::ffi::c_void,
    x_off: usize,
    h_buf: Option<&crate::metal::MtlBuf>,
    y: *mut std::ffi::c_void,
    y_off: usize,
    t: usize,
    x_stride: usize,
    y_stride: usize,
    y_col_off: usize,
) {
    let Some(lin) = lora.and_then(|l| l.block_slot(block_idx, slot)) else {
        return;
    };
    encode_lora_linear(
        Some(lin),
        x,
        x_off,
        h_buf,
        y,
        y_off,
        t,
        x_stride,
        y_stride,
        y_col_off,
    );
}

/// Apply all present LoRA deltas across the 6 fused GDP input projections in-place on `gdp_fused`.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_lora_gdp_fused(
    lora: Option<&crate::lora::LoraAdapter>,
    block_idx: usize,
    x: *mut std::ffi::c_void,
    h_buf: Option<&crate::metal::MtlBuf>,
    gdp_fused: *mut std::ffi::c_void,
    t: usize,
    dim: usize,
    gdp_fused_rows: usize,
    q_off: usize,
    k_off: usize,
    v_off: usize,
    b_off: usize,
    dec_off: usize,
    gate_off: usize,
) {
    let Some(adapter) = lora else {
        return;
    };
    let Some(bl) = adapter.blocks.get(block_idx) else {
        return;
    };
    let slots = [
        (bl.gdp_wq.as_ref(), q_off),
        (bl.gdp_wk.as_ref(), k_off),
        (bl.gdp_wv.as_ref(), v_off),
        (bl.gdp_w_beta.as_ref(), b_off),
        (bl.gdp_w_decay.as_ref(), dec_off),
        (bl.gdp_wo_gate.as_ref(), gate_off),
    ];
    for (lin, col_off) in slots {
        if lin.is_some() {
            encode_lora_linear(
                lin,
                x,
                0,
                h_buf,
                gdp_fused,
                0,
                t,
                dim,
                gdp_fused_rows,
                col_off,
            );
        }
    }
}

/// Single-launch heterogeneous multi-LoRA projection across `B <= 32` concurrent sessions.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_lora_multi<F>(
    loras: &[Option<&crate::lora::LoraAdapter>],
    select: F,
    x: *mut std::ffi::c_void,
    x_off: usize,
    h_buf: Option<&crate::metal::MtlBuf>,
    y: *mut std::ffi::c_void,
    y_off: usize,
    x_stride: usize,
    y_stride: usize,
    y_col_off: usize,
) where
    F: Fn(&crate::lora::LoraAdapter) -> Option<&crate::lora::LoraLinear>,
{
    let Some(h) = h_buf else {
        return;
    };
    let b = loras.len();
    if b == 0 {
        return;
    }
    debug_assert!(b <= 32);
    let mut a_bufs = [std::ptr::null_mut(); 32];
    let mut bt_bufs = [std::ptr::null_mut(); 32];
    let mut ranks = [0u32; 32];
    let mut scales = [0.0f32; 32];
    let mut max_r = 0u32;
    let mut m = 0u32;
    let mut k = 0u32;
    for (bi, opt) in loras.iter().enumerate() {
        if let Some(lin) = opt.and_then(&select) {
            if let (Some(a), Some(bt)) = (lin.a.mtl(), lin.bt.mtl()) {
                a_bufs[bi] = a.raw();
                bt_bufs[bi] = bt.raw();
                ranks[bi] = lin.rank as u32;
                scales[bi] = lin.scale;
                max_r = max_r.max(lin.rank as u32);
                m = lin.out_features as u32;
                k = lin.in_features as u32;
            }
        }
    }
    if max_r == 0 {
        return;
    }
    crate::metal::mist_mtl_enc_lora_add_multi(
        a_bufs.as_ptr(),
        bt_bufs.as_ptr(),
        ranks.as_ptr(),
        scales.as_ptr(),
        b as u32,
        max_r,
        x,
        x_off,
        h.raw(),
        y,
        y_off,
        m,
        k,
        x_stride as u32,
        y_stride as u32,
        y_col_off as u32,
    );
}

#[cfg(target_os = "macos")]
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_lora_multi_block_slot(
    loras: &[Option<&crate::lora::LoraAdapter>],
    block_idx: usize,
    slot: crate::lora::LoraBlockSlot,
    x: *mut std::ffi::c_void,
    x_off: usize,
    h_buf: Option<&crate::metal::MtlBuf>,
    y: *mut std::ffi::c_void,
    y_off: usize,
    x_stride: usize,
    y_stride: usize,
    y_col_off: usize,
) {
    encode_lora_multi(
        loras,
        |a| a.block_slot(block_idx, slot),
        x,
        x_off,
        h_buf,
        y,
        y_off,
        x_stride,
        y_stride,
        y_col_off,
    );
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn encode_lora_multi_gdp_fused(
    loras: &[Option<&crate::lora::LoraAdapter>],
    block_idx: usize,
    x: *mut std::ffi::c_void,
    h_buf: Option<&crate::metal::MtlBuf>,
    gdp_fused: *mut std::ffi::c_void,
    dim: usize,
    gdp_fused_rows: usize,
    q_off: usize,
    k_off: usize,
    v_off: usize,
    b_off: usize,
    dec_off: usize,
    gate_off: usize,
) {
    use crate::lora::LoraBlockSlot;
    let slots = [
        (LoraBlockSlot::GdpWq, q_off),
        (LoraBlockSlot::GdpWk, k_off),
        (LoraBlockSlot::GdpWv, v_off),
        (LoraBlockSlot::GdpWBeta, b_off),
        (LoraBlockSlot::GdpWDecay, dec_off),
        (LoraBlockSlot::GdpWoGate, gate_off),
    ];
    for (slot, col_off) in slots {
        encode_lora_multi_block_slot(
            loras,
            block_idx,
            slot,
            x,
            0,
            h_buf,
            gdp_fused,
            0,
            dim,
            gdp_fused_rows,
            col_off,
        );
    }
}
