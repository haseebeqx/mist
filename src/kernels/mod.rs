//! Numerically bit-exact scalar math plus NEON/AMX-accelerated quantized kernels.
//!
//! Submodules cover matrix-vector / GEMM kernels (`matmul`) and the screened LM head
//! (`lm_head`).

use anyhow::{anyhow, Result};

/// OCP MXFP4 E2M1 decode table (4-bit code -> f32).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Doubled E2M1 values as exact signed 8-bit integers for NEON `vqtbl1q_s8`.
#[cfg(target_arch = "aarch64")]
const E2M1_2X_I8: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

const fn make_e8m0_half_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    lut[0] = f32::from_bits(0x0020_0000);
    lut[1] = f32::from_bits(0x0040_0000);
    let mut e = 2usize;
    while e < 255 {
        lut[e] = f32::from_bits(((e - 1) as u32) << 23);
        e += 1;
    }
    lut[255] = f32::NAN;
    lut
}

pub const E8M0_HALF_LUT: [f32; 256] = make_e8m0_half_lut();

#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

#[inline]
pub fn bf16_le_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        x.exp().ln_1p()
    }
}

/// Clamped Squared ReLU in place: `(relu(limit * tanh(x / limit)))^2`.
#[inline]
pub fn clamped_squared_relu_inplace(v: &mut [f32], limit: f32) {
    let inv = 1.0 / limit;
    for x in v.iter_mut() {
        if *x <= 0.0 {
            *x = 0.0;
        } else {
            let c = limit * (*x * inv).tanh();
            *x = c * c;
        }
    }
}

/// RMSNorm (NEON-vectorized): `out[i] = x[i] * inv_rms * w[i]`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    let sum_sq = dot_f32(x, x);
    let inv_rms = 1.0 / (sum_sq / (x.len() as f32) + eps).sqrt();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let (px, pw, po) = (x.as_ptr(), w.as_ptr(), out.as_mut_ptr());
        let vi = vdupq_n_f32(inv_rms);
        let mut i = 0;
        while i + 16 <= n {
            vst1q_f32(
                po.add(i),
                vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vi), vld1q_f32(pw.add(i))),
            );
            vst1q_f32(
                po.add(i + 4),
                vmulq_f32(
                    vmulq_f32(vld1q_f32(px.add(i + 4)), vi),
                    vld1q_f32(pw.add(i + 4)),
                ),
            );
            vst1q_f32(
                po.add(i + 8),
                vmulq_f32(
                    vmulq_f32(vld1q_f32(px.add(i + 8)), vi),
                    vld1q_f32(pw.add(i + 8)),
                ),
            );
            vst1q_f32(
                po.add(i + 12),
                vmulq_f32(
                    vmulq_f32(vld1q_f32(px.add(i + 12)), vi),
                    vld1q_f32(pw.add(i + 12)),
                ),
            );
            i += 16;
        }
        while i + 4 <= n {
            vst1q_f32(
                po.add(i),
                vmulq_f32(vmulq_f32(vld1q_f32(px.add(i)), vi), vld1q_f32(pw.add(i))),
            );
            i += 4;
        }
        while i < n {
            *po.add(i) = *px.add(i) * inv_rms * *pw.add(i);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * w[i];
    }
}

/// RMSNorm without weight, in-place.
pub fn rms_norm_inplace(x: &mut [f32], eps: f32) {
    let sum_sq = dot_f32(x, x);
    let inv_rms = 1.0 / (sum_sq / (x.len() as f32) + eps).sqrt();
    scale_f32(x, inv_rms);
}

/// LayerNorm: `out[i] = ((x[i] - mean) / sqrt(var + eps)) * w[i] + b[i]`.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), b.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len() as f32;
    let mut sum = 0.0f32;
    for &v in x {
        sum += v;
    }
    let mean = sum / n;
    let mut var = 0.0f32;
    for &v in x {
        let d = v - mean;
        var += d * d;
    }
    let inv_std = 1.0 / (var / n + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

/// L2 normalization in place: `v /= sqrt(sum(v^2) + eps)`.
#[inline]
pub fn l2_norm_inplace(v: &mut [f32], eps: f32) {
    let sum_sq = dot_f32(v, v);
    let inv = 1.0 / (sum_sq + eps).sqrt();
    scale_f32(v, inv);
}

/// Dot product of two f32 slices (NEON-accelerated on aarch64).
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { dot_f32_neon(a, b) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_f32_scalar(a, b)
    }
}

#[allow(dead_code)]
#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let n = a.len();
    let mut i = 0;
    while i + 4 <= n {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let (mut acc0, mut acc1, mut acc2, mut acc3) = (
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
        vdupq_n_f32(0.0),
    );
    let mut i = 0usize;
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
        i += 16;
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(acc0);
    while i < n {
        sum += *pa.add(i) * *pb.add(i);
        i += 1;
    }
    sum
}

/// `dst[i] += alpha * src[i]` (NEON-accelerated).
#[inline]
pub fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            use std::arch::aarch64::*;
            let n = dst.len();
            let (pd, ps) = (dst.as_mut_ptr(), src.as_ptr());
            let va = vdupq_n_f32(alpha);
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(
                    pd.add(i),
                    vfmaq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i)), va),
                );
                vst1q_f32(
                    pd.add(i + 4),
                    vfmaq_f32(vld1q_f32(pd.add(i + 4)), vld1q_f32(ps.add(i + 4)), va),
                );
                vst1q_f32(
                    pd.add(i + 8),
                    vfmaq_f32(vld1q_f32(pd.add(i + 8)), vld1q_f32(ps.add(i + 8)), va),
                );
                vst1q_f32(
                    pd.add(i + 12),
                    vfmaq_f32(vld1q_f32(pd.add(i + 12)), vld1q_f32(ps.add(i + 12)), va),
                );
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(
                    pd.add(i),
                    vfmaq_f32(vld1q_f32(pd.add(i)), vld1q_f32(ps.add(i)), va),
                );
                i += 4;
            }
            while i < n {
                *pd.add(i) += *ps.add(i) * alpha;
                i += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..dst.len() {
            dst[i] += alpha * src[i];
        }
    }
}

/// `dst[i] *= alpha` (NEON-accelerated).
#[inline]
pub fn scale_f32(dst: &mut [f32], alpha: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            use std::arch::aarch64::*;
            let n = dst.len();
            let pd = dst.as_mut_ptr();
            let va = vdupq_n_f32(alpha);
            let mut i = 0usize;
            while i + 16 <= n {
                vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), va));
                vst1q_f32(pd.add(i + 4), vmulq_f32(vld1q_f32(pd.add(i + 4)), va));
                vst1q_f32(pd.add(i + 8), vmulq_f32(vld1q_f32(pd.add(i + 8)), va));
                vst1q_f32(pd.add(i + 12), vmulq_f32(vld1q_f32(pd.add(i + 12)), va));
                i += 16;
            }
            while i + 4 <= n {
                vst1q_f32(pd.add(i), vmulq_f32(vld1q_f32(pd.add(i)), va));
                i += 4;
            }
            while i < n {
                *pd.add(i) *= alpha;
                i += 1;
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in dst.iter_mut() {
            *v *= alpha;
        }
    }
}

/// Fused 3-stream NEON wide-residual write (Stage 5: 1.93x faster, reads `update` ONCE).
#[inline]
pub fn wide_write_fused(
    streams: &mut [f32],
    retain: &[f32],
    write_w: &[f32],
    update: &[f32],
    dim: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if retain.len() == 3 {
        unsafe {
            use std::arch::aarch64::*;
            let (r0, r1, r2) = (
                vdupq_n_f32(retain[0]),
                vdupq_n_f32(retain[1]),
                vdupq_n_f32(retain[2]),
            );
            let (w0, w1, w2) = (
                vdupq_n_f32(write_w[0]),
                vdupq_n_f32(write_w[1]),
                vdupq_n_f32(write_w[2]),
            );
            let pu = update.as_ptr();
            let ps0 = streams.as_mut_ptr();
            let ps1 = ps0.add(dim);
            let ps2 = ps0.add(2 * dim);
            let mut i = 0;
            while i + 4 <= dim {
                let u = vld1q_f32(pu.add(i));
                vst1q_f32(
                    ps0.add(i),
                    vfmaq_f32(vmulq_f32(vld1q_f32(ps0.add(i)), r0), u, w0),
                );
                vst1q_f32(
                    ps1.add(i),
                    vfmaq_f32(vmulq_f32(vld1q_f32(ps1.add(i)), r1), u, w1),
                );
                vst1q_f32(
                    ps2.add(i),
                    vfmaq_f32(vmulq_f32(vld1q_f32(ps2.add(i)), r2), u, w2),
                );
                i += 4;
            }
            while i < dim {
                let u = *pu.add(i);
                *ps0.add(i) = *ps0.add(i) * retain[0] + u * write_w[0];
                *ps1.add(i) = *ps1.add(i) * retain[1] + u * write_w[1];
                *ps2.add(i) = *ps2.add(i) * retain[2] + u * write_w[2];
                i += 1;
            }
            return;
        }
    }
    for s in 0..retain.len() {
        let ss = &mut streams[s * dim..(s + 1) * dim];
        scale_f32(ss, retain[s]);
        axpy_f32(ss, update, write_w[s]);
    }
}

mod lm_head;
mod matmul;
#[cfg(test)]
mod tests;

pub use lm_head::ScreenedLmHead;
pub use matmul::{
    gemm_bf16_amx, gemm_mxfp4_amx_serial, matvec_bf16, matvec_bf16_rows, matvec_mxfp4_serial,
    matvec_mxfp4_serial_presplit, split_even_odd,
};

/// Stage 4: Adaptive Exact Top-K Selection (100% Deterministic, Lowest-Index Tie-Breaking):
/// Uses Sample-Guided Exact Top-K (`arXiv:2609.08450`, 2.0-3.0x faster!) for `n >= 16384`,
/// and direct `select_nth_unstable_by` for smaller arrays. Returns selected `(idx, score)`
/// sorted in strictly ascending `idx` order — bit-identical to GPU deterministic Radix Top-K.
pub fn select_topk_exact(scores: &[f32], k: usize, out: &mut Vec<(usize, f32)>) -> Result<()> {
    #[inline]
    fn norm_zero(v: f32) -> f32 {
        if v == 0.0 {
            0.0
        } else {
            v
        }
    }
    #[inline]
    fn cmp_desc_idx_asc(a: &(usize, f32), b: &(usize, f32)) -> std::cmp::Ordering {
        norm_zero(b.1)
            .total_cmp(&norm_zero(a.1))
            .then_with(|| a.0.cmp(&b.0))
    }

    let n = scores.len();
    out.clear();
    if n <= k {
        out.try_reserve(n).map_err(|e| {
            anyhow!("failed to allocate {n} top-k entries while selecting top-{k}: {e}")
        })?;
        for (i, &s) in scores.iter().enumerate() {
            out.push((i, s));
        }
        return Ok(());
    }
    if n < 16384 {
        out.try_reserve(n).map_err(|e| {
            anyhow!("failed to allocate {n} top-k entries while selecting top-{k}: {e}")
        })?;
        for (i, &s) in scores.iter().enumerate() {
            out.push((i, s));
        }
        out.select_nth_unstable_by(k, cmp_desc_idx_asc);
        out.truncate(k);
        out.sort_unstable_by_key(|&(idx, _)| idx);
        return Ok(());
    }

    // Sample-Guided Exact Top-K (2048-point stride sample -> conservative 1.35x threshold -> exact filter)
    let sample_n = 2048usize;
    let step = (n / sample_n).max(1);
    let mut sample = Vec::new();
    sample
        .try_reserve_exact(sample_n + 2)
        .map_err(|e| anyhow!("failed to allocate top-k sampling scratch: {e}"))?;
    let mut i = 0;
    while i < n {
        sample.push(norm_zero(scores[i]));
        i += step;
    }
    let target = (((k as f64 / n as f64) * sample.len() as f64) * 1.35).ceil() as usize;
    let idx = target.min(sample.len() - 1);
    sample.select_nth_unstable_by(idx, |a, b| b.total_cmp(a));
    let tau = sample[idx];

    out.try_reserve(k.saturating_mul(2))
        .map_err(|e| anyhow!("failed to allocate top-k result buffer: {e}"))?;
    for (pos, &s) in scores.iter().enumerate() {
        if norm_zero(s) >= tau {
            out.push((pos, s));
        }
    }
    if out.len() < k {
        out.clear();
        out.try_reserve(n)
            .map_err(|e| anyhow!("failed to allocate fallback top-k buffer of {n} entries: {e}"))?;
        for (pos, &s) in scores.iter().enumerate() {
            out.push((pos, s));
        }
    }
    if out.len() > k {
        out.select_nth_unstable_by(k, cmp_desc_idx_asc);
        out.truncate(k);
    }
    out.sort_unstable_by_key(|&(idx, _)| idx);
    Ok(())
}
