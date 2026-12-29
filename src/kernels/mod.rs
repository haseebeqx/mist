//! Numerically bit-exact scalar math, NEON vector helpers, and AMX BF16 GEMM (used by vision `patch_conv`).

use anyhow::{anyhow, Result};

/// OCP MXFP4 E2M1 decode table (4-bit code -> f32).
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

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

mod matmul;
#[cfg(test)]
mod tests;

pub use matmul::gemm_bf16_amx;

/// Deterministic Exact Top-K Selection (Lowest-Index Tie-Breaking, `-0.0` normalized to `+0.0`).
/// Returns selected `(idx, score)` sorted in strictly ascending `idx` order — bit-identical
/// to GPU deterministic Radix Top-K.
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
