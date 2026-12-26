//! BF16 / MXFP4 matrix-vector and batched GEMM kernels (NEON + Apple AMX).

use anyhow::{anyhow, Result};

use crate::pool::global_pool;
use crate::weights::{Bf16MatrixView, Mxfp4Matrix};

use super::{bf16_le_to_f32, e8m0_to_f32, E2M1_2X_I8, E2M1_LUT, E8M0_HALF_LUT};

/// Compute `out = W_bf16 @ x` using persistent `SpinPool` (0.74 us barrier!) + 4-row NEON `vzip1/2`.
pub fn matvec_bf16(w: Bf16MatrixView<'_>, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(w.cols, x.len());
    debug_assert_eq!(w.rows, out.len());

    let work = w.rows * w.cols;
    if work < 256 * 1024 {
        matvec_bf16_rows(w.data, w.cols, x, out);
        return;
    }

    let pool = global_pool();
    let row_bytes = w.cols * 2;
    let total_rows = w.rows;
    let out_ptr = out.as_mut_ptr() as usize;
    let data = w.data;
    let cols = w.cols;

    pool.execute(|tid, n_threads| {
        // Align row split boundaries to multiples of 4 for 4-row NEON kernel.
        let rows_per = (total_rows.div_ceil(n_threads) + 3) & !3;
        let start = (tid * rows_per).min(total_rows);
        let end = (start + rows_per).min(total_rows);
        if start < end {
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(start), end - start)
            };
            let data_slice = &data[start * row_bytes..end * row_bytes];
            matvec_bf16_rows(data_slice, cols, x, out_slice);
        }
    });
}

#[inline]
pub fn matvec_bf16_rows(data: &[u8], cols: usize, x: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    {
        if (data.as_ptr() as usize) & 1 == 0 {
            let u16_slice =
                unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u16, data.len() / 2) };
            unsafe {
                matvec_bf16_rows_neon(u16_slice, cols, x, out);
            }
            return;
        }
    }
    matvec_bf16_rows_scalar(data, cols, x, out);
}

#[allow(dead_code)]
pub(super) fn matvec_bf16_rows_scalar(data: &[u8], cols: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = cols * 2;
    for (r, slot) in out.iter_mut().enumerate() {
        let row = &data[r * row_bytes..(r + 1) * row_bytes];
        let (mut s0, mut s1) = (0.0f32, 0.0f32);
        let mut c = 0;
        while c + 2 <= cols {
            s0 += bf16_le_to_f32(row[2 * c], row[2 * c + 1]) * x[c];
            s1 += bf16_le_to_f32(row[2 * c + 2], row[2 * c + 3]) * x[c + 1];
            c += 2;
        }
        let mut sum = s0 + s1;
        while c < cols {
            sum += bf16_le_to_f32(row[2 * c], row[2 * c + 1]) * x[c];
            c += 1;
        }
        *slot = sum;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn matvec_bf16_rows_neon(w: &[u16], cols: usize, x: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;

    let rows = out.len();
    let (px, pw) = (x.as_ptr(), w.as_ptr());
    let zero = vdupq_n_u16(0);
    let mut r = 0usize;

    while r + 4 <= rows {
        let p0 = pw.add(r * cols);
        let p1 = pw.add((r + 1) * cols);
        let p2 = pw.add((r + 2) * cols);
        let p3 = pw.add((r + 3) * cols);

        let (mut a0_lo, mut a0_hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut a1_lo, mut a1_hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut a2_lo, mut a2_hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let (mut a3_lo, mut a3_hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));

        let mut c = 0usize;
        while c + 8 <= cols {
            let x_lo = vld1q_f32(px.add(c));
            let x_hi = vld1q_f32(px.add(c + 4));

            let b0 = vld1q_u16(p0.add(c));
            a0_lo = vfmaq_f32(a0_lo, vreinterpretq_f32_u16(vzip1q_u16(zero, b0)), x_lo);
            a0_hi = vfmaq_f32(a0_hi, vreinterpretq_f32_u16(vzip2q_u16(zero, b0)), x_hi);

            let b1 = vld1q_u16(p1.add(c));
            a1_lo = vfmaq_f32(a1_lo, vreinterpretq_f32_u16(vzip1q_u16(zero, b1)), x_lo);
            a1_hi = vfmaq_f32(a1_hi, vreinterpretq_f32_u16(vzip2q_u16(zero, b1)), x_hi);

            let b2 = vld1q_u16(p2.add(c));
            a2_lo = vfmaq_f32(a2_lo, vreinterpretq_f32_u16(vzip1q_u16(zero, b2)), x_lo);
            a2_hi = vfmaq_f32(a2_hi, vreinterpretq_f32_u16(vzip2q_u16(zero, b2)), x_hi);

            let b3 = vld1q_u16(p3.add(c));
            a3_lo = vfmaq_f32(a3_lo, vreinterpretq_f32_u16(vzip1q_u16(zero, b3)), x_lo);
            a3_hi = vfmaq_f32(a3_hi, vreinterpretq_f32_u16(vzip2q_u16(zero, b3)), x_hi);

            c += 8;
        }

        let mut s0 = vaddvq_f32(vaddq_f32(a0_lo, a0_hi));
        let mut s1 = vaddvq_f32(vaddq_f32(a1_lo, a1_hi));
        let mut s2 = vaddvq_f32(vaddq_f32(a2_lo, a2_hi));
        let mut s3 = vaddvq_f32(vaddq_f32(a3_lo, a3_hi));

        while c < cols {
            let xv = *px.add(c);
            s0 += f32::from_bits((*p0.add(c) as u32) << 16) * xv;
            s1 += f32::from_bits((*p1.add(c) as u32) << 16) * xv;
            s2 += f32::from_bits((*p2.add(c) as u32) << 16) * xv;
            s3 += f32::from_bits((*p3.add(c) as u32) << 16) * xv;
            c += 1;
        }

        out[r] = s0;
        out[r + 1] = s1;
        out[r + 2] = s2;
        out[r + 3] = s3;
        r += 4;
    }

    while r < rows {
        let p0 = pw.add(r * cols);
        let (mut a0_lo, mut a0_hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
        let mut c = 0usize;
        while c + 8 <= cols {
            let x_lo = vld1q_f32(px.add(c));
            let x_hi = vld1q_f32(px.add(c + 4));
            let b0 = vld1q_u16(p0.add(c));
            a0_lo = vfmaq_f32(a0_lo, vreinterpretq_f32_u16(vzip1q_u16(zero, b0)), x_lo);
            a0_hi = vfmaq_f32(a0_hi, vreinterpretq_f32_u16(vzip2q_u16(zero, b0)), x_hi);
            c += 8;
        }
        let mut s0 = vaddvq_f32(vaddq_f32(a0_lo, a0_hi));
        while c < cols {
            s0 += f32::from_bits((*p0.add(c) as u32) << 16) * *px.add(c);
            c += 1;
        }
        out[r] = s0;
        r += 1;
    }
}

/// Batched BF16 GEMM (`out[T, M] = X[T, K] @ W[M, K]^T`).
/// - For `T <= 4` (speculative verification): reads BF16 weights ONCE across all `T` vectors in
///   NEON registers with ZERO F32 unpack (4x less memory traffic than AMX unpack!).
/// - For `T >= 5` (batched prefill): unpacks BF16 -> F32 once and invokes Apple AMX `cblas_sgemm`!
pub fn gemm_bf16_amx(
    w: Bf16MatrixView<'_>,
    x: &[f32], // [T, K]
    t: usize,
    out: &mut [f32], // [T, M]
    w_f32_scratch: &mut Vec<f32>,
) -> Result<()> {
    use crate::memory;
    debug_assert_eq!(x.len(), t * w.cols);
    debug_assert_eq!(out.len(), t * w.rows);
    if t == 1 {
        matvec_bf16(w, x, out);
        return Ok(());
    }
    if t <= 4 {
        gemm_bf16_small_t(w, x, t, out);
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        let n_elems = w.rows * w.cols;
        if w_f32_scratch.len() < n_elems {
            memory::try_resize(w_f32_scratch, n_elems, 0.0f32, "AMX BF16 weight scratch")?;
        }
        let dst_ptr = w_f32_scratch.as_mut_ptr() as usize;
        let data = w.data;
        let pool = global_pool();
        pool.execute(|tid, n_threads| {
            let chunk = n_elems.div_ceil(n_threads);
            let s = (tid * chunk).min(n_elems);
            let e = (s + chunk).min(n_elems);
            if s < e {
                let dst =
                    unsafe { std::slice::from_raw_parts_mut((dst_ptr as *mut f32).add(s), e - s) };
                let src = &data[s * 2..e * 2];
                for (i, ch) in src.as_chunks::<2>().0.iter().enumerate() {
                    dst[i] = bf16_le_to_f32(ch[0], ch[1]);
                }
            }
        });
        unsafe {
            crate::metal::mist_amx_sgemm_nt(
                t as i32,
                w.rows as i32,
                w.cols as i32,
                x.as_ptr(),
                w_f32_scratch.as_ptr(),
                out.as_mut_ptr(),
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        for ti in 0..t {
            matvec_bf16(
                w,
                &x[ti * w.cols..(ti + 1) * w.cols],
                &mut out[ti * w.rows..(ti + 1) * w.rows],
            );
        }
    }
    Ok(())
}

/// Zero-unpack small-batch (`T = 2..=4`) BF16 GEMM on SpinPool: reads each BF16 weight row ONCE
/// and accumulates all `T` token dot products in NEON registers (4x less traffic than F32 unpack!).
fn gemm_bf16_small_t(w: Bf16MatrixView<'_>, x: &[f32], t: usize, out: &mut [f32]) {
    let rows = w.rows;
    let cols = w.cols;
    let data = w.data;
    let out_ptr = out.as_mut_ptr() as usize;
    let pool = global_pool();
    pool.execute(|tid, nt| {
        let chunk = rows.div_ceil(nt);
        let rs = (tid * chunk).min(rows);
        let re = (rs + chunk).min(rows);
        if rs >= re {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let zero = vdupq_n_u16(0);
            let xp0 = x.as_ptr();
            let xp1 = x.as_ptr().add(cols);
            let xp2 = if t > 2 { x.as_ptr().add(2 * cols) } else { xp0 };
            let xp3 = if t > 3 { x.as_ptr().add(3 * cols) } else { xp0 };
            for r in rs..re {
                let wp = data.as_ptr().add(r * cols * 2) as *const u16;
                let (mut a0, mut a1, mut a2, mut a3) = (
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                );
                let (mut b0, mut b1, mut b2, mut b3) = (
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                );
                let mut c = 0usize;
                while c + 8 <= cols {
                    let bv = vld1q_u16(wp.add(c));
                    let wlo = vreinterpretq_f32_u16(vzip1q_u16(zero, bv));
                    let whi = vreinterpretq_f32_u16(vzip2q_u16(zero, bv));
                    a0 = vfmaq_f32(a0, wlo, vld1q_f32(xp0.add(c)));
                    b0 = vfmaq_f32(b0, whi, vld1q_f32(xp0.add(c + 4)));
                    a1 = vfmaq_f32(a1, wlo, vld1q_f32(xp1.add(c)));
                    b1 = vfmaq_f32(b1, whi, vld1q_f32(xp1.add(c + 4)));
                    if t > 2 {
                        a2 = vfmaq_f32(a2, wlo, vld1q_f32(xp2.add(c)));
                        b2 = vfmaq_f32(b2, whi, vld1q_f32(xp2.add(c + 4)));
                    }
                    if t > 3 {
                        a3 = vfmaq_f32(a3, wlo, vld1q_f32(xp3.add(c)));
                        b3 = vfmaq_f32(b3, whi, vld1q_f32(xp3.add(c + 4)));
                    }
                    c += 8;
                }
                let mut s0 = vaddvq_f32(vaddq_f32(a0, b0));
                let mut s1 = vaddvq_f32(vaddq_f32(a1, b1));
                let mut s2 = if t > 2 {
                    vaddvq_f32(vaddq_f32(a2, b2))
                } else {
                    0.0
                };
                let mut s3 = if t > 3 {
                    vaddvq_f32(vaddq_f32(a3, b3))
                } else {
                    0.0
                };
                while c < cols {
                    let wf = f32::from_bits((*wp.add(c) as u32) << 16);
                    s0 += wf * *xp0.add(c);
                    s1 += wf * *xp1.add(c);
                    if t > 2 {
                        s2 += wf * *xp2.add(c);
                    }
                    if t > 3 {
                        s3 += wf * *xp3.add(c);
                    }
                    c += 1;
                }
                let op = out_ptr as *mut f32;
                *op.add(r) = s0;
                *op.add(rows + r) = s1;
                if t > 2 {
                    *op.add(2 * rows + r) = s2;
                }
                if t > 3 {
                    *op.add(3 * rows + r) = s3;
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for r in rs..re {
                let row_b = &data[r * cols * 2..(r + 1) * cols * 2];
                for ti in 0..t {
                    let xv = &x[ti * cols..(ti + 1) * cols];
                    let mut s = 0.0f32;
                    for c in 0..cols {
                        s += bf16_le_to_f32(row_b[2 * c], row_b[2 * c + 1]) * xv[c];
                    }
                    unsafe {
                        *(out_ptr as *mut f32).add(ti * rows + r) = s;
                    }
                }
            }
        }
    });
}

/// Batched MXFP4 GEMM (`out[T, M] = X[T, K] @ W_mxfp4[M, K]^T`) for Token-Grouped MoE Prefill!
/// Dequantizes the expert matrix ONCE and multiplies all `T` routed tokens via Apple AMX `cblas_sgemm`!
pub fn gemm_mxfp4_amx_serial(
    w: &Mxfp4Matrix<'_>,
    x: &[f32], // [T, K]
    t: usize,
    out: &mut [f32], // [T, M]
    w_f32_scratch: &mut Vec<f32>,
) -> Result<()> {
    use crate::memory;
    if t <= 3 {
        for ti in 0..t {
            matvec_mxfp4_serial(
                w,
                &x[ti * w.cols..(ti + 1) * w.cols],
                &mut out[ti * w.rows..(ti + 1) * w.rows],
            )?;
        }
        return Ok(());
    }
    #[cfg(target_os = "macos")]
    {
        let n_elems = w.rows * w.cols;
        if w_f32_scratch.len() < n_elems {
            memory::try_resize(w_f32_scratch, n_elems, 0.0f32, "AMX MXFP4 weight scratch")?;
        }
        let n_blocks = w.cols / 32;
        let row_w = w.cols / 2;
        for r in 0..w.rows {
            let wr = &w.weight[r * row_w..(r + 1) * row_w];
            let sr = &w.scale[r * n_blocks..(r + 1) * n_blocks];
            let dr = &mut w_f32_scratch[r * w.cols..(r + 1) * w.cols];
            for b in 0..n_blocks {
                let sc = e8m0_to_f32(sr[b]);
                let wb = &wr[b * 16..(b + 1) * 16];
                for j in 0..16 {
                    let byte = wb[j];
                    dr[b * 32 + 2 * j] = E2M1_LUT[(byte & 0x0F) as usize] * sc;
                    dr[b * 32 + 2 * j + 1] = E2M1_LUT[(byte >> 4) as usize] * sc;
                }
            }
        }
        unsafe {
            crate::metal::mist_amx_sgemm_nt(
                t as i32,
                w.rows as i32,
                w.cols as i32,
                x.as_ptr(),
                w_f32_scratch.as_ptr(),
                out.as_mut_ptr(),
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        for ti in 0..t {
            matvec_mxfp4_serial(
                w,
                &x[ti * w.cols..(ti + 1) * w.cols],
                &mut out[ti * w.rows..(ti + 1) * w.rows],
            )?;
        }
    }
    Ok(())
}

/// Split input vector `x` into `(x_even, x_odd)` so 4-row MXFP4 NEON eliminates `vzip1/vzip2`!
#[inline]
pub fn split_even_odd(x: &[f32], x_even: &mut Vec<f32>, x_odd: &mut Vec<f32>) -> Result<()> {
    let half = x.len() / 2;
    x_even.clear();
    x_odd.clear();
    x_even.try_reserve_exact(half).map_err(|e| {
        anyhow!(
            "failed to allocate even split buffer for {} elements: {e}",
            half
        )
    })?;
    x_odd.try_reserve_exact(half).map_err(|e| {
        anyhow!(
            "failed to allocate odd split buffer for {} elements: {e}",
            half
        )
    })?;
    for ch in x.as_chunks::<2>().0 {
        x_even.push(ch[0]);
        x_odd.push(ch[1]);
    }
    Ok(())
}

/// 4-row blocked Even/Odd `x`-split MXFP4 NEON GEMV (Stage 5: shares `x` loads 4x, ZERO `vzip`!).
pub fn matvec_mxfp4_serial(w: &Mxfp4Matrix<'_>, x: &[f32], out: &mut [f32]) -> Result<()> {
    debug_assert_eq!(w.cols, x.len());
    debug_assert_eq!(w.rows, out.len());
    debug_assert_eq!(w.cols % 32, 0);

    #[cfg(target_arch = "aarch64")]
    {
        let half = x.len() / 2;
        let mut x_even = crate::memory::try_vec_with_capacity(half, "MXFP4 x_even")?;
        let mut x_odd = crate::memory::try_vec_with_capacity(half, "MXFP4 x_odd")?;
        split_even_odd(x, &mut x_even, &mut x_odd)?;
        unsafe {
            matvec_mxfp4_4row_evenodd_neon(&w.weight, &w.scale, w.cols, &x_even, &x_odd, out);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        matvec_mxfp4_rows_scalar(&w.weight, &w.scale, w.cols, x, out);
    }
    Ok(())
}

/// Same as `matvec_mxfp4_serial`, reusing pre-split `(x_even, x_odd)` across all 10 experts!
pub fn matvec_mxfp4_serial_presplit(
    w: &Mxfp4Matrix<'_>,
    x_even: &[f32],
    x_odd: &[f32],
    x_orig: &[f32],
    out: &mut [f32],
) {
    #[cfg(target_arch = "aarch64")]
    {
        let _ = x_orig;
        unsafe {
            matvec_mxfp4_4row_evenodd_neon(&w.weight, &w.scale, w.cols, x_even, x_odd, out);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (x_even, x_odd);
        matvec_mxfp4_rows_scalar(&w.weight, &w.scale, w.cols, x_orig, out);
    }
}

#[allow(dead_code)]
pub(super) fn matvec_mxfp4_rows_scalar(
    weight: &[u8],
    scale: &[u8],
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let n_blocks = cols / 32;
    let row_w_bytes = cols / 2;

    for (r, slot) in out.iter_mut().enumerate() {
        let w_row = &weight[r * row_w_bytes..(r + 1) * row_w_bytes];
        let s_row = &scale[r * n_blocks..(r + 1) * n_blocks];
        let mut row_sum = 0.0f32;
        for b in 0..n_blocks {
            let sc = e8m0_to_f32(s_row[b]);
            let wb = &w_row[b * 16..(b + 1) * 16];
            let xb = &x[b * 32..(b + 1) * 32];
            let mut blk_sum = 0.0f32;
            for j in 0..16 {
                let byte = wb[j];
                blk_sum += E2M1_LUT[(byte & 0x0F) as usize] * xb[2 * j]
                    + E2M1_LUT[(byte >> 4) as usize] * xb[2 * j + 1];
            }
            row_sum += blk_sum * sc;
        }
        *slot = row_sum;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn matvec_mxfp4_4row_evenodd_neon(
    weight: &[u8],
    scale: &[u8],
    cols: usize,
    x_even: &[f32],
    x_odd: &[f32],
    out: &mut [f32],
) {
    use std::arch::aarch64::*;

    let rows = out.len();
    let n_blocks = cols / 32;
    let row_w = cols / 2;
    let lut = vld1q_s8(E2M1_2X_I8.as_ptr());
    let mask = vdupq_n_u8(0x0F);
    let (pw, ps, pxe, pxo) = (
        weight.as_ptr(),
        scale.as_ptr(),
        x_even.as_ptr(),
        x_odd.as_ptr(),
    );

    let mut r = 0usize;
    while r + 4 <= rows {
        let (w0, w1, w2, w3) = (
            pw.add(r * row_w),
            pw.add((r + 1) * row_w),
            pw.add((r + 2) * row_w),
            pw.add((r + 3) * row_w),
        );
        let (s0, s1, s2, s3) = (
            ps.add(r * n_blocks),
            ps.add((r + 1) * n_blocks),
            ps.add((r + 2) * n_blocks),
            ps.add((r + 3) * n_blocks),
        );
        let (mut sum0, mut sum1, mut sum2, mut sum3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        for b in 0..n_blocks {
            let pe = pxe.add(b * 16);
            let po = pxo.add(b * 16);
            let (xe0, xe1, xe2, xe3) = (
                vld1q_f32(pe),
                vld1q_f32(pe.add(4)),
                vld1q_f32(pe.add(8)),
                vld1q_f32(pe.add(12)),
            );
            let (xo0, xo1, xo2, xo3) = (
                vld1q_f32(po),
                vld1q_f32(po.add(4)),
                vld1q_f32(po.add(8)),
                vld1q_f32(po.add(12)),
            );

            macro_rules! eval_row {
                ($wr:expr, $sr:expr, $sum:expr) => {{
                    let raw = vld1q_u8($wr.add(b * 16));
                    let lo_w = vqtbl1q_s8(lut, vandq_u8(raw, mask));
                    let hi_w = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
                    let l0 = vmovl_s8(vget_low_s8(lo_w));
                    let l1 = vmovl_s8(vget_high_s8(lo_w));
                    let h0 = vmovl_s8(vget_low_s8(hi_w));
                    let h1 = vmovl_s8(vget_high_s8(hi_w));
                    let mut a0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), xe0);
                    let mut a1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), xe1);
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), xe2);
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), xe3);
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), xo0);
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), xo1);
                    a0 = vfmaq_f32(a0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), xo2);
                    a1 = vfmaq_f32(a1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), xo3);
                    $sum += vaddvq_f32(vaddq_f32(a0, a1)) * E8M0_HALF_LUT[*$sr.add(b) as usize];
                }};
            }
            eval_row!(w0, s0, sum0);
            eval_row!(w1, s1, sum1);
            eval_row!(w2, s2, sum2);
            eval_row!(w3, s3, sum3);
        }
        out[r] = sum0;
        out[r + 1] = sum1;
        out[r + 2] = sum2;
        out[r + 3] = sum3;
        r += 4;
    }

    while r < rows {
        let w0 = pw.add(r * row_w);
        let s0 = ps.add(r * n_blocks);
        let mut sum0 = 0.0f32;
        for b in 0..n_blocks {
            let pe = pxe.add(b * 16);
            let po = pxo.add(b * 16);
            let raw = vld1q_u8(w0.add(b * 16));
            let lo_w = vqtbl1q_s8(lut, vandq_u8(raw, mask));
            let hi_w = vqtbl1q_s8(lut, vshrq_n_u8::<4>(raw));
            let l0 = vmovl_s8(vget_low_s8(lo_w));
            let l1 = vmovl_s8(vget_high_s8(lo_w));
            let h0 = vmovl_s8(vget_low_s8(hi_w));
            let h1 = vmovl_s8(vget_high_s8(hi_w));
            let mut a0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), vld1q_f32(pe));
            let mut a1 = vmulq_f32(
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))),
                vld1q_f32(pe.add(4)),
            );
            a0 = vfmaq_f32(
                a0,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),
                vld1q_f32(pe.add(8)),
            );
            a1 = vfmaq_f32(
                a1,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))),
                vld1q_f32(pe.add(12)),
            );
            a0 = vfmaq_f32(
                a0,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),
                vld1q_f32(po),
            );
            a1 = vfmaq_f32(
                a1,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))),
                vld1q_f32(po.add(4)),
            );
            a0 = vfmaq_f32(
                a0,
                vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),
                vld1q_f32(po.add(8)),
            );
            a1 = vfmaq_f32(
                a1,
                vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))),
                vld1q_f32(po.add(12)),
            );
            sum0 += vaddvq_f32(vaddq_f32(a0, a1)) * E8M0_HALF_LUT[*s0.add(b) as usize];
        }
        out[r] = sum0;
        r += 1;
    }
}
