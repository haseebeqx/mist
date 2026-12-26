//! Shared numerical, ring-buffer convolution and GDP head helpers.

use anyhow::Result;

use crate::kernels::{axpy_f32, dot_f32, rms_norm, scale_f32, silu};
use crate::memory;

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

/// Stage 4: Zero-shift Ring-Buffer NEON Causal Conv1D (`kernel = 4`) + SiLU!
#[inline]
pub(super) fn causal_conv1d_silu_ring(
    x: &[f32],
    ring: &mut [f32],
    head: &mut usize,
    weight_t: &[f32], // [4, ch]
    out: &mut [f32],
) {
    let ch = x.len();
    let idx0 = *head;
    let idx1 = (*head + 1) % 3;
    let idx2 = (*head + 2) % 3;

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let p0 = ring.as_ptr().add(idx0 * ch);
        let p1 = ring.as_ptr().add(idx1 * ch);
        let p2 = ring.as_ptr().add(idx2 * ch);
        let px = x.as_ptr();
        let pw0 = weight_t.as_ptr();
        let pw1 = pw0.add(ch);
        let pw2 = pw0.add(2 * ch);
        let pw3 = pw0.add(3 * ch);
        let pout = out.as_mut_ptr();
        let pdst = ring.as_mut_ptr().add(idx0 * ch);
        let mut c = 0;
        while c + 4 <= ch {
            let mut acc = vmulq_f32(vld1q_f32(p0.add(c)), vld1q_f32(pw0.add(c)));
            acc = vfmaq_f32(acc, vld1q_f32(p1.add(c)), vld1q_f32(pw1.add(c)));
            acc = vfmaq_f32(acc, vld1q_f32(p2.add(c)), vld1q_f32(pw2.add(c)));
            let vx = vld1q_f32(px.add(c));
            acc = vfmaq_f32(acc, vx, vld1q_f32(pw3.add(c)));
            vst1q_f32(pdst.add(c), vx);
            vst1q_f32(pout.add(c), acc);
            c += 4;
        }
        while c < ch {
            let vx = *px.add(c);
            let acc = *p0.add(c) * *pw0.add(c)
                + *p1.add(c) * *pw1.add(c)
                + *p2.add(c) * *pw2.add(c)
                + vx * *pw3.add(c);
            *pdst.add(c) = vx;
            *pout.add(c) = acc;
            c += 1;
        }
        for val in out.iter_mut() {
            *val = silu(*val);
        }
        *head = idx1;
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for c in 0..ch {
            let acc = ring[idx0 * ch + c] * weight_t[c]
                + ring[idx1 * ch + c] * weight_t[ch + c]
                + ring[idx2 * ch + c] * weight_t[2 * ch + c]
                + x[c] * weight_t[3 * ch + c];
            out[c] = silu(acc);
            ring[idx0 * ch + c] = x[c];
        }
        *head = idx1;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gdp_serial_head_snaps(
    t_len: usize,
    d: usize,
    v: usize,
    r: usize,
    q: &[f32],
    k: &[f32],
    val: &[f32],
    beta: &[f32],
    decay: &[f32],
    state: &mut [f32],
    out: &mut [f32],
    snaps: &mut [f32],
) {
    let q_scale = 1.0 / (d as f32).sqrt();
    for ti in 0..t_len {
        scale_f32(state, decay[ti]);
        for step in 0..r {
            let si = ti * r + step;
            let ks = &k[si * d..(si + 1) * d];
            let vs = &val[si * v..(si + 1) * v];
            let b = beta[si];
            for j in 0..v {
                let row = &mut state[j * d..(j + 1) * d];
                let pred = dot_f32(row, ks);
                axpy_f32(row, ks, (vs[j] - pred) * b);
            }
        }
        let qt = &q[ti * d..(ti + 1) * d];
        let ot = &mut out[ti * v..(ti + 1) * v];
        for j in 0..v {
            ot[j] = dot_f32(&state[j * d..(j + 1) * d], qt) * q_scale;
        }
        if ti + 1 < t_len {
            snaps[ti * v * d..(ti + 1) * v * d].copy_from_slice(state);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gdp_serial_head(
    t_len: usize,
    d: usize,
    v: usize,
    r: usize,
    q: &[f32],
    k: &[f32],
    val: &[f32],
    beta: &[f32],
    decay: &[f32],
    state: &mut [f32],
    out: &mut [f32],
) {
    let q_scale = 1.0 / (d as f32).sqrt();
    for ti in 0..t_len {
        scale_f32(state, decay[ti]);
        for step in 0..r {
            let si = ti * r + step;
            let ks = &k[si * d..(si + 1) * d];
            let vs = &val[si * v..(si + 1) * v];
            let b = beta[si];
            for j in 0..v {
                let row = &mut state[j * d..(j + 1) * d];
                let pred = dot_f32(row, ks);
                axpy_f32(row, ks, (vs[j] - pred) * b);
            }
        }
        let qt = &q[ti * d..(ti + 1) * d];
        let ot = &mut out[ti * v..(ti + 1) * v];
        for j in 0..v {
            ot[j] = dot_f32(&state[j * d..(j + 1) * d], qt) * q_scale;
        }
    }
}

/// Exact Chunked Parallel WY Gated DeltaProduct (DeltaProduct arXiv:2502.10297, AMX SGEMM!).
/// Uses log-space cumulative decay (`log_decay <= 0`) so `exp(log_gamma[i] - log_gamma[j])`
/// is always in `[0, 1]` and NEVER suffers `0.0 / 0.0` underflow `NaN`!
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub(super) fn gdp_chunked_wy_head_amx(
    t_tokens: usize,
    chunk_tokens: usize,
    d: usize,
    vd: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: &[f32],
    log_decay: &[f32],
    state: &mut [f32],
    out: &mut [f32],
) -> Result<()> {
    use crate::metal::{mist_amx_sgemm_nn, mist_amx_sgemm_nt};
    let q_scale = 1.0f32 / (d as f32).sqrt();
    let max_c = chunk_tokens * 3;
    let mut kk = memory::try_vec(max_c * max_c, 0.0f32, "GDP WY kk")?;
    let mut qk = memory::try_vec(chunk_tokens * max_c, 0.0f32, "GDP WY qk")?;
    let mut w_wy = memory::try_vec(max_c * d, 0.0f32, "GDP WY w_wy")?;
    let mut u_wy = memory::try_vec(max_c * vd, 0.0f32, "GDP WY u_wy")?;
    let mut u_corr = memory::try_vec(max_c * vd, 0.0f32, "GDP WY u_corr")?;
    let mut ws = memory::try_vec(max_c * vd, 0.0f32, "GDP WY ws")?;
    let mut qs = memory::try_vec(chunk_tokens * vd, 0.0f32, "GDP WY qs")?;
    let mut k_scaled = memory::try_vec(max_c * d, 0.0f32, "GDP WY k_scaled")?;
    let mut log_gamma = memory::try_vec(max_c, 0.0f32, "GDP WY log_gamma")?;
    let mut intra_o = memory::try_vec(chunk_tokens * vd, 0.0f32, "GDP WY intra_o")?;
    let mut u_corr_t = memory::try_vec(vd * max_c, 0.0f32, "GDP WY u_corr_t")?;
    let mut delta_s = memory::try_vec(vd * d, 0.0f32, "GDP WY delta_s")?;

    let mut t0 = 0usize;
    while t0 < t_tokens {
        let tc = (t_tokens - t0).min(chunk_tokens);
        let c_len = tc * 3;
        let k_ch = &k[t0 * 3 * d..(t0 + tc) * 3 * d];
        let v_ch = &v[t0 * 3 * vd..(t0 + tc) * 3 * vd];
        let b_ch = &beta[t0 * 3..(t0 + tc) * 3];
        let q_ch = &q[t0 * d..(t0 + tc) * d];

        let mut lg_cum = 0.0f32;
        for ti in 0..tc {
            lg_cum += log_decay[t0 + ti];
            log_gamma[ti * 3] = lg_cum;
            log_gamma[ti * 3 + 1] = lg_cum;
            log_gamma[ti * 3 + 2] = lg_cum;
        }
        let lg_end = log_gamma[c_len - 1];
        let g_end = lg_end.exp();

        unsafe {
            mist_amx_sgemm_nt(
                c_len as i32,
                c_len as i32,
                d as i32,
                k_ch.as_ptr(),
                k_ch.as_ptr(),
                kk.as_mut_ptr(),
            );
        }

        for i in 0..c_len {
            let bi = b_ch[i];
            let lgi = log_gamma[i];
            let bg = bi * lgi.exp();
            let wi = &mut w_wy[i * d..(i + 1) * d];
            let ki = &k_ch[i * d..(i + 1) * d];
            for col in 0..d {
                wi[col] = bg * ki[col];
            }
            let ui = &mut u_wy[i * vd..(i + 1) * vd];
            let vi = &v_ch[i * vd..(i + 1) * vd];
            for col in 0..vd {
                ui[col] = bi * vi[col];
            }
            for j in 0..i {
                let ratio = (lgi - log_gamma[j]).exp();
                let lij = bi * ratio * kk[i * c_len + j];
                if lij != 0.0 {
                    let (left_w, right_w) = w_wy.split_at_mut(i * d);
                    axpy_f32(&mut right_w[..d], &left_w[j * d..(j + 1) * d], -lij);
                    let (left_u, right_u) = u_wy.split_at_mut(i * vd);
                    axpy_f32(&mut right_u[..vd], &left_u[j * vd..(j + 1) * vd], -lij);
                }
            }
        }

        unsafe {
            mist_amx_sgemm_nt(
                c_len as i32,
                vd as i32,
                d as i32,
                w_wy.as_ptr(),
                state.as_ptr(),
                ws.as_mut_ptr(),
            );
        }
        for idx in 0..(c_len * vd) {
            u_corr[idx] = u_wy[idx] - ws[idx];
        }

        unsafe {
            mist_amx_sgemm_nt(
                tc as i32,
                vd as i32,
                d as i32,
                q_ch.as_ptr(),
                state.as_ptr(),
                qs.as_mut_ptr(),
            );
            mist_amx_sgemm_nt(
                tc as i32,
                c_len as i32,
                d as i32,
                q_ch.as_ptr(),
                k_ch.as_ptr(),
                qk.as_mut_ptr(),
            );
        }
        for ti in 0..tc {
            let end_step = ti * 3 + 2;
            let lg_t = log_gamma[end_step];
            let qk_row = &mut qk[ti * c_len..(ti + 1) * c_len];
            for j in 0..=end_step {
                qk_row[j] *= (lg_t - log_gamma[j]).exp();
            }
            qk_row[end_step + 1..].fill(0.0);
        }
        unsafe {
            mist_amx_sgemm_nn(
                tc as i32,
                vd as i32,
                c_len as i32,
                qk.as_ptr(),
                u_corr.as_ptr(),
                intra_o.as_mut_ptr(),
            );
        }
        for ti in 0..tc {
            let g_t = log_gamma[ti * 3 + 2].exp();
            let dst = &mut out[(t0 + ti) * vd..(t0 + ti + 1) * vd];
            for j in 0..vd {
                dst[j] = (g_t * qs[ti * vd + j] + intra_o[ti * vd + j]) * q_scale;
            }
        }

        for i in 0..c_len {
            let sc = (lg_end - log_gamma[i]).exp();
            let ki = &k_ch[i * d..(i + 1) * d];
            let ks = &mut k_scaled[i * d..(i + 1) * d];
            for col in 0..d {
                ks[col] = ki[col] * sc;
            }
        }
        for i in 0..c_len {
            for j in 0..vd {
                u_corr_t[j * c_len + i] = u_corr[i * vd + j];
            }
        }
        unsafe {
            mist_amx_sgemm_nn(
                vd as i32,
                d as i32,
                c_len as i32,
                u_corr_t.as_ptr(),
                k_scaled.as_ptr(),
                delta_s.as_mut_ptr(),
            );
        }
        for idx in 0..(vd * d) {
            state[idx] = state[idx] * g_end + delta_s[idx];
        }
        t0 += tc;
    }
    Ok(())
}
