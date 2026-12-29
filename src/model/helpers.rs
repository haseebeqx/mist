//! Shared wide-residual readout helper.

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
