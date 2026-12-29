//! Apple AMX BF16 GEMM helper (used by Pixtral vision `patch_conv`, where `K = 588` is not a multiple of 8).

use anyhow::Result;
use rayon::prelude::*;

use crate::memory;
use crate::weights::Bf16MatrixView;

use super::bf16_le_to_f32;

/// Batched BF16 GEMM (`out[T, M] = X[T, K] @ W[M, K]^T`) via Apple Accelerate AMX `cblas_sgemm`.
pub fn gemm_bf16_amx(
    w: Bf16MatrixView<'_>,
    x: &[f32], // [T, K]
    t: usize,
    out: &mut [f32], // [T, M]
    w_f32_scratch: &mut Vec<f32>,
) -> Result<()> {
    debug_assert_eq!(x.len(), t * w.cols);
    debug_assert_eq!(out.len(), t * w.rows);
    let n_elems = w.rows * w.cols;
    if w_f32_scratch.len() < n_elems {
        memory::try_resize(w_f32_scratch, n_elems, 0.0f32, "AMX BF16 weight scratch")?;
    }
    let data = w.data;
    let dst_slice = &mut w_f32_scratch[..n_elems];
    dst_slice
        .par_chunks_mut(4096)
        .enumerate()
        .for_each(|(ci, dst)| {
            let base = ci * 4096 * 2;
            let src = &data[base..base + dst.len() * 2];
            for (d, ch) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = bf16_le_to_f32(ch[0], ch[1]);
            }
        });

    #[cfg(target_os = "macos")]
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
    #[cfg(not(target_os = "macos"))]
    {
        for ti in 0..t {
            let x_row = &x[ti * w.cols..(ti + 1) * w.cols];
            let o_row = &mut out[ti * w.rows..(ti + 1) * w.rows];
            for r in 0..w.rows {
                let w_row = &w_f32_scratch[r * w.cols..(r + 1) * w.cols];
                let mut sum = 0.0f32;
                for c in 0..w.cols {
                    sum += w_row[c] * x_row[c];
                }
                o_row[r] = sum;
            }
        }
    }
    Ok(())
}
