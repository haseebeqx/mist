//! Kernel unit tests (AMX BF16 GEMM & deterministic exact Top-K).

use half::bf16;

use crate::weights::Bf16MatrixView;

use super::*;

#[test]
fn gemm_bf16_amx_matches_scalar() {
    let t = 7;
    let rows = 37;
    let cols = 77;
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let val = ((r * 13 + c * 7) as f32 * 0.013).sin() * 2.5;
            bytes.extend_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes());
        }
    }
    let x: Vec<f32> = (0..t * cols).map(|i| ((i as f32) * 0.17).cos()).collect();
    let view = Bf16MatrixView {
        data: &bytes,
        rows,
        cols,
    };
    let mut got = vec![0.0f32; t * rows];
    let mut scratch = Vec::new();
    gemm_bf16_amx(view, &x, t, &mut got, &mut scratch).unwrap();

    for ti in 0..t {
        for r in 0..rows {
            let mut want = 0.0f32;
            for c in 0..cols {
                let off = (r * cols + c) * 2;
                want += bf16_le_to_f32(bytes[off], bytes[off + 1]) * x[ti * cols + c];
            }
            let g = got[ti * rows + r];
            let tol = 1e-4 + want.abs() * 1e-5;
            assert!((g - want).abs() <= tol, "t={ti} r={r}: got={g} want={want}");
        }
    }
}

#[test]
fn select_topk_exact_breaks_ties_by_lowest_index_and_normalizes_neg_zero() {
    let mut scores = vec![-0.0f32; 20_000];
    scores[500] = 0.0;
    scores[10] = 1.0;
    scores[19_999] = 1.0;
    let mut out = Vec::new();
    select_topk_exact(&scores, 5, &mut out).unwrap();
    let ids: Vec<usize> = out.iter().map(|&(i, _)| i).collect();
    // Strict top-2 are 10 and 19999; remaining 3 ties at +/-0.0 must pick lowest indices 0, 1, 2!
    assert_eq!(ids, vec![0, 1, 2, 10, 19_999]);
}
