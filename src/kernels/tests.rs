//! Kernel parity tests (NEON / AMX vs scalar reference).

use super::matmul::{matvec_bf16_rows_scalar, matvec_mxfp4_rows_scalar};
use super::*;
use crate::weights::{Bf16MatrixView, Mxfp4Matrix};
use half::bf16;
use std::borrow::Cow;

#[test]
fn bf16_matvec_matches_scalar() {
    let rows = 37;
    let cols = 77;
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let val = ((r * 13 + c * 7) as f32 * 0.013).sin() * 2.5;
            bytes.extend_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes());
        }
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.17).cos()).collect();
    let view = Bf16MatrixView {
        data: &bytes,
        rows,
        cols,
    };
    let mut got = vec![0.0f32; rows];
    let mut want = vec![0.0f32; rows];
    matvec_bf16(view, &x, &mut got);
    matvec_bf16_rows_scalar(&bytes, cols, &x, &mut want);
    for r in 0..rows {
        let tol = 1e-4 + want[r].abs() * 1e-6;
        assert!(
            (got[r] - want[r]).abs() <= tol,
            "row {r}: got={} want={}",
            got[r],
            want[r]
        );
    }
}

#[test]
fn mxfp4_matvec_matches_scalar() {
    let rows = 19;
    let cols = 128;
    let mut weight = Vec::with_capacity(rows * cols / 2);
    let mut scale = Vec::with_capacity(rows * cols / 32);
    for r in 0..rows {
        for j in 0..(cols / 2) {
            let lo = ((r * 3 + j * 5) % 16) as u8;
            let hi = ((r * 7 + j * 11 + 1) % 16) as u8;
            weight.push(lo | (hi << 4));
        }
        for b in 0..(cols / 32) {
            scale.push((120 + (r + b) % 14) as u8);
        }
    }
    let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.23 - 1.5).sin()).collect();
    let mat = Mxfp4Matrix {
        weight: Cow::Borrowed(&weight),
        scale: Cow::Borrowed(&scale),
        rows,
        cols,
    };
    let mut got = vec![0.0f32; rows];
    let mut want = vec![0.0f32; rows];
    matvec_mxfp4_serial(&mat, &x, &mut got).unwrap();
    matvec_mxfp4_rows_scalar(&weight, &scale, cols, &x, &mut want);
    for r in 0..rows {
        let tol = 1e-4 + want[r].abs() * 1e-6;
        assert!(
            (got[r] - want[r]).abs() <= tol,
            "row {r}: got={} want={}",
            got[r],
            want[r]
        );
    }
}

#[test]
fn screened_lm_head_is_bit_exact() {
    let rows = 512;
    let cols = 128;
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        for c in 0..cols {
            let val = ((r * 17 + c * 3) as f32 * 0.031).sin() * 0.4;
            bytes.extend_from_slice(&bf16::from_f32(val).to_bits().to_le_bytes());
        }
    }
    let x: Vec<f32> = (0..cols)
        .map(|c| {
            bf16_le_to_f32(
                bytes[42 * cols * 2 + 2 * c],
                bytes[42 * cols * 2 + 2 * c + 1],
            ) * 10.0
        })
        .collect();
    let view = Bf16MatrixView {
        data: &bytes,
        rows,
        cols,
    };
    let mut exact = vec![0.0f32; rows];
    matvec_bf16_rows_scalar(&bytes, cols, &x, &mut exact);
    let (want_id, want_val) = exact
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let screen = ScreenedLmHead::build(view);
    let cands = screen.screened_exact_candidates(view, &x, 0.0);
    let best = cands
        .iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert_eq!(best.0 as usize, want_id);
    assert!((best.1 - *want_val).abs() < 1e-4);
}

#[test]
fn screened_lm_head_handles_large_i32_accumulators_and_exact_ties() {
    use crate::sampler::{Sampler, SamplerConfig};

    // K=4096 with constant rows -> acc_i32 = 127 * 127 * 4096 = 66,060,288 > 2^24!
    let rows = 64usize;
    let cols = 4096usize;
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for r in 0..rows {
        let v = if r == 10 || r == 20 {
            1.0f32
        } else {
            0.9921875f32
        };
        let bits = bf16::from_f32(v).to_bits().to_le_bytes();
        for _ in 0..cols {
            bytes.extend_from_slice(&bits);
        }
    }
    let x = vec![1.0f32; cols];
    let view = Bf16MatrixView {
        data: &bytes,
        rows,
        cols,
    };
    let screen = ScreenedLmHead::build(view);
    let cands = screen.screened_exact_candidates(view, &x, 0.0);
    // Both tied max rows (10 and 20) must survive screening, and greedy sampling picks lowest ID (10).
    assert!(cands.iter().any(|&(id, _)| id == 10));
    assert!(cands.iter().any(|&(id, _)| id == 20));
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: 0.0,
        ..Default::default()
    });
    assert_eq!(sampler.sample_from_candidates(&cands), 10);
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
