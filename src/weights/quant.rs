//! Compact GGML row dequantization (trunk tensors) and lossless GGUF MXFP4 expert unpacking.
//!
//! `mist` only accepts GGUF checkpoints whose routed MoE experts are already native
//! `GGML_TYPE_MXFP4` (100% lossless bit-exact de-interleave into `mist`'s split
//! `[weight | scale]` MXFP4 layout, zero re-quantization). Non-BF16 trunk tensors
//! (e.g. `F32`, `F16`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` in `MXFP4_MOE` / `UD-Q*_XL` GGUFs)
//! are expanded to `BF16` at load time so the Metal 3/4 and CPU kernels stay untouched.

use anyhow::{bail, ensure, Result};
use half::{bf16, f16};

const QK_K: usize = 256;

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Doubled E2M1 values matching `ggml-common.h` `kvalues_mxfp4`.
const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// GGML tensor element / quantization type IDs supported for NemoChonk GGUF checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    IQ4_NL = 20,
    IQ4_XS = 23,
    F64 = 28,
    BF16 = 30,
    MXFP4 = 39,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            20 => Self::IQ4_NL,
            23 => Self::IQ4_XS,
            28 => Self::F64,
            30 => Self::BF16,
            39 => Self::MXFP4,
            other => bail!("unsupported GGML tensor type id {other}"),
        })
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ4_XS => "IQ4_XS",
            Self::F64 => "F64",
            Self::BF16 => "BF16",
            Self::MXFP4 => "MXFP4",
        }
    }

    pub const fn is_quantized_trunk(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::BF16 | Self::F64)
    }

    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::F64 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::IQ4_NL
            | Self::MXFP4 => 32,
            Self::Q2_K | Self::Q3_K | Self::Q4_K | Self::Q5_K | Self::Q6_K | Self::IQ4_XS => QK_K,
        }
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
            Self::MXFP4 => 17,
            Self::Q4_0 | Self::IQ4_NL => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::IQ4_XS => 136,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }

    pub fn row_bytes(self, cols: usize) -> Result<usize> {
        let be = self.block_elems();
        ensure!(
            cols.is_multiple_of(be),
            "GGML type {} requires row length multiple of {be}, got {cols}",
            self.name()
        );
        (cols / be).checked_mul(self.block_bytes()).ok_or_else(|| {
            anyhow::anyhow!(
                "GGML type {} row byte length overflow for cols={cols}",
                self.name()
            )
        })
    }
}

#[inline]
fn f16_le(bytes: &[u8]) -> f32 {
    f16::from_le_bytes([bytes[0], bytes[1]]).to_f32()
}

#[inline]
fn u16_le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

#[inline]
fn u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline]
fn f32_le(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[inline]
fn e8m0_to_f32_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000 << (e as u32))
    } else if e == 255 {
        f32::NAN
    } else {
        f32::from_bits(((e - 1) as u32) << 23)
    }
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize one row of `dst.len()` elements from GGML type `ty` into `dst`.
#[allow(clippy::chunks_exact_to_as_chunks, clippy::needless_range_loop)]
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    let k = dst.len();
    let expected = ty.row_bytes(k)?;
    ensure!(
        src.len() == expected,
        "GGML {} row byte length mismatch: got {}, expected {} (k={k})",
        ty.name(),
        src.len(),
        expected
    );

    match ty {
        GgmlType::F32 => {
            for (d, ch) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = f32_le(ch);
            }
        }
        GgmlType::F16 => {
            for (d, ch) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = f16_le(ch);
            }
        }
        GgmlType::BF16 => {
            for (d, ch) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = bf16::from_le_bytes([ch[0], ch[1]]).to_f32();
            }
        }
        GgmlType::F64 => {
            for (d, ch) in dst.iter_mut().zip(src.chunks_exact(8)) {
                *d = f64::from_le_bytes(ch.try_into().unwrap()) as f32;
            }
        }
        GgmlType::Q4_0 => {
            for (blk, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                for j in 0..16 {
                    out[j] = ((qs[j] & 0x0F) as i32 - 8) as f32 * d;
                    out[j + 16] = ((qs[j] >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (blk, out) in src.chunks_exact(20).zip(dst.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let m = f16_le(&blk[2..4]);
                let qs = &blk[4..20];
                for j in 0..16 {
                    out[j] = (qs[j] & 0x0F) as f32 * d + m;
                    out[j + 16] = (qs[j] >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (blk, out) in src.chunks_exact(22).zip(dst.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let qh = u32_le(&blk[2..6]);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let xh0 = (((qh >> j) << 4) & 0x10) as u8;
                    let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
                    let x0 = ((qs[j] & 0x0F) | xh0) as i32 - 16;
                    let x1 = ((qs[j] >> 4) | xh1) as i32 - 16;
                    out[j] = x0 as f32 * d;
                    out[j + 16] = x1 as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (blk, out) in src.chunks_exact(24).zip(dst.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let m = f16_le(&blk[2..4]);
                let qh = u32_le(&blk[4..8]);
                let qs = &blk[8..24];
                for j in 0..16 {
                    let xh0 = (((qh >> j) << 4) & 0x10) as u8;
                    let xh1 = ((qh >> (j + 12)) & 0x10) as u8;
                    let x0 = ((qs[j] & 0x0F) | xh0) as f32;
                    let x1 = ((qs[j] >> 4) | xh1) as f32;
                    out[j] = x0 * d + m;
                    out[j + 16] = x1 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (blk, out) in src.chunks_exact(34).zip(dst.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let qs = &blk[2..34];
                for j in 0..32 {
                    out[j] = (qs[j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::MXFP4 => {
            for (blk, out) in src.chunks_exact(17).zip(dst.chunks_exact_mut(32)) {
                let d = e8m0_to_f32_half(blk[0]);
                let qs = &blk[1..17];
                for j in 0..16 {
                    out[j] = KVALUES_MXFP4[(qs[j] & 0x0F) as usize] as f32 * d;
                    out[j + 16] = KVALUES_MXFP4[(qs[j] >> 4) as usize] as f32 * d;
                }
            }
        }
        GgmlType::Q2_K => {
            for (blk, out) in src.chunks_exact(84).zip(dst.chunks_exact_mut(QK_K)) {
                let scales = &blk[0..16];
                let qs = &blk[16..80];
                let d = f16_le(&blk[80..82]);
                let dmin = f16_le(&blk[82..84]);
                let mut is = 0usize;
                let mut oi = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for &qb in &q[0..16] {
                            out[oi] = dl * (((qb >> shift) & 3) as f32) - ml;
                            oi += 1;
                        }
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0x0F) as f32;
                        let ml = dmin * (sc >> 4) as f32;
                        for &qb in &q[16..32] {
                            out[oi] = dl * (((qb >> shift) & 3) as f32) - ml;
                            oi += 1;
                        }
                        shift += 2;
                    }
                }
            }
        }
        GgmlType::Q3_K => {
            const KMASK1: u32 = 0x0303_0303;
            const KMASK2: u32 = 0x0f0f_0f0f;
            for (blk, out) in src.chunks_exact(110).zip(dst.chunks_exact_mut(QK_K)) {
                let hmask = &blk[0..32];
                let qs = &blk[32..96];
                let sc_raw = &blk[96..108];
                let d_all = f16_le(&blk[108..110]);
                let a0 = u32_le(&sc_raw[0..4]);
                let a1 = u32_le(&sc_raw[4..8]);
                let tmp = u32_le(&sc_raw[8..12]);
                let aux = [
                    (a0 & KMASK2) | ((tmp & KMASK1) << 4),
                    (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
                    ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
                    ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
                ];
                let mut scales = [0i8; 16];
                for (idx, word) in aux.iter().enumerate() {
                    let bs = word.to_le_bytes();
                    for k in 0..4 {
                        scales[idx * 4 + k] = bs[k] as i8;
                    }
                }
                let mut m = 1u8;
                let mut is = 0usize;
                let mut oi = 0usize;
                for n in 0..2 {
                    let q = &qs[n * 32..(n + 1) * 32];
                    let mut shift = 0u32;
                    for _ in 0..4 {
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let v = ((q[l] >> shift) & 3) as i8
                                - if (hmask[l] & m) != 0 { 0 } else { 4 };
                            out[oi] = dl * (v as f32);
                            oi += 1;
                        }
                        let dl = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let v = ((q[l + 16] >> shift) & 3) as i8
                                - if (hmask[l + 16] & m) != 0 { 0 } else { 4 };
                            out[oi] = dl * (v as f32);
                            oi += 1;
                        }
                        shift += 2;
                        m <<= 1;
                    }
                }
            }
        }
        GgmlType::Q4_K => {
            for (blk, out) in src.chunks_exact(144).zip(dst.chunks_exact_mut(QK_K)) {
                let d = f16_le(&blk[0..2]);
                let dmin = f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qs = &blk[16..144];
                let mut is = 0usize;
                let mut oi = 0usize;
                for q in qs.chunks_exact(32) {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    for &qb in q {
                        out[oi] = d1 * (qb & 0x0F) as f32 - min1;
                        oi += 1;
                    }
                    for &qb in q {
                        out[oi] = d2 * (qb >> 4) as f32 - min2;
                        oi += 1;
                    }
                    is += 2;
                }
            }
        }
        GgmlType::Q5_K => {
            for (blk, out) in src.chunks_exact(176).zip(dst.chunks_exact_mut(QK_K)) {
                let d = f16_le(&blk[0..2]);
                let dmin = f16_le(&blk[2..4]);
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut is = 0usize;
                let mut oi = 0usize;
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for ql in qs.chunks_exact(32) {
                    let (sc1, m1) = get_scale_min_k4(is, scales);
                    let d1 = d * sc1 as f32;
                    let min1 = dmin * m1 as f32;
                    let (sc2, m2) = get_scale_min_k4(is + 1, scales);
                    let d2 = d * sc2 as f32;
                    let min2 = dmin * m2 as f32;
                    for l in 0..32 {
                        let q = (ql[l] & 0x0F) + if (qh[l] & u1) != 0 { 16 } else { 0 };
                        out[oi] = d1 * q as f32 - min1;
                        oi += 1;
                    }
                    for l in 0..32 {
                        let q = (ql[l] >> 4) + if (qh[l] & u2) != 0 { 16 } else { 0 };
                        out[oi] = d2 * q as f32 - min2;
                        oi += 1;
                    }
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        GgmlType::Q6_K => {
            for (blk, out) in src.chunks_exact(210).zip(dst.chunks_exact_mut(QK_K)) {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = f16_le(&blk[208..210]);
                for n in 0..2 {
                    let ql = &ql_all[n * 64..(n + 1) * 64];
                    let qh = &qh_all[n * 32..(n + 1) * 32];
                    let sc = &sc_all[n * 8..(n + 1) * 8];
                    let y = &mut out[n * 128..(n + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i8 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::IQ4_NL => {
            for (blk, out) in src.chunks_exact(18).zip(dst.chunks_exact_mut(32)) {
                let d = f16_le(&blk[0..2]);
                let qs = &blk[2..18];
                for j in 0..16 {
                    out[j] = d * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
                    out[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                }
            }
        }
        GgmlType::IQ4_XS => {
            for (blk, out) in src.chunks_exact(136).zip(dst.chunks_exact_mut(QK_K)) {
                let d = f16_le(&blk[0..2]);
                let scales_h = u16_le(&blk[2..4]);
                let scales_l = &blk[4..8];
                let qs_all = &blk[8..136];
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32
                        | (((scales_h >> (2 * ib)) & 3) as i32) << 4;
                    let dl = d * (ls - 32) as f32;
                    let qs = &qs_all[ib * 16..(ib + 1) * 16];
                    let y = &mut out[ib * 32..(ib + 1) * 32];
                    for j in 0..16 {
                        y[j] = dl * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
                        y[j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Dequantize a GGML row directly into little-endian `BF16` bytes (`2 * cols`).
pub fn dequantize_row_to_bf16(
    ty: GgmlType,
    src: &[u8],
    dst_bf16: &mut [u8],
    f32_scratch: &mut Vec<f32>,
) -> Result<()> {
    let cols = dst_bf16.len() / 2;
    ensure!(dst_bf16.len() == cols * 2);
    if ty == GgmlType::BF16 {
        ensure!(src.len() == dst_bf16.len());
        dst_bf16.copy_from_slice(src);
        return Ok(());
    }
    if f32_scratch.len() < cols {
        f32_scratch.resize(cols, 0.0);
    }
    let tmp = &mut f32_scratch[..cols];
    dequantize_row(ty, src, tmp)?;
    for (i, &val) in tmp.iter().enumerate() {
        let b = bf16::from_f32(val).to_le_bytes();
        dst_bf16[2 * i] = b[0];
        dst_bf16[2 * i + 1] = b[1];
    }
    Ok(())
}

/// Lossless bit-exact de-interleave of one row of GGML `block_mxfp4` (`[e, qs[16]]` per 32 elems,
/// split-half nibble order) into `mist`'s native split MXFP4 layout (`dst_w` interleaved even/odd
/// nibbles, `dst_s` one E8M0 byte per 32 elems). Zero floating-point math.
pub fn unpack_ggml_mxfp4_row(
    src: &[u8],
    dst_w: &mut [u8],
    dst_s: &mut [u8],
    cols: usize,
) -> Result<()> {
    ensure!(
        cols.is_multiple_of(32),
        "MXFP4 cols ({cols}) must be a multiple of 32"
    );
    let n_blocks = cols / 32;
    ensure!(src.len() == n_blocks * 17);
    ensure!(dst_w.len() == cols / 2);
    ensure!(dst_s.len() == n_blocks);
    for b in 0..n_blocks {
        let blk = &src[b * 17..(b + 1) * 17];
        dst_s[b] = blk[0];
        let qs = &blk[1..17];
        let w = &mut dst_w[b * 16..(b + 1) * 16];
        for j in 0..8 {
            w[j] = (qs[2 * j] & 0x0F) | ((qs[2 * j + 1] & 0x0F) << 4);
            w[8 + j] = (qs[2 * j] >> 4) | (qs[2 * j + 1] & 0xF0);
        }
    }
    Ok(())
}

/// Losslessly unpack a full `[rows, cols]` GGML `MXFP4` matrix into `mist`'s native split MXFP4 buffers.
pub fn unpack_ggml_mxfp4_matrix(
    src: &[u8],
    rows: usize,
    cols: usize,
    dst_w: &mut [u8],
    dst_s: &mut [u8],
) -> Result<()> {
    let row_src = GgmlType::MXFP4.row_bytes(cols)?;
    let row_w = cols / 2;
    let row_s = cols / 32;
    ensure!(src.len() == rows * row_src);
    ensure!(dst_w.len() == rows * row_w);
    ensure!(dst_s.len() == rows * row_s);
    for r in 0..rows {
        unpack_ggml_mxfp4_row(
            &src[r * row_src..(r + 1) * row_src],
            &mut dst_w[r * row_w..(r + 1) * row_w],
            &mut dst_s[r * row_s..(r + 1) * row_s],
            cols,
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{e8m0_to_f32, E2M1_LUT};

    #[test]
    fn ggml_mxfp4_unpack_is_bit_exact_and_matches_dequant() {
        let cols = 64usize;
        let n_blocks = cols / 32;
        let mut orig_w = vec![0u8; cols / 2];
        let orig_s = [125u8, 129u8];
        for (i, b) in orig_w.iter_mut().enumerate() {
            let lo = ((i * 3 + 1) & 0x0F) as u8;
            let hi = ((i * 5 + 7) & 0x0F) as u8;
            *b = lo | (hi << 4);
        }

        let mut ggml_row = vec![0u8; n_blocks * 17];
        for b in 0..n_blocks {
            let mut vals = [0u8; 32];
            for j in 0..16 {
                let byte = orig_w[b * 16 + j];
                vals[2 * j] = byte & 0x0F;
                vals[2 * j + 1] = byte >> 4;
            }
            ggml_row[b * 17] = orig_s[b];
            for j in 0..16 {
                ggml_row[b * 17 + 1 + j] = vals[j] | (vals[j + 16] << 4);
            }
        }

        let mut got_w = vec![0u8; cols / 2];
        let mut got_s = vec![0u8; n_blocks];
        unpack_ggml_mxfp4_row(&ggml_row, &mut got_w, &mut got_s, cols).unwrap();
        assert_eq!(got_w, orig_w);
        assert_eq!(got_s, orig_s);

        let mut deq = vec![0.0f32; cols];
        dequantize_row(GgmlType::MXFP4, &ggml_row, &mut deq).unwrap();
        for b in 0..n_blocks {
            let sc = e8m0_to_f32(orig_s[b]);
            for j in 0..16 {
                let byte = orig_w[b * 16 + j];
                assert_eq!(deq[b * 32 + 2 * j], E2M1_LUT[(byte & 0x0F) as usize] * sc);
                assert_eq!(deq[b * 32 + 2 * j + 1], E2M1_LUT[(byte >> 4) as usize] * sc);
            }
        }
    }

    #[test]
    fn dequantize_supported_ggml_trunk_types() {
        // Q8_0 exact check
        let mut q8 = vec![0u8; 34];
        q8[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        for j in 0..32 {
            q8[2 + j] = (j as i8 - 16) as u8;
        }
        let mut out32 = vec![0.0f32; 32];
        dequantize_row(GgmlType::Q8_0, &q8, &mut out32).unwrap();
        for (j, &val) in out32.iter().enumerate() {
            assert_eq!(val, (j as i8 - 16) as f32 * 0.5);
        }

        // Smoke-test all supported trunk types on a 256-element row.
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::BF16,
            GgmlType::F64,
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q2_K,
            GgmlType::Q3_K,
            GgmlType::Q4_K,
            GgmlType::Q5_K,
            GgmlType::Q6_K,
            GgmlType::IQ4_NL,
            GgmlType::IQ4_XS,
            GgmlType::MXFP4,
        ];
        let mut out256 = vec![0.0f32; 256];
        for ty in types {
            let src = vec![0x11u8; ty.row_bytes(256).unwrap()];
            dequantize_row(ty, &src, &mut out256)
                .unwrap_or_else(|e| panic!("failed on {}: {e}", ty.name()));
            assert!(out256.iter().all(|v| v.is_finite()));
        }
    }
}
