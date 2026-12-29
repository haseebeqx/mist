//! E8M0 routed-expert scale storage modes and Pezzulli-3bit / ZSTD codecs.

use std::cell::RefCell;

use anyhow::Result;

use crate::metal::MtlBuf;

/// Compression mode for E8M0 routed-expert scales on Metal GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleCompressionMode {
    /// Automatically pick Raw single-slab recycler (>= 8 GiB expert budget), else Pezzulli3.
    Auto,
    /// Uncompressed raw E8M0 scales inline in the expert Metal slab (zero encode/decode tax).
    Raw,
    /// Fixed-width 3-bit base+offset+escape register-fused Metal scales (~28% scale savings).
    Pezzulli3,
}

impl ScaleCompressionMode {
    pub fn est_scale_ratio(self) -> f64 {
        match self {
            Self::Raw => 1.0,
            Self::Pezzulli3 => 0.718,
            Self::Auto => 1.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Raw => "scales-raw",
            Self::Pezzulli3 => "scales-pezzulli3",
        }
    }
}

pub(super) fn try_zeroed_bytes(len: usize, what: &str) -> Result<Vec<u8>> {
    let mut v: Vec<u8> = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| anyhow::anyhow!("{what}: allocation failed ({len} bytes)"))?;
    v.resize(len, 0);
    Ok(v)
}

thread_local! {
    static ZSTD_DECOMP: RefCell<zstd::bulk::Decompressor<'static>> = RefCell::new(
        zstd::bulk::Decompressor::new().expect("zstd decompressor"),
    );
}

/// Pezzulli 3-bit fixed-width base+offset+escape scale encoding for Metal GPU.
pub struct Pezzulli3Scales {
    pub base_scale: u32,
    pub packed: MtlBuf,
    pub row_esc_off: MtlBuf,
    pub esc_blk_val: MtlBuf,
    #[allow(dead_code)]
    pub raw_len: usize,
    pub rows: usize,
    pub n_blocks: usize,
}

impl Pezzulli3Scales {
    pub fn encode(scales: &[u8], rows: usize, n_blocks: usize) -> Option<Self> {
        let mut counts = [0usize; 256];
        for &v in scales {
            counts[v as usize] += 1;
        }
        let mut best_base = 0usize;
        let mut cur: usize = counts[..7].iter().sum();
        let mut best_cov = cur;
        for b in 1..=(256 - 7) {
            cur = cur - counts[b - 1] + counts[b + 6];
            if cur > best_cov {
                best_cov = cur;
                best_base = b;
            }
        }
        let base = best_base as u8;
        let g_per_row = n_blocks.div_ceil(8);
        let mut packed = vec![0u8; rows * g_per_row * 3];
        let mut row_off = Vec::with_capacity(rows + 1);
        let mut esc = Vec::new();
        row_off.push(0u32);
        for r in 0..rows {
            let srow = &scales[r * n_blocks..(r + 1) * n_blocks];
            let prow = &mut packed[r * g_per_row * 3..(r + 1) * g_per_row * 3];
            for g in 0..g_per_row {
                let mut bits24 = 0u32;
                for i in 0..8 {
                    let b = g * 8 + i;
                    let code = if b < n_blocks {
                        let s = srow[b];
                        if s >= base && (s - base) < 7 {
                            (s - base) as u32
                        } else {
                            esc.push(((b as u32) << 8) | (s as u32));
                            7u32
                        }
                    } else {
                        0
                    };
                    bits24 |= code << (i * 3);
                }
                prow[g * 3] = (bits24 & 0xFF) as u8;
                prow[g * 3 + 1] = ((bits24 >> 8) & 0xFF) as u8;
                prow[g * 3 + 2] = ((bits24 >> 16) & 0xFF) as u8;
            }
            row_off.push(esc.len() as u32);
        }
        let esc_nonempty = if esc.is_empty() { vec![0u32] } else { esc };
        Some(Self {
            base_scale: base as u32,
            packed: MtlBuf::from_bytes(&packed)?,
            row_esc_off: MtlBuf::from_u32(&row_off)?,
            esc_blk_val: MtlBuf::from_u32(&esc_nonempty)?,
            raw_len: scales.len(),
            rows,
            n_blocks,
        })
    }

    pub fn byte_len(&self) -> usize {
        self.packed.byte_len() + self.row_esc_off.byte_len() + self.esc_blk_val.byte_len()
    }

    pub fn decode_to(&self, dst: &mut [u8]) {
        let base = self.base_scale as u8;
        let g_per_row = self.n_blocks.div_ceil(8);
        let packed = self.packed.as_bytes();
        let row_off = self.row_esc_off.as_u32();
        let esc = self.esc_blk_val.as_u32();
        for r in 0..self.rows {
            let prow = &packed[r * g_per_row * 3..(r + 1) * g_per_row * 3];
            let orow = &mut dst[r * self.n_blocks..(r + 1) * self.n_blocks];
            let mut ec = row_off[r] as usize;
            for g in 0..g_per_row {
                let bits24 = (prow[g * 3] as u32)
                    | ((prow[g * 3 + 1] as u32) << 8)
                    | ((prow[g * 3 + 2] as u32) << 16);
                for i in 0..8 {
                    let b = g * 8 + i;
                    if b >= self.n_blocks {
                        break;
                    }
                    let code = ((bits24 >> (i * 3)) & 7) as u8;
                    orow[b] = if code < 7 {
                        base + code
                    } else {
                        let v = (esc[ec] & 0xFF) as u8;
                        ec += 1;
                        v
                    };
                }
            }
        }
    }
}

pub(super) enum ScaleData {
    /// Zero-copy UMA Metal buffer holding raw E8M0 scales.
    MetalRaw(MtlBuf),
    /// Single-slab zero-copy offset inside `ExpertBlob.weights` MtlBuf (1 MTLBuffer per expert!).
    InlineMetalOffset { offset: usize, len: usize },
    /// Pezzulli 3-bit register-fused Metal scales.
    Pezzulli3(Pezzulli3Scales),
}

impl ScaleData {
    #[inline]
    pub(super) fn byte_len(&self) -> usize {
        match self {
            Self::MetalRaw(b) => b.byte_len(),
            Self::InlineMetalOffset { len, .. } => *len,
            Self::Pezzulli3(p) => p.byte_len(),
        }
    }
}

/// Decompress `frame` into `dst` using a thread-local zstd decompressor.
pub(super) fn zstd_decompress_into(frame: &[u8], dst: &mut [u8]) -> usize {
    ZSTD_DECOMP.with(|d| d.borrow_mut().decompress_to_buffer(frame, dst).unwrap_or(0))
}
