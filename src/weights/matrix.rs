//! BF16 and MXFP4 matrix storage views plus the tiered token-embedding table.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::RwLock;

use anyhow::{bail, ensure, Context, Result};

use crate::memory;
use crate::metal::MtlBuf;

use super::scales::zstd_decompress_into;
use super::source::WeightSource;

#[derive(Clone, Copy)]
pub struct Bf16MatrixView<'a> {
    pub data: &'a [u8],
    pub rows: usize,
    pub cols: usize,
}

/// BF16 2D matrix backed by owned RAM, zero-copy `mmap`, OR zero-copy UMA `MtlBuf` (`StorageModeShared`)!
pub enum Bf16Backing<'a> {
    Cow(Cow<'a, [u8]>),
    Metal(MtlBuf),
}

pub struct Bf16Matrix<'a> {
    pub backing: Bf16Backing<'a>,
    pub rows: usize,
    pub cols: usize,
}

impl<'a> Bf16Matrix<'a> {
    pub fn from_owned(data: Vec<u8>, rows: usize, cols: usize, to_metal: bool) -> Result<Self> {
        if to_metal {
            let Some(mb) = MtlBuf::from_bytes(&data) else {
                bail!(
                    "failed to allocate Metal weight buffer ({} bytes)",
                    data.len()
                );
            };
            return Ok(Self {
                backing: Bf16Backing::Metal(mb),
                rows,
                cols,
            });
        }
        Ok(Self {
            backing: Bf16Backing::Cow(Cow::Owned(data)),
            rows,
            cols,
        })
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        match &self.backing {
            Bf16Backing::Cow(c) => c.as_ref(),
            Bf16Backing::Metal(b) => b.as_bytes(),
        }
    }

    #[inline]
    pub fn mtl(&self) -> Option<&MtlBuf> {
        match &self.backing {
            Bf16Backing::Metal(b) => Some(b),
            Bf16Backing::Cow(_) => None,
        }
    }

    #[inline]
    pub fn as_view(&self) -> Bf16MatrixView<'_> {
        Bf16MatrixView {
            data: self.bytes(),
            rows: self.rows,
            cols: self.cols,
        }
    }

    #[inline]
    pub fn row_bytes(&self, row: usize) -> &[u8] {
        let stride = self.cols * 2;
        &self.bytes()[row * stride..(row + 1) * stride]
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        self.bytes().len() as u64
    }
}

/// Stage 0 / Exp 11B: `tok_embeddings.weight` storage supporting:
/// - Full raw BF16 (`1.50 GiB`)
/// - Block-ZSTD-3 compressed (`~1.17 GiB`, legacy `--compress-embeddings`)
/// - **Hot-Prefix Tiered (`Exp 11B`)**: Keeps Tekken v15's frequency-ranked top `16,384` rows
///   (`96 MiB`) resident in RAM for O(1) zero-overhead hits (~92–97% of tokens) and streams
///   rare rows `>= 16,384` via 6 KiB `F_NOCACHE` `pread` + bounded 2,048-row (`12 MiB`) rare cache,
///   saving **`1.39 GiB` (~447 extra MXFP4 experts)** with 100% bit-exact `L-Exact` parity!
pub struct EmbeddingTable<'a> {
    raw: Option<Bf16Matrix<'a>>,
    blocks: Vec<Vec<u8>>, // 64 rows per ZSTD-3 block
    rows_per_block: usize,
    tiered: Option<TieredEmbedding<'a>>,
    cols: usize,
    stored_bytes: u64,
}

enum TieredSource<'a> {
    Safetensors {
        store: &'a super::safetensors::SafetensorsStore,
        shard_idx: usize,
        data_start: usize,
    },
    Gguf {
        store: &'a super::gguf::GgufStore,
        tensor_name: String,
    },
}

struct TieredEmbedding<'a> {
    hot_data: Vec<u8>,
    hot_rows: usize,
    source: TieredSource<'a>,
    rare_cache: RwLock<HashMap<usize, Vec<u8>>>,
    rare_cap: usize,
}

thread_local! {
    static EMB_DEC_SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

impl<'a> EmbeddingTable<'a> {
    #[cfg(test)]
    pub(crate) fn from_raw_bf16_for_test(data: Vec<u8>, vocab_size: usize, cols: usize) -> Self {
        let bytes = data.len() as u64;
        Self {
            raw: Some(Bf16Matrix {
                backing: Bf16Backing::Cow(Cow::Owned(data)),
                rows: vocab_size,
                cols,
            }),
            blocks: Vec::new(),
            rows_per_block: 0,
            tiered: None,
            cols,
            stored_bytes: bytes,
        }
    }

    pub const HOT_PREFIX_ROWS: usize = 16_384;
    pub const RARE_CACHE_CAP: usize = 2_048;

    pub fn estimated_tiered_bytes(vocab_size: usize, cols: usize) -> u64 {
        let hot = vocab_size.min(Self::HOT_PREFIX_ROWS);
        let rare = vocab_size.saturating_sub(hot).min(Self::RARE_CACHE_CAP);
        ((hot + rare) * cols * 2) as u64
    }

    pub fn from_store_tiered(
        store: &'a WeightSource,
        name: &str,
        vocab_size: usize,
        cols: usize,
    ) -> Result<Self> {
        let row_bytes = cols * 2;
        let hot_rows = vocab_size.min(Self::HOT_PREFIX_ROWS);
        let hot_bytes = hot_rows * row_bytes;
        let mut hot_data = memory::try_vec(hot_bytes, 0u8, "tiered embedding hot prefix")?;

        let source = match store {
            WeightSource::Safetensors(st) => {
                let meta = st.meta(name)?;
                ensure!(
                    meta.dtype == "BF16",
                    "tensor '{name}' dtype {} != BF16",
                    meta.dtype
                );
                ensure!(
                    meta.shape == [vocab_size, cols],
                    "tensor '{name}' shape {:?} != [{vocab_size}, {cols}]",
                    meta.shape
                );
                ensure!(meta.end - meta.start == vocab_size * row_bytes);
                st.read_range_into(meta.shard_idx, meta.start, &mut hot_data)?;
                TieredSource::Safetensors {
                    store: st,
                    shard_idx: meta.shard_idx,
                    data_start: meta.start,
                }
            }
            WeightSource::Gguf(g) => {
                g.read_prefix_bf16(name, vocab_size, cols, hot_rows, &mut hot_data)?;
                TieredSource::Gguf {
                    store: g.as_ref(),
                    tensor_name: name.to_string(),
                }
            }
        };

        let rare_cap = vocab_size
            .saturating_sub(hot_rows)
            .min(Self::RARE_CACHE_CAP);
        let stored_bytes = ((hot_rows + rare_cap) * row_bytes) as u64;
        Ok(Self {
            raw: None,
            blocks: Vec::new(),
            rows_per_block: 0,
            tiered: Some(TieredEmbedding {
                hot_data,
                hot_rows,
                source,
                rare_cache: RwLock::new(HashMap::with_capacity(rare_cap.min(512))),
                rare_cap,
            }),
            cols,
            stored_bytes,
        })
    }

    pub fn from_bf16(mat: Bf16Matrix<'a>, compress: bool) -> Result<Self> {
        if !compress {
            let sz = mat.byte_len();
            return Ok(Self {
                cols: mat.cols,
                raw: Some(mat),
                blocks: Vec::new(),
                rows_per_block: 0,
                tiered: None,
                stored_bytes: sz,
            });
        }
        use rayon::prelude::*;
        let rows_per_block = 64usize;
        let row_bytes = mat.cols * 2;
        let data = mat.bytes();
        let blocks: Vec<Vec<u8>> = data
            .par_chunks(rows_per_block * row_bytes)
            .map(|ch| -> Result<Vec<u8>> {
                match zstd::bulk::compress(ch, 3) {
                    Ok(c) => Ok(c),
                    Err(_) => {
                        let mut raw =
                            memory::try_vec(ch.len(), 0u8, "compressed embedding fallback")?;
                        raw.copy_from_slice(ch);
                        Ok(raw)
                    }
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let stored_bytes: u64 = blocks.iter().map(|b| b.len() as u64).sum();
        Ok(Self {
            raw: None,
            blocks,
            rows_per_block,
            tiered: None,
            cols: mat.cols,
            stored_bytes,
        })
    }

    pub fn byte_len(&self) -> u64 {
        self.stored_bytes
    }

    /// Decode a single token's BF16 embedding row directly into `out[0..cols]` as F32.
    pub fn lookup_f32(&self, token_id: usize, out: &mut [f32]) -> Result<()> {
        if let Some(ref tiered) = self.tiered {
            let row_bytes = self.cols * 2;
            if token_id < tiered.hot_rows {
                let row = &tiered.hot_data[token_id * row_bytes..(token_id + 1) * row_bytes];
                for d in 0..self.cols {
                    out[d] = crate::kernels::bf16_le_to_f32(row[2 * d], row[2 * d + 1]);
                }
                return Ok(());
            }
            {
                let cache = tiered.rare_cache.read().unwrap();
                if let Some(row) = cache.get(&token_id) {
                    for d in 0..self.cols {
                        out[d] = crate::kernels::bf16_le_to_f32(row[2 * d], row[2 * d + 1]);
                    }
                    return Ok(());
                }
            }
            let mut row = memory::try_vec(row_bytes, 0u8, "rare token embedding row")?;
            match &tiered.source {
                TieredSource::Safetensors {
                    store,
                    shard_idx,
                    data_start,
                } => {
                    let off = data_start + token_id * row_bytes;
                    store
                        .read_range_into(*shard_idx, off, &mut row)
                        .with_context(|| {
                            format!("failed to pread rare tok_embeddings row {token_id}")
                        })?;
                    for d in 0..self.cols {
                        out[d] = crate::kernels::bf16_le_to_f32(row[2 * d], row[2 * d + 1]);
                    }
                }
                TieredSource::Gguf { store, tensor_name } => {
                    store
                        .read_row_f32(tensor_name, token_id, self.cols, out)
                        .with_context(|| {
                            format!("failed to read rare GGUF tok_embeddings row {token_id}")
                        })?;
                    for d in 0..self.cols {
                        let bf = half::bf16::from_f32(out[d]);
                        // Round `out[d]` through BF16 on cache miss so misses and hits (and
                        // full-resident BF16 embeddings) are bit-identical.
                        out[d] = bf.to_f32();
                        let b = bf.to_le_bytes();
                        row[2 * d] = b[0];
                        row[2 * d + 1] = b[1];
                    }
                }
            }
            if tiered.rare_cap > 0 {
                let mut cache = tiered.rare_cache.write().unwrap();
                if cache.len() >= tiered.rare_cap {
                    cache.clear();
                }
                cache.insert(token_id, row);
            }
            return Ok(());
        }
        if let Some(ref mat) = self.raw {
            let row = mat.row_bytes(token_id);
            for d in 0..self.cols {
                out[d] = crate::kernels::bf16_le_to_f32(row[2 * d], row[2 * d + 1]);
            }
            return Ok(());
        }
        let blk_idx = token_id / self.rows_per_block;
        let in_blk = token_id % self.rows_per_block;
        let row_bytes = self.cols * 2;
        let need_len = self.rows_per_block * row_bytes;
        EMB_DEC_SCRATCH.with(|cell| -> Result<()> {
            let mut dec = cell.borrow_mut();
            if dec.len() < need_len {
                let additional = need_len - dec.len();
                dec.try_reserve(additional).map_err(|e| {
                    anyhow::anyhow!("failed to allocate embedding decode scratch: {e}")
                })?;
                dec.resize(need_len, 0);
            }
            let n = zstd_decompress_into(&self.blocks[blk_idx], &mut dec[..need_len]);
            let row = if n >= (in_blk + 1) * row_bytes {
                &dec[in_blk * row_bytes..(in_blk + 1) * row_bytes]
            } else {
                &self.blocks[blk_idx][in_blk * row_bytes..(in_blk + 1) * row_bytes]
            };
            for d in 0..self.cols {
                out[d] = crate::kernels::bf16_le_to_f32(row[2 * d], row[2 * d + 1]);
            }
            Ok(())
        })?;
        Ok(())
    }
}

pub struct Mxfp4Matrix<'a> {
    pub weight: Cow<'a, [u8]>,
    pub scale: Cow<'a, [u8]>,
    pub rows: usize,
    pub cols: usize,
}
