//! Routed-expert blobs, matrix views and the `ExpertStore` abstraction.

use std::borrow::Cow;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::Result;

use crate::metal::MtlBuf;

use super::matrix::Mxfp4Matrix;
use super::scales::ScaleData;

pub struct ExpertBlob {
    pub(super) weights: Option<MtlBuf>,
    pub(super) w1_w_len: usize,
    pub(super) w2_w_len: usize,
    pub(super) w1_scale: RwLock<ScaleData>,
    pub(super) w2_scale: RwLock<ScaleData>,
    pub(super) w1_s_raw_len: usize,
    pub(super) w2_s_raw_len: usize,
    pub(super) stored_bytes_atomic: AtomicU64,
    pub(super) scale_stored_atomic: AtomicU64,
    /// Zero-allocation Metal slab recycler: when the last `Arc<ExpertBlob>` drops (strictly AFTER
    /// any in-flight Metal command buffer completes!), return its MtlBuf to the free-list instead
    /// of tearing down GPU MMU mappings and re-zeroing 3.2 MiB pages!
    pub(super) slab_return: Option<Arc<Mutex<Vec<MtlBuf>>>>,
}

impl Drop for ExpertBlob {
    fn drop(&mut self) {
        if let Some(ref pool) = self.slab_return {
            if crate::memory::global().is_none() {
                if let Some(mb) = self.weights.take() {
                    if let Ok(mut g) = pool.lock() {
                        if g.len() < 64 {
                            g.push(mb);
                        }
                    }
                }
            }
        }
    }
}

impl ExpertBlob {
    #[cfg(test)]
    pub(crate) fn from_raw_mxfp4_for_test(
        w1_w: &[u8],
        w1_s: &[u8],
        w2_w: &[u8],
        w2_s: &[u8],
    ) -> Option<Arc<Self>> {
        let mut combined = Vec::with_capacity(w1_w.len() + w2_w.len() + w1_s.len() + w2_s.len());
        combined.extend_from_slice(w1_w);
        combined.extend_from_slice(w2_w);
        let s1_off = combined.len();
        combined.extend_from_slice(w1_s);
        let s2_off = combined.len();
        combined.extend_from_slice(w2_s);
        let total = combined.len() as u64;
        let mb = MtlBuf::from_bytes(&combined)?;
        Some(Arc::new(Self {
            weights: Some(mb),
            w1_w_len: w1_w.len(),
            w2_w_len: w2_w.len(),
            w1_scale: RwLock::new(ScaleData::InlineMetalOffset {
                offset: s1_off,
                len: w1_s.len(),
            }),
            w2_scale: RwLock::new(ScaleData::InlineMetalOffset {
                offset: s2_off,
                len: w2_s.len(),
            }),
            w1_s_raw_len: w1_s.len(),
            w2_s_raw_len: w2_s.len(),
            stored_bytes_atomic: AtomicU64::new(total),
            scale_stored_atomic: AtomicU64::new((w1_s.len() + w2_s.len()) as u64),
            slab_return: None,
        }))
    }

    #[inline]
    pub fn w1_weight(&self) -> &[u8] {
        &self.weights.as_ref().unwrap().as_bytes()[..self.w1_w_len]
    }
    #[inline]
    pub fn w2_weight(&self) -> &[u8] {
        &self.weights.as_ref().unwrap().as_bytes()[self.w1_w_len..self.w1_w_len + self.w2_w_len]
    }
    #[allow(dead_code)]
    #[inline]
    pub fn weights_mtl(&self) -> Option<&MtlBuf> {
        self.weights.as_ref()
    }
    #[allow(dead_code)]
    #[inline]
    pub fn w1_w_len(&self) -> usize {
        self.w1_w_len
    }
    #[inline]
    pub fn stored_bytes(&self) -> u64 {
        self.stored_bytes_atomic.load(Ordering::Relaxed)
    }
    #[inline]
    pub fn scale_raw_bytes(&self) -> u64 {
        (self.w1_s_raw_len + self.w2_s_raw_len) as u64
    }
    #[inline]
    pub fn scale_stored_bytes(&self) -> u64 {
        self.scale_stored_atomic.load(Ordering::Relaxed)
    }

    /// Return raw Metal buffer pointers `(w_raw, w_off, s_raw, s_off)` for single-launch indirect
    /// `mxfp4_gather_gemv_k` (returns `None` for Pezzulli3 or CPU storage).
    #[cfg(target_os = "macos")]
    #[inline]
    pub fn metal_raw_ptrs(
        &self,
        is_w1: bool,
    ) -> Option<(*mut std::ffi::c_void, u32, *mut std::ffi::c_void, u32)> {
        let w_mtl = self.weights.as_ref()?;
        let w_off = if is_w1 { 0u32 } else { self.w1_w_len as u32 };
        let lock = if is_w1 {
            &self.w1_scale
        } else {
            &self.w2_scale
        };
        let guard = lock.read().unwrap();
        match &*guard {
            ScaleData::InlineMetalOffset { offset, .. } => {
                Some((w_mtl.raw(), w_off, w_mtl.raw(), *offset as u32))
            }
            ScaleData::MetalRaw(s_mtl) => Some((w_mtl.raw(), w_off, s_mtl.raw(), 0u32)),
            ScaleData::Pezzulli3(_) => None,
        }
    }

    /// Return `[w1_w, w1_s, w2_w, w2_s]` 64-bit GPU addresses for zero-CPU-sync indexed gather.
    #[cfg(target_os = "macos")]
    #[inline]
    pub fn metal_full_gpu_addrs(&self) -> Option<[u64; 4]> {
        let w_mtl = self.weights.as_ref()?;
        let base = w_mtl.gpu_addr();
        let g1 = self.w1_scale.read().unwrap();
        let s1 = match &*g1 {
            ScaleData::InlineMetalOffset { offset, .. } => base + *offset as u64,
            ScaleData::MetalRaw(b) => b.gpu_addr(),
            ScaleData::Pezzulli3(_) => return None,
        };
        let g2 = self.w2_scale.read().unwrap();
        let s2 = match &*g2 {
            ScaleData::InlineMetalOffset { offset, .. } => base + *offset as u64,
            ScaleData::MetalRaw(b) => b.gpu_addr(),
            ScaleData::Pezzulli3(_) => return None,
        };
        Some([base, s1, base + self.w1_w_len as u64, s2])
    }

    /// Encode one MXFP4 matvec directly into the active Metal command encoder (zero CPU copy!).
    /// Automatically uses **Pezzulli-3bit register-fused kernel** (+15.9% faster!) or raw Metal kernel!
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_metal_gemv(
        &self,
        is_w1: bool,
        x_buf: &MtlBuf,
        x_off: usize,
        out_buf: &MtlBuf,
        out_off: usize,
        m: u32,
        k: u32,
        relu_limit: f32,
    ) -> bool {
        let Some(w_mtl) = self.weights.as_ref() else {
            return false;
        };
        let w_off = if is_w1 { 0u32 } else { self.w1_w_len as u32 };
        let lock = if is_w1 {
            &self.w1_scale
        } else {
            &self.w2_scale
        };
        let guard = lock.read().unwrap();
        match &*guard {
            ScaleData::Pezzulli3(p) => {
                unsafe {
                    crate::metal::mist_mtl_enc_pezzulli_mxfp4_gemv(
                        w_mtl.raw(),
                        w_off,
                        p.packed.raw(),
                        p.row_esc_off.raw(),
                        p.esc_blk_val.raw(),
                        x_buf.raw(),
                        x_off,
                        out_buf.raw(),
                        out_off,
                        m,
                        k,
                        p.base_scale,
                        relu_limit,
                    );
                }
                true
            }
            ScaleData::MetalRaw(s_mtl) => {
                unsafe {
                    crate::metal::mist_mtl_enc_mxfp4_gemv(
                        w_mtl.raw(),
                        w_off,
                        s_mtl.raw(),
                        0,
                        x_buf.raw(),
                        x_off,
                        out_buf.raw(),
                        out_off,
                        m,
                        k,
                        relu_limit,
                    );
                }
                true
            }
            ScaleData::InlineMetalOffset { offset, .. } => {
                unsafe {
                    crate::metal::mist_mtl_enc_mxfp4_gemv(
                        w_mtl.raw(),
                        w_off,
                        w_mtl.raw(),
                        *offset as u32,
                        x_buf.raw(),
                        x_off,
                        out_buf.raw(),
                        out_off,
                        m,
                        k,
                        relu_limit,
                    );
                }
                true
            }
        }
    }

    /// Encode batched token-grouped MXFP4 GEMM (`out[B, M] = X[B, K] @ W[M, K]^T`) on Metal GPU!
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn encode_metal_gemm_batch(
        &self,
        is_w1: bool,
        x_buf: &MtlBuf,
        x_off: usize,
        out_buf: &MtlBuf,
        out_off: usize,
        m: u32,
        k: u32,
        b: u32,
        relu_limit: f32,
    ) -> bool {
        if b == 1 {
            return self.encode_metal_gemv(is_w1, x_buf, x_off, out_buf, out_off, m, k, relu_limit);
        }
        let Some(w_mtl) = self.weights.as_ref() else {
            return false;
        };
        let w_off = if is_w1 { 0u32 } else { self.w1_w_len as u32 };
        let lock = if is_w1 {
            &self.w1_scale
        } else {
            &self.w2_scale
        };
        let guard = lock.read().unwrap();
        match &*guard {
            ScaleData::Pezzulli3(p) => {
                unsafe {
                    crate::metal::mist_mtl_enc_pezzulli_mxfp4_gemm_batch(
                        w_mtl.raw(),
                        w_off,
                        p.packed.raw(),
                        p.row_esc_off.raw(),
                        p.esc_blk_val.raw(),
                        x_buf.raw(),
                        x_off,
                        out_buf.raw(),
                        out_off,
                        m,
                        k,
                        b,
                        p.base_scale,
                        relu_limit,
                    );
                }
                true
            }
            ScaleData::MetalRaw(s_mtl) => {
                unsafe {
                    crate::metal::mist_mtl_enc_mxfp4_gemm_batch(
                        w_mtl.raw(),
                        w_off,
                        s_mtl.raw(),
                        0,
                        x_buf.raw(),
                        x_off,
                        out_buf.raw(),
                        out_off,
                        m,
                        k,
                        b,
                        relu_limit,
                    );
                }
                true
            }
            ScaleData::InlineMetalOffset { offset, .. } => {
                unsafe {
                    crate::metal::mist_mtl_enc_mxfp4_gemm_batch(
                        w_mtl.raw(),
                        w_off,
                        w_mtl.raw(),
                        *offset as u32,
                        x_buf.raw(),
                        x_off,
                        out_buf.raw(),
                        out_off,
                        m,
                        k,
                        b,
                        relu_limit,
                    );
                }
                true
            }
        }
    }
}

pub(super) enum ExpertBacking<'a> {
    Borrowed {
        w1_w: &'a [u8],
        w1_s: &'a [u8],
        w2_w: &'a [u8],
        w2_s: &'a [u8],
    },
    Owned(Arc<ExpertBlob>),
}

pub struct ExpertWeights<'a> {
    pub(super) backing: ExpertBacking<'a>,
    pub(super) miss_raw_scales: Option<(Vec<u8>, Vec<u8>)>,
    pub(super) latent_dim: usize,
    pub(super) hidden_dim: usize,
}

impl<'a> ExpertWeights<'a> {
    #[inline]
    pub fn blob(&self) -> Option<&Arc<ExpertBlob>> {
        match &self.backing {
            ExpertBacking::Owned(b) => Some(b),
            ExpertBacking::Borrowed { .. } => None,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_blob_for_test(
        blob: Arc<ExpertBlob>,
        latent_dim: usize,
        hidden_dim: usize,
    ) -> Self {
        Self {
            backing: ExpertBacking::Owned(blob),
            miss_raw_scales: None,
            latent_dim,
            hidden_dim,
        }
    }

    #[inline]
    pub fn w1_with_scratch<'b>(&'b self, scale_buf: &'b mut Vec<u8>) -> Mxfp4Matrix<'b> {
        let weight = match &self.backing {
            ExpertBacking::Borrowed { w1_w, .. } => *w1_w,
            ExpertBacking::Owned(blob) => blob.w1_weight(),
        };
        let scale: &'b [u8] = if let Some((ref s1, _)) = self.miss_raw_scales {
            s1.as_slice()
        } else {
            match &self.backing {
                ExpertBacking::Borrowed { w1_s, .. } => w1_s,
                ExpertBacking::Owned(blob) => {
                    let guard = blob.w1_scale.read().unwrap();
                    if scale_buf.len() < blob.w1_s_raw_len {
                        scale_buf.resize(blob.w1_s_raw_len, 0);
                    }
                    match &*guard {
                        ScaleData::MetalRaw(b) => {
                            scale_buf[..blob.w1_s_raw_len].copy_from_slice(b.as_bytes())
                        }
                        ScaleData::InlineMetalOffset { offset, len } => scale_buf[..*len]
                            .copy_from_slice(
                                &blob.weights.as_ref().unwrap().as_bytes()[*offset..*offset + *len],
                            ),
                        ScaleData::Pezzulli3(p) => p.decode_to(&mut scale_buf[..blob.w1_s_raw_len]),
                    }
                    &scale_buf[..blob.w1_s_raw_len]
                }
            }
        };
        Mxfp4Matrix {
            weight: Cow::Borrowed(weight),
            scale: Cow::Borrowed(scale),
            rows: self.hidden_dim,
            cols: self.latent_dim,
        }
    }

    #[inline]
    pub fn w2_with_scratch<'b>(&'b self, scale_buf: &'b mut Vec<u8>) -> Mxfp4Matrix<'b> {
        let weight = match &self.backing {
            ExpertBacking::Borrowed { w2_w, .. } => *w2_w,
            ExpertBacking::Owned(blob) => blob.w2_weight(),
        };
        let scale: &'b [u8] = if let Some((_, ref s2)) = self.miss_raw_scales {
            s2.as_slice()
        } else {
            match &self.backing {
                ExpertBacking::Borrowed { w2_s, .. } => w2_s,
                ExpertBacking::Owned(blob) => {
                    let guard = blob.w2_scale.read().unwrap();
                    if scale_buf.len() < blob.w2_s_raw_len {
                        scale_buf.resize(blob.w2_s_raw_len, 0);
                    }
                    match &*guard {
                        ScaleData::MetalRaw(b) => {
                            scale_buf[..blob.w2_s_raw_len].copy_from_slice(b.as_bytes())
                        }
                        ScaleData::InlineMetalOffset { offset, len } => scale_buf[..*len]
                            .copy_from_slice(
                                &blob.weights.as_ref().unwrap().as_bytes()[*offset..*offset + *len],
                            ),
                        ScaleData::Pezzulli3(p) => p.decode_to(&mut scale_buf[..blob.w2_s_raw_len]),
                    }
                    &scale_buf[..blob.w2_s_raw_len]
                }
            }
        };
        Mxfp4Matrix {
            weight: Cow::Borrowed(weight),
            scale: Cow::Borrowed(scale),
            rows: self.latent_dim,
            cols: self.hidden_dim,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ExpertStoreStats {
    pub fetches: u64,
    pub cache_hits: u64,
    pub ssd_reads: u64,
    pub evictions: u64,
    pub prefetches: u64,
    pub bytes_logical: u64,
    pub bytes_ssd_read: u64,
    pub cached_experts: usize,
    pub resident_bytes: u64,
    pub budget_bytes: u64,
    pub scale_mode: &'static str,
    pub scale_raw_bytes: u64,
    pub scale_stored_bytes: u64,
}

/// Pinned expert blobs and their `[w1_w, w1_s, w2_w, w2_s]` GPU addresses.
#[cfg(target_os = "macos")]
pub type FullLayerGpuSnapshot = (Vec<Arc<ExpertBlob>>, Vec<[u64; 4]>);

pub trait ExpertStore: Sync {
    fn get_expert(&self, moe_idx: usize, expert_id: usize) -> Result<ExpertWeights<'_>>;
    /// Non-blocking exact pre-mixer prefetch hint (Stage 3: hides 100% of 1-6 cold misses/layer!).
    fn prefetch_experts(&self, _moe_idx: usize, _expert_ids: &[usize]) {}
    /// Experiment 13A: Record token-count-weighted prefill hits in one batched lock.
    fn record_prefill_hits(&self, _moe_idx: usize, _hits: &[(usize, usize)]) {}
    /// Experiment 13A: Scan-resistant W-TinyLFU prefill miss streaming.
    fn fetch_prefill_misses_scan_resistant(
        &self,
        _moe_idx: usize,
        _misses: &[(usize, usize)],
    ) -> Result<Vec<Arc<ExpertBlob>>> {
        Ok(Vec::new())
    }
    /// Trim idle recycled slabs in `slab_pool` down to `max_slabs` (frees wired UMA memory after prefill).
    fn trim_slab_pool(&self, _max_slabs: usize) {}
    /// Fast check whether an expert is currently resident in RAM cache.
    fn is_cached(&self, _moe_idx: usize, _expert_id: usize) -> bool {
        true
    }
    /// If ALL experts of layer `moe_idx` are currently cached as single-slab Metal buffers,
    /// return pinned `Arc<ExpertBlob>`s + their `[w1_w, w1_s, w2_w, w2_s]` GPU addresses so
    /// decode can run GPU-side router Top-K + indexed gather with ZERO GPU->CPU sync!
    #[cfg(target_os = "macos")]
    fn snapshot_full_layer_gpu_ptrs(&self, _moe_idx: usize) -> Option<FullLayerGpuSnapshot> {
        None
    }
    fn stats(&self) -> ExpertStoreStats;
    fn reset_stats(&self);
    fn total_expert_bytes(&self) -> u64;
}
