//! Per-sequence inference state, Metal/MTP scratch, and HiState v3 prefix cache.

mod cache;
mod codec;
mod cpu;
mod crypto;
mod metal;
mod serialize;
#[cfg(test)]
mod tests;

pub use cache::{
    auto_disk_quota_bytes, auto_disk_write_budget_24h, HiStatePrefixCache, PrefixCacheDiskConfig,
    PrefixCacheWritePolicy, StorageStats, StorageTelemetry,
};
pub use codec::{blake3_hash, splitzip_f32_compress, splitzip_f32_decompress};
pub use cpu::{DsaLayerState, GdpLayerState, ScratchBuffers};
pub use crypto::{EncryptedPayloadKind, PrefixCacheCipher, PrefixCacheKeySource, SpillCipher};
pub use metal::{
    kv_spill_encryption_enabled, resolve_kv_ram_pages_per_layer, set_kv_spill_encryption,
    total_kv_spill_write_bytes, MetalBatchDecodeScratch, MetalDsaState, MetalGdpSnap,
    MetalGdpState, MetalModelState, MetalMtpScratch, MetalScratch, MetalVerifyScratch,
    SharedMetalDsaPages,
};

use std::sync::Arc;

use anyhow::Result;

use crate::config::MistralParams;
use crate::memory::{self};

use cpu::{clone_gdp_fallible, resize_f32_from_slice};
use metal::{copy_snapshot_dsa_to_metal, fill_cpu_dsa_from_metal, snapshot_dsa_from_metal};

/// Complete mutable per-sequence inference state (CPU + optional zero-copy Metal state).
pub struct ModelState {
    pub pos: usize,
    pub gdp: Vec<GdpLayerState>,
    pub dsa: Vec<DsaLayerState>,
    /// Separate DSA KV cache for native MTP-3 head (Stage 6).
    pub mtp_dsa: DsaLayerState,
    pub scratch: ScratchBuffers,
    pub metal: Option<MetalModelState>,
}

/// Compact serializable snapshot for Stage 2 HiState Exact Hybrid Prefix Cache & Stage 6 rollback.
#[derive(Clone)]
pub struct StateSnapshot {
    pub pos: usize,
    pub gdp: Vec<GdpLayerState>,
    pub dsa: Vec<DsaLayerState>,
    pub mtp_dsa: DsaLayerState,
    pub last_hidden_pre_norm: Vec<f32>,
}

/// Zero-copy Copy-on-Write (CoW) shared prefix state for concurrent Metal sessions.
///
/// Full `256`-token DSA and MTP-DSA prefix pages live once in immutable `Arc<SharedMetalDsaPages>`
/// GPU slabs shared directly via each session's `ik_page_table` / `kv_page_table`. Only the small
/// O(1) GDP recurrent state and the `< 256`-token partial tail are copied per restoring session.
pub struct SharedPrefixMetalKv {
    pub pos: usize,
    pub gdp: Vec<GdpLayerState>,
    pub dsa_pages: Vec<Option<Arc<SharedMetalDsaPages>>>,
    pub dsa_tail: Vec<DsaLayerState>,
    pub mtp_dsa_pages: Option<Arc<SharedMetalDsaPages>>,
    pub mtp_dsa_tail: DsaLayerState,
    pub last_hidden_pre_norm: Vec<f32>,
}

impl SharedPrefixMetalKv {
    /// Bytes held on CPU (GDP recurrent states + `< 256`-token partial KV tails + hidden vector).
    pub fn cpu_bytes(&self) -> usize {
        let gdp_b: usize = self.gdp.iter().map(|g| g.memory_bytes()).sum();
        let tail_b: usize = self.dsa_tail.iter().map(|d| d.memory_bytes()).sum();
        gdp_b + tail_b + self.mtp_dsa_tail.memory_bytes() + self.last_hidden_pre_norm.len() * 4
    }

    /// Bytes held once in immutable GPU slabs (shared across all concurrent sessions).
    pub fn gpu_pages_bytes(&self) -> usize {
        let dsa_b: usize = self
            .dsa_pages
            .iter()
            .filter_map(|p| p.as_ref().map(|s| s.total_bytes()))
            .sum();
        let mtp_b = self.mtp_dsa_pages.as_ref().map_or(0, |s| s.total_bytes());
        dsa_b + mtp_b
    }

    /// Logical total size (CPU metadata/tails + shared GPU pages) for RAM-LRU budget checks.
    pub fn approx_total_bytes(&self) -> usize {
        self.cpu_bytes().saturating_add(self.gpu_pages_bytes())
    }

    /// Reconstruct a full serializable `StateSnapshot` on demand (used only when flushing a reused
    /// CoW prefix entry to SSD under `WriteBack` / `WriteThrough`).
    pub fn to_state_snapshot(&self) -> Result<StateSnapshot> {
        let merge_layer = |shared: Option<&Arc<SharedMetalDsaPages>>,
                           tail: &DsaLayerState|
         -> Result<DsaLayerState> {
            let full_toks = shared.map_or(0, |s| s.n_pages * MetalDsaState::PAGE_TOKENS);
            let total_toks = full_toks + tail.len;
            let hd = tail.head_dim;
            let id = tail.idx_head_dim;
            let mut k = memory::try_vec(total_toks * hd, 0.0f32, "CoW snapshot K")?;
            let mut v = memory::try_vec(total_toks * hd, 0.0f32, "CoW snapshot V")?;
            let mut ik = memory::try_vec(total_toks * id, 0.0f32, "CoW snapshot idx K")?;
            if let Some(sh) = shared {
                for pg in 0..sh.n_pages {
                    let dst_tok = pg * MetalDsaState::PAGE_TOKENS;
                    let k_base = pg * MetalDsaState::KV_FLOATS_PER_PAGE;
                    let kdata =
                        &sh.kv_slab.as_f32()[k_base..k_base + MetalDsaState::KV_FLOATS_PER_PAGE];
                    k[dst_tok * hd..(dst_tok + MetalDsaState::PAGE_TOKENS) * hd]
                        .copy_from_slice(&kdata[..MetalDsaState::K_FLOATS_PER_PAGE]);
                    v[dst_tok * hd..(dst_tok + MetalDsaState::PAGE_TOKENS) * hd].copy_from_slice(
                        &kdata[MetalDsaState::V_FLOAT_OFF
                            ..MetalDsaState::V_FLOAT_OFF + MetalDsaState::V_FLOATS_PER_PAGE],
                    );
                    let i_base = pg * MetalDsaState::IK_FLOATS_PER_PAGE;
                    let idata =
                        &sh.ik_slab.as_f32()[i_base..i_base + MetalDsaState::IK_FLOATS_PER_PAGE];
                    ik[dst_tok * id..(dst_tok + MetalDsaState::PAGE_TOKENS) * id]
                        .copy_from_slice(idata);
                }
            }
            if tail.len > 0 {
                k[full_toks * hd..total_toks * hd].copy_from_slice(&tail.k_cache[..tail.len * hd]);
                v[full_toks * hd..total_toks * hd].copy_from_slice(&tail.v_cache[..tail.len * hd]);
                ik[full_toks * id..total_toks * id]
                    .copy_from_slice(&tail.idx_k_cache[..tail.len * id]);
            }
            Ok(DsaLayerState {
                len: total_toks,
                head_dim: hd,
                idx_head_dim: id,
                k_cache: k,
                v_cache: v,
                idx_k_cache: ik,
                charged_bytes: 0,
            })
        };

        let mut dsa = memory::try_vec_with_capacity(self.dsa_tail.len(), "CoW snapshot DSA")?;
        for (sh, tail) in self.dsa_pages.iter().zip(self.dsa_tail.iter()) {
            dsa.push(merge_layer(sh.as_ref(), tail)?);
        }
        let mtp_dsa = merge_layer(self.mtp_dsa_pages.as_ref(), &self.mtp_dsa_tail)?;
        let gdp = self
            .gdp
            .iter()
            .map(clone_gdp_fallible)
            .collect::<Result<Vec<_>>>()?;
        let mut last_hidden_pre_norm = memory::try_vec(
            self.last_hidden_pre_norm.len(),
            0.0f32,
            "CoW snapshot hidden",
        )?;
        last_hidden_pre_norm.copy_from_slice(&self.last_hidden_pre_norm);
        Ok(StateSnapshot {
            pos: self.pos,
            gdp,
            dsa,
            mtp_dsa,
            last_hidden_pre_norm,
        })
    }
}

impl ModelState {
    pub fn new(
        p: &MistralParams,
        n_gdp: usize,
        n_dsa: usize,
        reserve_tokens: usize,
        use_metal: bool,
    ) -> Result<Self> {
        Self::new_with_kv_cap(p, n_gdp, n_dsa, reserve_tokens, use_metal, None)
    }

    pub fn new_with_kv_cap(
        p: &MistralParams,
        n_gdp: usize,
        n_dsa: usize,
        reserve_tokens: usize,
        use_metal: bool,
        max_kv_pages_override: Option<usize>,
    ) -> Result<Self> {
        let metal = if use_metal {
            Some(MetalModelState::new_with_kv_cap(
                p,
                n_gdp,
                n_dsa,
                reserve_tokens,
                max_kv_pages_override,
            )?)
        } else {
            None
        };
        let cpu_reserve = if metal.is_some() { 0 } else { reserve_tokens };
        Ok(Self {
            pos: 0,
            // Experiment 14: On Metal, keep CPU GDP buffers empty (saves 30.2 MiB) and
            // lazily materialize only during `sync_metal_to_cpu()` / `snapshot()`.
            gdp: (0..n_gdp)
                .map(|_| {
                    if metal.is_some() {
                        Ok(GdpLayerState::new_empty(p))
                    } else {
                        GdpLayerState::new(p)
                    }
                })
                .collect::<Result<Vec<_>>>()?,
            dsa: (0..n_dsa)
                .map(|_| DsaLayerState::new(p, cpu_reserve))
                .collect::<Result<Vec<_>>>()?,
            mtp_dsa: DsaLayerState::new(p, cpu_reserve.min(512))?,
            scratch: ScratchBuffers::new(p)?,
            metal,
        })
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for g in &mut self.gdp {
            g.reset();
        }
        for d in &mut self.dsa {
            d.reset();
        }
        self.mtp_dsa.reset();
        if let Some(ref mut m) = self.metal {
            m.reset();
        }
    }

    /// Sync CPU GDP/DSA state into Metal zero-copy buffers and release duplicate CPU KV RAM!
    pub fn sync_cpu_to_metal(&mut self) -> Result<()> {
        if let Some(ref mut m) = self.metal {
            for (cg, mg) in self.gdp.iter_mut().zip(m.gdp.iter_mut()) {
                mg.q_head = cg.q_head as u32;
                mg.k_head = cg.k_head as u32;
                mg.v_head = cg.v_head as u32;
                if !cg.q_conv.is_empty() {
                    mg.q_conv.as_f32_mut().copy_from_slice(&cg.q_conv);
                    mg.k_conv.as_f32_mut().copy_from_slice(&cg.k_conv);
                    mg.v_conv.as_f32_mut().copy_from_slice(&cg.v_conv);
                    mg.ssm.as_f32_mut().copy_from_slice(&cg.ssm);
                }
                // Free duplicate CPU GDP memory immediately after syncing to UMA Metal!
                cg.release_buffers();
            }
            for (cd, md) in self.dsa.iter_mut().zip(m.dsa.iter_mut()) {
                md.ensure_cap(cd.len.max(1))?;
                md.len = cd.len;
                if cd.len > 0 {
                    md.copy_range_from_cpu(0, cd.len, &cd.k_cache, &cd.v_cache, &cd.idx_k_cache)?;
                }
                // Single-copy UMA KV: free duplicate CPU KV memory immediately!
                cd.release_buffers();
            }
            // Sync mtp_dsa too!
            let cd = &mut self.mtp_dsa;
            let md = &mut m.mtp_dsa;
            md.ensure_cap(cd.len.max(1))?;
            md.len = cd.len;
            if cd.len > 0 {
                md.copy_range_from_cpu(0, cd.len, &cd.k_cache, &cd.v_cache, &cd.idx_k_cache)?;
            }
            cd.release_buffers();
        }
        Ok(())
    }

    /// Sync Metal GPU state back to CPU (e.g., before saving a HiState prefix checkpoint).
    pub fn sync_metal_to_cpu(&mut self) -> Result<()> {
        if let Some(ref m) = self.metal {
            for (cg, mg) in self.gdp.iter_mut().zip(m.gdp.iter()) {
                cg.q_head = mg.q_head as usize;
                cg.k_head = mg.k_head as usize;
                cg.v_head = mg.v_head as usize;
                resize_f32_from_slice(&mut cg.q_conv, mg.q_conv.as_f32(), "CPU GDP q_conv")?;
                resize_f32_from_slice(&mut cg.k_conv, mg.k_conv.as_f32(), "CPU GDP k_conv")?;
                resize_f32_from_slice(&mut cg.v_conv, mg.v_conv.as_f32(), "CPU GDP v_conv")?;
                resize_f32_from_slice(&mut cg.ssm, mg.ssm.as_f32(), "CPU GDP ssm")?;
                cg.charge_existing_buffers("CPU GDP sync")?;
            }
            for (cd, md) in self.dsa.iter_mut().zip(m.dsa.iter()) {
                fill_cpu_dsa_from_metal(cd, md)?;
            }
            // Sync mtp_dsa back to CPU too!
            fill_cpu_dsa_from_metal(&mut self.mtp_dsa, &m.mtp_dsa)?;
        }
        Ok(())
    }

    /// Upper-bound bytes needed to materialize a full `StateSnapshot` copy.
    pub fn estimated_snapshot_bytes(&self) -> u64 {
        let mut est = (self.scratch.last_hidden_pre_norm.len().saturating_mul(4)) as u64;
        if let Some(ref m) = self.metal {
            for mg in &m.gdp {
                est = est.saturating_add(
                    (mg.q_conv.byte_len()
                        + mg.k_conv.byte_len()
                        + mg.v_conv.byte_len()
                        + mg.ssm.byte_len()) as u64,
                );
            }
            for md in &m.dsa {
                let raw = (md.len.saturating_mul(2 * md.head_dim + md.idx_dim)) as u64 * 4;
                est = est.saturating_add(raw);
            }
            let raw = (m
                .mtp_dsa
                .len
                .saturating_mul(2 * m.mtp_dsa.head_dim + m.mtp_dsa.idx_dim))
                as u64
                * 4;
            est = est.saturating_add(raw);
        } else {
            for g in &self.gdp {
                est = est.saturating_add(g.memory_bytes() as u64);
            }
            for d in &self.dsa {
                est = est.saturating_add(d.memory_bytes() as u64);
            }
            est = est.saturating_add(self.mtp_dsa.memory_bytes() as u64);
        }
        est
    }

    pub fn snapshot(&mut self) -> Result<StateSnapshot> {
        if let Some(ref m) = self.metal {
            // Build the snapshot directly from paged Metal state under a transient reservation,
            // avoiding a full CPU copy plus a second clone (triple KV peak on long contexts).
            let est = self.estimated_snapshot_bytes();
            let _transient = memory::reserve_transient(est, "state snapshot")?;

            let mut gdp = memory::try_vec_with_capacity(m.gdp.len(), "snapshot GDP layers")?;
            for (gi, mg) in m.gdp.iter().enumerate() {
                let conv_len = self.gdp.get(gi).map(|g| g.conv_len).unwrap_or(0);
                let qc = mg.q_conv.as_f32();
                let kc = mg.k_conv.as_f32();
                let vc = mg.v_conv.as_f32();
                let sm = mg.ssm.as_f32();
                let mut q_conv = memory::try_vec(qc.len(), 0.0f32, "snapshot GDP q_conv")?;
                q_conv.copy_from_slice(qc);
                let mut k_conv = memory::try_vec(kc.len(), 0.0f32, "snapshot GDP k_conv")?;
                k_conv.copy_from_slice(kc);
                let mut v_conv = memory::try_vec(vc.len(), 0.0f32, "snapshot GDP v_conv")?;
                v_conv.copy_from_slice(vc);
                let mut ssm = memory::try_vec(sm.len(), 0.0f32, "snapshot GDP ssm")?;
                ssm.copy_from_slice(sm);
                gdp.push(GdpLayerState {
                    conv_len,
                    q_head: mg.q_head as usize,
                    k_head: mg.k_head as usize,
                    v_head: mg.v_head as usize,
                    q_conv,
                    k_conv,
                    v_conv,
                    ssm,
                    charged_bytes: 0,
                });
            }
            let mut dsa = memory::try_vec_with_capacity(m.dsa.len(), "snapshot DSA layers")?;
            for md in &m.dsa {
                dsa.push(snapshot_dsa_from_metal(md)?);
            }
            let mtp_dsa = snapshot_dsa_from_metal(&m.mtp_dsa)?;
            let mut last_hidden_pre_norm = memory::try_vec(
                self.scratch.last_hidden_pre_norm.len(),
                0.0f32,
                "snapshot hidden pre-norm",
            )?;
            last_hidden_pre_norm.copy_from_slice(&self.scratch.last_hidden_pre_norm);
            return Ok(StateSnapshot {
                pos: self.pos,
                gdp,
                dsa,
                mtp_dsa,
                last_hidden_pre_norm,
            });
        }

        let est = self.estimated_snapshot_bytes();
        let _transient = memory::reserve_transient(est, "state snapshot")?;
        let gdp = self
            .gdp
            .iter()
            .map(clone_gdp_fallible)
            .collect::<Result<Vec<_>>>()?;
        let dsa = self
            .dsa
            .iter()
            .map(DsaLayerState::clone_fallible_uncharged)
            .collect::<Result<Vec<_>>>()?;
        let mtp_dsa = self.mtp_dsa.clone_fallible_uncharged()?;
        let mut last_hidden_pre_norm = memory::try_vec(
            self.scratch.last_hidden_pre_norm.len(),
            0.0f32,
            "snapshot hidden pre-norm",
        )?;
        last_hidden_pre_norm.copy_from_slice(&self.scratch.last_hidden_pre_norm);
        Ok(StateSnapshot {
            pos: self.pos,
            gdp,
            dsa,
            mtp_dsa,
            last_hidden_pre_norm,
        })
    }

    pub fn restore(&mut self, snap: &StateSnapshot) -> Result<()> {
        self.pos = snap.pos;
        if let Some(ref mut m) = self.metal {
            anyhow::ensure!(
                m.gdp.len() == snap.gdp.len()
                    && m.dsa.len() == snap.dsa.len()
                    && self.scratch.last_hidden_pre_norm.len() == snap.last_hidden_pre_norm.len(),
                "snapshot shape does not match model state"
            );
            for (gi, (mg, sg)) in m.gdp.iter_mut().zip(snap.gdp.iter()).enumerate() {
                let sizes = (
                    mg.q_conv.byte_len() / 4,
                    mg.k_conv.byte_len() / 4,
                    mg.v_conv.byte_len() / 4,
                    mg.ssm.byte_len() / 4,
                );
                anyhow::ensure!(
                    sg.q_conv.len() == sizes.0
                        && sg.k_conv.len() == sizes.1
                        && sg.v_conv.len() == sizes.2
                        && sg.ssm.len() == sizes.3,
                    "GDP snapshot shape mismatch at layer {gi}"
                );
                mg.q_head = sg.q_head as u32;
                mg.k_head = sg.k_head as u32;
                mg.v_head = sg.v_head as u32;
                mg.q_conv.as_f32_mut().copy_from_slice(&sg.q_conv);
                mg.k_conv.as_f32_mut().copy_from_slice(&sg.k_conv);
                mg.v_conv.as_f32_mut().copy_from_slice(&sg.v_conv);
                mg.ssm.as_f32_mut().copy_from_slice(&sg.ssm);
            }
            for (md, sd) in m.dsa.iter_mut().zip(snap.dsa.iter()) {
                copy_snapshot_dsa_to_metal(md, sd)?;
            }
            copy_snapshot_dsa_to_metal(&mut m.mtp_dsa, &snap.mtp_dsa)?;

            // Keep metadata mirrored on CPU state, with duplicate CPU buffers released.
            for (cg, sg) in self.gdp.iter_mut().zip(snap.gdp.iter()) {
                cg.q_head = sg.q_head;
                cg.k_head = sg.k_head;
                cg.v_head = sg.v_head;
                cg.release_buffers();
            }
            for (cd, sd) in self.dsa.iter_mut().zip(snap.dsa.iter()) {
                cd.len = sd.len;
                cd.release_buffers();
            }
            self.mtp_dsa.len = snap.mtp_dsa.len;
            self.mtp_dsa.release_buffers();
            self.scratch
                .last_hidden_pre_norm
                .copy_from_slice(&snap.last_hidden_pre_norm);
            return Ok(());
        }

        // CPU path: release old buffers first to avoid double-peak, then clone fallibly.
        for g in &mut self.gdp {
            g.release_buffers();
        }
        for d in &mut self.dsa {
            d.release_buffers();
        }
        self.mtp_dsa.release_buffers();
        let mut gdp = memory::try_vec_with_capacity(snap.gdp.len(), "CPU GDP restore layers")?;
        for g in &snap.gdp {
            let mut c = clone_gdp_fallible(g)?;
            c.charge_existing_buffers("CPU GDP restore")?;
            gdp.push(c);
        }
        let mut dsa = memory::try_vec_with_capacity(snap.dsa.len(), "CPU KV restore layers")?;
        for d in &snap.dsa {
            let mut c = d.clone_fallible_uncharged()?;
            c.charge_existing_buffers("CPU KV restore")?;
            dsa.push(c);
        }
        let mut mtp_dsa = snap.mtp_dsa.clone_fallible_uncharged()?;
        mtp_dsa.charge_existing_buffers("CPU KV restore")?;
        let mut last_hidden_pre_norm = memory::try_vec(
            snap.last_hidden_pre_norm.len(),
            0.0f32,
            "restore hidden pre-norm",
        )?;
        last_hidden_pre_norm.copy_from_slice(&snap.last_hidden_pre_norm);
        self.gdp = gdp;
        self.dsa = dsa;
        self.mtp_dsa = mtp_dsa;
        self.scratch.last_hidden_pre_norm = last_hidden_pre_norm;
        Ok(())
    }

    /// Capture an immutable zero-copy CoW prefix snapshot directly from Metal GPU state when at
    /// least one full `256`-token page is present (`None` on CPU or `< 256`-token prefixes).
    pub fn snapshot_cow(&self) -> Result<Option<Arc<SharedPrefixMetalKv>>> {
        let Some(ref m) = self.metal else {
            return Ok(None);
        };
        let has_full = m.dsa.iter().any(|d| d.len >= MetalDsaState::PAGE_TOKENS)
            || m.mtp_dsa.len >= MetalDsaState::PAGE_TOKENS;
        if !has_full {
            return Ok(None);
        }
        let gdp = self.snapshot_gdp_only()?;
        let copy_tail = |md: &MetalDsaState| -> Result<DsaLayerState> {
            let full_toks = (md.len / MetalDsaState::PAGE_TOKENS) * MetalDsaState::PAGE_TOKENS;
            let tail_len = md.len - full_toks;
            let mut k = memory::try_vec(tail_len * md.head_dim, 0.0f32, "CoW tail K")?;
            let mut v = memory::try_vec(tail_len * md.head_dim, 0.0f32, "CoW tail V")?;
            let mut ik = memory::try_vec(tail_len * md.idx_dim, 0.0f32, "CoW tail idx K")?;
            if tail_len > 0 {
                md.copy_range_to_cpu(full_toks, tail_len, &mut k, &mut v, &mut ik);
            }
            Ok(DsaLayerState {
                len: tail_len,
                head_dim: md.head_dim,
                idx_head_dim: md.idx_dim,
                k_cache: k,
                v_cache: v,
                idx_k_cache: ik,
                charged_bytes: 0,
            })
        };

        let mut dsa_pages = memory::try_vec_with_capacity(m.dsa.len(), "CoW dsa pages")?;
        let mut dsa_tail = memory::try_vec_with_capacity(m.dsa.len(), "CoW dsa tails")?;
        for md in &m.dsa {
            dsa_pages.push(md.export_shared_full_pages()?);
            dsa_tail.push(copy_tail(md)?);
        }
        let mtp_dsa_pages = m.mtp_dsa.export_shared_full_pages()?;
        let mtp_dsa_tail = copy_tail(&m.mtp_dsa)?;
        let mut last_hidden_pre_norm = memory::try_vec(
            self.scratch.last_hidden_pre_norm.len(),
            0.0f32,
            "CoW hidden pre-norm",
        )?;
        last_hidden_pre_norm.copy_from_slice(&self.scratch.last_hidden_pre_norm);

        Ok(Some(Arc::new(SharedPrefixMetalKv {
            pos: self.pos,
            gdp,
            dsa_pages,
            dsa_tail,
            mtp_dsa_pages,
            mtp_dsa_tail,
            last_hidden_pre_norm,
        })))
    }

    /// Restore a `ModelState` zero-copy from a `SharedPrefixMetalKv`: attaches immutable full
    /// `256`-token GPU pages directly into each DSA layer's page table (zero KV memcpy, zero
    /// duplicate KV RAM) and copies only the O(1) GDP state + `< 256`-token partial tail.
    pub fn restore_cow(&mut self, cow: &SharedPrefixMetalKv) -> Result<()> {
        let Some(ref mut m) = self.metal else {
            let snap = cow.to_state_snapshot()?;
            return self.restore(&snap);
        };
        anyhow::ensure!(
            m.gdp.len() == cow.gdp.len()
                && m.dsa.len() == cow.dsa_pages.len()
                && m.dsa.len() == cow.dsa_tail.len()
                && self.scratch.last_hidden_pre_norm.len() == cow.last_hidden_pre_norm.len(),
            "CoW prefix shape does not match model state"
        );
        self.pos = cow.pos;
        for (mg, sg) in m.gdp.iter_mut().zip(cow.gdp.iter()) {
            mg.q_head = sg.q_head as u32;
            mg.k_head = sg.k_head as u32;
            mg.v_head = sg.v_head as u32;
            mg.q_conv.as_f32_mut().copy_from_slice(&sg.q_conv);
            mg.k_conv.as_f32_mut().copy_from_slice(&sg.k_conv);
            mg.v_conv.as_f32_mut().copy_from_slice(&sg.v_conv);
            mg.ssm.as_f32_mut().copy_from_slice(&sg.ssm);
        }

        let attach_layer = |md: &mut MetalDsaState,
                            pages: Option<&Arc<SharedMetalDsaPages>>,
                            tail: &DsaLayerState|
         -> Result<()> {
            if let Some(sh) = pages {
                md.attach_shared_prefix(Arc::clone(sh))?;
            } else {
                md.reset();
            }
            let base = md.len;
            if tail.len > 0 {
                md.copy_range_from_cpu(
                    base,
                    tail.len,
                    &tail.k_cache[..tail.len * tail.head_dim],
                    &tail.v_cache[..tail.len * tail.head_dim],
                    &tail.idx_k_cache[..tail.len * tail.idx_head_dim],
                )?;
                md.len = base + tail.len;
            }
            Ok(())
        };

        for ((md, pages), tail) in m
            .dsa
            .iter_mut()
            .zip(cow.dsa_pages.iter())
            .zip(cow.dsa_tail.iter())
        {
            attach_layer(md, pages.as_ref(), tail)?;
        }
        attach_layer(
            &mut m.mtp_dsa,
            cow.mtp_dsa_pages.as_ref(),
            &cow.mtp_dsa_tail,
        )?;

        for (cg, sg) in self.gdp.iter_mut().zip(cow.gdp.iter()) {
            cg.q_head = sg.q_head;
            cg.k_head = sg.k_head;
            cg.v_head = sg.v_head;
            cg.release_buffers();
        }
        for (cd, md) in self.dsa.iter_mut().zip(m.dsa.iter()) {
            cd.len = md.len;
            cd.release_buffers();
        }
        self.mtp_dsa.len = m.mtp_dsa.len;
        self.mtp_dsa.release_buffers();
        self.scratch
            .last_hidden_pre_norm
            .copy_from_slice(&cow.last_hidden_pre_norm);
        Ok(())
    }

    /// Re-bind this leader session's full `256`-token KV pages onto `cow`'s immutable GPU slabs,
    /// releasing duplicate private slabs so leader and concurrent followers share the exact same
    /// physical pages zero-copy.
    pub fn attach_cow_kv(&mut self, cow: &SharedPrefixMetalKv) -> Result<()> {
        if self.metal.is_none() {
            return Ok(());
        }
        self.restore_cow(cow)
    }

    /// Bytes of immutable prefix KV currently shared zero-copy (CoW) by this session.
    pub fn cow_shared_kv_bytes(&self) -> usize {
        let Some(ref m) = self.metal else {
            return 0;
        };
        let dsa_b: usize = m.dsa.iter().map(|d| d.shared_cow_bytes()).sum();
        dsa_b + m.mtp_dsa.shared_cow_bytes()
    }

    pub fn dsa_lens(&self) -> Vec<usize> {
        if let Some(ref m) = self.metal {
            m.dsa.iter().map(|d| d.len).collect()
        } else {
            self.dsa.iter().map(|d| d.len).collect()
        }
    }

    pub fn mtp_dsa_len(&self) -> usize {
        if let Some(ref m) = self.metal {
            m.mtp_dsa.len
        } else {
            self.mtp_dsa.len
        }
    }

    pub fn truncate_mtp_dsa(&mut self, new_len: usize) {
        if let Some(ref mut m) = self.metal {
            if new_len < m.mtp_dsa.len {
                m.mtp_dsa.len = new_len;
            }
        }
        self.mtp_dsa.truncate(new_len);
    }

    /// Zero-alloc GPU-only rollback of all 32 GDP layers from `gdp_snaps[snap_idx]` (~0.15 ms!).
    #[cfg(target_os = "macos")]
    pub fn restore_gdp_from_metal_snap(&mut self, snap_idx: usize) -> bool {
        let Some(ref mut m) = self.metal else {
            return false;
        };
        let Some(ref snaps) = m.gdp_snaps else {
            return false;
        };
        if snap_idx >= MetalGdpSnap::MAX_SNAPS {
            return false;
        }
        unsafe {
            crate::metal::mist_mtl_begin_batch();
            for (mg, snap) in m.gdp.iter_mut().zip(snaps.iter()) {
                mg.q_head = 0;
                mg.k_head = 0;
                mg.v_head = 0;
                crate::metal::mist_mtl_enc_copy_f32(
                    snap.q_conv.raw(),
                    snap_idx * snap.q_conv_len * 4,
                    mg.q_conv.raw(),
                    0,
                    snap.q_conv_len as u32,
                );
                crate::metal::mist_mtl_enc_copy_f32(
                    snap.k_conv.raw(),
                    snap_idx * snap.k_conv_len * 4,
                    mg.k_conv.raw(),
                    0,
                    snap.k_conv_len as u32,
                );
                crate::metal::mist_mtl_enc_copy_f32(
                    snap.v_conv.raw(),
                    snap_idx * snap.v_conv_len * 4,
                    mg.v_conv.raw(),
                    0,
                    snap.v_conv_len as u32,
                );
                crate::metal::mist_mtl_enc_copy_f32(
                    snap.ssm.raw(),
                    snap_idx * snap.ssm_len * 4,
                    mg.ssm.raw(),
                    0,
                    snap.ssm_len as u32,
                );
            }
            crate::metal::mist_mtl_commit_and_wait();
        }
        true
    }

    pub fn truncate_dsa(&mut self, lens: &[usize]) {
        if let Some(ref mut m) = self.metal {
            for (md, &l) in m.dsa.iter_mut().zip(lens.iter()) {
                if l < md.len {
                    md.len = l;
                }
            }
        }
        for (cd, &l) in self.dsa.iter_mut().zip(lens.iter()) {
            cd.truncate(l);
        }
    }

    pub fn restore_gdp_only(&mut self, gdp_snaps: &[GdpLayerState]) {
        for (gidx, gstate) in self.gdp.iter_mut().enumerate() {
            *gstate = gdp_snaps[gidx].clone();
        }
        if let Some(ref mut m) = self.metal {
            for (cg, mg) in self.gdp.iter_mut().zip(m.gdp.iter_mut()) {
                mg.q_head = cg.q_head as u32;
                mg.k_head = cg.k_head as u32;
                mg.v_head = cg.v_head as u32;
                if !cg.q_conv.is_empty() {
                    mg.q_conv.as_f32_mut().copy_from_slice(&cg.q_conv);
                    mg.k_conv.as_f32_mut().copy_from_slice(&cg.k_conv);
                    mg.v_conv.as_f32_mut().copy_from_slice(&cg.v_conv);
                    mg.ssm.as_f32_mut().copy_from_slice(&cg.ssm);
                }
                // Free duplicate CPU GDP memory immediately after syncing to UMA Metal!
                cg.release_buffers();
            }
        }
    }

    /// Snapshot only the O(1) GDP state (conv rings + recurrent SSM matrices) without copying
    /// the DSA KV caches. Used for fast sub-2ms frontier rollback during `mist bench`.
    pub fn snapshot_gdp_only(&self) -> Result<Vec<GdpLayerState>> {
        if let Some(ref m) = self.metal {
            let mut gdp = memory::try_vec_with_capacity(m.gdp.len(), "GDP-only snapshot")?;
            for (gi, mg) in m.gdp.iter().enumerate() {
                let conv_len = self.gdp.get(gi).map(|g| g.conv_len).unwrap_or(0);
                let qc = mg.q_conv.as_f32();
                let kc = mg.k_conv.as_f32();
                let vc = mg.v_conv.as_f32();
                let sm = mg.ssm.as_f32();
                let mut q_conv = memory::try_vec(qc.len(), 0.0f32, "GDP-only q_conv")?;
                q_conv.copy_from_slice(qc);
                let mut k_conv = memory::try_vec(kc.len(), 0.0f32, "GDP-only k_conv")?;
                k_conv.copy_from_slice(kc);
                let mut v_conv = memory::try_vec(vc.len(), 0.0f32, "GDP-only v_conv")?;
                v_conv.copy_from_slice(vc);
                let mut ssm = memory::try_vec(sm.len(), 0.0f32, "GDP-only ssm")?;
                ssm.copy_from_slice(sm);
                gdp.push(GdpLayerState {
                    conv_len,
                    q_head: mg.q_head as usize,
                    k_head: mg.k_head as usize,
                    v_head: mg.v_head as usize,
                    q_conv,
                    k_conv,
                    v_conv,
                    ssm,
                    charged_bytes: 0,
                });
            }
            return Ok(gdp);
        }
        self.gdp
            .iter()
            .map(clone_gdp_fallible)
            .collect::<Result<Vec<_>>>()
    }

    /// Aggregate Tier-2 NVMe KV spill telemetry across all DSA layers and the MTP DSA layer.
    /// Returns `(any_spilled, total_spilled_evictions, total_cold_ssd_read_bytes)`.
    pub fn kv_spill_stats(&self) -> (bool, u64, u64) {
        if let Some(ref m) = self.metal {
            let mut any_spilled = m.mtp_dsa.has_spilled();
            let mut evictions = m.mtp_dsa.spilled_evictions;
            let mut ssd_reads = m.mtp_dsa.cold_ssd_read_bytes;
            for md in &m.dsa {
                any_spilled |= md.has_spilled();
                evictions = evictions.saturating_add(md.spilled_evictions);
                ssd_reads = ssd_reads.saturating_add(md.cold_ssd_read_bytes);
            }
            (any_spilled, evictions, ssd_reads)
        } else {
            (false, 0, 0)
        }
    }

    /// Cumulative bytes spilled from Tier-1 RAM to Tier-2 NVMe KV storage for this state.
    pub fn kv_spill_write_bytes(&self) -> u64 {
        if let Some(ref m) = self.metal {
            let mut total = m.mtp_dsa.spilled_write_bytes;
            for md in &m.dsa {
                total = total.saturating_add(md.spilled_write_bytes);
            }
            total
        } else {
            0
        }
    }

    pub fn state_memory_bytes(&self) -> usize {
        if let Some(ref m) = self.metal {
            let gdp_bytes: usize = m
                .gdp
                .iter()
                .map(|g| {
                    g.q_conv.byte_len()
                        + g.k_conv.byte_len()
                        + g.v_conv.byte_len()
                        + g.ssm.byte_len()
                })
                .sum();
            let dsa_bytes: usize = m.dsa.iter().map(|d| d.memory_bytes()).sum();
            gdp_bytes + dsa_bytes + m.mtp_dsa.memory_bytes() + self.scratch.memory_bytes()
        } else {
            let gdp_bytes: usize = self.gdp.iter().map(|g| g.memory_bytes()).sum();
            let dsa_bytes: usize = self.dsa.iter().map(|d| d.memory_bytes()).sum();
            gdp_bytes + dsa_bytes + self.mtp_dsa.memory_bytes() + self.scratch.memory_bytes()
        }
    }

    /// Estimate additional KV/state bytes to grow this sequence to `final_tokens`.
    /// Used for per-request preflight reservations so impossible long-context growth is denied
    /// cleanly (and reclaimable caches are evicted) before starting prefill/decode.
    pub fn estimate_growth_bytes(&self, final_tokens: usize) -> u64 {
        let final_tokens = final_tokens.max(1);
        let mut extra = 0u64;
        if let Some(ref m) = self.metal {
            for md in &m.dsa {
                extra = extra.saturating_add(md.estimate_growth_bytes(final_tokens));
            }
            extra = extra.saturating_add(m.mtp_dsa.estimate_growth_bytes(final_tokens));
        } else {
            let target_tokens = final_tokens
                .checked_next_power_of_two()
                .unwrap_or(final_tokens)
                .max(64);
            for d in &self.dsa {
                extra = extra.saturating_add(d.estimate_growth_bytes(target_tokens));
            }
            extra = extra.saturating_add(self.mtp_dsa.estimate_growth_bytes(target_tokens));
            let target_scores = final_tokens.saturating_mul(4);
            let current_scores = self.scratch.dsa_scores.capacity().saturating_mul(4);
            extra = extra.saturating_add(target_scores.saturating_sub(current_scores) as u64);
        }
        extra
    }

    /// Dynamically divide the Tier-1 RAM `K+V` page cap across `active_sessions` so concurrent
    /// long-context sessions share a single global `MIST_KV_RAM_BUDGET` instead of multiplying it.
    pub fn set_kv_ram_budget_divisor(&mut self, active_sessions: usize) {
        if let Some(ref mut m) = self.metal {
            let base = resolve_kv_ram_pages_per_layer(m.dsa.len() + 1);
            let cap = if base == usize::MAX {
                usize::MAX
            } else {
                (base / active_sessions.max(1)).max(8)
            };
            for d in &mut m.dsa {
                d.set_max_ram_kv_pages(cap);
            }
            m.mtp_dsa.set_max_ram_kv_pages(cap);
        }
    }

    /// Estimated baseline bytes for allocating one lean concurrent session slot (`256`-tok initial
    /// DSA page + GDP state + minimal scratch) for upfront `MemoryManager` admission control.
    pub fn estimated_concurrent_slot_bytes(p: &MistralParams, n_gdp: usize, n_dsa: usize) -> u64 {
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let conv_len = p.gdp.conv_kernel_size - 1;
        let gdp_one = (conv_len * (h * d + h * r * d + h * r * v) + h * v * d) as u64 * 4;
        let kv_pg_bytes = MetalDsaState::KV_PAGE_BYTES as u64;
        let dsa_init_one = (MetalDsaState::IK_PAGE_BYTES as u64) + kv_pg_bytes + 65536;
        // Include baseline scratch overhead (~6 MiB).
        gdp_one * (n_gdp as u64) + dsa_init_one * ((n_dsa + 1) as u64) + 8 * 1024 * 1024
    }

    pub fn estimated_bytes(
        p: &MistralParams,
        n_gdp: usize,
        n_dsa: usize,
        reserve_tokens: usize,
    ) -> u64 {
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let conv_len = p.gdp.conv_kernel_size - 1;
        let gdp_one = (conv_len * (h * d + h * r * d + h * r * v) + h * v * d) as u64 * 4;
        // VAMP dynamic reserve: only reserve initial working window, not worst-case 128K!
        let init_tok = reserve_tokens.min(512);
        let dsa_one = (init_tok * (2 * p.head_dim + p.dsa.head_dim)) as u64 * 4;
        let scratch_est =
            (p.vocab_size + p.hidden_dim + p.num_streams() * p.dim + 65536) as u64 * 4;
        gdp_one * n_gdp as u64 + dsa_one * n_dsa as u64 + scratch_est
    }
}
