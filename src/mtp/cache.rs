//! MTP expert blob storage, on-demand cache and prefetching.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

use crate::config::MistralParams;
use crate::memory::{self, MemoryAccount};
use crate::metal::MtlBuf;
use crate::weights::{build_mtp_expert_locs, ExpertBlobFile, Mxfp4Loc, SafetensorsStore};

pub(super) enum MtpExpertStorage {
    Cpu(Vec<u8>),
    #[cfg(target_os = "macos")]
    Metal(MtlBuf),
}

impl MtpExpertStorage {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Cpu(v) => v.as_slice(),
            #[cfg(target_os = "macos")]
            Self::Metal(b) => b.as_bytes(),
        }
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn mtl(&self) -> Option<&MtlBuf> {
        match self {
            Self::Metal(b) => Some(b),
            Self::Cpu(_) => None,
        }
    }
}

/// Single-slab zero-copy MTP expert (`w1_w || w2_w || w1_s || w2_s` in 1 `MtlBuf` on Metal!).
pub(super) struct MtpExpertBlob {
    pub(super) slab: MtpExpertStorage,
    pub(super) w1_w_len: usize,
    pub(super) w2_w_len: usize,
    pub(super) s1_off: usize,
    pub(super) s1_len: usize,
    pub(super) s2_off: usize,
    pub(super) s2_len: usize,
}

impl MtpExpertBlob {
    #[inline]
    pub(super) fn byte_len(&self) -> u64 {
        match &self.slab {
            MtpExpertStorage::Cpu(v) => v.len() as u64,
            #[cfg(target_os = "macos")]
            MtpExpertStorage::Metal(b) => b.byte_len() as u64,
        }
    }

    #[inline]
    pub(super) fn w1_w(&self) -> &[u8] {
        &self.slab.as_slice()[..self.w1_w_len]
    }
    #[inline]
    pub(super) fn w2_w(&self) -> &[u8] {
        &self.slab.as_slice()[self.w1_w_len..self.w1_w_len + self.w2_w_len]
    }
    #[inline]
    pub(super) fn w1_s(&self) -> &[u8] {
        &self.slab.as_slice()[self.s1_off..self.s1_off + self.s1_len]
    }
    #[inline]
    pub(super) fn w2_s(&self) -> &[u8] {
        &self.slab.as_slice()[self.s2_off..self.s2_off + self.s2_len]
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub(super) fn metal_raw_ptrs(
        &self,
        is_w1: bool,
    ) -> Option<(*mut std::ffi::c_void, u32, *mut std::ffi::c_void, u32)> {
        let mb = self.slab.mtl()?;
        let (w_off, s_off) = if is_w1 {
            (0u32, self.s1_off as u32)
        } else {
            (self.w1_w_len as u32, self.s2_off as u32)
        };
        Some((mb.raw(), w_off, mb.raw(), s_off))
    }

    #[cfg(target_os = "macos")]
    #[allow(dead_code, clippy::too_many_arguments)]
    pub(super) fn encode_metal_gemv(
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
        let Some(mb) = self.slab.mtl() else {
            return false;
        };
        let (w_off, s_off) = if is_w1 {
            (0u32, self.s1_off as u32)
        } else {
            (self.w1_w_len as u32, self.s2_off as u32)
        };
        unsafe {
            crate::metal::mist_mtl_enc_mxfp4_gemv(
                mb.raw(),
                w_off,
                mb.raw(),
                s_off,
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

struct MtpLruState {
    tick: u64,
    last_seen: Vec<u64>,
    resident: Vec<usize>,
}

pub(super) struct MtpCacheShared {
    pub(super) slots: Vec<RwLock<Option<Arc<MtpExpertBlob>>>>,
    pub(super) resident_bytes: AtomicU64,
    lru: Mutex<MtpLruState>,
    max_slots: usize,
}

pub(super) struct MtpExpertCache {
    pub(super) locs: Vec<(Mxfp4Loc, Mxfp4Loc)>,
    pub(super) blob_file: Option<Arc<ExpertBlobFile>>,
    pub(super) shared: Arc<MtpCacheShared>,
    pub(super) latent_dim: usize,
    pub(super) hidden_dim: usize,
    pub(super) metal_enabled: bool,
    pub(super) io_pool: rayon::ThreadPool,
}

impl Drop for MtpExpertCache {
    fn drop(&mut self) {
        memory::set_current_global(MemoryAccount::MtpExperts, 0);
    }
}

impl MtpExpertCache {
    pub(super) fn new(
        store: &SafetensorsStore,
        p: &MistralParams,
        metal_enabled: bool,
        blob_file: Option<Arc<ExpertBlobFile>>,
    ) -> Result<Self> {
        let locs = build_mtp_expert_locs(
            store,
            p.moe.num_experts,
            p.moe.expert_latent_dim,
            p.moe.expert_hidden_dim,
        )?;
        let exp_bytes = crate::weights::routed_expert_byte_size(
            p.moe.expert_latent_dim,
            p.moe.expert_hidden_dim,
        );
        let max_slots = std::env::var("MIST_MTP_EXPERT_BUDGET")
            .ok()
            .and_then(|s| crate::weights::parse_byte_size(&s).ok())
            .map(|cap| ((cap / exp_bytes.max(1)) as usize).max(p.moe.num_experts_per_tok * 2))
            .unwrap_or(usize::MAX);
        let shared = Arc::new(MtpCacheShared {
            slots: (0..p.moe.num_experts).map(|_| RwLock::new(None)).collect(),
            resident_bytes: AtomicU64::new(0),
            lru: Mutex::new(MtpLruState {
                tick: 1,
                last_seen: vec![0u64; p.moe.num_experts],
                resident: Vec::new(),
            }),
            max_slots,
        });
        if let Some(mgr) = memory::global() {
            let weak = Arc::downgrade(&shared);
            mgr.register_reclaimer(MemoryAccount::MtpExperts, move |want| {
                let Some(sh) = weak.upgrade() else {
                    return 0;
                };
                let mut freed = 0u64;
                let mut evicted_ids = Vec::new();
                for (eid, slot) in sh.slots.iter().enumerate() {
                    if freed >= want {
                        break;
                    }
                    if let Ok(mut g) = slot.write() {
                        if let Some(b) = g.take() {
                            let bytes = b.byte_len();
                            freed = freed.saturating_add(bytes);
                            let mut cur = sh.resident_bytes.load(Ordering::Relaxed);
                            while let Err(actual) = sh.resident_bytes.compare_exchange_weak(
                                cur,
                                cur.saturating_sub(bytes),
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            ) {
                                cur = actual;
                            }
                            evicted_ids.push(eid);
                        }
                    }
                }
                if !evicted_ids.is_empty() {
                    if let Ok(mut lru) = sh.lru.lock() {
                        lru.resident.retain(|id| !evicted_ids.contains(id));
                    }
                }
                freed
            });
        }
        let io_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .thread_name(|i| format!("mist-mtp-io-{i}"))
            .build()?;
        Ok(Self {
            locs,
            blob_file,
            shared,
            latent_dim: p.moe.expert_latent_dim,
            hidden_dim: p.moe.expert_hidden_dim,
            metal_enabled,
            io_pool,
        })
    }

    #[inline]
    pub(super) fn is_cached(&self, eid: usize) -> bool {
        self.shared.slots[eid].read().unwrap().is_some()
    }

    pub(super) fn blob_bytes(&self, eid: usize) -> u64 {
        let (l1, l2) = &self.locs[eid];
        ((l1.w_end - l1.w_start)
            + (l2.w_end - l2.w_start)
            + (l1.s_end - l1.s_start)
            + (l2.s_end - l2.s_start)) as u64
    }

    pub(super) fn read_blob(
        &self,
        store: &SafetensorsStore,
        eid: usize,
    ) -> Result<Arc<MtpExpertBlob>> {
        let (l1, l2) = &self.locs[eid];
        let w1_w_len = l1.w_end - l1.w_start;
        let w2_w_len = l2.w_end - l2.w_start;
        let s1_len = l1.s_end - l1.s_start;
        let s2_len = l2.s_end - l2.s_start;
        let s1_off = w1_w_len + w2_w_len;
        let s2_off = s1_off + s1_len;
        let total = s2_off + s2_len;

        #[cfg(target_os = "macos")]
        if self.metal_enabled {
            let Some(mut mb) = MtlBuf::alloc(total) else {
                bail!("MTP expert Metal alloc failed ({total} bytes)");
            };
            let dst = mb.as_bytes_mut();
            if let Some(ref bf) = self.blob_file {
                if eid < bf.num_mtp_experts {
                    bf.read_slot_into(bf.num_main_experts + eid, &mut dst[..total])
                        .context("mtp 1-blob read")?;
                } else {
                    store
                        .read_range_into(l1.w_shard, l1.w_start, &mut dst[..w1_w_len])
                        .context("mtp expert read")?;
                    store
                        .read_range_into(l2.w_shard, l2.w_start, &mut dst[w1_w_len..s1_off])
                        .context("mtp expert read")?;
                    store
                        .read_range_into(l1.s_shard, l1.s_start, &mut dst[s1_off..s2_off])
                        .context("mtp expert read")?;
                    store
                        .read_range_into(l2.s_shard, l2.s_start, &mut dst[s2_off..total])
                        .context("mtp expert read")?;
                }
            } else {
                store
                    .read_range_into(l1.w_shard, l1.w_start, &mut dst[..w1_w_len])
                    .context("mtp expert read")?;
                store
                    .read_range_into(l2.w_shard, l2.w_start, &mut dst[w1_w_len..s1_off])
                    .context("mtp expert read")?;
                store
                    .read_range_into(l1.s_shard, l1.s_start, &mut dst[s1_off..s2_off])
                    .context("mtp expert read")?;
                store
                    .read_range_into(l2.s_shard, l2.s_start, &mut dst[s2_off..total])
                    .context("mtp expert read")?;
            }
            return Ok(Arc::new(MtpExpertBlob {
                slab: MtpExpertStorage::Metal(mb),
                w1_w_len,
                w2_w_len,
                s1_off,
                s1_len,
                s2_off,
                s2_len,
            }));
        }

        let mut buf = Vec::new();
        buf.try_reserve_exact(total)
            .map_err(|_| anyhow::anyhow!("MTP expert CPU alloc failed ({total} bytes)"))?;
        buf.resize(total, 0u8);
        if let Some(ref bf) = self.blob_file {
            if eid < bf.num_mtp_experts {
                bf.read_slot_into(bf.num_main_experts + eid, &mut buf[..total])
                    .context("mtp 1-blob read")?;
            } else {
                store
                    .read_range_into(l1.w_shard, l1.w_start, &mut buf[..w1_w_len])
                    .context("mtp expert read")?;
                store
                    .read_range_into(l2.w_shard, l2.w_start, &mut buf[w1_w_len..s1_off])
                    .context("mtp expert read")?;
                store
                    .read_range_into(l1.s_shard, l1.s_start, &mut buf[s1_off..s2_off])
                    .context("mtp expert read")?;
                store
                    .read_range_into(l2.s_shard, l2.s_start, &mut buf[s2_off..total])
                    .context("mtp expert read")?;
            }
        } else {
            store
                .read_range_into(l1.w_shard, l1.w_start, &mut buf[..w1_w_len])
                .context("mtp expert read")?;
            store
                .read_range_into(l2.w_shard, l2.w_start, &mut buf[w1_w_len..s1_off])
                .context("mtp expert read")?;
            store
                .read_range_into(l1.s_shard, l1.s_start, &mut buf[s1_off..s2_off])
                .context("mtp expert read")?;
            store
                .read_range_into(l2.s_shard, l2.s_start, &mut buf[s2_off..total])
                .context("mtp expert read")?;
        }
        Ok(Arc::new(MtpExpertBlob {
            slab: MtpExpertStorage::Cpu(buf),
            w1_w_len,
            w2_w_len,
            s1_off,
            s1_len,
            s2_off,
            s2_len,
        }))
    }

    pub(super) fn get(&self, store: &SafetensorsStore, eid: usize) -> Result<Arc<MtpExpertBlob>> {
        if let Some(ref b) = *self.shared.slots[eid].read().unwrap() {
            if self.shared.max_slots < self.shared.slots.len() {
                let mut lru = self.shared.lru.lock().unwrap();
                lru.tick += 1;
                lru.last_seen[eid] = lru.tick;
            }
            return Ok(Arc::clone(b));
        }
        let bytes = self.blob_bytes(eid);
        memory::charge_global(MemoryAccount::MtpExperts, bytes, "MTP expert cache")?;
        let arc = match self.read_blob(store, eid) {
            Ok(a) => a,
            Err(e) => {
                memory::release_global(MemoryAccount::MtpExperts, bytes);
                return Err(e);
            }
        };
        let mut victim_to_evict = None;
        if self.shared.max_slots < self.shared.slots.len() {
            let mut lru = self.shared.lru.lock().unwrap();
            lru.tick += 1;
            lru.last_seen[eid] = lru.tick;
            if !lru.resident.contains(&eid) {
                if lru.resident.len() >= self.shared.max_slots {
                    if let Some((pos, &v)) = lru
                        .resident
                        .iter()
                        .enumerate()
                        .min_by_key(|&(_, &id)| lru.last_seen[id])
                    {
                        lru.resident.swap_remove(pos);
                        victim_to_evict = Some(v);
                    }
                }
                lru.resident.push(eid);
            }
        }
        if let Some(v) = victim_to_evict {
            if v != eid {
                if let Some(old) = self.shared.slots[v].write().unwrap().take() {
                    let old_bytes = old.byte_len();
                    let prev = self
                        .shared
                        .resident_bytes
                        .fetch_sub(old_bytes, Ordering::Relaxed);
                    memory::set_current_global(
                        MemoryAccount::MtpExperts,
                        prev.saturating_sub(old_bytes),
                    );
                }
            }
        }
        let mut g = self.shared.slots[eid].write().unwrap();
        if let Some(ref existing) = *g {
            memory::release_global(MemoryAccount::MtpExperts, bytes);
            return Ok(Arc::clone(existing));
        }
        *g = Some(Arc::clone(&arc));
        let new_res = self
            .shared
            .resident_bytes
            .fetch_add(bytes, Ordering::Relaxed)
            .saturating_add(bytes);
        memory::set_current_global(MemoryAccount::MtpExperts, new_res);
        Ok(arc)
    }

    /// Parallel NVMe prefetch of cold MTP experts (overlapped with Metal DSA + shared expert!).
    pub(super) fn prefetch(&self, store: &SafetensorsStore, eids: &[usize]) {
        let misses: Vec<usize> = eids
            .iter()
            .copied()
            .filter(|&eid| !self.is_cached(eid))
            .collect();
        if misses.is_empty() {
            return;
        }
        if misses.len() == 1 {
            let _ = self.get(store, misses[0]);
            return;
        }
        self.io_pool.install(|| {
            misses.par_iter().for_each(|&eid| {
                let _ = self.get(store, eid);
            });
        });
    }
}
