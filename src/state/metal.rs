//! Zero-copy UMA Metal state, paged KV caches, scratch buffers and CPU/GPU sync helpers.

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{bail, Context, Result};
use half::bf16;
use rayon::prelude::*;

use crate::config::MistralParams;
use crate::memory::{self, MemoryAccount};
use crate::metal::MtlBuf;

use super::cpu::DsaLayerState;

/// Zero-copy UMA Metal GPU state buffers for one sequence (allocated only when `--metal` is active).
pub struct MetalGdpState {
    pub q_head: u32,
    pub k_head: u32,
    pub v_head: u32,
    pub q_conv: MtlBuf,
    pub k_conv: MtlBuf,
    pub v_conv: MtlBuf,
    pub ssm: MtlBuf,
}

struct KvSlab {
    buf: MtlBuf,
    n_pages: usize,
}

static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

fn open_temp_spill_file() -> Option<File> {
    let seq = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".cache/mist"))
        .unwrap_or_else(std::env::temp_dir);
    let _ = fs::create_dir_all(&dir);
    let path = dir.join(format!("kv_spill_{pid}_{seq}.bin"));
    let file = fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(true)
        .open(&path)
        .ok()?;
    let _ = crate::weights::enable_nocache(&file);
    #[cfg(unix)]
    let _ = fs::remove_file(&path);
    Some(file)
}

/// Resolve per-layer Tier-1 RAM `K+V` page cap (`512 KiB/page` F32 or `256 KiB/page` BF16) from
/// `MIST_KV_RAM_BUDGET` or hardware RAM auto-calibration (unlocks 1M context on 32-64 GiB Macs!).
pub fn resolve_kv_ram_pages_per_layer(n_layers_total: usize, kv_bf16: bool) -> usize {
    let page_bytes = if kv_bf16 {
        MetalDsaState::KV_PAGE_BYTES / 2
    } else {
        MetalDsaState::KV_PAGE_BYTES
    } as u64;
    if let Ok(raw) = std::env::var("MIST_KV_RAM_BUDGET") {
        let s = raw.trim().to_ascii_lowercase();
        if s == "0" || s == "off" || s == "unlimited" || s == "none" {
            return usize::MAX;
        }
        if s != "auto" {
            if let Ok(bytes) = crate::weights::parse_byte_size(&s) {
                let per_l = bytes / (n_layers_total.max(1) as u64);
                return ((per_l / page_bytes) as usize).max(8);
            }
        }
    }
    let total_ram = crate::weights::detect_total_ram_bytes().unwrap_or(64 * 1024 * 1024 * 1024);
    let gib = 1024u64 * 1024 * 1024;
    let total_kv_ram = if total_ram >= 92 * gib {
        return usize::MAX; // 96-128+ GiB Macs hold 100% of 1M KV + 100% MoE in RAM!
    } else if total_ram >= 60 * gib {
        6 * gib // 64 GiB Mac: 6 GiB hot K+V (~349K F32 / ~699K BF16 in RAM) + 4.5 GiB idx_k
    } else if total_ram >= 44 * gib {
        3 * gib // 48 GiB Mac: 3 GiB hot K+V (~174K F32 / ~349K BF16 in RAM)
    } else {
        (3 * gib) / 2 // 32 GiB Mac: 1.5 GiB hot K+V (~87K F32 / ~174K BF16 in RAM)
    };
    let per_l = total_kv_ram / (n_layers_total.max(1) as u64);
    ((per_l / page_bytes) as usize).max(8)
}

/// Experiment 9 + 28 + 32 + 35: Split-Tiered Super-Slab PagedAttention Metal KV Cache (`PAGE_TOKENS = 256`).
/// - **Arena A (`ik_slabs` + `ik_page_table`) — ALWAYS IN UMA RAM (Strictly F32!):** Contiguous
///   `128 KiB` `idx_k` pages (`4.0–4.5 GiB` @ 1M) in progressive Super-Slabs (`61x` fewer buffers!).
/// - **Arena B (`kv_slabs` + `kv_page_table`) — TWO-TIER (Hot UMA RAM LRU + 16 KiB APFS NVMe Spill):**
///   `512 KiB` F32 (`L-Exact` default) or `256 KiB` BF16 (`--kv-bf16`) pages, spilling cold pages in
///   per-token interleaved `[K_t|V_t]` `16 KiB` APFS blocks with a per-layer block cache & bit-31 GPU gather.
pub struct MetalDsaState {
    pub len: usize,
    pub cap: usize,
    pub kv_bf16: bool,
    init_pages: usize,
    pub head_dim: usize,
    pub idx_dim: usize,
    ik_slabs: Vec<KvSlab>,
    ik_page_map: Vec<(usize, usize)>,
    pub ik_page_table: MtlBuf,
    kv_slabs: Vec<KvSlab>,
    kv_page_map: Vec<Option<(usize, usize)>>,
    free_kv_slots: Vec<(usize, usize)>,
    ram_fifo: VecDeque<usize>,
    ram_kv_pages_allocated: usize,
    max_ram_kv_pages: usize,
    pub kv_page_table: MtlBuf,
    page_table_cap: usize,
    has_spilled: bool,
    spill_file: Option<File>,
    apfs8_cache: HashMap<usize, Box<[u8; 16384]>>,
    apfs8_order: VecDeque<usize>,
    cold_kv_buf: Option<MtlBuf>,
    charged_bytes: u64,
    pub spilled_evictions: u64,
    pub cold_apfs_hits: u64,
    pub cold_apfs_misses: u64,
    pub cold_ssd_read_bytes: u64,
}

impl MetalDsaState {
    pub const PAGE_TOKENS: usize = 256;
    pub const PAGE_SHIFT: usize = 8;
    pub const PAGE_MASK: usize = Self::PAGE_TOKENS - 1;
    pub const K_FLOATS_PER_PAGE: usize = Self::PAGE_TOKENS * 256;
    pub const V_FLOATS_PER_PAGE: usize = Self::PAGE_TOKENS * 256;
    pub const IK_FLOATS_PER_PAGE: usize = Self::PAGE_TOKENS * 128;
    pub const V_FLOAT_OFF: usize = Self::K_FLOATS_PER_PAGE;
    pub const KV_FLOATS_PER_PAGE: usize = Self::K_FLOATS_PER_PAGE + Self::V_FLOATS_PER_PAGE;
    pub const KV_PAGE_BYTES: usize = Self::KV_FLOATS_PER_PAGE * 4; // 512 KiB (F32); BF16 = 256 KiB
    pub const IK_PAGE_BYTES: usize = Self::IK_FLOATS_PER_PAGE * 4; // 128 KiB
    pub const PAGE_BYTES: usize = Self::KV_PAGE_BYTES + Self::IK_PAGE_BYTES;
    const APFS8_CACHE_CAP: usize = 1024; // 16 MiB/layer hot APFS block cache (allocated only if spilling)

    #[inline]
    pub fn kv_elem_bytes(&self) -> usize {
        if self.kv_bf16 {
            2
        } else {
            4
        }
    }

    #[inline]
    pub fn kv_page_bytes(&self) -> usize {
        Self::KV_FLOATS_PER_PAGE * self.kv_elem_bytes()
    }

    fn charge_state(&mut self, bytes: u64, label: &str) -> Result<()> {
        if bytes > 0 {
            memory::charge_global(MemoryAccount::State, bytes, label)?;
            self.charged_bytes = self.charged_bytes.saturating_add(bytes);
        }
        Ok(())
    }

    fn release_state(&mut self, bytes: u64) {
        let b = bytes.min(self.charged_bytes);
        if b > 0 {
            memory::release_global(MemoryAccount::State, b);
            self.charged_bytes -= b;
        }
    }

    pub fn new(
        p: &MistralParams,
        init_cap: usize,
        max_ram_kv_pages: usize,
        kv_bf16: bool,
    ) -> Result<Self> {
        debug_assert_eq!(p.head_dim, 256);
        debug_assert_eq!(p.dsa.head_dim, 128);
        let kv_pg_bytes = Self::KV_FLOATS_PER_PAGE * if kv_bf16 { 2 } else { 4 };
        let init_pages = init_cap
            .max(Self::PAGE_TOKENS)
            .div_ceil(Self::PAGE_TOKENS)
            .max(1);
        let max_ram_kv_pages = max_ram_kv_pages.max(init_pages).max(8);
        let page_table_cap = 4096usize.max(init_pages);
        let init_bytes = (page_table_cap * 8 * 2
            + init_pages * Self::IK_PAGE_BYTES
            + init_pages * kv_pg_bytes) as u64;
        memory::charge_global(MemoryAccount::State, init_bytes, "Metal KV initial slabs")?;
        let alloc_all = || -> Option<(MtlBuf, MtlBuf, MtlBuf, MtlBuf)> {
            Some((
                MtlBuf::alloc(page_table_cap * 8)?,
                MtlBuf::alloc(page_table_cap * 8)?,
                MtlBuf::alloc(init_pages * Self::IK_PAGE_BYTES)?,
                MtlBuf::alloc(init_pages * kv_pg_bytes)?,
            ))
        };
        let Some((mut ik_page_table, mut kv_page_table, ik_slab0, kv_slab0)) = alloc_all() else {
            memory::release_global(MemoryAccount::State, init_bytes);
            bail!("MTL split KV initial alloc failed ({init_bytes} bytes)");
        };
        let ik_base = ik_slab0.gpu_addr();
        let kv_base = kv_slab0.gpu_addr();
        let mut ik_page_map = Vec::with_capacity(init_pages);
        let mut kv_page_map = Vec::with_capacity(init_pages);
        let mut ram_fifo = VecDeque::with_capacity(init_pages);
        {
            let ik_pt = ik_page_table.as_u64_mut();
            let kv_pt = kv_page_table.as_u64_mut();
            for i in 0..init_pages {
                ik_pt[i] = ik_base + (i * Self::IK_PAGE_BYTES) as u64;
                kv_pt[i] = kv_base + (i * kv_pg_bytes) as u64;
                ik_page_map.push((0usize, i));
                kv_page_map.push(Some((0usize, i)));
                if i > 0 {
                    ram_fifo.push_back(i);
                }
            }
        }
        Ok(Self {
            len: 0,
            cap: init_pages * Self::PAGE_TOKENS,
            kv_bf16,
            init_pages,
            head_dim: p.head_dim,
            idx_dim: p.dsa.head_dim,
            ik_slabs: vec![KvSlab {
                buf: ik_slab0,
                n_pages: init_pages,
            }],
            ik_page_map,
            ik_page_table,
            kv_slabs: vec![KvSlab {
                buf: kv_slab0,
                n_pages: init_pages,
            }],
            kv_page_map,
            free_kv_slots: Vec::new(),
            ram_fifo,
            ram_kv_pages_allocated: init_pages,
            max_ram_kv_pages,
            kv_page_table,
            page_table_cap,
            has_spilled: false,
            spill_file: None,
            apfs8_cache: HashMap::new(),
            apfs8_order: VecDeque::new(),
            cold_kv_buf: None,
            charged_bytes: init_bytes,
            spilled_evictions: 0,
            cold_apfs_hits: 0,
            cold_apfs_misses: 0,
            cold_ssd_read_bytes: 0,
        })
    }

    #[inline]
    pub fn has_spilled(&self) -> bool {
        self.has_spilled
    }

    /// Update the Tier-1 RAM `K+V` page cap dynamically (e.g. dividing the global KV RAM budget
    /// across concurrent sessions so multi-session KV never exceeds `MIST_KV_RAM_BUDGET`).
    pub fn set_max_ram_kv_pages(&mut self, max_pages: usize) {
        self.max_ram_kv_pages = max_pages.max(self.init_pages).max(8);
    }

    fn grow_page_tables(&mut self, min_pages: usize) -> Result<()> {
        if min_pages <= self.page_table_cap {
            return Ok(());
        }
        let new_pt_cap = min_pages.next_power_of_two().max(4096);
        let new_pt_bytes = new_pt_cap * 8;
        let old_pt_bytes = self.page_table_cap * 8;
        let delta = (new_pt_bytes.saturating_sub(old_pt_bytes) * 2) as u64;
        self.charge_state(delta, "Metal split KV page_table growth")?;
        let Some(mut new_ik_pt) = MtlBuf::alloc(new_pt_bytes) else {
            self.release_state(delta);
            bail!("MTL ik page_table alloc failed ({new_pt_bytes} bytes)");
        };
        let Some(mut new_kv_pt) = MtlBuf::alloc(new_pt_bytes) else {
            self.release_state(delta);
            bail!("MTL kv page_table alloc failed ({new_pt_bytes} bytes)");
        };
        let kv_pg_bytes = self.kv_page_bytes();
        {
            let dst_ik = new_ik_pt.as_u64_mut();
            for (pg, &(si, pi)) in self.ik_page_map.iter().enumerate() {
                dst_ik[pg] = self.ik_slabs[si].buf.gpu_addr() + (pi * Self::IK_PAGE_BYTES) as u64;
            }
            let dst_kv = new_kv_pt.as_u64_mut();
            for (pg, slot) in self.kv_page_map.iter().enumerate() {
                dst_kv[pg] = match *slot {
                    Some((si, pi)) => self.kv_slabs[si].buf.gpu_addr() + (pi * kv_pg_bytes) as u64,
                    None => 0,
                };
            }
        }
        self.ik_page_table = new_ik_pt;
        self.kv_page_table = new_kv_pt;
        self.page_table_cap = new_pt_cap;
        Ok(())
    }

    fn spill_kv_page_to_ssd(&mut self, vpg: usize) -> Result<(usize, usize)> {
        let (vsi, vpi) = self.kv_page_map[vpg]
            .take()
            .context("evicted KV page must be in RAM")?;
        self.kv_page_table.as_u64_mut()[vpg] = 0;

        if self.spill_file.is_none() {
            self.spill_file = open_temp_spill_file();
        }
        let file = self
            .spill_file
            .as_ref()
            .context("failed to open NVMe KV spill file")?;

        let kv_pg_bytes = self.kv_page_bytes();
        let row_bytes = 256 * self.kv_elem_bytes();
        let v_byte_off = Self::V_FLOAT_OFF * self.kv_elem_bytes();
        let pbase = vpi * kv_pg_bytes;
        let src = &self.kv_slabs[vsi].buf.as_bytes()[pbase..pbase + kv_pg_bytes];
        let mut interleaved = vec![0u8; kv_pg_bytes];
        for tok in 0..Self::PAGE_TOKENS {
            let dst_off = tok * (2 * row_bytes);
            interleaved[dst_off..dst_off + row_bytes]
                .copy_from_slice(&src[tok * row_bytes..(tok + 1) * row_bytes]);
            interleaved[dst_off + row_bytes..dst_off + 2 * row_bytes].copy_from_slice(
                &src[v_byte_off + tok * row_bytes..v_byte_off + (tok + 1) * row_bytes],
            );
        }
        #[cfg(unix)]
        file.write_all_at(&interleaved, (vpg as u64) * (kv_pg_bytes as u64))
            .context("NVMe KV page spill write failed")?;

        self.has_spilled = true;
        self.spilled_evictions += 1;
        Ok((vsi, vpi))
    }

    /// Release oversized prefill `cold_kv_buf` (> 8 MiB) back down after chunk prefill.
    pub fn shrink_cold_kv_buf(&mut self) {
        if let Some(old_len) = self.cold_kv_buf.as_ref().map(MtlBuf::byte_len) {
            if old_len > 8 * 1024 * 1024 {
                let target = 4 * 1024 * 1024;
                if let Some(b) = MtlBuf::alloc(target) {
                    self.cold_kv_buf = Some(b);
                    self.release_state((old_len - target) as u64);
                }
            }
        }
    }

    fn alloc_kv_slab(&mut self, slab_pages: usize, label: &str) -> Result<(usize, usize)> {
        let kv_pg_bytes = self.kv_page_bytes();
        let bytes = (slab_pages * kv_pg_bytes) as u64;
        self.charge_state(bytes, label)?;
        let Some(slab_buf) = MtlBuf::alloc(slab_pages * kv_pg_bytes) else {
            self.release_state(bytes);
            bail!("MTL kv super-slab alloc failed ({bytes} bytes)");
        };
        let si = self.kv_slabs.len();
        self.kv_slabs.push(KvSlab {
            buf: slab_buf,
            n_pages: slab_pages,
        });
        self.ram_kv_pages_allocated += slab_pages;
        for pi in (1..slab_pages).rev() {
            self.free_kv_slots.push((si, pi));
        }
        Ok((si, 0usize))
    }

    /// Ensure logical capacity up to `need` tokens, protecting pages `>= (protect_from >> 8)`
    /// from eviction while the current write batch is active.
    pub fn ensure_cap_for_write(&mut self, need: usize, protect_from: usize) -> Result<()> {
        if need <= self.cap {
            return Ok(());
        }
        let need_pages = need.div_ceil(Self::PAGE_TOKENS);
        let protect_start_pg = protect_from >> Self::PAGE_SHIFT;
        self.grow_page_tables(need_pages + 64)?;

        // 1. Grow Arena A (`idx_k`, always in RAM in progressive Super-Slabs)
        while self.ik_page_map.len() < need_pages {
            let cur = self.ik_page_map.len();
            let slab_pages = if cur < 16 {
                8
            } else if cur < 32 {
                16
            } else if cur < 64 {
                32
            } else {
                64
            };
            let bytes = (slab_pages * Self::IK_PAGE_BYTES) as u64;
            self.charge_state(bytes, "Metal ik super-slab")?;
            let Some(slab_buf) = MtlBuf::alloc(slab_pages * Self::IK_PAGE_BYTES) else {
                self.release_state(bytes);
                bail!("MTL ik super-slab alloc failed ({bytes} bytes)");
            };
            let base_addr = slab_buf.gpu_addr();
            let si = self.ik_slabs.len();
            self.ik_slabs.push(KvSlab {
                buf: slab_buf,
                n_pages: slab_pages,
            });
            let ik_pt = self.ik_page_table.as_u64_mut();
            for pi in 0..slab_pages {
                let pg = self.ik_page_map.len();
                if pg >= self.page_table_cap {
                    break;
                }
                ik_pt[pg] = base_addr + (pi * Self::IK_PAGE_BYTES) as u64;
                self.ik_page_map.push((si, pi));
            }
        }

        // 2. Grow Arena B (`K+V`, Tier-1 RAM Super-Slabs up to `max_ram_kv_pages`, then NVMe spill!)
        let kv_pg_bytes = self.kv_page_bytes();
        while self.kv_page_map.len() < need_pages {
            let pg = self.kv_page_map.len();
            let slot = if let Some(s) = self.free_kv_slots.pop() {
                s
            } else if self.ram_kv_pages_allocated < self.max_ram_kv_pages {
                let rem_budget = self.max_ram_kv_pages - self.ram_kv_pages_allocated;
                let cur = self.ram_kv_pages_allocated;
                let prog = if cur < 16 {
                    8
                } else if cur < 32 {
                    16
                } else if cur < 64 {
                    32
                } else {
                    64
                };
                let slab_pages = prog.min(rem_budget).max(1);
                self.alloc_kv_slab(slab_pages, "Metal kv super-slab")?
            } else if let Some(&front) = self.ram_fifo.front() {
                if front < protect_start_pg && front > 0 && protect_start_pg >= 8 {
                    let vpg = self.ram_fifo.pop_front().unwrap();
                    self.spill_kv_page_to_ssd(vpg)?
                } else {
                    self.alloc_kv_slab(8, "Metal kv temp slab")?
                }
            } else {
                self.alloc_kv_slab(8, "Metal kv fallback slab")?
            };
            let (si, pi) = slot;
            self.kv_page_table.as_u64_mut()[pg] =
                self.kv_slabs[si].buf.gpu_addr() + (pi * kv_pg_bytes) as u64;
            self.kv_page_map.push(Some((si, pi)));
            if pg > 0 {
                self.ram_fifo.push_back(pg);
            }
        }
        self.cap = self.kv_page_map.len() * Self::PAGE_TOKENS;
        Ok(())
    }

    pub fn ensure_cap(&mut self, need: usize) -> Result<()> {
        self.ensure_cap_for_write(need, self.len)
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn kv_page_table_raw(&self) -> *mut std::ffi::c_void {
        self.kv_page_table.raw()
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn ik_page_table_raw(&self) -> *mut std::ffi::c_void {
        self.ik_page_table.raw()
    }

    /// Return `(kv_slab_raw, k_byte_off, v_byte_off, ik_slab_raw, ik_byte_off)` for token `pos`.
    #[cfg(target_os = "macos")]
    #[inline]
    pub fn write_targets(
        &self,
        pos: usize,
    ) -> (
        *mut std::ffi::c_void,
        usize,
        usize,
        *mut std::ffi::c_void,
        usize,
    ) {
        let pg = pos >> Self::PAGE_SHIFT;
        let off = pos & Self::PAGE_MASK;
        let eb = self.kv_elem_bytes();
        let kv_pg_bytes = self.kv_page_bytes();
        let (ksi, kpi) =
            self.kv_page_map[pg].expect("write target KV page must be resident in RAM");
        let k_base = kpi * kv_pg_bytes;
        let (isi, ipi) = self.ik_page_map[pg];
        let i_base = ipi * Self::IK_PAGE_BYTES;
        (
            self.kv_slabs[ksi].buf.raw(),
            k_base + off * self.head_dim * eb,
            k_base + (Self::V_FLOAT_OFF + off * self.head_dim) * eb,
            self.ik_slabs[isi].buf.raw(),
            i_base + off * self.idx_dim * 4,
        )
    }

    /// Gather any cold (NVMe-spilled) tokens referenced by `sel_idx` via the 16 KiB APFS block
    /// LRU cache (`8 F32` or `16 BF16` tok/block) + parallel `F_NOCACHE` `pread`s into UMA
    /// `cold_kv_buf`, and rewrite cold entries in `sel_idx` to `0x8000_0000 | gather_slot`.
    #[cfg(target_os = "macos")]
    pub fn prepare_cold_kv_gather(
        &mut self,
        sel_idx: &mut [u32],
        sparse_row_spec: Option<(usize, usize, usize)>,
    ) -> Result<Option<*mut std::ffi::c_void>> {
        if !self.has_spilled {
            return Ok(None);
        }
        let blk_shift: usize = if self.kv_bf16 { 4 } else { 3 };
        let blk_mask: usize = (1usize << blk_shift) - 1;
        let tok_bytes: usize = 512 * self.kv_elem_bytes();

        let mut tok_to_slot: HashMap<u32, u32> = HashMap::new();
        let mut unique_toks: Vec<u32> = Vec::new();
        let mut missing_blks: Vec<usize> = Vec::new();
        let mut seen_missing = HashMap::<usize, ()>::new();

        let visit_slice = |slice: &[u32],
                           kv_map: &[Option<(usize, usize)>],
                           apfs_cache: &HashMap<usize, Box<[u8; 16384]>>,
                           tok_to_slot: &mut HashMap<u32, u32>,
                           unique_toks: &mut Vec<u32>,
                           missing_blks: &mut Vec<usize>,
                           seen_missing: &mut HashMap<usize, ()>| {
            for &raw in slice {
                if (raw & 0x8000_0000u32) != 0 {
                    continue;
                }
                let pg = (raw as usize) >> Self::PAGE_SHIFT;
                if pg < kv_map.len() && kv_map[pg].is_none() {
                    if let std::collections::hash_map::Entry::Vacant(e) = tok_to_slot.entry(raw) {
                        let slot = unique_toks.len() as u32;
                        e.insert(slot);
                        unique_toks.push(raw);
                        let blk = (raw as usize) >> blk_shift;
                        if !apfs_cache.contains_key(&blk) && seen_missing.insert(blk, ()).is_none()
                        {
                            missing_blks.push(blk);
                        }
                    }
                }
            }
        };

        if let Some((base_pos, topk, t_len)) = sparse_row_spec {
            for ti in 0..t_len {
                if base_pos + ti + 1 > topk {
                    let row = &sel_idx[ti * topk..(ti + 1) * topk];
                    visit_slice(
                        row,
                        &self.kv_page_map,
                        &self.apfs8_cache,
                        &mut tok_to_slot,
                        &mut unique_toks,
                        &mut missing_blks,
                        &mut seen_missing,
                    );
                }
            }
        } else {
            visit_slice(
                sel_idx,
                &self.kv_page_map,
                &self.apfs8_cache,
                &mut tok_to_slot,
                &mut unique_toks,
                &mut missing_blks,
                &mut seen_missing,
            );
        }

        if unique_toks.is_empty() {
            return Ok(None);
        }

        if !missing_blks.is_empty() {
            missing_blks.sort_unstable();
            let file = self.spill_file.as_ref().context("spill file missing")?;
            let fetched: Result<Vec<(usize, Box<[u8; 16384]>)>> = if missing_blks.len() >= 4 {
                missing_blks
                    .par_iter()
                    .map(|&blk| -> Result<(usize, Box<[u8; 16384]>)> {
                        let mut data = Box::new([0u8; 16384]);
                        #[cfg(unix)]
                        file.read_exact_at(&mut data[..], (blk as u64) * 16384)
                            .context("NVMe cold KV block pread failed")?;
                        Ok((blk, data))
                    })
                    .collect()
            } else {
                missing_blks
                    .iter()
                    .map(|&blk| -> Result<(usize, Box<[u8; 16384]>)> {
                        let mut data = Box::new([0u8; 16384]);
                        #[cfg(unix)]
                        file.read_exact_at(&mut data[..], (blk as u64) * 16384)
                            .context("NVMe cold KV block pread failed")?;
                        Ok((blk, data))
                    })
                    .collect()
            };
            let fetched = fetched?;
            self.cold_apfs_misses += fetched.len() as u64;
            self.cold_ssd_read_bytes += (fetched.len() as u64) * 16384;
            for (blk, data) in fetched {
                self.apfs8_cache.insert(blk, data);
                self.apfs8_order.push_back(blk);
            }
        }
        let total_blks = {
            let mut s = std::collections::HashSet::with_capacity(unique_toks.len());
            for &t in &unique_toks {
                s.insert((t as usize) >> blk_shift);
            }
            s.len() as u64
        };
        let misses_u64 = missing_blks.len() as u64;
        self.cold_apfs_hits += total_blks.saturating_sub(misses_u64);

        let need_bytes = unique_toks.len() * tok_bytes;
        let old_cold_bytes = self.cold_kv_buf.as_ref().map_or(0, MtlBuf::byte_len);
        if old_cold_bytes < need_bytes {
            let alloc_bytes = need_bytes.next_power_of_two().max(4 * 1024 * 1024);
            let delta = (alloc_bytes - old_cold_bytes) as u64;
            self.charge_state(delta, "Metal cold_kv_buf")?;
            let Some(buf) = MtlBuf::alloc(alloc_bytes) else {
                self.release_state(delta);
                bail!("MTL cold_kv_buf alloc failed ({alloc_bytes} bytes)");
            };
            self.cold_kv_buf = Some(buf);
        }
        let dst = self.cold_kv_buf.as_mut().unwrap().as_bytes_mut();
        for (slot, &tok) in unique_toks.iter().enumerate() {
            let blk = (tok as usize) >> blk_shift;
            let in_blk = (tok as usize) & blk_mask;
            let src = &self.apfs8_cache[&blk][in_blk * tok_bytes..(in_blk + 1) * tok_bytes];
            dst[slot * tok_bytes..(slot + 1) * tok_bytes].copy_from_slice(src);
        }
        while self.apfs8_cache.len() > Self::APFS8_CACHE_CAP {
            if let Some(old_blk) = self.apfs8_order.pop_front() {
                self.apfs8_cache.remove(&old_blk);
            } else {
                break;
            }
        }

        if let Some((base_pos, topk, t_len)) = sparse_row_spec {
            for ti in 0..t_len {
                if base_pos + ti + 1 > topk {
                    for slot_ref in &mut sel_idx[ti * topk..(ti + 1) * topk] {
                        if let Some(&gslot) = tok_to_slot.get(slot_ref) {
                            *slot_ref = 0x8000_0000u32 | gslot;
                        }
                    }
                }
            }
        } else {
            for slot_ref in sel_idx.iter_mut() {
                if let Some(&gslot) = tok_to_slot.get(slot_ref) {
                    *slot_ref = 0x8000_0000u32 | gslot;
                }
            }
        }

        Ok(Some(self.cold_kv_buf.as_ref().unwrap().raw()))
    }

    /// Copy `[start .. start + count)` tokens of K, V, idx_k out of split-tiered UMA/NVMe memory.
    pub fn copy_range_to_cpu(
        &self,
        start: usize,
        count: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
        ik_out: &mut [f32],
    ) {
        let mut done = 0usize;
        let kv_pg_bytes = self.kv_page_bytes();
        let tok_bytes = 512 * self.kv_elem_bytes();
        let mut spill_buf: Vec<u8> = Vec::new();
        while done < count {
            let pos = start + done;
            let pg = pos >> Self::PAGE_SHIFT;
            let off = pos & Self::PAGE_MASK;
            let take = (count - done).min(Self::PAGE_TOKENS - off);

            let (isi, ipi) = self.ik_page_map[pg];
            let ibase = ipi * Self::IK_FLOATS_PER_PAGE;
            let idata = &self.ik_slabs[isi].buf.as_f32()[ibase..ibase + Self::IK_FLOATS_PER_PAGE];
            ik_out[done * self.idx_dim..(done + take) * self.idx_dim]
                .copy_from_slice(&idata[off * self.idx_dim..(off + take) * self.idx_dim]);

            if let Some((ksi, kpi)) = self.kv_page_map[pg] {
                let kbase = kpi * Self::KV_FLOATS_PER_PAGE;
                if self.kv_bf16 {
                    let kdata =
                        &self.kv_slabs[ksi].buf.as_u16()[kbase..kbase + Self::KV_FLOATS_PER_PAGE];
                    for t in 0..take {
                        let d = (done + t) * self.head_dim;
                        let s_k = (off + t) * self.head_dim;
                        let s_v = Self::V_FLOAT_OFF + (off + t) * self.head_dim;
                        for j in 0..self.head_dim {
                            k_out[d + j] = f32::from_bits((kdata[s_k + j] as u32) << 16);
                            v_out[d + j] = f32::from_bits((kdata[s_v + j] as u32) << 16);
                        }
                    }
                } else {
                    let kdata =
                        &self.kv_slabs[ksi].buf.as_f32()[kbase..kbase + Self::KV_FLOATS_PER_PAGE];
                    k_out[done * self.head_dim..(done + take) * self.head_dim]
                        .copy_from_slice(&kdata[off * self.head_dim..(off + take) * self.head_dim]);
                    v_out[done * self.head_dim..(done + take) * self.head_dim].copy_from_slice(
                        &kdata[Self::V_FLOAT_OFF + off * self.head_dim
                            ..Self::V_FLOAT_OFF + (off + take) * self.head_dim],
                    );
                }
            } else {
                let file = self.spill_file.as_ref().expect("spill file missing");
                if spill_buf.len() < take * tok_bytes {
                    spill_buf.resize(take * tok_bytes, 0);
                }
                let byte_off =
                    (pg as u64) * (kv_pg_bytes as u64) + (off as u64) * (tok_bytes as u64);
                #[cfg(unix)]
                file.read_exact_at(&mut spill_buf[..take * tok_bytes], byte_off)
                    .expect("NVMe KV copy_range_to_cpu pread failed");
                if self.kv_bf16 {
                    let u16s = unsafe {
                        std::slice::from_raw_parts(spill_buf.as_ptr() as *const u16, take * 512)
                    };
                    for t in 0..take {
                        let s = t * 512;
                        let d = (done + t) * self.head_dim;
                        for j in 0..self.head_dim {
                            k_out[d + j] = f32::from_bits((u16s[s + j] as u32) << 16);
                            v_out[d + j] = f32::from_bits((u16s[s + 256 + j] as u32) << 16);
                        }
                    }
                } else {
                    let f32s = unsafe {
                        std::slice::from_raw_parts(spill_buf.as_ptr() as *const f32, take * 512)
                    };
                    for t in 0..take {
                        let s = t * 512;
                        let d = (done + t) * self.head_dim;
                        k_out[d..d + self.head_dim].copy_from_slice(&f32s[s..s + 256]);
                        v_out[d..d + self.head_dim].copy_from_slice(&f32s[s + 256..s + 512]);
                    }
                }
            }
            done += take;
        }
    }

    /// Copy `[start .. start + count)` tokens of K, V, idx_k directly into split-tiered memory.
    pub fn copy_range_from_cpu(
        &mut self,
        start: usize,
        count: usize,
        k_in: &[f32],
        v_in: &[f32],
        ik_in: &[f32],
    ) -> Result<()> {
        let mut done = 0usize;
        while done < count {
            let pos = start + done;
            let off = pos & Self::PAGE_MASK;
            let take = (count - done).min(Self::PAGE_TOKENS - off);
            self.ensure_cap_for_write(pos + take, pos)?;
            let pg = pos >> Self::PAGE_SHIFT;

            let (isi, ipi) = self.ik_page_map[pg];
            let ibase = ipi * Self::IK_FLOATS_PER_PAGE;
            let idata =
                &mut self.ik_slabs[isi].buf.as_f32_mut()[ibase..ibase + Self::IK_FLOATS_PER_PAGE];
            idata[off * self.idx_dim..(off + take) * self.idx_dim]
                .copy_from_slice(&ik_in[done * self.idx_dim..(done + take) * self.idx_dim]);

            let (ksi, kpi) = self.kv_page_map[pg].expect("target KV page must be resident");
            let kbase = kpi * Self::KV_FLOATS_PER_PAGE;
            if self.kv_bf16 {
                let kdata = &mut self.kv_slabs[ksi].buf.as_u16_mut()
                    [kbase..kbase + Self::KV_FLOATS_PER_PAGE];
                for t in 0..take {
                    let s = (done + t) * self.head_dim;
                    let dk = (off + t) * self.head_dim;
                    let dv = Self::V_FLOAT_OFF + (off + t) * self.head_dim;
                    for j in 0..self.head_dim {
                        kdata[dk + j] = bf16::from_f32(k_in[s + j]).to_bits();
                        kdata[dv + j] = bf16::from_f32(v_in[s + j]).to_bits();
                    }
                }
            } else {
                let kdata = &mut self.kv_slabs[ksi].buf.as_f32_mut()
                    [kbase..kbase + Self::KV_FLOATS_PER_PAGE];
                kdata[off * self.head_dim..(off + take) * self.head_dim]
                    .copy_from_slice(&k_in[done * self.head_dim..(done + take) * self.head_dim]);
                kdata[Self::V_FLOAT_OFF + off * self.head_dim
                    ..Self::V_FLOAT_OFF + (off + take) * self.head_dim]
                    .copy_from_slice(&v_in[done * self.head_dim..(done + take) * self.head_dim]);
            }
            done += take;
        }
        Ok(())
    }

    pub fn memory_bytes(&self) -> usize {
        let kv_pg_bytes = self.kv_page_bytes();
        let ik_bytes: usize = self
            .ik_slabs
            .iter()
            .map(|s| s.n_pages * Self::IK_PAGE_BYTES)
            .sum();
        let kv_bytes: usize = self.kv_slabs.iter().map(|s| s.n_pages * kv_pg_bytes).sum();
        let apfs_bytes = self.apfs8_cache.len() * 16384;
        let cold_bytes = self.cold_kv_buf.as_ref().map_or(0, MtlBuf::byte_len);
        ik_bytes
            + kv_bytes
            + apfs_bytes
            + cold_bytes
            + self.ik_page_table.byte_len()
            + self.kv_page_table.byte_len()
    }

    /// Estimate additional Tier-1 RAM Metal KV/page-table bytes needed to hold `final_tokens`
    /// tokens, accurately capping `K+V` at `max_ram_kv_pages` (Tier-2 spills to NVMe!).
    pub fn estimate_growth_bytes(&self, final_tokens: usize) -> u64 {
        let need_pages = final_tokens.max(1).div_ceil(Self::PAGE_TOKENS);
        let extra_ik = need_pages.saturating_sub(self.ik_page_map.len());
        let extra_kv = need_pages
            .min(self.max_ram_kv_pages)
            .saturating_sub(self.ram_kv_pages_allocated);
        let mut extra = (extra_ik.saturating_mul(Self::IK_PAGE_BYTES)
            + extra_kv.saturating_mul(self.kv_page_bytes())) as u64;
        if need_pages > self.page_table_cap {
            let new_pt_cap = need_pages.next_power_of_two().max(4096);
            let new_pt_bytes = new_pt_cap.saturating_mul(8);
            let old_pt_bytes = self.page_table_cap.saturating_mul(8);
            extra = extra.saturating_add((new_pt_bytes.saturating_sub(old_pt_bytes) * 2) as u64);
        }
        extra
    }

    pub fn reset(&mut self) {
        let kv_pg_bytes = self.kv_page_bytes();
        self.len = 0;
        self.has_spilled = false;
        self.spill_file = None;
        self.apfs8_cache.clear();
        self.apfs8_order.clear();
        self.cold_kv_buf = None;
        self.spilled_evictions = 0;
        self.cold_apfs_hits = 0;
        self.cold_apfs_misses = 0;
        self.cold_ssd_read_bytes = 0;
        self.free_kv_slots.clear();
        self.ram_fifo.clear();
        if self.ik_slabs.len() > 1 {
            self.ik_slabs.truncate(1);
            self.ik_slabs.shrink_to_fit();
        }
        if self.kv_slabs.len() > 1 {
            self.kv_slabs.truncate(1);
            self.kv_slabs.shrink_to_fit();
        }
        self.ik_page_map.clear();
        self.kv_page_map.clear();
        let ik_base = self.ik_slabs[0].buf.gpu_addr();
        let kv_base = self.kv_slabs[0].buf.gpu_addr();
        let ik_pt = self.ik_page_table.as_u64_mut();
        let kv_pt = self.kv_page_table.as_u64_mut();
        for i in 0..self.init_pages {
            ik_pt[i] = ik_base + (i * Self::IK_PAGE_BYTES) as u64;
            kv_pt[i] = kv_base + (i * kv_pg_bytes) as u64;
            self.ik_page_map.push((0usize, i));
            self.kv_page_map.push(Some((0usize, i)));
            if i > 0 {
                self.ram_fifo.push_back(i);
            }
        }
        self.ram_kv_pages_allocated = self.init_pages;
        self.cap = self.init_pages * Self::PAGE_TOKENS;
        let baseline = self.memory_bytes() as u64;
        if self.charged_bytes > baseline {
            let delta = self.charged_bytes - baseline;
            self.release_state(delta);
        }
    }
}

impl Drop for MetalDsaState {
    fn drop(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::State, self.charged_bytes);
            self.charged_bytes = 0;
        }
    }
}

pub struct MetalScratch {
    pub streams: MtlBuf,
    pub cur: MtlBuf,
    pub shortcut: MtlBuf,
    pub update: MtlBuf,
    pub dense_hidden: MtlBuf,
    pub gdp_fused_out: MtlBuf,
    pub gdp_q_conv: MtlBuf,
    pub gdp_k_conv: MtlBuf,
    pub gdp_v_conv: MtlBuf,
    pub gdp_out: MtlBuf,
    pub dsa_q: MtlBuf,
    #[allow(dead_code)]
    pub dsa_k: MtlBuf,
    #[allow(dead_code)]
    pub dsa_v: MtlBuf,
    pub dsa_attn_out: MtlBuf,
    pub dsa_idx_k_raw: MtlBuf,
    #[allow(dead_code)]
    pub dsa_idx_k: MtlBuf,
    pub dsa_idx_q_in: MtlBuf,
    pub dsa_idx_q: MtlBuf,
    pub dsa_idx_w: MtlBuf,
    pub dsa_scores: MtlBuf,
    pub dsa_topk_scratch: MtlBuf,
    pub dsa_sel_idx: MtlBuf,
    pub dsa_part_o: MtlBuf,
    pub dsa_part_m: MtlBuf,
    pub dsa_part_l: MtlBuf,
    pub router_logits: MtlBuf,
    pub latent_in: MtlBuf,
    pub latent_acc: MtlBuf,
    pub latent_norm: MtlBuf,
    pub routed_out: MtlBuf,
    pub shared_hidden: MtlBuf,
    pub shared_out: MtlBuf,
    pub exp_hidden: MtlBuf,      // [topk, expert_hidden_dim]
    pub exp_out: MtlBuf,         // [topk, expert_latent_dim]
    pub exp_weights: MtlBuf,     // [topk]
    pub exp_top_ids: MtlBuf,     // [topk] (GPU-side router Top-K output!)
    pub layer_exp_table: MtlBuf, // [512, 4] u64 GPU addresses for zero-sync indexed gather
    pub flash_blk_max: MtlBuf,
    pub flash_blk_idx: MtlBuf,
    pub logits: MtlBuf,
}

impl MetalScratch {
    pub fn memory_bytes(&self) -> usize {
        self.streams.byte_len()
            + self.cur.byte_len()
            + self.shortcut.byte_len()
            + self.update.byte_len()
            + self.dense_hidden.byte_len()
            + self.gdp_fused_out.byte_len()
            + self.gdp_q_conv.byte_len()
            + self.gdp_k_conv.byte_len()
            + self.gdp_v_conv.byte_len()
            + self.gdp_out.byte_len()
            + self.dsa_q.byte_len()
            + self.dsa_k.byte_len()
            + self.dsa_v.byte_len()
            + self.dsa_attn_out.byte_len()
            + self.dsa_idx_k_raw.byte_len()
            + self.dsa_idx_k.byte_len()
            + self.dsa_idx_q_in.byte_len()
            + self.dsa_idx_q.byte_len()
            + self.dsa_idx_w.byte_len()
            + self.dsa_scores.byte_len()
            + self.dsa_topk_scratch.byte_len()
            + self.dsa_sel_idx.byte_len()
            + self.dsa_part_o.byte_len()
            + self.dsa_part_m.byte_len()
            + self.dsa_part_l.byte_len()
            + self.router_logits.byte_len()
            + self.latent_in.byte_len()
            + self.latent_acc.byte_len()
            + self.latent_norm.byte_len()
            + self.routed_out.byte_len()
            + self.shared_hidden.byte_len()
            + self.shared_out.byte_len()
            + self.exp_hidden.byte_len()
            + self.exp_out.byte_len()
            + self.exp_weights.byte_len()
            + self.exp_top_ids.byte_len()
            + self.layer_exp_table.byte_len()
            + self.flash_blk_max.byte_len()
            + self.flash_blk_idx.byte_len()
            + self.logits.byte_len()
    }
}

/// Pre-allocated zero-copy UMA GPU scratch for native MTP-3 drafting (allocated lazily once!).
pub struct MetalMtpScratch {
    pub emb: MtlBuf,
    pub h_prev: MtlBuf,
    pub cat: MtlBuf,
    pub x: MtlBuf,
    pub shortcut: MtlBuf,
    pub attn_in: MtlBuf,
    pub dsa_out: MtlBuf,
    pub ffn_in: MtlBuf,
    pub h_normed: MtlBuf,
}

impl MetalMtpScratch {
    pub fn new(p: &MistralParams) -> Result<Self> {
        let dim = p.dim;
        Ok(Self {
            emb: MtlBuf::alloc(dim * 4).context("MTL MTP scratch emb")?,
            h_prev: MtlBuf::alloc(dim * 4).context("MTL MTP scratch h_prev")?,
            cat: MtlBuf::alloc(2 * dim * 4).context("MTL MTP scratch cat")?,
            x: MtlBuf::alloc(dim * 4).context("MTL MTP scratch x")?,
            shortcut: MtlBuf::alloc(dim * 4).context("MTL MTP scratch shortcut")?,
            attn_in: MtlBuf::alloc(dim * 4).context("MTL MTP scratch attn_in")?,
            dsa_out: MtlBuf::alloc(dim * 4).context("MTL MTP scratch dsa_out")?,
            ffn_in: MtlBuf::alloc(dim * 4).context("MTL MTP scratch ffn_in")?,
            h_normed: MtlBuf::alloc(dim * 4).context("MTL MTP scratch h_normed")?,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.emb.byte_len()
            + self.h_prev.byte_len()
            + self.cat.byte_len()
            + self.x.byte_len()
            + self.shortcut.byte_len()
            + self.attn_in.byte_len()
            + self.dsa_out.byte_len()
            + self.ffn_in.byte_len()
            + self.h_normed.byte_len()
    }
}

/// Pre-allocated GPU GDP snapshots (`max_snaps = 3`) for <0.15ms zero-alloc speculative rollback!
pub struct MetalGdpSnap {
    pub q_conv_len: usize,
    pub k_conv_len: usize,
    pub v_conv_len: usize,
    pub ssm_len: usize,
    pub q_conv: MtlBuf, // [3, 3 * h * d]
    pub k_conv: MtlBuf, // [3, 3 * h * r * d]
    pub v_conv: MtlBuf, // [3, 3 * h * r * v]
    pub ssm: MtlBuf,    // [3, h * v * d]
}

impl MetalGdpSnap {
    pub const MAX_SNAPS: usize = 3;

    pub fn new(p: &MistralParams) -> Result<Self> {
        let conv_len = p.gdp.conv_kernel_size - 1;
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let q_conv_len = conv_len * h * d;
        let k_conv_len = conv_len * h * r * d;
        let v_conv_len = conv_len * h * r * v;
        let ssm_len = h * v * d;
        Ok(Self {
            q_conv_len,
            k_conv_len,
            v_conv_len,
            ssm_len,
            q_conv: MtlBuf::alloc(Self::MAX_SNAPS * q_conv_len * 4)
                .context("MTL GDP snap q_conv")?,
            k_conv: MtlBuf::alloc(Self::MAX_SNAPS * k_conv_len * 4)
                .context("MTL GDP snap k_conv")?,
            v_conv: MtlBuf::alloc(Self::MAX_SNAPS * v_conv_len * 4)
                .context("MTL GDP snap v_conv")?,
            ssm: MtlBuf::alloc(Self::MAX_SNAPS * ssm_len * 4).context("MTL GDP snap ssm")?,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.q_conv.byte_len()
            + self.k_conv.byte_len()
            + self.v_conv.byte_len()
            + self.ssm.byte_len()
    }
}

/// Pre-allocated zero-copy UMA GPU scratch for `T <= 4` speculative verification (allocated once!).
pub struct MetalVerifyScratch {
    pub streams: MtlBuf,
    pub cur: MtlBuf,
    pub shortcut: MtlBuf,
    pub update: MtlBuf,
    pub pre_hidden: MtlBuf,
    pub dense_h: MtlBuf,
    pub gdp_fused: MtlBuf,
    pub gdp_q_conv: MtlBuf,
    pub gdp_k_conv: MtlBuf,
    pub gdp_v_conv: MtlBuf,
    pub gdp_out: MtlBuf,
    pub dsa_q: MtlBuf,
    pub dsa_ik_raw: MtlBuf,
    pub dsa_attn: MtlBuf,
    pub dsa_iq_in: MtlBuf,
    pub dsa_iq: MtlBuf,
    pub dsa_iw: MtlBuf,
    pub dsa_scores_b: MtlBuf,
    pub dsa_sel: MtlBuf,
    pub dsa_part_o: MtlBuf,
    pub dsa_part_m: MtlBuf,
    pub dsa_part_l: MtlBuf,
    pub rlogits: MtlBuf,
    pub lat_in: MtlBuf,
    pub lat_acc: MtlBuf,
    pub lat_norm: MtlBuf,
    pub routed_out: MtlBuf,
    pub sh_h: MtlBuf,
    pub sh_out: MtlBuf,
    pub x_pack: MtlBuf,
    pub hid_pack: MtlBuf,
    pub out_pack: MtlBuf,
    pub slot_tok: MtlBuf,
    pub slot_wt: MtlBuf,
    pub flash_blk_max: MtlBuf,
    pub flash_blk_idx: MtlBuf,
    pub logits_b: Option<MtlBuf>,
}

impl MetalVerifyScratch {
    pub const MAX_T: usize = 4;

    pub fn new(p: &MistralParams) -> Result<Self> {
        let t = Self::MAX_T;
        let dim = p.dim;
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let gdp_fused_rows = h * d + h * r * d + h * r * v + h * r + h + h * v;
        let topk_moe = p.moe.num_experts_per_tok;
        let total_routed = t * topk_moe;
        let n_flash_tg = p.vocab_size.div_ceil(32);
        Ok(Self {
            streams: MtlBuf::alloc(t * p.num_streams() * dim * 4).context("MTL verify streams")?,
            cur: MtlBuf::alloc(t * dim * 4).context("MTL verify cur")?,
            shortcut: MtlBuf::alloc(t * dim * 4).context("MTL verify shortcut")?,
            update: MtlBuf::alloc(t * dim * 4).context("MTL verify update")?,
            pre_hidden: MtlBuf::alloc(t * dim * 4).context("MTL verify pre_hidden")?,
            dense_h: MtlBuf::alloc(t * p.hidden_dim * 4).context("MTL verify dense_h")?,
            gdp_fused: MtlBuf::alloc(t * gdp_fused_rows * 4).context("MTL verify gdp_fused")?,
            gdp_q_conv: MtlBuf::alloc(t * h * d * 4).context("MTL verify gdp_q_conv")?,
            gdp_k_conv: MtlBuf::alloc(t * h * r * d * 4).context("MTL verify gdp_k_conv")?,
            gdp_v_conv: MtlBuf::alloc(t * h * r * v * 4).context("MTL verify gdp_v_conv")?,
            gdp_out: MtlBuf::alloc(t * h * v * 4).context("MTL verify gdp_out")?,
            dsa_q: MtlBuf::alloc(t * p.n_heads * p.head_dim * 4).context("MTL verify dsa_q")?,
            dsa_ik_raw: MtlBuf::alloc(t * p.dsa.head_dim * 4).context("MTL verify dsa_ik_raw")?,
            dsa_attn: MtlBuf::alloc(t * p.n_heads * p.head_dim * 4)
                .context("MTL verify dsa_attn")?,
            dsa_iq_in: MtlBuf::alloc(t * dim * 4).context("MTL verify dsa_iq_in")?,
            dsa_iq: MtlBuf::alloc(t * p.dsa.n_heads * p.dsa.head_dim * 4)
                .context("MTL verify dsa_iq")?,
            dsa_iw: MtlBuf::alloc(t * p.dsa.n_heads * 4).context("MTL verify dsa_iw")?,
            dsa_scores_b: MtlBuf::alloc(t * 4096 * 4).context("MTL verify dsa_scores_b")?,
            dsa_sel: MtlBuf::alloc(t * p.dsa.topk * 4).context("MTL verify dsa_sel")?,
            dsa_part_o: MtlBuf::alloc(t * 16 * p.n_heads * p.head_dim * 4)
                .context("MTL verify dsa_part_o")?,
            dsa_part_m: MtlBuf::alloc(t * 16 * p.n_heads * 4).context("MTL verify dsa_part_m")?,
            dsa_part_l: MtlBuf::alloc(t * 16 * p.n_heads * 4).context("MTL verify dsa_part_l")?,
            rlogits: MtlBuf::alloc(t * p.moe.num_experts * 4).context("MTL verify rlogits")?,
            lat_in: MtlBuf::alloc(t * p.moe.expert_latent_dim * 4).context("MTL verify lat_in")?,
            lat_acc: MtlBuf::alloc(t * p.moe.expert_latent_dim * 4)
                .context("MTL verify lat_acc")?,
            lat_norm: MtlBuf::alloc(t * p.moe.expert_latent_dim * 4)
                .context("MTL verify lat_norm")?,
            routed_out: MtlBuf::alloc(t * dim * 4).context("MTL verify routed_out")?,
            sh_h: MtlBuf::alloc(t * p.moe.expert_hidden_dim * 4).context("MTL verify sh_h")?,
            sh_out: MtlBuf::alloc(t * dim * 4).context("MTL verify sh_out")?,
            x_pack: MtlBuf::alloc(total_routed * p.moe.expert_latent_dim * 4)
                .context("MTL verify x_pack")?,
            hid_pack: MtlBuf::alloc(total_routed * p.moe.expert_hidden_dim * 4)
                .context("MTL verify hid_pack")?,
            out_pack: MtlBuf::alloc(total_routed * p.moe.expert_latent_dim * 4)
                .context("MTL verify out_pack")?,
            slot_tok: MtlBuf::alloc(total_routed * 4).context("MTL verify slot_tok")?,
            slot_wt: MtlBuf::alloc(total_routed * 4).context("MTL verify slot_wt")?,
            flash_blk_max: MtlBuf::alloc(t * n_flash_tg * 4).context("MTL verify flash_blk_max")?,
            flash_blk_idx: MtlBuf::alloc(t * n_flash_tg * 4).context("MTL verify flash_blk_idx")?,
            logits_b: None,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.streams.byte_len()
            + self.cur.byte_len()
            + self.shortcut.byte_len()
            + self.update.byte_len()
            + self.pre_hidden.byte_len()
            + self.dense_h.byte_len()
            + self.gdp_fused.byte_len()
            + self.gdp_q_conv.byte_len()
            + self.gdp_k_conv.byte_len()
            + self.gdp_v_conv.byte_len()
            + self.gdp_out.byte_len()
            + self.dsa_q.byte_len()
            + self.dsa_ik_raw.byte_len()
            + self.dsa_attn.byte_len()
            + self.dsa_iq_in.byte_len()
            + self.dsa_iq.byte_len()
            + self.dsa_iw.byte_len()
            + self.dsa_scores_b.byte_len()
            + self.dsa_sel.byte_len()
            + self.dsa_part_o.byte_len()
            + self.dsa_part_m.byte_len()
            + self.dsa_part_l.byte_len()
            + self.rlogits.byte_len()
            + self.lat_in.byte_len()
            + self.lat_acc.byte_len()
            + self.lat_norm.byte_len()
            + self.routed_out.byte_len()
            + self.sh_h.byte_len()
            + self.sh_out.byte_len()
            + self.x_pack.byte_len()
            + self.hid_pack.byte_len()
            + self.out_pack.byte_len()
            + self.slot_tok.byte_len()
            + self.slot_wt.byte_len()
            + self.flash_blk_max.byte_len()
            + self.flash_blk_idx.byte_len()
            + self.logits_b.as_ref().map_or(0, MtlBuf::byte_len)
    }
}

/// Shared engine-owned Metal scratch arena for continuous batched decode (`B = 2..=max_batch`).
/// Allocated lazily only when `B >= 2`, fully charged to `MemoryAccount::Backend`, and released
/// immediately when dropped or reclaimed on idle/pressure (~16–41 MiB total, zero per-session bloat!).
pub struct MetalBatchDecodeScratch {
    pub max_batch: usize,
    pub streams: MtlBuf,
    pub cur: MtlBuf,
    pub shortcut: MtlBuf,
    pub update: MtlBuf,
    pub pre_hidden: MtlBuf,
    pub dense_h: MtlBuf,
    pub rlogits: MtlBuf,
    pub lat_in: MtlBuf,
    pub lat_acc: MtlBuf,
    pub lat_norm: MtlBuf,
    pub routed_out: MtlBuf,
    pub sh_h: MtlBuf,
    pub sh_out: MtlBuf,
    pub x_pack: MtlBuf,
    pub hid_pack: MtlBuf,
    pub out_pack: MtlBuf,
    pub slot_tok: MtlBuf,
    pub tok_slots: MtlBuf,
    pub tok_wts: MtlBuf,
    pub gdp_fused: MtlBuf,
    pub gdp_q: MtlBuf,
    pub gdp_k: MtlBuf,
    pub gdp_v: MtlBuf,
    pub gdp_out: MtlBuf,
    pub dsa_q: MtlBuf,
    pub dsa_ik_raw: MtlBuf,
    pub dsa_attn: MtlBuf,
    pub dsa_iq_in: MtlBuf,
    pub dsa_iq: MtlBuf,
    pub dsa_iw: MtlBuf,
    pub dsa_scores: MtlBuf,
    pub dsa_topk_scratch: MtlBuf,
    pub dsa_sel: MtlBuf,
    pub dsa_part_o: MtlBuf,
    pub dsa_part_m: MtlBuf,
    pub dsa_part_l: MtlBuf,
    pub flash_blk_max: MtlBuf,
    pub flash_blk_idx: MtlBuf,
    pub logits_b: Option<MtlBuf>,
    pub tok_k_cursor: Vec<usize>,
    pub buckets: Vec<Vec<(usize, f32)>>,
    charged_bytes: u64,
}

impl MetalBatchDecodeScratch {
    pub fn new(p: &MistralParams, max_batch: usize) -> Result<Self> {
        let max_batch = max_batch.clamp(2, 32);
        let dim = p.dim;
        let n_streams = p.num_streams();
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let q_len = h * d;
        let k_len = h * r * d;
        let v_len = h * r * v;
        let gdp_fused_rows = q_len + k_len + v_len + h * r + h + h * v;
        let nh = p.n_heads;
        let hd = p.head_dim;
        let ih = p.dsa.n_heads;
        let id = p.dsa.head_dim;
        let topk_dsa = p.dsa.topk;
        let ne = p.moe.num_experts;
        let topk_moe = p.moe.num_experts_per_tok;
        let lat = p.moe.expert_latent_dim;
        let eh = p.moe.expert_hidden_dim;
        let total_routed = max_batch * topk_moe;
        let n_flash_tg = p.vocab_size.div_ceil(32);

        let est_bytes = ((max_batch * n_streams * dim
            + max_batch * dim * 6
            + max_batch * p.hidden_dim
            + max_batch * ne
            + max_batch * lat * 3
            + max_batch * eh
            + total_routed * (lat * 2 + eh + 3)
            + max_batch * (gdp_fused_rows + q_len + k_len + v_len + h * v)
            + max_batch * (nh * hd * 2 + id + ih * id + ih + topk_dsa)
            + 16384
            + 12800
            + 8 * nh * (hd + 2)
            + max_batch * n_flash_tg * 2) as u64)
            * 4;
        memory::charge_global(
            MemoryAccount::Backend,
            est_bytes,
            "Metal continuous-batch scratch",
        )?;

        let build = (|| -> Result<Self> {
            let alloc = |bytes: usize, label: &str| -> Result<MtlBuf> {
                MtlBuf::alloc(bytes)
                    .with_context(|| format!("MTL batch-decode {label} alloc failed ({bytes} B)"))
            };
            let sc = Self {
                max_batch,
                streams: alloc(max_batch * n_streams * dim * 4, "streams")?,
                cur: alloc(max_batch * dim * 4, "cur")?,
                shortcut: alloc(max_batch * dim * 4, "shortcut")?,
                update: alloc(max_batch * dim * 4, "update")?,
                pre_hidden: alloc(max_batch * dim * 4, "pre_hidden")?,
                dense_h: alloc(max_batch * p.hidden_dim * 4, "dense_h")?,
                rlogits: alloc(max_batch * ne * 4, "rlogits")?,
                lat_in: alloc(max_batch * lat * 4, "lat_in")?,
                lat_acc: alloc(max_batch * lat * 4, "lat_acc")?,
                lat_norm: alloc(max_batch * lat * 4, "lat_norm")?,
                routed_out: alloc(max_batch * dim * 4, "routed_out")?,
                sh_h: alloc(max_batch * eh * 4, "sh_h")?,
                sh_out: alloc(max_batch * dim * 4, "sh_out")?,
                x_pack: alloc(total_routed * lat * 4, "x_pack")?,
                hid_pack: alloc(total_routed * eh * 4, "hid_pack")?,
                out_pack: alloc(total_routed * lat * 4, "out_pack")?,
                slot_tok: alloc(total_routed * 4, "slot_tok")?,
                tok_slots: alloc(total_routed * 4, "tok_slots")?,
                tok_wts: alloc(total_routed * 4, "tok_wts")?,
                gdp_fused: alloc(max_batch * gdp_fused_rows * 4, "gdp_fused")?,
                gdp_q: alloc(max_batch * q_len * 4, "gdp_q")?,
                gdp_k: alloc(max_batch * k_len * 4, "gdp_k")?,
                gdp_v: alloc(max_batch * v_len * 4, "gdp_v")?,
                gdp_out: alloc(max_batch * (h * v) * 4, "gdp_out")?,
                dsa_q: alloc(max_batch * nh * hd * 4, "dsa_q")?,
                dsa_ik_raw: alloc(max_batch * id * 4, "dsa_ik_raw")?,
                dsa_attn: alloc(max_batch * nh * hd * 4, "dsa_attn")?,
                dsa_iq_in: alloc(max_batch * dim * 4, "dsa_iq_in")?,
                dsa_iq: alloc(max_batch * ih * id * 4, "dsa_iq")?,
                dsa_iw: alloc(max_batch * ih * 4, "dsa_iw")?,
                dsa_scores: alloc(16384 * 4, "dsa_scores")?,
                dsa_topk_scratch: alloc(12800 * 4, "dsa_topk_scratch")?,
                dsa_sel: alloc(max_batch * topk_dsa * 4, "dsa_sel")?,
                dsa_part_o: alloc(8 * nh * hd * 4, "dsa_part_o")?,
                dsa_part_m: alloc(8 * nh * 4, "dsa_part_m")?,
                dsa_part_l: alloc(8 * nh * 4, "dsa_part_l")?,
                flash_blk_max: alloc(max_batch * n_flash_tg * 4, "flash_blk_max")?,
                flash_blk_idx: alloc(max_batch * n_flash_tg * 4, "flash_blk_idx")?,
                logits_b: None,
                tok_k_cursor: memory::try_vec(max_batch, 0usize, "batch tok_k_cursor")?,
                buckets: memory::try_vec(ne, Vec::new(), "batch MoE buckets")?,
                charged_bytes: 0,
            };
            Ok(sc)
        })();

        match build {
            Ok(mut sc) => {
                let actual = sc.memory_bytes() as u64;
                if actual > est_bytes {
                    if let Err(e) = memory::charge_global(
                        MemoryAccount::Backend,
                        actual - est_bytes,
                        "Metal continuous-batch scratch",
                    ) {
                        memory::release_global(MemoryAccount::Backend, est_bytes);
                        return Err(e);
                    }
                } else if actual < est_bytes {
                    memory::release_global(MemoryAccount::Backend, est_bytes - actual);
                }
                sc.charged_bytes = actual;
                Ok(sc)
            }
            Err(e) => {
                memory::release_global(MemoryAccount::Backend, est_bytes);
                Err(e)
            }
        }
    }

    pub fn ensure_dsa_scores(&mut self, need_bytes: usize) -> Result<()> {
        if self.dsa_scores.byte_len() >= need_bytes {
            return Ok(());
        }
        let step = 4096 * 4;
        let alloc_bytes = need_bytes.div_ceil(step) * step;
        memory::charge_global(
            MemoryAccount::Backend,
            alloc_bytes as u64,
            "Metal batch dsa_scores growth",
        )?;
        let Some(buf) = MtlBuf::alloc(alloc_bytes) else {
            memory::release_global(MemoryAccount::Backend, alloc_bytes as u64);
            bail!("MTL batch dsa_scores alloc failed ({alloc_bytes} bytes)");
        };
        let old = self.dsa_scores.byte_len();
        self.dsa_scores = buf;
        memory::release_global(MemoryAccount::Backend, old as u64);
        self.charged_bytes = self
            .charged_bytes
            .saturating_add(alloc_bytes as u64)
            .saturating_sub(old as u64);
        Ok(())
    }

    /// Lazily allocate `[n_rows, vocab_size]` logits buffer only when a concurrent batch contains
    /// non-greedy (`temp > 0`) samplers; shrinks/keeps bounded by `max_batch`.
    pub fn ensure_logits_buf(&mut self, n_rows: usize, vocab_size: usize) -> Result<&MtlBuf> {
        let need = n_rows.max(1) * vocab_size * 4;
        let cur = self.logits_b.as_ref().map_or(0, MtlBuf::byte_len);
        if cur < need {
            memory::charge_global(
                MemoryAccount::Backend,
                need as u64,
                "Metal batch logits_b",
            )?;
            let Some(buf) = MtlBuf::alloc(need) else {
                memory::release_global(MemoryAccount::Backend, need as u64);
                bail!("MTL batch logits_b alloc failed ({need} bytes)");
            };
            self.logits_b = Some(buf);
            if cur > 0 {
                memory::release_global(MemoryAccount::Backend, cur as u64);
            }
            self.charged_bytes = self
                .charged_bytes
                .saturating_add(need as u64)
                .saturating_sub(cur as u64);
        }
        Ok(self.logits_b.as_ref().expect("logits_b allocated above"))
    }

    pub fn memory_bytes(&self) -> usize {
        self.streams.byte_len()
            + self.cur.byte_len()
            + self.shortcut.byte_len()
            + self.update.byte_len()
            + self.pre_hidden.byte_len()
            + self.dense_h.byte_len()
            + self.rlogits.byte_len()
            + self.lat_in.byte_len()
            + self.lat_acc.byte_len()
            + self.lat_norm.byte_len()
            + self.routed_out.byte_len()
            + self.sh_h.byte_len()
            + self.sh_out.byte_len()
            + self.x_pack.byte_len()
            + self.hid_pack.byte_len()
            + self.out_pack.byte_len()
            + self.slot_tok.byte_len()
            + self.tok_slots.byte_len()
            + self.tok_wts.byte_len()
            + self.gdp_fused.byte_len()
            + self.gdp_q.byte_len()
            + self.gdp_k.byte_len()
            + self.gdp_v.byte_len()
            + self.gdp_out.byte_len()
            + self.dsa_q.byte_len()
            + self.dsa_ik_raw.byte_len()
            + self.dsa_attn.byte_len()
            + self.dsa_iq_in.byte_len()
            + self.dsa_iq.byte_len()
            + self.dsa_iw.byte_len()
            + self.dsa_scores.byte_len()
            + self.dsa_topk_scratch.byte_len()
            + self.dsa_sel.byte_len()
            + self.dsa_part_o.byte_len()
            + self.dsa_part_m.byte_len()
            + self.dsa_part_l.byte_len()
            + self.flash_blk_max.byte_len()
            + self.flash_blk_idx.byte_len()
            + self.logits_b.as_ref().map_or(0, MtlBuf::byte_len)
    }
}

impl Drop for MetalBatchDecodeScratch {
    fn drop(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::Backend, self.charged_bytes);
            self.charged_bytes = 0;
        }
    }
}

pub struct MetalModelState {
    pub gdp: Vec<MetalGdpState>,
    pub dsa: Vec<MetalDsaState>,
    pub mtp_dsa: MetalDsaState,
    pub sc: MetalScratch,
    pub mtp: Option<MetalMtpScratch>,
    pub verify: Option<MetalVerifyScratch>,
    pub gdp_snaps: Option<Vec<MetalGdpSnap>>,
    backend_charged: u64,
    gdp_state_charged: u64,
}

impl MetalModelState {
    pub fn new(
        p: &MistralParams,
        n_gdp: usize,
        n_dsa: usize,
        reserve_tokens: usize,
        kv_bf16: bool,
    ) -> Result<Self> {
        Self::new_with_kv_cap(p, n_gdp, n_dsa, reserve_tokens, kv_bf16, None)
    }

    pub fn new_with_kv_cap(
        p: &MistralParams,
        n_gdp: usize,
        n_dsa: usize,
        reserve_tokens: usize,
        kv_bf16: bool,
        max_kv_pages_override: Option<usize>,
    ) -> Result<Self> {
        let dim = p.dim;
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let conv_len = p.gdp.conv_kernel_size - 1;
        let topk = p.moe.num_experts_per_tok;
        let gdp_fused_rows = h * d + h * r * d + h * r * v + h * r + h + h * v;

        let mut gdp = memory::try_vec_with_capacity(n_gdp, "Metal GDP layers")?;
        for _ in 0..n_gdp {
            let mut q_conv = MtlBuf::alloc(conv_len * h * d * 4).context("MTL GDP q_conv alloc")?;
            let mut k_conv =
                MtlBuf::alloc(conv_len * h * r * d * 4).context("MTL GDP k_conv alloc")?;
            let mut v_conv =
                MtlBuf::alloc(conv_len * h * r * v * 4).context("MTL GDP v_conv alloc")?;
            let mut ssm = MtlBuf::alloc(h * v * d * 4).context("MTL GDP ssm alloc")?;
            q_conv.as_bytes_mut().fill(0);
            k_conv.as_bytes_mut().fill(0);
            v_conv.as_bytes_mut().fill(0);
            ssm.as_bytes_mut().fill(0);
            gdp.push(MetalGdpState {
                q_head: 0,
                k_head: 0,
                v_head: 0,
                q_conv,
                k_conv,
                v_conv,
                ssm,
            });
        }
        let max_kv_pages = max_kv_pages_override
            .unwrap_or_else(|| resolve_kv_ram_pages_per_layer(n_dsa + 1, kv_bf16));
        let mut dsa = memory::try_vec_with_capacity(n_dsa, "Metal DSA layers")?;
        for _ in 0..n_dsa {
            dsa.push(MetalDsaState::new(
                p,
                reserve_tokens.min(2048),
                max_kv_pages,
                kv_bf16,
            )?);
        }
        let n_flash_tg = p.vocab_size.div_ceil(32);
        let sc = MetalScratch {
            streams: MtlBuf::alloc(p.num_streams() * dim * 4).context("MTL scratch streams")?,
            cur: MtlBuf::alloc(dim * 4).context("MTL scratch cur")?,
            shortcut: MtlBuf::alloc(dim * 4).context("MTL scratch shortcut")?,
            update: MtlBuf::alloc(dim * 4).context("MTL scratch update")?,
            dense_hidden: MtlBuf::alloc(p.hidden_dim * 4).context("MTL scratch dense_hidden")?,
            gdp_fused_out: MtlBuf::alloc(gdp_fused_rows * 4)
                .context("MTL scratch gdp_fused_out")?,
            gdp_q_conv: MtlBuf::alloc(h * d * 4).context("MTL scratch gdp_q_conv")?,
            gdp_k_conv: MtlBuf::alloc(h * r * d * 4).context("MTL scratch gdp_k_conv")?,
            gdp_v_conv: MtlBuf::alloc(h * r * v * 4).context("MTL scratch gdp_v_conv")?,
            gdp_out: MtlBuf::alloc(h * v * 4).context("MTL scratch gdp_out")?,
            dsa_q: MtlBuf::alloc(p.n_heads * p.head_dim * 4).context("MTL scratch dsa_q")?,
            dsa_k: MtlBuf::alloc(p.head_dim * 4).context("MTL scratch dsa_k")?,
            dsa_v: MtlBuf::alloc(p.head_dim * 4).context("MTL scratch dsa_v")?,
            dsa_attn_out: MtlBuf::alloc(p.n_heads * p.head_dim * 4)
                .context("MTL scratch dsa_attn_out")?,
            dsa_idx_k_raw: MtlBuf::alloc(p.dsa.head_dim * 4)
                .context("MTL scratch dsa_idx_k_raw")?,
            dsa_idx_k: MtlBuf::alloc(p.dsa.head_dim * 4).context("MTL scratch dsa_idx_k")?,
            dsa_idx_q_in: MtlBuf::alloc(dim * 4).context("MTL scratch dsa_idx_q_in")?,
            dsa_idx_q: MtlBuf::alloc(p.dsa.n_heads * p.dsa.head_dim * 4)
                .context("MTL scratch dsa_idx_q")?,
            dsa_idx_w: MtlBuf::alloc(p.dsa.n_heads * 4).context("MTL scratch dsa_idx_w")?,
            dsa_scores: MtlBuf::alloc(4096 * 4).context("MTL scratch dsa_scores")?,
            dsa_topk_scratch: MtlBuf::alloc(12800 * 4).context("MTL scratch dsa_topk_scratch")?,
            dsa_sel_idx: MtlBuf::alloc(p.dsa.topk * 4).context("MTL scratch dsa_sel_idx")?,
            dsa_part_o: MtlBuf::alloc(8 * p.n_heads * p.head_dim * 4)
                .context("MTL scratch dsa_part_o")?,
            dsa_part_m: MtlBuf::alloc(8 * p.n_heads * 4).context("MTL scratch dsa_part_m")?,
            dsa_part_l: MtlBuf::alloc(8 * p.n_heads * 4).context("MTL scratch dsa_part_l")?,
            router_logits: MtlBuf::alloc(p.moe.num_experts * 4)
                .context("MTL scratch router_logits")?,
            latent_in: MtlBuf::alloc(p.moe.expert_latent_dim * 4)
                .context("MTL scratch latent_in")?,
            latent_acc: MtlBuf::alloc(p.moe.expert_latent_dim * 4)
                .context("MTL scratch latent_acc")?,
            latent_norm: MtlBuf::alloc(p.moe.expert_latent_dim * 4)
                .context("MTL scratch latent_norm")?,
            routed_out: MtlBuf::alloc(dim * 4).context("MTL scratch routed_out")?,
            shared_hidden: MtlBuf::alloc(p.moe.expert_hidden_dim * 4)
                .context("MTL scratch shared_hidden")?,
            shared_out: MtlBuf::alloc(dim * 4).context("MTL scratch shared_out")?,
            exp_hidden: MtlBuf::alloc(topk * p.moe.expert_hidden_dim * 4)
                .context("MTL scratch exp_hidden")?,
            exp_out: MtlBuf::alloc(topk * p.moe.expert_latent_dim * 4)
                .context("MTL scratch exp_out")?,
            exp_weights: MtlBuf::alloc(topk * 4).context("MTL scratch exp_weights")?,
            exp_top_ids: MtlBuf::alloc(topk.max(32) * 4).context("MTL scratch exp_top_ids")?,
            layer_exp_table: MtlBuf::alloc(p.moe.num_experts * 4 * 8)
                .context("MTL scratch layer_exp_table")?,
            flash_blk_max: MtlBuf::alloc(n_flash_tg * 4).context("MTL scratch flash_blk_max")?,
            flash_blk_idx: MtlBuf::alloc(n_flash_tg * 4).context("MTL scratch flash_blk_idx")?,
            logits: MtlBuf::alloc(p.vocab_size * 4).context("MTL scratch logits")?,
        };
        let mtp_dsa = MetalDsaState::new(p, reserve_tokens.min(512), max_kv_pages, kv_bf16)?;
        let mut metal = Self {
            gdp,
            dsa,
            mtp_dsa,
            sc,
            mtp: None,
            verify: None,
            gdp_snaps: None,
            backend_charged: 0,
            gdp_state_charged: 0,
        };
        let gdp_bytes: u64 = metal
            .gdp
            .iter()
            .map(|g| {
                (g.q_conv.byte_len() + g.k_conv.byte_len() + g.v_conv.byte_len() + g.ssm.byte_len())
                    as u64
            })
            .sum();
        memory::charge_global(MemoryAccount::State, gdp_bytes, "Metal GDP state")?;
        metal.gdp_state_charged = gdp_bytes;
        let sc_bytes = metal.sc.memory_bytes() as u64;
        if let Err(e) = memory::charge_global(MemoryAccount::Backend, sc_bytes, "Metal scratch") {
            memory::release_global(MemoryAccount::State, gdp_bytes);
            metal.gdp_state_charged = 0;
            return Err(e);
        }
        metal.backend_charged = sc_bytes;
        Ok(metal)
    }

    fn add_backend_charge(&mut self, bytes: u64, label: &str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        memory::charge_global(MemoryAccount::Backend, bytes, label)?;
        self.backend_charged = self.backend_charged.saturating_add(bytes);
        Ok(())
    }

    fn release_backend_charge(&mut self, bytes: u64) {
        let b = bytes.min(self.backend_charged);
        if b > 0 {
            memory::release_global(MemoryAccount::Backend, b);
            self.backend_charged -= b;
        }
    }

    /// Grow the single-token DSA score buffer fallibly (evicts/reclaims before failing).
    pub fn ensure_dsa_scores(&mut self, alloc_bytes: usize) -> Result<()> {
        if self.sc.dsa_scores.byte_len() >= alloc_bytes {
            return Ok(());
        }
        memory::charge_global(
            MemoryAccount::Backend,
            alloc_bytes as u64,
            "Metal dsa_scores growth",
        )?;
        let Some(buf) = MtlBuf::alloc(alloc_bytes) else {
            memory::release_global(MemoryAccount::Backend, alloc_bytes as u64);
            bail!("Metal dsa_scores alloc failed ({alloc_bytes} bytes)");
        };
        let old = self.sc.dsa_scores.byte_len();
        self.sc.dsa_scores = buf;
        memory::release_global(MemoryAccount::Backend, old as u64);
        self.backend_charged = self
            .backend_charged
            .saturating_add(alloc_bytes as u64)
            .saturating_sub(old as u64);
        Ok(())
    }

    /// Grow the batched-verify DSA score buffer fallibly.
    pub fn ensure_verify_dsa_scores(&mut self, alloc_bytes: usize) -> Result<()> {
        let Some(vsc) = self.verify.as_mut() else {
            bail!("verify scratch buffers are not initialized");
        };
        if vsc.dsa_scores_b.byte_len() >= alloc_bytes {
            return Ok(());
        }
        memory::charge_global(
            MemoryAccount::Backend,
            alloc_bytes as u64,
            "Metal verify dsa_scores growth",
        )?;
        let Some(buf) = MtlBuf::alloc(alloc_bytes) else {
            memory::release_global(MemoryAccount::Backend, alloc_bytes as u64);
            bail!("Metal verify dsa_scores_b alloc failed ({alloc_bytes} bytes)");
        };
        let old = vsc.dsa_scores_b.byte_len();
        vsc.dsa_scores_b = buf;
        memory::release_global(MemoryAccount::Backend, old as u64);
        self.backend_charged = self
            .backend_charged
            .saturating_add(alloc_bytes as u64)
            .saturating_sub(old as u64);
        Ok(())
    }

    pub fn ensure_logits_buf(&mut self, vocab_size: usize) -> Result<&MtlBuf> {
        let needs = self.verify.as_ref().is_none_or(|v| v.logits_b.is_none());
        if needs {
            let bytes = MetalVerifyScratch::MAX_T * vocab_size * 4;
            self.add_backend_charge(bytes as u64, "Metal verify logits_b")?;
            let Some(buf) = MtlBuf::alloc(bytes) else {
                self.release_backend_charge(bytes as u64);
                bail!("Metal verify logits_b alloc failed ({bytes} bytes)");
            };
            if let Some(vsc) = self.verify.as_mut() {
                vsc.logits_b = Some(buf);
            } else {
                self.release_backend_charge(bytes as u64);
                bail!("verify scratch buffers are not initialized");
            }
        }
        Ok(self
            .verify
            .as_ref()
            .and_then(|v| v.logits_b.as_ref())
            .expect("debug: logits_b initialized above"))
    }

    pub fn ensure_mtp_buffers(&mut self, p: &MistralParams) -> Result<()> {
        if self.mtp.is_none() {
            let mtp = MetalMtpScratch::new(p)?;
            let bytes = mtp.memory_bytes() as u64;
            self.add_backend_charge(bytes, "Metal MTP scratch")?;
            self.mtp = Some(mtp);
        }
        Ok(())
    }

    pub fn ensure_verify_buffers(&mut self, p: &MistralParams) -> Result<()> {
        if self.verify.is_none() {
            let verify = MetalVerifyScratch::new(p)?;
            let bytes = verify.memory_bytes() as u64;
            self.add_backend_charge(bytes, "Metal verify scratch")?;
            self.verify = Some(verify);
        }
        if self.gdp_snaps.is_none() {
            let n_gdp = self.gdp.len();
            let mut snaps = memory::try_vec_with_capacity(n_gdp, "Metal GDP snapshots")?;
            for _ in 0..n_gdp {
                snaps.push(MetalGdpSnap::new(p)?);
            }
            let bytes: u64 = snaps.iter().map(|s| s.memory_bytes() as u64).sum();
            self.add_backend_charge(bytes, "Metal GDP snapshots")?;
            self.gdp_snaps = Some(snaps);
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        for g in &mut self.gdp {
            g.q_head = 0;
            g.k_head = 0;
            g.v_head = 0;
            g.q_conv.as_bytes_mut().fill(0);
            g.k_conv.as_bytes_mut().fill(0);
            g.v_conv.as_bytes_mut().fill(0);
            g.ssm.as_bytes_mut().fill(0);
        }
        for d in &mut self.dsa {
            d.reset();
        }
        self.mtp_dsa.reset();
        // Experiment 14: Trim grown DSA score buffers back to default 4K baseline on reset.
        let mut trim_backend = 0u64;
        if self.sc.dsa_scores.byte_len() > 4096 * 4 {
            let base = 4096 * 4;
            if let Some(b) = MtlBuf::alloc(base) {
                let old = self.sc.dsa_scores.byte_len();
                self.sc.dsa_scores = b;
                trim_backend = trim_backend.saturating_add((old - base) as u64);
            }
        }
        if let Some(ref mut vsc) = self.verify {
            let base_bytes = MetalVerifyScratch::MAX_T * 4096 * 4;
            if vsc.dsa_scores_b.byte_len() > base_bytes {
                if let Some(b) = MtlBuf::alloc(base_bytes) {
                    let old = vsc.dsa_scores_b.byte_len();
                    vsc.dsa_scores_b = b;
                    trim_backend = trim_backend.saturating_add((old - base_bytes) as u64);
                }
            }
        }
        if trim_backend > 0 {
            self.release_backend_charge(trim_backend);
        }
    }
}

impl Drop for MetalModelState {
    fn drop(&mut self) {
        memory::release_global(MemoryAccount::Backend, self.backend_charged);
        memory::release_global(MemoryAccount::State, self.gdp_state_charged);
    }
}

pub(super) fn fill_cpu_dsa_from_metal(cd: &mut DsaLayerState, md: &MetalDsaState) -> Result<()> {
    cd.len = md.len;
    if md.len == 0 {
        cd.k_cache.clear();
        cd.v_cache.clear();
        cd.k_cache_bf16.clear();
        cd.v_cache_bf16.clear();
        cd.idx_k_cache.clear();
        return Ok(());
    }
    cd.ensure_for_tokens(md.len, "CPU DSA cache sync")?;
    let kv_elems = md.len * cd.head_dim;
    let idx_elems = md.len * cd.idx_head_dim;
    if cd.kv_bf16 {
        let _temp = memory::reserve_transient((kv_elems * 8) as u64, "CPU DSA bf16 sync")?;
        let mut kf = memory::try_vec(kv_elems, 0.0f32, "CPU DSA bf16 K temp")?;
        let mut vf = memory::try_vec(kv_elems, 0.0f32, "CPU DSA bf16 V temp")?;
        cd.idx_k_cache.resize(idx_elems, 0.0);
        md.copy_range_to_cpu(0, md.len, &mut kf, &mut vf, &mut cd.idx_k_cache);
        cd.k_cache_bf16.clear();
        cd.k_cache_bf16
            .extend(kf.iter().map(|&x| bf16::from_f32(x).to_bits()));
        cd.v_cache_bf16.clear();
        cd.v_cache_bf16
            .extend(vf.iter().map(|&x| bf16::from_f32(x).to_bits()));
    } else {
        cd.k_cache.resize(kv_elems, 0.0);
        cd.v_cache.resize(kv_elems, 0.0);
        cd.idx_k_cache.resize(idx_elems, 0.0);
        md.copy_range_to_cpu(
            0,
            md.len,
            &mut cd.k_cache,
            &mut cd.v_cache,
            &mut cd.idx_k_cache,
        );
    }
    Ok(())
}

pub(super) fn snapshot_dsa_from_metal(md: &MetalDsaState, kv_bf16: bool) -> Result<DsaLayerState> {
    let len = md.len;
    let kv_elems = len * md.head_dim;
    let idx_elems = len * md.idx_dim;
    if kv_bf16 {
        let mut kf = memory::try_vec(kv_elems, 0.0f32, "snapshot DSA K temp")?;
        let mut vf = memory::try_vec(kv_elems, 0.0f32, "snapshot DSA V temp")?;
        let mut idx = memory::try_vec(idx_elems, 0.0f32, "snapshot DSA idx K")?;
        if len > 0 {
            md.copy_range_to_cpu(0, len, &mut kf, &mut vf, &mut idx);
        }
        let mut k_bf16 = memory::try_vec_with_capacity(kv_elems, "snapshot DSA bf16 K")?;
        k_bf16.extend(kf.iter().map(|&x| bf16::from_f32(x).to_bits()));
        let mut v_bf16 = memory::try_vec_with_capacity(kv_elems, "snapshot DSA bf16 V")?;
        v_bf16.extend(vf.iter().map(|&x| bf16::from_f32(x).to_bits()));
        Ok(DsaLayerState {
            len,
            head_dim: md.head_dim,
            idx_head_dim: md.idx_dim,
            kv_bf16,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_cache_bf16: k_bf16,
            v_cache_bf16: v_bf16,
            idx_k_cache: idx,
            charged_bytes: 0,
        })
    } else {
        let mut k = memory::try_vec(kv_elems, 0.0f32, "snapshot DSA K")?;
        let mut v = memory::try_vec(kv_elems, 0.0f32, "snapshot DSA V")?;
        let mut idx = memory::try_vec(idx_elems, 0.0f32, "snapshot DSA idx K")?;
        if len > 0 {
            md.copy_range_to_cpu(0, len, &mut k, &mut v, &mut idx);
        }
        Ok(DsaLayerState {
            len,
            head_dim: md.head_dim,
            idx_head_dim: md.idx_dim,
            kv_bf16,
            k_cache: k,
            v_cache: v,
            k_cache_bf16: Vec::new(),
            v_cache_bf16: Vec::new(),
            idx_k_cache: idx,
            charged_bytes: 0,
        })
    }
}

pub(super) fn copy_snapshot_dsa_to_metal(md: &mut MetalDsaState, sd: &DsaLayerState) -> Result<()> {
    md.ensure_cap(sd.len.max(1))?;
    md.len = sd.len;
    if sd.len == 0 {
        return Ok(());
    }
    let kv_elems = sd.len * sd.head_dim;
    let idx_elems = sd.len * sd.idx_head_dim;
    if sd.kv_bf16 && !sd.k_cache_bf16.is_empty() {
        anyhow::ensure!(
            sd.k_cache_bf16.len() >= kv_elems
                && sd.v_cache_bf16.len() >= kv_elems
                && sd.idx_k_cache.len() >= idx_elems,
            "bf16 DSA snapshot shape mismatch"
        );
        let _temp = memory::reserve_transient((kv_elems * 8) as u64, "DSA bf16 restore temp")?;
        let mut kf = memory::try_vec(kv_elems, 0.0f32, "DSA bf16 restore K temp")?;
        let mut vf = memory::try_vec(kv_elems, 0.0f32, "DSA bf16 restore V temp")?;
        for i in 0..kv_elems {
            kf[i] = f32::from_bits((sd.k_cache_bf16[i] as u32) << 16);
            vf[i] = f32::from_bits((sd.v_cache_bf16[i] as u32) << 16);
        }
        md.copy_range_from_cpu(0, sd.len, &kf, &vf, &sd.idx_k_cache[..idx_elems])?;
    } else {
        anyhow::ensure!(
            sd.k_cache.len() >= kv_elems
                && sd.v_cache.len() >= kv_elems
                && sd.idx_k_cache.len() >= idx_elems,
            "f32 DSA snapshot shape mismatch"
        );
        md.copy_range_from_cpu(
            0,
            sd.len,
            &sd.k_cache[..kv_elems],
            &sd.v_cache[..kv_elems],
            &sd.idx_k_cache[..idx_elems],
        )?;
    }
    Ok(())
}
