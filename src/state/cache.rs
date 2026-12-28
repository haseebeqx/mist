//! HiState v3 BLAKE3 paged-radix hybrid prefix cache (RAM LRU + disk mmap pages).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use anyhow::Result;
use memmap2::Mmap;

use crate::memory::{self, MemoryAccount};

use super::codec::{blake3_hash, hex16, splitzip_f32_compress, splitzip_f32_decompress};
use super::serialize::{
    deserialize_snapshot, read_blob, read_bytes, read_u32_le, read_u64_le, write_blob,
    write_snapshot,
};
use super::{ModelState, StateSnapshot};

/// Stage 2 + Experiment 9 + Experiment 14: HiState v3 BLAKE3 Paged Radix SSD Prefix Cache.
/// - Exact full-prefix snapshots (`MISTHS02` / `MISTHS03`) with zero-copy `mmap` hydration
/// - 1,024-token hash-chained **Paged Radix SSD pages** (`MISTPGK3` SplitZip KV + `MISTPGG3`
///   Hybrid GDP boundary snapshots) enabling **instant partial-prefix reuse** on branching prompts!
/// - **Bounded RAM LRU (`MAX_RAM_BYTES = 256 MiB`)**: prevents unbounded memory leaks in long-running
///   `mist serve` deployments (oversized snapshots spill to disk-only `mmap`!).
struct PrefixRamState {
    ram: HashMap<[u8; 32], (Vec<u32>, StateSnapshot, usize, u64)>,
    ram_bytes: usize,
    max_ram_bytes: usize,
    access_tick: u64,
}

pub struct HiStatePrefixCache {
    ram: Arc<Mutex<PrefixRamState>>,
    disk_dir: Option<PathBuf>,
    model_fingerprint: [u8; 32],
}

impl Drop for HiStatePrefixCache {
    fn drop(&mut self) {
        if let Ok(mut g) = self.ram.lock() {
            let bytes = g.ram_bytes as u64;
            if bytes > 0 {
                memory::release_global(MemoryAccount::PrefixRam, bytes);
            }
            g.ram.clear();
            g.ram_bytes = 0;
        }
    }
}

impl StateSnapshot {
    pub fn approx_memory_bytes(&self) -> usize {
        let gdp_b: usize = self.gdp.iter().map(|g| g.memory_bytes()).sum();
        let dsa_b: usize = self.dsa.iter().map(|d| d.memory_bytes()).sum();
        gdp_b + dsa_b + self.mtp_dsa.memory_bytes() + self.last_hidden_pre_norm.len() * 4
    }
}

impl HiStatePrefixCache {
    pub const RADIX_PAGE_TOKENS: usize = 1024;
    pub const DEFAULT_MAX_RAM_BYTES: usize = 256 * 1024 * 1024;

    pub fn new(disk_dir: Option<PathBuf>) -> Self {
        Self::with_max_ram_bytes(disk_dir, Self::DEFAULT_MAX_RAM_BYTES)
    }

    pub fn with_model_fingerprint(
        disk_dir: Option<PathBuf>,
        max_ram_bytes: usize,
        model_fingerprint: [u8; 32],
    ) -> Self {
        let mut cache = Self::with_max_ram_bytes(disk_dir, max_ram_bytes);
        cache.model_fingerprint = model_fingerprint;
        cache
    }

    pub fn model_fingerprint(&self) -> &[u8; 32] {
        &self.model_fingerprint
    }

    /// Compute a stable 256-bit BLAKE3 fingerprint for a checkpoint directory (`params.json`
    /// contents + `tekken.json` length + sorted `*.safetensors` names and byte lengths) so
    /// different models/checkpoints sharing `~/.cache/mist/prefix-cache` can never collide.
    pub fn compute_model_fingerprint(model_dir: &std::path::Path) -> [u8; 32] {
        let mut buf = Vec::with_capacity(4096);
        buf.extend_from_slice(b"MIST_MODEL_FP_V1\0");
        if let Ok(params_bytes) = fs::read(model_dir.join("params.json")) {
            buf.extend_from_slice(&(params_bytes.len() as u64).to_le_bytes());
            buf.extend_from_slice(&params_bytes);
        }
        if let Ok(md) = fs::metadata(model_dir.join("tekken.json")) {
            buf.extend_from_slice(&md.len().to_le_bytes());
        }
        if let Ok(rd) = fs::read_dir(model_dir) {
            let mut shards: Vec<(String, u64)> = Vec::new();
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                    if let (Some(name), Ok(md)) =
                        (p.file_name().and_then(|n| n.to_str()), ent.metadata())
                    {
                        shards.push((name.to_string(), md.len()));
                    }
                }
            }
            shards.sort();
            buf.extend_from_slice(&(shards.len() as u64).to_le_bytes());
            for (name, len) in shards {
                buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
                buf.extend_from_slice(name.as_bytes());
                buf.extend_from_slice(&len.to_le_bytes());
            }
        }
        blake3_hash(&buf)
    }

    /// True when 1,024-token radix pages can be persisted to disk (requires 1,024-token
    /// prefill chunk boundaries so each page boundary emits an exact snapshot).
    pub fn has_disk_cache(&self) -> bool {
        self.disk_dir.is_some()
    }

    pub fn with_max_ram_bytes(disk_dir: Option<PathBuf>, max_ram_bytes: usize) -> Self {
        if let Some(ref dir) = disk_dir {
            let _ = fs::create_dir_all(dir);
        }
        let ram = Arc::new(Mutex::new(PrefixRamState {
            ram: HashMap::new(),
            ram_bytes: 0,
            max_ram_bytes,
            access_tick: 0,
        }));
        if let Some(mgr) = memory::global() {
            let weak: Weak<Mutex<PrefixRamState>> = Arc::downgrade(&ram);
            mgr.register_reclaimer(MemoryAccount::PrefixRam, move |need| {
                let Some(ram) = weak.upgrade() else {
                    return 0;
                };
                let Ok(mut g) = ram.lock() else {
                    return 0;
                };
                let mut freed = 0u64;
                while freed < need {
                    let victim = g
                        .ram
                        .iter()
                        .min_by_key(|(_, (_, _, _, tick))| *tick)
                        .map(|(k, (_, _, bytes, _))| (*k, *bytes));
                    let Some((key, bytes)) = victim else {
                        break;
                    };
                    if let Some((_, _, old_bytes, _)) = g.ram.remove(&key) {
                        g.ram_bytes = g.ram_bytes.saturating_sub(old_bytes);
                        freed = freed.saturating_add(old_bytes as u64);
                    } else {
                        break;
                    }
                    let _ = bytes;
                }
                freed
            });
        }
        Self {
            ram,
            disk_dir,
            model_fingerprint: [0u8; 32],
        }
    }

    #[allow(dead_code)]
    pub fn ram_resident_bytes(&self) -> usize {
        self.ram.lock().map(|g| g.ram_bytes).unwrap_or(0)
    }

    #[allow(dead_code)]
    pub fn ram_entry_count(&self) -> usize {
        self.ram.lock().map(|g| g.ram.len()).unwrap_or(0)
    }

    pub fn hash_tokens_blake3(tokens: &[u32]) -> [u8; 32] {
        let bytes =
            unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, tokens.len() * 4) };
        blake3_hash(bytes)
    }

    pub fn hash_tokens_with_seed(seed: &[u8; 32], tokens: &[u32]) -> [u8; 32] {
        if *seed == [0u8; 32] {
            return Self::hash_tokens_blake3(tokens);
        }
        let mut buf = Vec::with_capacity(32 + tokens.len() * 4);
        buf.extend_from_slice(seed);
        for &t in tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        blake3_hash(&buf)
    }

    /// Hash-chain page `p`: `BLAKE3(prev_key || page_tokens_le)` (exact Radix Tree chain!).
    pub fn chain_page_key(prev: &[u8; 32], page_tokens: &[u32]) -> Result<[u8; 32]> {
        let mut buf =
            memory::try_vec_with_capacity(32 + page_tokens.len() * 4, "radix page key bytes")?;
        buf.extend_from_slice(prev);
        for &t in page_tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        Ok(blake3_hash(&buf))
    }

    fn legacy_hash_tokens(tokens: &[u32]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &t in tokens {
            h ^= t as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    fn write_radix_kv_page(
        dir: &std::path::Path,
        key: &[u8; 32],
        start_tok: usize,
        state: &ModelState,
    ) -> Result<()> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let end_tok = start_tok + pt;
        let tag = hex16(key);
        let kv_path = dir.join(format!("page_{tag}_kv.bin"));
        if kv_path.exists() {
            return Ok(());
        }

        // Stream ONLY this page's 1,024 tokens of DSA KV + mtp_dsa KV via SplitZip F32!
        let kv_tmp = kv_path.with_extension("tmp");
        {
            let f = File::create(&kv_tmp)?;
            let mut w = BufWriter::with_capacity(1024 * 1024, f);
            w.write_all(b"MISTPGK3")?;
            w.write_all(key)?;
            w.write_all(&(pt as u32).to_le_bytes())?;
            if let Some(ref m) = state.metal {
                w.write_all(&(m.dsa.len() as u32).to_le_bytes())?;
                let mut k_tmp = memory::try_vec(pt * 256, 0.0f32, "radix page K temp")?;
                let mut v_tmp = memory::try_vec(pt * 256, 0.0f32, "radix page V temp")?;
                let mut ik_tmp = memory::try_vec(pt * 128, 0.0f32, "radix page idx K temp")?;
                for md in &m.dsa {
                    md.copy_range_to_cpu(start_tok, pt, &mut k_tmp, &mut v_tmp, &mut ik_tmp);
                    write_blob(&mut w, &splitzip_f32_compress(&k_tmp)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(&v_tmp)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(&ik_tmp)?)?;
                }
                let has_mtp = m.mtp_dsa.len >= end_tok;
                w.write_all(&[if has_mtp { 1 } else { 0 }])?;
                if has_mtp {
                    m.mtp_dsa
                        .copy_range_to_cpu(start_tok, pt, &mut k_tmp, &mut v_tmp, &mut ik_tmp);
                    write_blob(&mut w, &splitzip_f32_compress(&k_tmp)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(&v_tmp)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(&ik_tmp)?)?;
                }
            } else {
                w.write_all(&(state.dsa.len() as u32).to_le_bytes())?;
                for cd in &state.dsa {
                    let k_sl = &cd.k_cache[start_tok * cd.head_dim..end_tok * cd.head_dim];
                    let v_sl = &cd.v_cache[start_tok * cd.head_dim..end_tok * cd.head_dim];
                    let ik_sl =
                        &cd.idx_k_cache[start_tok * cd.idx_head_dim..end_tok * cd.idx_head_dim];
                    write_blob(&mut w, &splitzip_f32_compress(k_sl)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(v_sl)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(ik_sl)?)?;
                }
                let has_mtp = state.mtp_dsa.len >= end_tok;
                w.write_all(&[if has_mtp { 1 } else { 0 }])?;
                if has_mtp {
                    let cd = &state.mtp_dsa;
                    let k_sl = &cd.k_cache[start_tok * cd.head_dim..end_tok * cd.head_dim];
                    let v_sl = &cd.v_cache[start_tok * cd.head_dim..end_tok * cd.head_dim];
                    let ik_sl =
                        &cd.idx_k_cache[start_tok * cd.idx_head_dim..end_tok * cd.idx_head_dim];
                    write_blob(&mut w, &splitzip_f32_compress(k_sl)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(v_sl)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(ik_sl)?)?;
                }
            }
            w.flush()?;
        }
        fs::rename(&kv_tmp, &kv_path)?;
        Ok(())
    }

    /// Save one 1,024-token BLAKE3-chained Radix Page (`page_<hash>_kv.bin` SplitZip F32 KV
    /// and `page_<hash>_gdp.bin` Hybrid GDP boundary snapshot) directly from `state`.
    /// Called at every 1,024-token prefill chunk boundary so branching prompts reuse all matching
    /// pages. If any earlier page in the chain is missing its KV file on disk (e.g. restored from
    /// an exact snapshot or skipped under transient pressure), backfills its KV directly from
    /// `state` so the full chain up to `prefix_so_far.len()` remains restorable.
    pub fn save_radix_page(
        &self,
        prefix_so_far: &[u32],
        prev_key: &[u8; 32],
        state: &ModelState,
    ) -> Result<[u8; 32]> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let end_tok = prefix_so_far.len();
        let start_tok = end_tok - pt;
        let page_tokens = &prefix_so_far[start_tok..end_tok];
        let key = Self::chain_page_key(prev_key, page_tokens)?;
        let Some(ref dir) = self.disk_dir else {
            return Ok(key);
        };
        let tag = hex16(&key);
        let kv_path = dir.join(format!("page_{tag}_kv.bin"));
        let gdp_path = dir.join(format!("page_{tag}_gdp.bin"));
        let prior_missing = start_tok > 0
            && !dir
                .join(format!("page_{}_kv.bin", hex16(prev_key)))
                .exists();
        if kv_path.exists() && gdp_path.exists() && !prior_missing {
            return Ok(key);
        }

        // Reserve transient budget for the bounded per-page staging buffers before allocating.
        // Each layer is compressed and streamed to disk one at a time (no giant in-RAM page Vec).
        let scratch_bytes = (pt * (256 * 2 + 128) * 8 + 4 * 1024 * 1024) as u64;
        let _transient = memory::reserve_transient(scratch_bytes, "radix page save")?;

        // Backfill any missing earlier KV pages from `state` so the chain is contiguous on disk.
        if prior_missing {
            let mut chain = self.model_fingerprint;
            for p in 0..(start_tok / pt) {
                chain = Self::chain_page_key(&chain, &prefix_so_far[p * pt..(p + 1) * pt])?;
                Self::write_radix_kv_page(dir, &chain, p * pt, state)?;
            }
        }

        // 1. Stream ONLY this page's 1,024 tokens of DSA KV + mtp_dsa KV via SplitZip F32!
        Self::write_radix_kv_page(dir, &key, start_tok, state)?;

        // 2. Stream Hybrid GDP Boundary Snapshot at `end_tok` via SplitZip F32!
        Self::write_radix_gdp_checkpoint(dir, &key, end_tok, state)?;
        Self::prune_disk_cache_if_needed(dir);
        Ok(key)
    }

    fn write_radix_gdp_checkpoint(
        dir: &std::path::Path,
        key: &[u8; 32],
        end_tok: usize,
        state: &ModelState,
    ) -> Result<()> {
        let tag = hex16(key);
        let gdp_path = dir.join(format!("page_{tag}_gdp.bin"));
        if gdp_path.exists() {
            return Ok(());
        }
        let gdp_tmp = gdp_path.with_extension("tmp");
        {
            let f = File::create(&gdp_tmp)?;
            let mut w = BufWriter::with_capacity(1024 * 1024, f);
            w.write_all(b"MISTPGG3")?;
            w.write_all(key)?;
            w.write_all(&(end_tok as u64).to_le_bytes())?;
            if let Some(ref m) = state.metal {
                w.write_all(&(m.gdp.len() as u32).to_le_bytes())?;
                for mg in &m.gdp {
                    w.write_all(&mg.q_head.to_le_bytes())?;
                    w.write_all(&mg.k_head.to_le_bytes())?;
                    w.write_all(&mg.v_head.to_le_bytes())?;
                    write_blob(&mut w, &splitzip_f32_compress(mg.q_conv.as_f32())?)?;
                    write_blob(&mut w, &splitzip_f32_compress(mg.k_conv.as_f32())?)?;
                    write_blob(&mut w, &splitzip_f32_compress(mg.v_conv.as_f32())?)?;
                    write_blob(&mut w, &splitzip_f32_compress(mg.ssm.as_f32())?)?;
                }
            } else {
                w.write_all(&(state.gdp.len() as u32).to_le_bytes())?;
                for cg in &state.gdp {
                    w.write_all(&(cg.q_head as u32).to_le_bytes())?;
                    w.write_all(&(cg.k_head as u32).to_le_bytes())?;
                    w.write_all(&(cg.v_head as u32).to_le_bytes())?;
                    write_blob(&mut w, &splitzip_f32_compress(&cg.q_conv)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(&cg.k_conv)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(&cg.v_conv)?)?;
                    write_blob(&mut w, &splitzip_f32_compress(&cg.ssm)?)?;
                }
            }
            write_blob(
                &mut w,
                &splitzip_f32_compress(&state.scratch.last_hidden_pre_norm)?,
            )?;
            w.flush()?;
        }
        fs::rename(&gdp_tmp, &gdp_path)?;
        Ok(())
    }

    /// Exp 27: Emit all completed 1,024-token `_kv.bin` radix pages across `[prev_pos .. end_tok)`
    /// after a balanced 4K-8K prefill chunk, plus a strided `_gdp.bin` checkpoint at `end_tok`
    /// (every chunk `<= 64K`, whenever crossing a `16K` boundary beyond `64K`, or whenever
    /// `force_gdp` is true) provided `state.pos == end_tok`.
    pub fn save_radix_chunk_range(
        &self,
        prefix_so_far: &[u32],
        prev_pos: usize,
        prev_key: &[u8; 32],
        state: &ModelState,
        force_gdp: bool,
    ) -> Result<[u8; 32]> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let end_tok = prefix_so_far.len();
        debug_assert!(end_tok.is_multiple_of(pt) && prev_pos.is_multiple_of(pt));
        if end_tok <= prev_pos {
            return Ok(*prev_key);
        }
        let Some(ref dir) = self.disk_dir else {
            let mut key = *prev_key;
            for s in (prev_pos..end_tok).step_by(pt) {
                key = Self::chain_page_key(&key, &prefix_so_far[s..s + pt])?;
            }
            return Ok(key);
        };

        let scratch_bytes = (pt * (256 * 2 + 128) * 8 + 4 * 1024 * 1024) as u64;
        let _transient = memory::reserve_transient(scratch_bytes, "radix chunk range save")?;

        // Backfill missing earlier KV pages if restored from a non-radix snapshot.
        let prior_missing = prev_pos > 0
            && !dir
                .join(format!("page_{}_kv.bin", hex16(prev_key)))
                .exists();
        if prior_missing {
            let mut chain = self.model_fingerprint;
            for p in 0..(prev_pos / pt) {
                chain = Self::chain_page_key(&chain, &prefix_so_far[p * pt..(p + 1) * pt])?;
                Self::write_radix_kv_page(dir, &chain, p * pt, state)?;
            }
        }

        let mut key = *prev_key;
        for s in (prev_pos..end_tok).step_by(pt) {
            key = Self::chain_page_key(&key, &prefix_so_far[s..s + pt])?;
            Self::write_radix_kv_page(dir, &key, s, state)?;
        }

        let crossed_16k = (end_tok / 16_384) > (prev_pos / 16_384);
        let want_gdp = force_gdp || end_tok <= 65_536 || crossed_16k;
        if want_gdp && state.pos == end_tok {
            Self::write_radix_gdp_checkpoint(dir, &key, end_tok, state)?;
        }
        Self::prune_disk_cache_if_needed(dir);
        Ok(key)
    }

    /// Exp 27: Bounded mtime-LRU disk quota for `HiState v3` (`MIST_PREFIX_CACHE_MAX_GB`, default 64 GiB).
    fn prune_disk_cache_if_needed(dir: &std::path::Path) {
        let max_gb: u64 = std::env::var("MIST_PREFIX_CACHE_MAX_GB")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(64);
        if max_gb == 0 {
            return;
        }
        let max_bytes = max_gb.saturating_mul(1024 * 1024 * 1024);
        let Ok(rd) = fs::read_dir(dir) else { return };
        let mut files: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = Vec::new();
        let mut total: u64 = 0;
        for ent in rd.flatten() {
            let p = ent.path();
            if p.extension().and_then(|e| e.to_str()) != Some("bin") {
                continue;
            }
            if let Ok(md) = ent.metadata() {
                if md.is_file() {
                    let len = md.len();
                    total = total.saturating_add(len);
                    let mt = md.modified().unwrap_or(std::time::UNIX_EPOCH);
                    files.push((mt, len, p));
                }
            }
        }
        if total <= max_bytes {
            return;
        }
        files.sort_by_key(|(mt, _, _)| *mt);
        let target = (max_bytes * 9) / 10;
        for (_, len, p) in files {
            if total <= target {
                break;
            }
            if fs::remove_file(&p).is_ok() {
                total = total.saturating_sub(len);
            }
        }
    }

    fn try_restore_exact_disk(
        &self,
        dir: &std::path::Path,
        prefix: &[u32],
        state: &mut ModelState,
    ) -> Result<bool> {
        let b3 = Self::hash_tokens_with_seed(&self.model_fingerprint, prefix);
        let b3_path = dir.join(format!("histate_b3_{}_{}.bin", hex16(&b3), prefix.len()));
        if let Ok(file) = File::open(&b3_path) {
            if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                match self.try_restore_deserialized(&mmap, prefix, state) {
                    Ok(true) => return Ok(true),
                    Ok(false) => {}
                    Err(e) if memory::is_allocation_error(&e) => {
                        state.reset();
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        // Only fall back to un-fingerprinted legacy snapshot filenames when no model fingerprint is set.
        if self.model_fingerprint == [0u8; 32] {
            let leg_h = Self::legacy_hash_tokens(prefix);
            let leg_path = dir.join(format!("histate_{:016x}_{}.bin", leg_h, prefix.len()));
            if let Ok(file) = File::open(&leg_path) {
                if let Ok(mmap) = unsafe { Mmap::map(&file) } {
                    match self.try_restore_deserialized(&mmap, prefix, state) {
                        Ok(true) => return Ok(true),
                        Ok(false) => {}
                        Err(e) if memory::is_allocation_error(&e) => {
                            state.reset();
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        }
        Ok(false)
    }

    /// Walk BLAKE3-chained 1,024-token radix pages on disk. Intermediate pages only need their
    /// KV file (`page_<tag>_kv.bin`); the terminal page must also have its GDP boundary snapshot
    /// (`page_<tag>_gdp.bin`).
    fn find_radix_page_keys(
        &self,
        dir: &std::path::Path,
        prompt_ids: &[u32],
        max_pages: usize,
    ) -> Result<Vec<[u8; 32]>> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let mut matched_keys = memory::try_vec_with_capacity(max_pages, "radix matched keys")?;
        let mut prev_key = self.model_fingerprint;
        let mut best_valid_len = 0usize;
        for p in 0..max_pages {
            let page_toks = &prompt_ids[p * pt..(p + 1) * pt];
            let key = Self::chain_page_key(&prev_key, page_toks)?;
            let tag = hex16(&key);
            let kv_path = dir.join(format!("page_{tag}_kv.bin"));
            if !kv_path.exists() {
                break;
            }
            matched_keys.push(key);
            let gdp_path = dir.join(format!("page_{tag}_gdp.bin"));
            if gdp_path.exists() {
                best_valid_len = matched_keys.len();
            }
            prev_key = key;
        }
        matched_keys.truncate(best_valid_len);
        Ok(matched_keys)
    }

    /// Find the longest cached exact OR partial-page radix prefix strictly shorter than
    /// `prompt_ids` and hydrate it directly into `state` (zero-copy `mmap` hydration on SSD!).
    pub fn try_restore_longest(&self, prompt_ids: &[u32], state: &mut ModelState) -> Result<usize> {
        if prompt_ids.len() < 2 {
            return Ok(0);
        }
        let prefix = &prompt_ids[..prompt_ids.len() - 1];

        // 1. Scan in-RAM exact prefixes first, but do not return early if disk may hold a
        //    longer exact snapshot or longer BLAKE3-chained radix page prefix.
        let mut best_ram_len = 0usize;
        let mut best_ram_key: Option<[u8; 32]> = None;
        if let Ok(g) = self.ram.lock() {
            for (key, (stored_ids, _, _, _)) in g.ram.iter() {
                let l = stored_ids.len();
                if l > best_ram_len
                    && l < prompt_ids.len()
                    && &prompt_ids[..l] == stored_ids.as_slice()
                {
                    best_ram_len = l;
                    best_ram_key = Some(*key);
                }
            }
        }

        // Exact full-prefix hit in RAM cannot be beaten in length; restore immediately.
        if best_ram_len == prefix.len() {
            if let Some(key) = best_ram_key.take() {
                if self.restore_ram_entry(&key, state)? {
                    return Ok(best_ram_len);
                }
                best_ram_len = 0;
            }
        }

        let mut tried_radix = false;
        if let Some(ref dir) = self.disk_dir {
            // 2. Check exact full-prefix SSD snapshot (`MISTHS03` BLAKE3 or legacy `MISTHS02`) via mmap!
            if prefix.len() > best_ram_len && self.try_restore_exact_disk(dir, prefix, state)? {
                return Ok(prefix.len());
            }

            // 3. Walk BLAKE3-chained 1,024-token Paged Radix SSD cache when it can beat RAM.
            let pt = Self::RADIX_PAGE_TOKENS;
            let max_pages = prefix.len() / pt;
            if max_pages * pt > best_ram_len {
                tried_radix = true;
                let matched_keys = self.find_radix_page_keys(dir, prompt_ids, max_pages)?;
                let radix_len = matched_keys.len() * pt;
                if radix_len > best_ram_len {
                    match self.hydrate_radix_pages(dir, &matched_keys, state) {
                        Ok(()) => return Ok(radix_len),
                        Err(_) => state.reset(),
                    }
                }
            }
        }

        // 4. Restore the longest in-RAM prefix when nothing longer was restored from disk.
        if let Some(key) = best_ram_key {
            if self.restore_ram_entry(&key, state)? {
                return Ok(best_ram_len);
            }
            // RAM entry was evicted or could not be restored; fall back to disk radix pages.
            if !tried_radix {
                if let Some(ref dir) = self.disk_dir {
                    let pt = Self::RADIX_PAGE_TOKENS;
                    let max_pages = prefix.len() / pt;
                    if max_pages > 0 {
                        let matched_keys = self.find_radix_page_keys(dir, prompt_ids, max_pages)?;
                        if !matched_keys.is_empty() {
                            match self.hydrate_radix_pages(dir, &matched_keys, state) {
                                Ok(()) => return Ok(matched_keys.len() * pt),
                                Err(_) => state.reset(),
                            }
                        }
                    }
                }
            }
        }

        Ok(0)
    }

    fn try_restore_deserialized(
        &self,
        mmap: &[u8],
        prefix: &[u32],
        state: &mut ModelState,
    ) -> Result<bool> {
        let snap = match deserialize_snapshot(mmap, prefix) {
            Ok(s) => s,
            Err(e) if memory::is_allocation_error(&e) => return Ok(false),
            Err(_) => return Ok(false),
        };
        let bytes = snap.approx_memory_bytes() as u64;
        let _guard = match memory::reserve_transient(bytes, "prefix snapshot restore") {
            Ok(g) => g,
            Err(e) if memory::is_allocation_error(&e) => return Ok(false),
            Err(e) => return Err(e),
        };
        match state.restore(&snap) {
            Ok(()) => Ok(true),
            Err(e) if memory::is_allocation_error(&e) => {
                state.reset();
                Ok(false)
            }
            Err(e) => Err(e),
        }
    }

    fn restore_ram_entry(&self, key: &[u8; 32], state: &mut ModelState) -> Result<bool> {
        let taken = {
            let mut g = self
                .ram
                .lock()
                .map_err(|_| anyhow::anyhow!("prefix cache lock poisoned"))?;
            let Some(entry) = g.ram.remove(key) else {
                return Ok(false);
            };
            g.ram_bytes = g.ram_bytes.saturating_sub(entry.2);
            entry
        };
        let (ids, snap, bytes, _) = taken;
        let len = ids.len();
        memory::release_global(MemoryAccount::PrefixRam, bytes as u64);
        let _guard = match memory::reserve_transient(bytes as u64, "prefix RAM restore temp") {
            Ok(g) => g,
            Err(e) if memory::is_allocation_error(&e) => return Ok(false),
            Err(e) => return Err(e),
        };
        let restore_res = state.restore(&snap);
        drop(_guard);
        match restore_res {
            Ok(()) => {}
            Err(e) if memory::is_allocation_error(&e) => {
                state.reset();
                return Ok(false);
            }
            Err(e) => return Err(e),
        }
        if let Err(e) = self.insert_ram_bounded(*key, ids, snap) {
            if memory::is_allocation_error(&e) {
                return Ok(true);
            }
            return Err(e);
        }
        Ok(len > 0)
    }

    fn hydrate_radix_pages(
        &self,
        dir: &std::path::Path,
        keys: &[[u8; 32]],
        state: &mut ModelState,
    ) -> Result<()> {
        let pt = Self::RADIX_PAGE_TOKENS;
        let total_toks = keys.len() * pt;
        state.reset();
        let scratch_bytes = (pt * (256 * 2 + 128) * 4 + 2 * 1024 * 1024) as u64;
        let _scratch_guard = memory::reserve_transient(scratch_bytes, "radix hydrate scratch")?;
        let mut k_tmp = memory::try_vec(pt * 256, 0.0f32, "radix hydrate K temp")?;
        let mut v_tmp = memory::try_vec(pt * 256, 0.0f32, "radix hydrate V temp")?;
        let mut ik_tmp = memory::try_vec(pt * 128, 0.0f32, "radix hydrate idx K temp")?;

        if let Some(ref mut m) = state.metal {
            for md in &mut m.dsa {
                md.ensure_cap(total_toks)?;
            }
            m.mtp_dsa.ensure_cap(total_toks)?;
        } else {
            for cd in &mut state.dsa {
                cd.ensure_for_tokens(total_toks, "prefix CPU KV hydrate")?;
            }
            state
                .mtp_dsa
                .ensure_for_tokens(total_toks, "prefix CPU KV hydrate")?;
        }

        for (pi, key) in keys.iter().enumerate() {
            let tag = hex16(key);
            let f = File::open(dir.join(format!("page_{tag}_kv.bin")))?;
            let mmap = unsafe { Mmap::map(&f)? };
            anyhow::ensure!(mmap.len() >= 48 && &mmap[0..8] == b"MISTPGK3");
            anyhow::ensure!(&mmap[8..40] == key);
            let mut pos = 40usize;
            let file_pt = read_u32_le(&mmap, &mut pos)? as usize;
            anyhow::ensure!(file_pt == pt);
            let n_dsa = read_u32_le(&mmap, &mut pos)? as usize;
            let start_tok = pi * pt;

            if let Some(ref mut m) = state.metal {
                anyhow::ensure!(n_dsa == m.dsa.len());
                for md in &mut m.dsa {
                    let kb = read_blob(&mmap, &mut pos)?;
                    let vb = read_blob(&mmap, &mut pos)?;
                    let ikb = read_blob(&mmap, &mut pos)?;
                    splitzip_f32_decompress(kb, &mut k_tmp)?;
                    splitzip_f32_decompress(vb, &mut v_tmp)?;
                    splitzip_f32_decompress(ikb, &mut ik_tmp)?;
                    md.copy_range_from_cpu(start_tok, pt, &k_tmp, &v_tmp, &ik_tmp)?;
                    md.len = start_tok + pt;
                }
                let has_mtp = read_bytes(&mmap, &mut pos, 1)?[0] != 0;
                if has_mtp {
                    let kb = read_blob(&mmap, &mut pos)?;
                    let vb = read_blob(&mmap, &mut pos)?;
                    let ikb = read_blob(&mmap, &mut pos)?;
                    splitzip_f32_decompress(kb, &mut k_tmp)?;
                    splitzip_f32_decompress(vb, &mut v_tmp)?;
                    splitzip_f32_decompress(ikb, &mut ik_tmp)?;
                    m.mtp_dsa
                        .copy_range_from_cpu(start_tok, pt, &k_tmp, &v_tmp, &ik_tmp)?;
                    m.mtp_dsa.len = start_tok + pt;
                }
            } else {
                anyhow::ensure!(n_dsa == state.dsa.len());
                for cd in &mut state.dsa {
                    let kb = read_blob(&mmap, &mut pos)?;
                    let vb = read_blob(&mmap, &mut pos)?;
                    let ikb = read_blob(&mmap, &mut pos)?;
                    let mut kt = memory::try_vec(pt * cd.head_dim, 0.0f32, "radix hydrate CPU K")?;
                    let mut vt = memory::try_vec(pt * cd.head_dim, 0.0f32, "radix hydrate CPU V")?;
                    let mut ikt =
                        memory::try_vec(pt * cd.idx_head_dim, 0.0f32, "radix hydrate CPU idx K")?;
                    splitzip_f32_decompress(kb, &mut kt)?;
                    splitzip_f32_decompress(vb, &mut vt)?;
                    splitzip_f32_decompress(ikb, &mut ikt)?;
                    cd.k_cache.extend_from_slice(&kt);
                    cd.v_cache.extend_from_slice(&vt);
                    cd.idx_k_cache.extend_from_slice(&ikt);
                    cd.len = start_tok + pt;
                }
                let has_mtp = read_bytes(&mmap, &mut pos, 1)?[0] != 0;
                if has_mtp {
                    let cd = &mut state.mtp_dsa;
                    let kb = read_blob(&mmap, &mut pos)?;
                    let vb = read_blob(&mmap, &mut pos)?;
                    let ikb = read_blob(&mmap, &mut pos)?;
                    let mut kt = memory::try_vec(pt * cd.head_dim, 0.0f32, "radix hydrate CPU K")?;
                    let mut vt = memory::try_vec(pt * cd.head_dim, 0.0f32, "radix hydrate CPU V")?;
                    let mut ikt =
                        memory::try_vec(pt * cd.idx_head_dim, 0.0f32, "radix hydrate CPU idx K")?;
                    splitzip_f32_decompress(kb, &mut kt)?;
                    splitzip_f32_decompress(vb, &mut vt)?;
                    splitzip_f32_decompress(ikb, &mut ikt)?;
                    cd.k_cache.extend_from_slice(&kt);
                    cd.v_cache.extend_from_slice(&vt);
                    cd.idx_k_cache.extend_from_slice(&ikt);
                    cd.len = start_tok + pt;
                }
            }
        }

        // Hydrate ONLY the last matched page's Hybrid GDP Boundary Snapshot!
        let last_key = keys.last().unwrap();
        let last_tag = hex16(last_key);
        let gf = File::open(dir.join(format!("page_{last_tag}_gdp.bin")))?;
        let gmmap = unsafe { Mmap::map(&gf)? };
        anyhow::ensure!(gmmap.len() >= 52 && &gmmap[0..8] == b"MISTPGG3");
        anyhow::ensure!(&gmmap[8..40] == last_key);
        let mut pos = 40usize;
        let end_tok = read_u64_le(&gmmap, &mut pos)? as usize;
        anyhow::ensure!(end_tok == total_toks);
        let n_gdp = read_u32_le(&gmmap, &mut pos)? as usize;

        if let Some(ref mut m) = state.metal {
            anyhow::ensure!(n_gdp == m.gdp.len());
            for mg in &mut m.gdp {
                mg.q_head = read_u32_le(&gmmap, &mut pos)?;
                mg.k_head = read_u32_le(&gmmap, &mut pos)?;
                mg.v_head = read_u32_le(&gmmap, &mut pos)?;
                let qb = read_blob(&gmmap, &mut pos)?;
                let kb = read_blob(&gmmap, &mut pos)?;
                let vb = read_blob(&gmmap, &mut pos)?;
                let sb = read_blob(&gmmap, &mut pos)?;
                splitzip_f32_decompress(qb, mg.q_conv.as_f32_mut())?;
                splitzip_f32_decompress(kb, mg.k_conv.as_f32_mut())?;
                splitzip_f32_decompress(vb, mg.v_conv.as_f32_mut())?;
                splitzip_f32_decompress(sb, mg.ssm.as_f32_mut())?;
            }
        } else {
            anyhow::ensure!(n_gdp == state.gdp.len());
            for cg in &mut state.gdp {
                cg.q_head = read_u32_le(&gmmap, &mut pos)? as usize;
                cg.k_head = read_u32_le(&gmmap, &mut pos)? as usize;
                cg.v_head = read_u32_le(&gmmap, &mut pos)? as usize;
                let qb = read_blob(&gmmap, &mut pos)?;
                let kb = read_blob(&gmmap, &mut pos)?;
                let vb = read_blob(&gmmap, &mut pos)?;
                let sb = read_blob(&gmmap, &mut pos)?;
                splitzip_f32_decompress(qb, &mut cg.q_conv)?;
                splitzip_f32_decompress(kb, &mut cg.k_conv)?;
                splitzip_f32_decompress(vb, &mut cg.v_conv)?;
                splitzip_f32_decompress(sb, &mut cg.ssm)?;
            }
        }
        let hb = read_blob(&gmmap, &mut pos)?;
        splitzip_f32_decompress(hb, &mut state.scratch.last_hidden_pre_norm)?;
        state.pos = total_toks;
        Ok(())
    }

    pub fn save_prefix(&mut self, prefix_ids: &[u32], state: &mut ModelState) -> Result<()> {
        if prefix_ids.is_empty() {
            return Ok(());
        }
        let max_ram_bytes = self.ram.lock().map(|g| g.max_ram_bytes).unwrap_or(0);
        let est_snapshot = state.estimated_snapshot_bytes() as usize;
        let est_entry = est_snapshot.saturating_add(prefix_ids.len().saturating_mul(4));
        // Exact full-prefix snapshots are bounded by the RAM prefix-cache cap. Larger
        // contexts are already covered by the 1024-token radix pages; materializing a
        // multi-GB full snapshot copy under pressure is both risky and unnecessary.
        if max_ram_bytes == 0 || est_entry > max_ram_bytes {
            return Ok(());
        }
        let key = Self::hash_tokens_with_seed(&self.model_fingerprint, prefix_ids);
        let snap = match state.snapshot() {
            Ok(s) => s,
            Err(e) if memory::is_allocation_error(&e) => return Ok(()),
            Err(e) => return Err(e),
        };
        let snap_bytes = snap.approx_memory_bytes() as u64;
        // Keep the in-memory snapshot accounted while it is serialized/staged.
        let _snap_guard = match memory::reserve_transient(snap_bytes, "prefix snapshot") {
            Ok(g) => g,
            Err(e) if memory::is_allocation_error(&e) => return Ok(()),
            Err(e) => return Err(e),
        };
        if let Some(ref dir) = self.disk_dir {
            let path = dir.join(format!(
                "histate_b3_{}_{}.bin",
                hex16(&key),
                prefix_ids.len()
            ));
            let tmp = path.with_extension("tmp");
            let f = File::create(&tmp)?;
            let mut w = BufWriter::with_capacity(1024 * 1024, f);
            write_snapshot(&mut w, prefix_ids, &snap)?;
            w.flush()?;
            drop(w);
            fs::rename(&tmp, &path)?;
        }
        let mut ids = memory::try_vec_with_capacity(prefix_ids.len(), "prefix ids")?;
        ids.extend_from_slice(prefix_ids);
        drop(_snap_guard);
        match self.insert_ram_bounded(key, ids, snap) {
            Ok(()) => Ok(()),
            Err(e) if memory::is_allocation_error(&e) => Ok(()),
            Err(e) => Err(e),
        }
    }

    pub(super) fn insert_ram_bounded(
        &self,
        key: [u8; 32],
        prefix_ids: Vec<u32>,
        snap: StateSnapshot,
    ) -> Result<()> {
        let entry_bytes = snap
            .approx_memory_bytes()
            .saturating_add(prefix_ids.len().saturating_mul(4));
        let mut to_release = 0u64;
        {
            let mut g = self
                .ram
                .lock()
                .map_err(|_| anyhow::anyhow!("prefix cache lock poisoned"))?;
            if entry_bytes > g.max_ram_bytes {
                return Ok(());
            }
            if let Some((_, _, old_bytes, _)) = g.ram.remove(&key) {
                g.ram_bytes = g.ram_bytes.saturating_sub(old_bytes);
                to_release = to_release.saturating_add(old_bytes as u64);
            }
            while g.ram_bytes.saturating_add(entry_bytes) > g.max_ram_bytes {
                let victim = g
                    .ram
                    .iter()
                    .min_by_key(|(_, (_, _, _, tick))| *tick)
                    .map(|(k, _)| *k);
                if let Some(evict_key) = victim {
                    if let Some((_, _, old_b, _)) = g.ram.remove(&evict_key) {
                        g.ram_bytes = g.ram_bytes.saturating_sub(old_b);
                        to_release = to_release.saturating_add(old_b as u64);
                    }
                } else {
                    break;
                }
            }
        }
        if to_release > 0 {
            memory::release_global(MemoryAccount::PrefixRam, to_release);
        }
        memory::charge_global(
            MemoryAccount::PrefixRam,
            entry_bytes as u64,
            "prefix cache RAM",
        )?;
        let mut evicted_after = 0u64;
        {
            let mut g = self
                .ram
                .lock()
                .map_err(|_| anyhow::anyhow!("prefix cache lock poisoned"))?;
            while g.ram_bytes.saturating_add(entry_bytes) > g.max_ram_bytes {
                let victim = g
                    .ram
                    .iter()
                    .min_by_key(|(_, (_, _, _, tick))| *tick)
                    .map(|(k, _)| *k);
                if let Some(evict_key) = victim {
                    if let Some((_, _, old_b, _)) = g.ram.remove(&evict_key) {
                        g.ram_bytes = g.ram_bytes.saturating_sub(old_b);
                        evicted_after = evicted_after.saturating_add(old_b as u64);
                    }
                } else {
                    break;
                }
            }
            g.access_tick += 1;
            let tick = g.access_tick;
            g.ram_bytes = g.ram_bytes.saturating_add(entry_bytes);
            g.ram.insert(key, (prefix_ids, snap, entry_bytes, tick));
        }
        if evicted_after > 0 {
            memory::release_global(MemoryAccount::PrefixRam, evicted_after);
        }
        Ok(())
    }
}
