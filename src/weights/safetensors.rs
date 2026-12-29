//! Safetensors shard index reader and expert-weight location resolution.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use half::bf16;
use memmap2::Mmap;
use serde::Deserialize;

use crate::memory;
use crate::metal::MtlBuf;

use super::matrix::{Bf16Backing, Bf16Matrix};

use super::memory::{enable_nocache, LoadMode};

#[derive(Debug, Clone, Deserialize)]
struct IndexFile {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone, Deserialize)]
struct TensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub shard_idx: usize,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

pub struct SafetensorsStore {
    pub model_dir: PathBuf,
    load_mode: LoadMode,
    shard_names: Vec<String>,
    shard_lens: Vec<u64>,
    shard_files: Vec<File>,
    shards_mmap: Option<Vec<Mmap>>,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsStore {
    pub fn open(model_dir: &Path, load_mode: LoadMode) -> Result<Self> {
        let index_path = model_dir.join("consolidated.safetensors.index.json");
        let index_text = fs::read_to_string(&index_path)
            .with_context(|| format!("failed to read {}", index_path.display()))?;
        let index: IndexFile = serde_json::from_str(&index_text)
            .with_context(|| format!("failed to parse {}", index_path.display()))?;

        let mut shard_set: BTreeMap<String, usize> = BTreeMap::new();
        for shard_name in index.weight_map.values() {
            shard_set.insert(shard_name.clone(), 0);
        }
        let mut shard_names =
            memory::try_vec_with_capacity(shard_set.len(), "safetensors shard names")?;
        for (idx, (name, slot)) in shard_set.iter_mut().enumerate() {
            *slot = idx;
            shard_names.push(name.clone());
        }

        let mut shard_lens =
            memory::try_vec_with_capacity(shard_names.len(), "safetensors shard lens")?;
        let mut shard_files =
            memory::try_vec_with_capacity(shard_names.len(), "safetensors shard files")?;
        let mut shards_mmap = if load_mode == LoadMode::Mmap {
            Some(memory::try_vec_with_capacity(
                shard_names.len(),
                "safetensors mmaps",
            )?)
        } else {
            None
        };
        let mut tensors = HashMap::new();
        tensors
            .try_reserve(index.weight_map.len())
            .map_err(|e| anyhow::anyhow!("failed to reserve safetensors tensor index: {e}"))?;

        for (shard_idx, shard_name) in shard_names.iter().enumerate() {
            let shard_path = model_dir.join(shard_name);
            let mut file = File::open(&shard_path)
                .with_context(|| format!("failed to open shard {}", shard_path.display()))?;
            let file_len = file.metadata()?.len();

            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)?;
            let header_len = u64::from_le_bytes(len_buf) as usize;
            let data_base = 8u64 + header_len as u64;
            ensure!(data_base <= file_len);

            let mut hdr_bytes = memory::try_vec(header_len, 0u8, "safetensors shard header")?;
            file.read_exact(&mut hdr_bytes)?;
            let hdr_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)?;

            for (name, val) in hdr_map {
                if name == "__metadata__" {
                    continue;
                }
                let th: TensorHeader = serde_json::from_value(val)?;
                let start = (data_base + th.data_offsets[0]) as usize;
                let end = (data_base + th.data_offsets[1]) as usize;
                ensure!(start <= end && (end as u64) <= file_len);
                tensors.insert(
                    name,
                    TensorMeta {
                        shard_idx,
                        dtype: th.dtype,
                        shape: th.shape,
                        start,
                        end,
                    },
                );
            }

            if let Some(ref mut mmaps) = shards_mmap {
                let mmap = unsafe { Mmap::map(&file)? };
                mmaps.push(mmap);
            } else {
                let _ = enable_nocache(&file);
            }

            shard_lens.push(file_len);
            shard_files.push(file);
        }

        Ok(Self {
            model_dir: model_dir.to_path_buf(),
            load_mode,
            shard_names,
            shard_lens,
            shard_files,
            shards_mmap,
            tensors,
        })
    }

    pub fn load_mode(&self) -> LoadMode {
        self.load_mode
    }
    pub fn shard_count(&self) -> usize {
        self.shard_names.len()
    }
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
    pub fn total_shard_bytes(&self) -> u64 {
        self.shard_lens.iter().copied().sum()
    }
    #[allow(dead_code)]
    pub fn shard_names(&self) -> &[String] {
        &self.shard_names
    }
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing required tensor '{name}'"))
    }

    pub fn read_range_into(&self, shard_idx: usize, start: usize, dst: &mut [u8]) -> Result<()> {
        if let Some(ref mmaps) = self.shards_mmap {
            dst.copy_from_slice(&mmaps[shard_idx][start..start + dst.len()]);
            return Ok(());
        }
        #[cfg(unix)]
        {
            self.shard_files[shard_idx].read_exact_at(dst, start as u64)?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            bail!("RamFNoCache pread is only supported on Unix targets");
        }
    }

    pub fn bf16_matrix_raw(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<u8>> {
        let meta = self.meta(name)?;
        ensure!(
            meta.dtype == "BF16",
            "tensor '{name}' dtype {} != BF16",
            meta.dtype
        );
        ensure!(
            meta.shape == [rows, cols],
            "tensor '{name}' shape {:?} != [{rows}, {cols}]",
            meta.shape
        );
        let expected_bytes = rows * cols * 2;
        ensure!(meta.end - meta.start == expected_bytes);
        let mut buf = memory::try_vec(expected_bytes, 0u8, "safetensors bf16 matrix raw")?;
        self.read_range_into(meta.shard_idx, meta.start, &mut buf)?;
        Ok(buf)
    }

    pub fn bf16_matrix(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        to_metal: bool,
    ) -> Result<Bf16Matrix<'_>> {
        self.bf16_matrix_shaped(name, &[rows, cols], rows, cols, to_metal)
    }

    pub fn bf16_matrix_shaped(
        &self,
        name: &str,
        expected_shape: &[usize],
        rows: usize,
        cols: usize,
        to_metal: bool,
    ) -> Result<Bf16Matrix<'_>> {
        let meta = self.meta(name)?;
        ensure!(
            meta.dtype == "BF16",
            "tensor '{name}' dtype {} != BF16",
            meta.dtype
        );
        ensure!(
            meta.shape == expected_shape,
            "tensor '{name}' shape {:?} != {:?}",
            meta.shape,
            expected_shape
        );
        let expected_bytes = rows * cols * 2;
        ensure!(meta.end - meta.start == expected_bytes);

        if to_metal {
            let Some(mut mb) = MtlBuf::alloc(expected_bytes) else {
                bail!(
                    "failed to allocate Metal weight buffer '{name}' ({} bytes)",
                    expected_bytes
                );
            };
            self.read_range_into(meta.shard_idx, meta.start, mb.as_bytes_mut())?;
            return Ok(Bf16Matrix {
                backing: Bf16Backing::Metal(mb),
                rows,
                cols,
            });
        }
        if let Some(ref mmaps) = self.shards_mmap {
            Ok(Bf16Matrix {
                backing: Bf16Backing::Cow(Cow::Borrowed(
                    &mmaps[meta.shard_idx][meta.start..meta.end],
                )),
                rows,
                cols,
            })
        } else {
            let mut buf = memory::try_vec(expected_bytes, 0u8, "safetensors bf16 matrix")?;
            self.read_range_into(meta.shard_idx, meta.start, &mut buf)?;
            Ok(Bf16Matrix {
                backing: Bf16Backing::Cow(Cow::Owned(buf)),
                rows,
                cols,
            })
        }
    }

    pub fn load_f32_vec(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let meta = self.meta(name)?;
        ensure!(
            meta.shape == expected_shape,
            "tensor '{name}' shape {:?} != {:?}",
            meta.shape,
            expected_shape
        );
        let n_elems: usize = expected_shape.iter().product();
        let raw_cow: Cow<'_, [u8]> = if let Some(ref mmaps) = self.shards_mmap {
            Cow::Borrowed(&mmaps[meta.shard_idx][meta.start..meta.end])
        } else {
            let mut buf = memory::try_vec(meta.end - meta.start, 0u8, "safetensors f32 raw")?;
            self.read_range_into(meta.shard_idx, meta.start, &mut buf)?;
            Cow::Owned(buf)
        };
        let bytes = &raw_cow[..];
        match meta.dtype.as_str() {
            "BF16" => {
                ensure!(bytes.len() == n_elems * 2);
                let mut out = memory::try_vec_with_capacity(n_elems, "safetensors BF16 vector")?;
                for ch in bytes.as_chunks::<2>().0 {
                    out.push(bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32());
                }
                Ok(out)
            }
            "F32" => {
                ensure!(bytes.len() == n_elems * 4);
                let mut out = memory::try_vec_with_capacity(n_elems, "safetensors F32 vector")?;
                for ch in bytes.as_chunks::<4>().0 {
                    out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                Ok(out)
            }
            other => bail!("tensor '{name}' unsupported dtype '{other}'"),
        }
    }

    pub fn mxfp4_loc(
        &self,
        weight_name: &str,
        scale_name: &str,
        rows: usize,
        cols: usize,
    ) -> Result<Mxfp4Loc> {
        ensure!(cols % 32 == 0);
        let wm = self.meta(weight_name)?;
        let sm = self.meta(scale_name)?;
        ensure!(wm.dtype == "U8" && sm.dtype == "U8");
        ensure!(wm.shape == [rows, cols / 2] && sm.shape == [rows, cols / 32]);
        Ok(Mxfp4Loc {
            w_shard: wm.shard_idx,
            w_start: wm.start,
            w_end: wm.end,
            s_shard: sm.shard_idx,
            s_start: sm.start,
            s_end: sm.end,
            rows,
            cols,
        })
    }

    #[inline]
    pub(super) fn mmap_slices(&self, loc: &Mxfp4Loc) -> (&[u8], &[u8]) {
        let mmaps = self
            .shards_mmap
            .as_ref()
            .expect("MmapExpertStore requires Mmap");
        (
            &mmaps[loc.w_shard][loc.w_start..loc.w_end],
            &mmaps[loc.s_shard][loc.s_start..loc.s_end],
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Mxfp4Loc {
    pub w_shard: usize,
    pub w_start: usize,
    pub w_end: usize,
    pub s_shard: usize,
    pub s_start: usize,
    pub s_end: usize,
    #[allow(dead_code)]
    pub rows: usize,
    #[allow(dead_code)]
    pub cols: usize,
}

impl Mxfp4Loc {
    #[inline]
    pub fn byte_len(&self) -> u64 {
        ((self.w_end - self.w_start) + (self.s_end - self.s_start)) as u64
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ExpertLoc {
    pub(super) w1: Mxfp4Loc,
    pub(super) w2: Mxfp4Loc,
}

#[allow(dead_code)]
impl ExpertLoc {
    #[inline]
    pub(super) fn weights_byte_len(&self) -> u64 {
        ((self.w1.w_end - self.w1.w_start) + (self.w2.w_end - self.w2.w_start)) as u64
    }
    #[allow(dead_code)]
    #[inline]
    fn scales_byte_len(&self) -> u64 {
        ((self.w1.s_end - self.w1.s_start) + (self.w2.s_end - self.w2.s_start)) as u64
    }
    #[inline]
    pub(super) fn byte_len(&self) -> u64 {
        self.w1.byte_len() + self.w2.byte_len()
    }
}

pub(super) fn build_expert_locs(
    store: &SafetensorsStore,
    moe_layer_indices: &[usize],
    num_experts: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Result<Vec<ExpertLoc>> {
    let mut locs =
        memory::try_vec_with_capacity(moe_layer_indices.len() * num_experts, "expert locations")?;
    for &layer_idx in moe_layer_indices {
        for eid in 0..num_experts {
            let prefix = format!("layers.{layer_idx}.experts.{eid}");
            let w1 = store.mxfp4_loc(
                &format!("{prefix}.w1.weight"),
                &format!("{prefix}.w1.weight_scale"),
                hidden_dim,
                latent_dim,
            )?;
            let w2 = store.mxfp4_loc(
                &format!("{prefix}.w2.weight"),
                &format!("{prefix}.w2.weight_scale"),
                latent_dim,
                hidden_dim,
            )?;
            locs.push(ExpertLoc { w1, w2 });
        }
    }
    Ok(locs)
}

/// Build expert locs for a custom prefix (e.g., `mtp_layers.0`).
pub fn build_mtp_expert_locs(
    store: &SafetensorsStore,
    num_experts: usize,
    latent_dim: usize,
    hidden_dim: usize,
) -> Result<Vec<(Mxfp4Loc, Mxfp4Loc)>> {
    let mut locs = memory::try_vec_with_capacity(num_experts, "MTP expert locations")?;
    for eid in 0..num_experts {
        let prefix = format!("mtp_layers.0.experts.{eid}");
        let w1 = store.mxfp4_loc(
            &format!("{prefix}.w1.weight"),
            &format!("{prefix}.w1.weight_scale"),
            hidden_dim,
            latent_dim,
        )?;
        let w2 = store.mxfp4_loc(
            &format!("{prefix}.w2.weight"),
            &format!("{prefix}.w2.weight_scale"),
            latent_dim,
            hidden_dim,
        )?;
        locs.push((w1, w2));
    }
    Ok(locs)
}

const PREFERRED_HF_REPOS: &[&str] = &[
    "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "mistralai/NemoChonk-Flash-422B-A24B-Preview",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HfModelHandle<'a> {
    org: &'a str,
    repo: &'a str,
    revision: Option<&'a str>,
}

impl HfModelHandle<'_> {
    fn cache_folder_name(&self) -> String {
        format!("models--{}--{}", self.org, self.repo)
    }

    fn repo_id(&self) -> String {
        format!("{}/{}", self.org, self.repo)
    }
}

fn is_valid_hf_ident(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn is_valid_hf_revision(rev: &str) -> bool {
    if rev.is_empty()
        || rev.starts_with('/')
        || rev.ends_with('/')
        || rev.contains('\\')
        || rev.contains('@')
        || rev.chars().any(char::is_whitespace)
    {
        return false;
    }
    rev.split('/')
        .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

fn is_explicit_path(raw: &str) -> bool {
    raw.starts_with('/')
        || raw.starts_with("./")
        || raw.starts_with("../")
        || raw == "."
        || raw == ".."
        || raw == "~"
        || raw.starts_with("~/")
        || raw.contains('\\')
}

fn expand_tilde(raw: &str, home: Option<&Path>) -> PathBuf {
    if raw == "~" {
        return home.unwrap_or_else(|| Path::new("~")).to_path_buf();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(h) = home {
            return h.join(rest);
        }
    }
    PathBuf::from(raw)
}

fn parse_hf_handle(raw: &str) -> Option<HfModelHandle<'_>> {
    if raw.is_empty() || is_explicit_path(raw) {
        return None;
    }
    let (repo_part, revision) = match raw.split_once('@') {
        Some((repo_part, rev)) => {
            if !is_valid_hf_revision(rev) {
                return None;
            }
            (repo_part, Some(rev))
        }
        None => (raw, None),
    };
    let (org, repo) = repo_part.split_once('/')?;
    if repo.contains('/') || !is_valid_hf_ident(org) || !is_valid_hf_ident(repo) {
        return None;
    }
    Some(HfModelHandle {
        org,
        repo,
        revision,
    })
}

fn is_checkpoint_dir(dir: &Path) -> bool {
    (dir.join("params.json").exists() && dir.join("consolidated.safetensors.index.json").exists())
        || super::gguf::is_gguf_path(dir)
}

fn huggingface_hub_cache_dirs_from(
    hf_hub_cache: Option<&str>,
    hf_home: Option<&str>,
    xdg_cache_home: Option<&str>,
    home: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut push_unique = |p: PathBuf| {
        if !dirs.contains(&p) {
            dirs.push(p);
        }
    };
    if let Some(hub) = hf_hub_cache.filter(|v| !v.is_empty()) {
        push_unique(expand_tilde(hub, home));
    }
    if let Some(hf_home) = hf_home.filter(|v| !v.is_empty()) {
        push_unique(expand_tilde(hf_home, home).join("hub"));
    }
    if let Some(xdg) = xdg_cache_home.filter(|v| !v.is_empty()) {
        push_unique(expand_tilde(xdg, home).join("huggingface/hub"));
    }
    if let Some(home) = home {
        push_unique(home.join(".cache/huggingface/hub"));
    }
    dirs
}

fn huggingface_hub_cache_dirs() -> Vec<PathBuf> {
    let hf_hub_cache = std::env::var("HF_HUB_CACHE").ok();
    let hf_home = std::env::var("HF_HOME").ok();
    let xdg_cache_home = std::env::var("XDG_CACHE_HOME").ok();
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    huggingface_hub_cache_dirs_from(
        hf_hub_cache.as_deref(),
        hf_home.as_deref(),
        xdg_cache_home.as_deref(),
        home.as_deref(),
    )
}

fn resolve_ref_snapshot(repo_dir: &Path, ref_name: &str) -> Option<PathBuf> {
    let ref_path = repo_dir.join("refs").join(ref_name);
    let raw = fs::read_to_string(ref_path).ok()?;
    let commit = raw.trim();
    if commit.is_empty()
        || commit == "."
        || commit == ".."
        || commit.contains('/')
        || commit.contains('\\')
    {
        return None;
    }
    let snap = repo_dir.join("snapshots").join(commit);
    if is_checkpoint_dir(&snap) {
        Some(snap)
    } else {
        None
    }
}

fn resolve_hf_repo_dir(repo_dir: &Path, revision: Option<&str>) -> Option<PathBuf> {
    if let Some(rev) = revision {
        if let Some(snap) = resolve_ref_snapshot(repo_dir, rev) {
            return Some(snap);
        }
        if !rev.contains('/') {
            let direct = repo_dir.join("snapshots").join(rev);
            if is_checkpoint_dir(&direct) {
                return Some(direct);
            }
        }
        return None;
    }

    if let Some(snap) = resolve_ref_snapshot(repo_dir, "main") {
        return Some(snap);
    }

    let entries = fs::read_dir(repo_dir.join("snapshots")).ok()?;
    let mut candidates: Vec<(std::time::SystemTime, String, PathBuf)> = entries
        .flatten()
        .filter_map(|entry| {
            let p = entry.path();
            if !is_checkpoint_dir(&p) {
                return None;
            }
            let mtime = entry
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            let name = entry.file_name().to_string_lossy().into_owned();
            Some((mtime, name, p))
        })
        .collect();
    // Pick the newest valid snapshot, breaking ties deterministically by snapshot name.
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
    candidates.into_iter().next().map(|(_, _, p)| p)
}

fn resolve_local_dir(path: &Path) -> Result<PathBuf> {
    if !path.exists() {
        bail!("model path '{}' does not exist", path.display());
    }
    if path.is_file() {
        if super::gguf::is_gguf_path(path) {
            return Ok(path.to_path_buf());
        }
        bail!(
            "model path '{}' is a file, not a checkpoint directory or .gguf file",
            path.display()
        );
    }
    if is_checkpoint_dir(path) {
        return Ok(path.to_path_buf());
    }
    if path.join("snapshots").is_dir() {
        if let Some(snap) = resolve_hf_repo_dir(path, None) {
            return Ok(snap);
        }
        bail!(
            "Hugging Face cache directory '{}' has no complete Mistral checkpoint snapshot (expected params.json and consolidated.safetensors.index.json, or .gguf)",
            path.display()
        );
    }
    Ok(path.to_path_buf())
}

fn format_cache_dirs(hub_dirs: &[PathBuf]) -> String {
    if hub_dirs.is_empty() {
        "none (HF_HUB_CACHE, HF_HOME, and HOME are unset)".to_string()
    } else {
        hub_dirs
            .iter()
            .map(|d| d.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }
}

fn default_model_dir_in(hub_dirs: &[PathBuf]) -> Option<PathBuf> {
    for repo in PREFERRED_HF_REPOS {
        let handle = parse_hf_handle(repo)?;
        let folder = handle.cache_folder_name();
        for hub_dir in hub_dirs {
            let repo_dir = hub_dir.join(&folder);
            if let Some(snap) = resolve_hf_repo_dir(&repo_dir, None) {
                return Some(snap);
            }
        }
    }
    None
}

/// Auto-detect an official MXFP4 Mistral checkpoint from the local Hugging Face Hub cache.
pub fn default_model_dir() -> Option<PathBuf> {
    default_model_dir_in(&huggingface_hub_cache_dirs())
}

fn resolve_model_dir_with_env(
    spec: Option<&Path>,
    hub_dirs: &[PathBuf],
    home: Option<&Path>,
) -> Result<PathBuf> {
    let Some(raw_path) = spec else {
        return default_model_dir_in(hub_dirs).ok_or_else(|| {
            anyhow!(
                "could not auto-detect official MXFP4 Mistral checkpoint in Hugging Face cache (searched: {}); pass --model <ORG/MODEL|PATH> or download one with:\n  hf download mistralai/NemoChonk-Nano-95B-A7B-Preview",
                format_cache_dirs(hub_dirs)
            )
        });
    };

    let Some(raw) = raw_path.to_str() else {
        return resolve_local_dir(raw_path);
    };
    if raw.trim().is_empty() {
        bail!("--model value cannot be empty");
    }

    if is_explicit_path(raw) {
        let expanded = expand_tilde(raw, home);
        return resolve_local_dir(&expanded);
    }

    let local = Path::new(raw);
    if (local.is_file() && super::gguf::is_gguf_path(local))
        || (local.is_dir() && (is_checkpoint_dir(local) || local.join("snapshots").is_dir()))
    {
        return resolve_local_dir(local);
    }

    if let Some(handle) = parse_hf_handle(raw) {
        let folder = handle.cache_folder_name();
        let mut saw_repo_dir = false;
        for hub_dir in hub_dirs {
            let repo_dir = hub_dir.join(&folder);
            if repo_dir.is_dir() {
                saw_repo_dir = true;
                if let Some(snap) = resolve_hf_repo_dir(&repo_dir, handle.revision) {
                    return Ok(snap);
                }
            }
        }

        let searched = format_cache_dirs(hub_dirs);
        if local.exists() {
            bail!(
                "model '{raw}' not found in Hugging Face cache (searched: {searched}); local path '{raw}' is also not a complete Mistral checkpoint (missing params.json, consolidated.safetensors.index.json, or .gguf)"
            );
        }
        let dl_cmd = match handle.revision {
            Some(rev) => format!("hf download {} --revision {rev}", handle.repo_id()),
            None => format!("hf download {}", handle.repo_id()),
        };
        if saw_repo_dir {
            if let Some(rev) = handle.revision {
                bail!(
                    "revision '{rev}' for model '{}' was not found as a complete checkpoint in Hugging Face cache (searched: {searched}). Download it with:\n  {dl_cmd}",
                    handle.repo_id()
                );
            }
            bail!(
                "model '{}' was found in Hugging Face cache but has no complete Mistral checkpoint snapshot (missing params.json, consolidated.safetensors.index.json, or .gguf; searched: {searched}). Complete the download with:\n  {dl_cmd}",
                handle.repo_id()
            );
        }
        bail!(
            "model '{raw}' not found in Hugging Face cache (searched: {searched}). Download it first with:\n  {dl_cmd}"
        );
    }

    if local.exists() {
        return resolve_local_dir(local);
    }

    bail!(
        "model '{raw}' not found as a local directory and is not a valid Hugging Face handle (<org>/<model>)"
    )
}

/// Resolve a `--model` specification to a local Mistral checkpoint directory.
///
/// Accepts:
/// - `None`: auto-detects Nano-95B or Flash-422B in the local Hugging Face Hub cache.
/// - A Hugging Face handle (`org/model` or `org/model@revision`): resolved from the local
///   Hugging Face Hub cache (`HF_HUB_CACHE`, `HF_HOME/hub`, `XDG_CACHE_HOME/huggingface/hub`,
///   or `~/.cache/huggingface/hub`).
/// - A local filesystem path (absolute, `~/...`, `./...`, or existing local directory): used
///   directly (and if it points to an HF `models--*` repo root, resolves its snapshot).
pub fn resolve_model_dir(spec: Option<&Path>) -> Result<PathBuf> {
    let hub_dirs = huggingface_hub_cache_dirs();
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    resolve_model_dir_with_env(spec, &hub_dirs, home.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mist_model_resolve_{label}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fake_checkpoint(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("params.json"), "{}").unwrap();
        fs::write(
            dir.join("consolidated.safetensors.index.json"),
            r#"{"weight_map":{}}"#,
        )
        .unwrap();
    }

    #[test]
    fn parse_hf_handle_distinguishes_handles_from_paths() {
        assert_eq!(
            parse_hf_handle("mistralai/NemoChonk-Nano-95B-A7B-Preview"),
            Some(HfModelHandle {
                org: "mistralai",
                repo: "NemoChonk-Nano-95B-A7B-Preview",
                revision: None,
            })
        );
        assert_eq!(
            parse_hf_handle("mistralai/NemoChonk-Flash-422B-A24B-Preview@main"),
            Some(HfModelHandle {
                org: "mistralai",
                repo: "NemoChonk-Flash-422B-A24B-Preview",
                revision: Some("main"),
            })
        );
        assert_eq!(
            parse_hf_handle("org_1/model.v2@refs/pr/4"),
            Some(HfModelHandle {
                org: "org_1",
                repo: "model.v2",
                revision: Some("refs/pr/4"),
            })
        );

        for non_handle in [
            "",
            "/abs/path",
            "./org/model",
            "../org/model",
            "~/org/model",
            "a/b/c",
            "single-segment",
            "org/",
            "/model",
            "org/model@",
            "org/model@../escape",
            "org/model@a b",
            "../model",
            ".",
            "..",
        ] {
            assert_eq!(
                parse_hf_handle(non_handle),
                None,
                "expected '{non_handle}' not to parse as HF handle"
            );
        }
    }

    #[test]
    fn cache_dirs_respect_precedence_and_deduplicate() {
        let home = Path::new("/Users/tester");
        let dirs = huggingface_hub_cache_dirs_from(
            Some("~/custom-hub"),
            Some("/data/hf_home"),
            Some("/data/xdg"),
            Some(home),
        );
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/Users/tester/custom-hub"),
                PathBuf::from("/data/hf_home/hub"),
                PathBuf::from("/data/xdg/huggingface/hub"),
                PathBuf::from("/Users/tester/.cache/huggingface/hub"),
            ]
        );

        let dedup = huggingface_hub_cache_dirs_from(
            Some("/Users/tester/.cache/huggingface/hub"),
            None,
            None,
            Some(home),
        );
        assert_eq!(
            dedup,
            vec![PathBuf::from("/Users/tester/.cache/huggingface/hub")]
        );
    }

    #[test]
    fn resolves_hf_handles_refs_revisions_and_auto_detect() {
        let root = temp_dir("hf_cache");
        let hub = root.join("hub");

        let nano_repo = hub.join("models--mistralai--NemoChonk-Nano-95B-A7B-Preview");
        let nano_old = nano_repo.join("snapshots/1111111");
        let nano_main = nano_repo.join("snapshots/2222222");
        write_fake_checkpoint(&nano_old);
        write_fake_checkpoint(&nano_main);
        fs::create_dir_all(nano_repo.join("refs")).unwrap();
        fs::write(nano_repo.join("refs/main"), "2222222\n").unwrap();

        let flash_repo = hub.join("models--mistralai--NemoChonk-Flash-422B-A24B-Preview");
        let flash_snap = flash_repo.join("snapshots/abcdef0");
        write_fake_checkpoint(&flash_snap);
        fs::create_dir_all(flash_repo.join("refs")).unwrap();
        fs::write(flash_repo.join("refs/v1"), "abcdef0\n").unwrap();

        // Auto-detect prefers Nano and honors refs/main.
        assert_eq!(
            resolve_model_dir_with_env(None, std::slice::from_ref(&hub), Some(&root)).unwrap(),
            nano_main
        );

        // Explicit HF handle selects Flash even when Nano is cached.
        assert_eq!(
            resolve_model_dir_with_env(
                Some(Path::new("mistralai/NemoChonk-Flash-422B-A24B-Preview")),
                std::slice::from_ref(&hub),
                Some(&root),
            )
            .unwrap(),
            flash_snap
        );

        // Explicit @revision works for both ref names and direct commit hashes.
        assert_eq!(
            resolve_model_dir_with_env(
                Some(Path::new("mistralai/NemoChonk-Flash-422B-A24B-Preview@v1")),
                std::slice::from_ref(&hub),
                Some(&root),
            )
            .unwrap(),
            flash_snap
        );
        assert_eq!(
            resolve_model_dir_with_env(
                Some(Path::new(
                    "mistralai/NemoChonk-Nano-95B-A7B-Preview@1111111"
                )),
                std::slice::from_ref(&hub),
                Some(&root),
            )
            .unwrap(),
            nano_old
        );

        // Passing the full path to a HF repo root resolves its refs/main snapshot.
        assert_eq!(
            resolve_model_dir_with_env(Some(&nano_repo), std::slice::from_ref(&hub), Some(&root))
                .unwrap(),
            nano_main
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn resolves_full_and_tilde_paths_directly_and_reports_clear_errors() {
        let root = temp_dir("paths");
        let hub = root.join("hub");
        fs::create_dir_all(&hub).unwrap();

        let direct = root.join("custom-checkpoint");
        write_fake_checkpoint(&direct);

        // Full path is used directly without looking up HF cache.
        assert_eq!(
            resolve_model_dir_with_env(Some(&direct), std::slice::from_ref(&hub), Some(&root))
                .unwrap(),
            direct
        );

        // Tilde path expands HOME.
        assert_eq!(
            resolve_model_dir_with_env(
                Some(Path::new("~/custom-checkpoint")),
                std::slice::from_ref(&hub),
                Some(&root),
            )
            .unwrap(),
            direct
        );

        // Missing HF handle reports clear hf download instruction.
        let err = resolve_model_dir_with_env(
            Some(Path::new("mistralai/NemoChonk-Flash-422B-A24B-Preview")),
            std::slice::from_ref(&hub),
            Some(&root),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("hf download mistralai/NemoChonk-Flash-422B-A24B-Preview"),
            "unexpected error: {msg}"
        );

        // Missing @revision includes --revision in hf download hint.
        let err = resolve_model_dir_with_env(
            Some(Path::new("mistralai/NemoChonk-Flash-422B-A24B-Preview@dev")),
            std::slice::from_ref(&hub),
            Some(&root),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("hf download mistralai/NemoChonk-Flash-422B-A24B-Preview --revision dev"),
            "unexpected error: {msg}"
        );

        // Incomplete HF snapshot explains missing checkpoint files.
        let incomplete_snap = hub.join("models--org--incomplete/snapshots/abc");
        fs::create_dir_all(&incomplete_snap).unwrap();
        fs::write(incomplete_snap.join("params.json"), "{}").unwrap();
        let err = resolve_model_dir_with_env(
            Some(Path::new("org/incomplete")),
            std::slice::from_ref(&hub),
            Some(&root),
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("no complete Mistral checkpoint snapshot")
                && msg.contains("hf download org/incomplete"),
            "unexpected error: {msg}"
        );

        // Missing absolute path errors as missing directory (not HF handle).
        let missing_abs = root.join("does-not-exist");
        let err =
            resolve_model_dir_with_env(Some(&missing_abs), std::slice::from_ref(&hub), Some(&root))
                .unwrap_err();
        assert!(format!("{err:#}").contains("does not exist"));

        // Direct .gguf file and HF GGUF snapshot resolve cleanly.
        let gguf_file = root.join("NemoChonk-Nano-MXFP4.gguf");
        fs::write(&gguf_file, b"GGUF").unwrap();
        assert_eq!(
            resolve_model_dir_with_env(Some(&gguf_file), std::slice::from_ref(&hub), Some(&root))
                .unwrap(),
            gguf_file
        );
        let gguf_repo_snap =
            hub.join("models--unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/snapshots/abc123");
        fs::create_dir_all(&gguf_repo_snap).unwrap();
        fs::write(gguf_repo_snap.join("NemoChonk-UD-Q4_K_XL.gguf"), b"GGUF").unwrap();
        assert_eq!(
            resolve_model_dir_with_env(
                Some(Path::new("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF")),
                std::slice::from_ref(&hub),
                Some(&root),
            )
            .unwrap(),
            gguf_repo_snap
        );

        let _ = fs::remove_dir_all(&root);
    }
}
