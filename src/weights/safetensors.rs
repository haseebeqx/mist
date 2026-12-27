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

fn huggingface_hub_cache_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(hub) = std::env::var_os("HF_HUB_CACHE").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(hub));
    }
    if let Some(hf_home) = std::env::var_os("HF_HOME").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(hf_home).join("hub"));
    }
    if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(home).join(".cache/huggingface/hub"));
    }
    dirs
}

pub fn default_model_dir() -> Option<PathBuf> {
    let preferred_repos = [
        "models--mistralai--NemoChonk-Nano-95B-A7B-Preview",
        "models--mistralai--NemoChonk-Flash-422B-A24B-Preview",
    ];
    for repo in preferred_repos {
        for hub_dir in huggingface_hub_cache_dirs() {
            let snapshots = hub_dir.join(repo).join("snapshots");
            let Ok(entries) = fs::read_dir(snapshots) else {
                continue;
            };
            for entry in entries.flatten() {
                let p = entry.path();
                if p.join("params.json").exists()
                    && p.join("consolidated.safetensors.index.json").exists()
                {
                    return Some(p);
                }
            }
        }
    }
    None
}
