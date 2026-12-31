//! Lightweight GGUF v2/v3 reader (single & sharded) and NemoChonk schema/tensor mapper.
//!
//! Supports NemoChonk GGUF checkpoints whose routed MoE experts are already native
//! `GGML_TYPE_MXFP4` (100% lossless bit-exact de-interleave into `mist`'s split MXFP4
//! format, zero re-quantization — e.g. `MXFP4_MOE`, Unsloth `UD-Q4_K_XL` / `UD-Q8_K_XL`).
//! Non-BF16 trunk tensors are expanded row-by-row to `BF16` at load time so the Metal 3/4
//! and CPU execution engines stay untouched.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};

use crate::config::{
    ConvertedConfig, DsaConfig, GdpConfig, GdpDecayConfig, MistralParams, MoeConfig, MtpConfig,
    ResidualConfig, RetentionConfig, VisionEncoderConfig, WideResidualConfig,
};
use crate::memory;

use super::memory::enable_nocache;
use super::quant::GgmlType;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
/// Row-aligned chunk ceiling for reusable thread-local GGUF I/O buffers.
const GGUF_IO_CHUNK_BYTES: usize = 512 * 1024;
/// Spot-sample window size (head, middle, tail) hashed per shard for GGUF fingerprints.
const SPOT_FP_SAMPLE_BYTES: usize = 64 * 1024;
/// Defensive header bounds against malformed or hostile GGUF files.
const MAX_GGUF_KV_COUNT: u64 = 1_000_000;
const MAX_GGUF_TENSOR_COUNT: u64 = 1_000_000;
const MAX_GGUF_ARRAY_COUNT: u64 = 16_000_000;
const MAX_GGUF_STRING_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GGUF_SKIP_DEPTH: usize = 8;
const MAX_GGUF_BLOCKS: usize = 4096;
const MAX_GGUF_SHARDS: usize = 1024;

thread_local! {
    static GGUF_IO_BUF: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn with_io_buf<T, F>(len: usize, f: F) -> Result<T>
where
    F: FnOnce(&mut [u8]) -> Result<T>,
{
    GGUF_IO_BUF.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            let add = len - buf.len();
            buf.try_reserve(add)
                .map_err(|e| anyhow!("GGUF thread-local I/O buffer ({len} bytes): {e}"))?;
            buf.resize(len, 0);
        }
        let res = f(&mut buf[..len]);
        if buf.capacity() > GGUF_IO_CHUNK_BYTES * 2 {
            buf.truncate(GGUF_IO_CHUNK_BYTES);
            buf.shrink_to(GGUF_IO_CHUNK_BYTES);
        }
        res
    })
}

/// GGUF metadata scalar/array value subset needed for NemoChonk config + tokenizer.
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    U32Array(Vec<u32>),
    I32Array(Vec<i32>),
    StringArray(Vec<String>),
    /// Large arrays we don't need to materialize (e.g. `tokenizer.ggml.merges` / `scores`).
    SkippedArray,
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            Self::U8(v) => Some(v as usize),
            Self::U16(v) => Some(v as usize),
            Self::U32(v) => Some(v as usize),
            Self::U64(v) => usize::try_from(v).ok(),
            Self::I8(v) if v >= 0 => Some(v as usize),
            Self::I16(v) if v >= 0 => Some(v as usize),
            Self::I32(v) if v >= 0 => Some(v as usize),
            Self::I64(v) if v >= 0 => usize::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            Self::U32(v) => Some(v as f32),
            Self::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            Self::U8(v) => Some(v != 0),
            Self::U32(v) => Some(v != 0),
            Self::I32(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_u32_vec(&self, expected_len: usize) -> Option<Vec<u32>> {
        match self {
            Self::U32Array(v) => Some(v.clone()),
            Self::I32Array(v) => v.iter().map(|&x| u32::try_from(x).ok()).collect(),
            other => other
                .as_usize()
                .and_then(|x| u32::try_from(x).ok())
                .map(|x| vec![x; expected_len]),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub shard_idx: usize,
    /// Row-major dimensions (reversed from GGUF column-major `ne`, with GGML trailing unit
    /// padding dimensions stripped down to at least 1 dimension).
    pub shape: Vec<usize>,
    pub ggml_type: GgmlType,
    /// Absolute byte offset within the shard file.
    pub offset: u64,
    pub byte_len: usize,
}

impl GgufTensor {
    /// Compare row-major shapes ignoring leading unit outer dimensions, matching GGML's
    /// convention where trailing `ne[i] == 1` padding is semantically indistinguishable from
    /// a lower-rank tensor with the same inner dimensions.
    pub fn shape_matches(&self, expected: &[usize]) -> bool {
        fn strip_leading_ones(mut s: &[usize]) -> &[usize] {
            while s.len() > 1 && s[0] == 1 {
                s = &s[1..];
            }
            s
        }
        strip_leading_ones(&self.shape) == strip_leading_ones(expected)
    }
}

/// Byte slice of a single native `MXFP4` expert inside a GGUF stacked 3D expert tensor.
#[derive(Debug, Clone, Copy)]
pub struct GgufExpertSlice {
    pub shard_idx: usize,
    pub offset: u64,
    pub byte_len: usize,
    pub rows: usize,
    pub cols: usize,
}

/// Parsed single- or multi-shard GGUF checkpoint with NemoChonk canonical name mapping.
pub struct GgufStore {
    pub primary_path: PathBuf,
    shard_names: Vec<String>,
    shard_lens: Vec<u64>,
    shard_files: Vec<File>,
    content_fingerprint: u64,
    metadata: HashMap<String, GgufValue>,
    tensors: HashMap<String, GgufTensor>,
    /// Mapping from Mistral's `layers.{layer_idx}` index to fused GGUF `blk.{bid}` index.
    layer_to_block: HashMap<usize, usize>,
    /// Whether fused block `bid` is a GDP recurrent mixer (needs `_reorder_updates` inverse).
    block_is_gdp: Vec<bool>,
    /// Fused block index holding the MTP layer (`nextn`), if present in the GGUF or MTP sidecar.
    mtp_block_id: Option<usize>,
    /// Extracted Pixtral vision configuration from an attached `mmproj-*.gguf` sidecar, if present.
    vision_config: Option<VisionEncoderConfig>,
    /// Path of the attached `mmproj-*.gguf` vision sidecar, if any.
    vision_sidecar_path: Option<PathBuf>,
    /// Path of the attached `mtp-*.gguf` MTP sidecar, if any.
    mtp_sidecar_path: Option<PathBuf>,
    /// GDP parameters cached for un-reordering `(r, h, d) -> (h, r, d)` on load.
    gdp_heads: usize,
    gdp_householder: usize,
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn read_i8<R: Read>(r: &mut R) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}
fn read_u16<R: Read>(r: &mut R) -> Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn read_i16<R: Read>(r: &mut R) -> Result<i16> {
    Ok(read_u16(r)? as i16)
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32<R: Read>(r: &mut R) -> Result<i32> {
    Ok(read_u32(r)? as i32)
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn read_i64<R: Read>(r: &mut R) -> Result<i64> {
    Ok(read_u64(r)? as i64)
}
fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64<R: Read>(r: &mut R) -> Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}

/// Byte width of fixed-size GGUF scalar metadata value types.
fn fixed_gguf_scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn seek_forward<R: Seek>(r: &mut R, bytes: u64) -> Result<()> {
    let delta = i64::try_from(bytes).map_err(|_| anyhow!("GGUF seek offset overflow: {bytes}"))?;
    r.seek(SeekFrom::Current(delta))?;
    Ok(())
}

fn read_gguf_string<R: Read>(r: &mut R) -> Result<String> {
    let raw_len = read_u64(r)?;
    ensure!(
        raw_len <= MAX_GGUF_STRING_BYTES,
        "GGUF string length too large: {raw_len}"
    );
    let len = raw_len as usize;
    let mut buf = memory::try_vec(len, 0u8, "GGUF string")?;
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8(buf)
        .unwrap_or_else(|e| String::from_utf8_lossy(e.as_bytes()).into_owned()))
}

fn skip_gguf_array<R: Read + Seek>(
    r: &mut R,
    elem_ty: u32,
    count: u64,
    depth: usize,
) -> Result<()> {
    ensure!(
        depth <= MAX_GGUF_SKIP_DEPTH,
        "GGUF metadata array nesting too deep (>{MAX_GGUF_SKIP_DEPTH})"
    );
    ensure!(
        count <= MAX_GGUF_ARRAY_COUNT,
        "GGUF metadata array length too large: {count}"
    );
    if let Some(sz) = fixed_gguf_scalar_size(elem_ty) {
        let bytes = count
            .checked_mul(sz)
            .ok_or_else(|| anyhow!("GGUF array byte length overflow"))?;
        seek_forward(r, bytes)
    } else {
        for _ in 0..count {
            skip_gguf_value(r, elem_ty, depth + 1)?;
        }
        Ok(())
    }
}

fn skip_gguf_value<R: Read + Seek>(r: &mut R, vtype: u32, depth: usize) -> Result<()> {
    ensure!(
        depth <= MAX_GGUF_SKIP_DEPTH,
        "GGUF metadata value nesting too deep (>{MAX_GGUF_SKIP_DEPTH})"
    );
    if let Some(sz) = fixed_gguf_scalar_size(vtype) {
        return seek_forward(r, sz);
    }
    match vtype {
        8 => {
            let len = read_u64(r)?;
            ensure!(
                len <= MAX_GGUF_STRING_BYTES,
                "GGUF skipped string too large: {len}"
            );
            seek_forward(r, len)
        }
        9 => {
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)?;
            skip_gguf_array(r, elem_ty, count, depth + 1)
        }
        other => bail!("unknown GGUF metadata value type {other}"),
    }
}

fn read_gguf_value<R: Read + Seek>(
    r: &mut R,
    key: &str,
    vtype: u32,
    keep_tokenizer_arrays: bool,
) -> Result<GgufValue> {
    Ok(match vtype {
        0 => GgufValue::U8(read_u8(r)?),
        1 => GgufValue::I8(read_i8(r)?),
        2 => GgufValue::U16(read_u16(r)?),
        3 => GgufValue::I16(read_i16(r)?),
        4 => GgufValue::U32(read_u32(r)?),
        5 => GgufValue::I32(read_i32(r)?),
        6 => GgufValue::F32(read_f32(r)?),
        7 => GgufValue::Bool(read_u8(r)? != 0),
        8 => GgufValue::String(read_gguf_string(r)?),
        10 => GgufValue::U64(read_u64(r)?),
        11 => GgufValue::I64(read_i64(r)?),
        12 => GgufValue::F64(read_f64(r)?),
        9 => {
            let elem_ty = read_u32(r)?;
            let raw_count = read_u64(r)?;
            ensure!(
                raw_count <= MAX_GGUF_ARRAY_COUNT,
                "GGUF metadata array '{key}' length too large: {raw_count}"
            );
            let keep_array = (keep_tokenizer_arrays
                && (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.token_type"))
                || key.ends_with(".attention.head_count")
                || key.ends_with(".attention.head_count_kv")
                || key.ends_with(".feed_forward_length")
                || key.ends_with(".expert_feed_forward_length");
            if !keep_array {
                skip_gguf_array(r, elem_ty, raw_count, 0)?;
                return Ok(GgufValue::SkippedArray);
            }
            let count = raw_count as usize;
            match elem_ty {
                4 => {
                    let mut v = memory::try_vec_with_capacity(count, "GGUF u32 array")?;
                    for _ in 0..count {
                        v.push(read_u32(r)?);
                    }
                    GgufValue::U32Array(v)
                }
                5 => {
                    let mut v = memory::try_vec_with_capacity(count, "GGUF i32 array")?;
                    for _ in 0..count {
                        v.push(read_i32(r)?);
                    }
                    GgufValue::I32Array(v)
                }
                8 => {
                    let mut v = memory::try_vec_with_capacity(count, "GGUF string array")?;
                    for _ in 0..count {
                        v.push(read_gguf_string(r)?);
                    }
                    GgufValue::StringArray(v)
                }
                other => {
                    skip_gguf_array(r, other, raw_count, 0)?;
                    GgufValue::SkippedArray
                }
            }
        }
        other => bail!("unknown GGUF metadata value type {other}"),
    })
}

fn is_mmproj_gguf_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("mmproj") || lower.contains("-mmproj")
}

fn is_mtp_gguf_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.starts_with("mtp-") || lower.starts_with("mtp_")
}

fn is_auxiliary_gguf_name(name: &str) -> bool {
    is_mmproj_gguf_name(name) || is_mtp_gguf_name(name)
}

fn mmproj_name_rank(path: &Path) -> (u8, String) {
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let tier = if lower.contains("bf16") {
        0
    } else if lower.contains("f16") {
        1
    } else if lower.contains("f32") {
        2
    } else if lower.contains("q8_0") || lower.contains("q8") {
        3
    } else {
        4
    };
    (tier, path.to_string_lossy().into_owned())
}

fn mtp_name_rank(path: &Path) -> (u8, String) {
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let tier = if lower.contains("bf16") {
        0
    } else if lower.contains("mxfp4") {
        1
    } else if lower.contains("f16") {
        2
    } else if lower.contains("q8_0") || lower.contains("q8") {
        3
    } else {
        4
    };
    (tier, path.to_string_lossy().into_owned())
}

fn collect_ggufs_in_dir(dir: &Path, pred: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    rd.flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                && p.file_name().and_then(|s| s.to_str()).is_some_and(&pred)
        })
        .collect()
}

/// Discover candidate auxiliary sidecar GGUFs (`mmproj` or `mtp`) near `primary_path`.
/// Searches the main shard's directory (and its `mtp/` subdir) first, then its parent repo
/// root (and `<parent>/mtp/`, matching Unsloth's `UD-Q4_K_XL/` + root `mmproj`/`mtp/` layout).
/// Within each search tier, higher-precision / lossless variants are ranked first.
fn discover_sidecar_candidates(
    primary_path: &Path,
    pred: impl Fn(&str) -> bool,
    rank: impl Fn(&Path) -> (u8, String),
) -> Vec<PathBuf> {
    let Some(shard_dir) = primary_path.parent() else {
        return Vec::new();
    };
    let mut tiers: Vec<Vec<PathBuf>> = Vec::with_capacity(2);
    tiers.push(vec![shard_dir.to_path_buf(), shard_dir.join("mtp")]);
    if let Some(parent_dir) = shard_dir.parent() {
        if parent_dir != shard_dir && !parent_dir.as_os_str().is_empty() {
            tiers.push(vec![parent_dir.to_path_buf(), parent_dir.join("mtp")]);
        }
    }

    let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
    let mut out = Vec::new();
    for dirs in tiers {
        let mut tier_found = Vec::new();
        for d in dirs {
            for p in collect_ggufs_in_dir(&d, &pred) {
                if seen.insert(p.clone()) {
                    tier_found.push(p);
                }
            }
        }
        tier_found.sort_by_key(|p| rank(p));
        out.extend(tier_found);
    }
    out
}

fn dir_main_ggufs(dir: &Path) -> Vec<PathBuf> {
    let mut ggufs: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_file()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|n| !is_auxiliary_gguf_name(n))
            })
            .collect(),
        Err(_) => Vec::new(),
    };
    ggufs.sort();
    ggufs
}

fn gguf_child_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut subdirs: Vec<PathBuf> = match fs::read_dir(dir) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_dir() && !dir_main_ggufs(p).is_empty())
            .collect(),
        Err(_) => Vec::new(),
    };
    subdirs.sort();
    subdirs
}

/// Detect whether `path` is a `.gguf` file or a directory containing a non-auxiliary `.gguf` model
/// (either directly or 1 level down, matching Unsloth HF snapshot layouts like `UD-Q4_K_XL/`).
pub fn is_gguf_path(path: &Path) -> bool {
    if path.is_file() {
        return path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    }
    if path.is_dir() && !path.join("consolidated.safetensors.index.json").exists() {
        if !dir_main_ggufs(path).is_empty() {
            return true;
        }
        return !gguf_child_dirs(path).is_empty();
    }
    false
}

/// Parse trailing `-00001-of-00003.gguf` shard pattern, returning
/// `(prefix, idx_1based, total, width, ext)`.
fn parse_gguf_shard_name(file_name: &str) -> Option<(&str, usize, usize, usize, &str)> {
    let (stem, ext) = if let Some(s) = file_name.strip_suffix(".gguf") {
        (s, ".gguf")
    } else {
        (file_name.strip_suffix(".GGUF")?, ".GGUF")
    };
    let (before_of, total_str) = stem.rsplit_once("-of-")?;
    let (prefix, idx_str) = before_of.rsplit_once('-')?;
    if idx_str.is_empty()
        || total_str.is_empty()
        || !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let idx: usize = idx_str.parse().ok()?;
    let total: usize = total_str.parse().ok()?;
    if idx == 0 || total == 0 || idx > total || total > MAX_GGUF_SHARDS {
        return None;
    }
    Some((prefix, idx, total, total_str.len(), ext))
}

/// Discover all `.gguf` shard paths in order starting from either a single `.gguf` file or a directory.
pub fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        let fname = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| anyhow!("invalid GGUF file path {}", path.display()))?;
        if let Some((prefix, _idx, total, width, ext)) = parse_gguf_shard_name(fname) {
            let parent = path.parent().unwrap_or_else(|| Path::new("."));
            let mut shards = Vec::with_capacity(total);
            for i in 1..=total {
                let candidate =
                    parent.join(format!("{prefix}-{i:0width$}-of-{total:0width$}{ext}"));
                ensure!(
                    candidate.is_file(),
                    "missing GGUF shard {i}/{total}: {}",
                    candidate.display()
                );
                shards.push(candidate);
            }
            return Ok(shards);
        }
        return Ok(vec![path.to_path_buf()]);
    }

    ensure!(
        path.is_dir(),
        "GGUF path '{}' does not exist",
        path.display()
    );
    let main_ggufs = dir_main_ggufs(path);
    if main_ggufs.is_empty() {
        // Support 1-level quant subdirectories used by Unsloth HF repos (e.g. `UD-Q4_K_XL/`).
        let subdirs = gguf_child_dirs(path);
        if subdirs.len() == 1 {
            return discover_gguf_shards(&subdirs[0]);
        }
        if subdirs.len() > 1 {
            let names = subdirs
                .iter()
                .filter_map(|p| p.file_name().and_then(|s| s.to_str()))
                .collect::<Vec<_>>()
                .join(", ");
            bail!(
                "directory '{}' contains multiple GGUF subdirectories ({names}); pass the desired subdirectory or .gguf file via --model",
                path.display()
            );
        }
        bail!("no model .gguf files found in {}", path.display());
    }

    if main_ggufs.len() == 1 {
        return discover_gguf_shards(&main_ggufs[0]);
    }

    // Check if all main GGUFs belong to a single sharded set.
    let first_name = main_ggufs[0]
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if let Some((prefix, _, total, _, ext)) = parse_gguf_shard_name(first_name) {
        let same_set = main_ggufs.len() == total
            && main_ggufs.iter().all(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .and_then(parse_gguf_shard_name)
                    .is_some_and(|(pr, _, tot, _, e)| pr == prefix && tot == total && e == ext)
            });
        if same_set {
            return discover_gguf_shards(&main_ggufs[0]);
        }
    }

    let names = main_ggufs
        .iter()
        .filter_map(|p| p.file_name().and_then(|s| s.to_str()))
        .collect::<Vec<_>>()
        .join(", ");
    bail!(
        "directory '{}' contains multiple GGUF files ({names}); pass the specific .gguf file via --model",
        path.display()
    );
}

/// Feed up to three 64 KiB spot samples (head, middle, tail) of a GGUF shard into `sink` so
/// fingerprints distinguish different metadata, quant recipes, and same-size fine-tunes whose
/// leading metadata exceeds 64 KiB, without hashing tens of gigabytes at startup.
pub(crate) fn feed_shard_spot_samples(
    file: &mut File,
    file_len: u64,
    buf: &mut [u8],
    mut sink: impl FnMut(&[u8]),
) -> Result<()> {
    let cap = buf.len().min(SPOT_FP_SAMPLE_BYTES) as u64;
    if file_len == 0 || cap == 0 {
        return Ok(());
    }
    let mut offsets = [0u64; 3];
    let mut n = 0usize;
    offsets[n] = 0;
    n += 1;
    if file_len > cap {
        let tail = file_len - cap;
        let mid = (file_len / 2).saturating_sub(cap / 2);
        if mid > 0 && mid < tail {
            offsets[n] = mid;
            n += 1;
        }
        offsets[n] = tail;
        n += 1;
    }
    for &off in &offsets[..n] {
        let take = (file_len - off).min(cap) as usize;
        file.seek(SeekFrom::Start(off))?;
        file.read_exact(&mut buf[..take])?;
        sink(&off.to_le_bytes());
        sink(&(take as u64).to_le_bytes());
        sink(&buf[..take]);
    }
    Ok(())
}

#[inline]
fn fnv1a_update(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

struct ParsedGgufShard {
    file: File,
    file_len: u64,
    file_name: String,
    metadata: HashMap<String, GgufValue>,
    tensors: HashMap<String, GgufTensor>,
}

fn parse_gguf_shard_file(
    sp: &Path,
    shard_idx: usize,
    keep_tokenizer_arrays: bool,
    fingerprint: Option<(&mut u64, &mut [u8])>,
) -> Result<ParsedGgufShard> {
    let mut file =
        File::open(sp).with_context(|| format!("failed to open GGUF file {}", sp.display()))?;
    let file_len = file.metadata()?.len();

    if let Some((fp, sample_buf)) = fingerprint {
        // Hash head + middle + tail spot samples before enabling F_NOCACHE.
        fnv1a_update(fp, &(shard_idx as u64).to_le_bytes());
        fnv1a_update(fp, &file_len.to_le_bytes());
        feed_shard_spot_samples(&mut file, file_len, sample_buf, |chunk| {
            fnv1a_update(fp, chunk);
        })?;
        file.seek(SeekFrom::Start(0))?;
    }

    let mut reader = BufReader::with_capacity(256 * 1024, &file);
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    ensure!(
        &magic == GGUF_MAGIC,
        "'{}' is not a valid GGUF file (bad magic)",
        sp.display()
    );
    let version = read_u32(&mut reader)?;
    ensure!(
        version == 2 || version == 3,
        "unsupported GGUF version {version} in '{}'",
        sp.display()
    );
    let raw_tensor_count = read_u64(&mut reader)?;
    let raw_kv_count = read_u64(&mut reader)?;
    ensure!(
        raw_tensor_count <= MAX_GGUF_TENSOR_COUNT,
        "GGUF tensor count too large ({raw_tensor_count}) in '{}'",
        sp.display()
    );
    ensure!(
        raw_kv_count <= MAX_GGUF_KV_COUNT,
        "GGUF metadata KV count too large ({raw_kv_count}) in '{}'",
        sp.display()
    );
    let tensor_count = raw_tensor_count as usize;
    let kv_count = raw_kv_count as usize;

    let mut alignment = GGUF_DEFAULT_ALIGNMENT;
    let mut metadata: HashMap<String, GgufValue> = HashMap::new();
    for _ in 0..kv_count {
        let key = read_gguf_string(&mut reader)?;
        let vtype = read_u32(&mut reader)?;
        let val = read_gguf_value(&mut reader, &key, vtype, keep_tokenizer_arrays)?;
        if key == "general.alignment" {
            if let Some(a) = val.as_usize() {
                alignment = (a as u64).max(1);
            }
        }
        metadata.insert(key, val);
    }

    let mut raw_tensors: Vec<(String, Vec<usize>, GgmlType, u64)> =
        memory::try_vec_with_capacity(tensor_count, "GGUF tensor table")?;
    for _ in 0..tensor_count {
        let name = read_gguf_string(&mut reader)?;
        let n_dims = read_u32(&mut reader)? as usize;
        ensure!(
            n_dims <= 8,
            "invalid GGUF tensor rank {n_dims} for '{name}'"
        );
        let mut ne = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            let dim = usize::try_from(read_u64(&mut reader)?)
                .map_err(|_| anyhow!("GGUF tensor '{name}' dimension overflow"))?;
            ne.push(dim);
        }
        let ty = GgmlType::from_u32(read_u32(&mut reader)?)
            .with_context(|| format!("tensor '{name}' in {}", sp.display()))?;
        let rel_offset = read_u64(&mut reader)?;
        raw_tensors.push((name, ne, ty, rel_offset));
    }

    let pos = reader.stream_position()?;
    let data_base = pos
        .div_ceil(alignment)
        .checked_mul(alignment)
        .ok_or_else(|| anyhow!("GGUF data section offset overflow in {}", sp.display()))?;
    ensure!(
        data_base <= file_len,
        "GGUF data section out of bounds in {}",
        sp.display()
    );

    let mut tensors: HashMap<String, GgufTensor> = HashMap::with_capacity(tensor_count);
    for (name, ne, ggml_type, rel_offset) in raw_tensors {
        let cols = *ne.first().unwrap_or(&1);
        let row_bytes = ggml_type.row_bytes(cols)?;
        let mut outer = 1usize;
        for &d in ne.iter().skip(1) {
            outer = outer
                .checked_mul(d)
                .ok_or_else(|| anyhow!("GGUF tensor '{name}' shape overflow"))?;
        }
        let byte_len = row_bytes
            .checked_mul(outer)
            .ok_or_else(|| anyhow!("GGUF tensor '{name}' byte length overflow"))?;
        let offset = data_base
            .checked_add(rel_offset)
            .ok_or_else(|| anyhow!("GGUF tensor '{name}' offset overflow"))?;
        let end = offset
            .checked_add(byte_len as u64)
            .ok_or_else(|| anyhow!("GGUF tensor '{name}' end offset overflow"))?;
        ensure!(
            end <= file_len,
            "GGUF tensor '{name}' exceeds file size in {}",
            sp.display()
        );
        // Strip GGML's trailing unit padding dims (e.g. `llama-gguf-split` writing
        // `n_dims = 4` with `[ne0, ne1, ne2, 1]` / `[ne0, ne1, 1, 1]`) before reversing
        // column-major `ne` into row-major `shape`, matching `ggml_n_dims()`.
        let mut shape = ne;
        while shape.len() > 1 && shape.last() == Some(&1) {
            shape.pop();
        }
        shape.reverse(); // GGUF column-major -> row-major
        tensors.insert(
            name,
            GgufTensor {
                shard_idx,
                shape,
                ggml_type,
                offset,
                byte_len,
            },
        );
    }

    drop(reader);
    let _ = enable_nocache(&file);
    let file_name = sp
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_string();
    Ok(ParsedGgufShard {
        file,
        file_len,
        file_name,
        metadata,
        tensors,
    })
}

impl GgufStore {
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_sidecars(path, None, None)
    }

    pub fn open_with_sidecars(
        path: &Path,
        mmproj_override: Option<&Path>,
        mtp_override: Option<&Path>,
    ) -> Result<Self> {
        let shard_paths = discover_gguf_shards(path)?;
        let primary_path = shard_paths[0].clone();

        let mut shard_names = Vec::with_capacity(shard_paths.len());
        let mut shard_lens = Vec::with_capacity(shard_paths.len());
        let mut shard_files = Vec::with_capacity(shard_paths.len());
        let mut content_fingerprint = 0xcbf29ce484222325u64;
        let mut metadata: HashMap<String, GgufValue> = HashMap::new();
        let mut tensors: HashMap<String, GgufTensor> = HashMap::new();
        let mut sample_buf = vec![0u8; SPOT_FP_SAMPLE_BYTES];

        for (shard_idx, sp) in shard_paths.iter().enumerate() {
            let parsed = parse_gguf_shard_file(
                sp,
                shard_idx,
                true,
                Some((&mut content_fingerprint, &mut sample_buf)),
            )?;
            for (k, v) in parsed.metadata {
                if shard_idx == 0 || !metadata.contains_key(&k) {
                    metadata.insert(k, v);
                }
            }
            tensors.extend(parsed.tensors);
            shard_names.push(parsed.file_name);
            shard_lens.push(parsed.file_len);
            shard_files.push(parsed.file);
        }

        let mut store = Self {
            primary_path,
            shard_names,
            shard_lens,
            shard_files,
            content_fingerprint,
            metadata,
            tensors,
            layer_to_block: HashMap::new(),
            block_is_gdp: Vec::new(),
            mtp_block_id: None,
            vision_config: None,
            vision_sidecar_path: None,
            mtp_sidecar_path: None,
            gdp_heads: 0,
            gdp_householder: 3,
        };
        store.build_nemochonk_index()?;
        store.validate_mxfp4_experts()?;
        store.attach_sidecars(mmproj_override, mtp_override, &mut sample_buf)?;
        Ok(store)
    }

    fn attach_sidecars(
        &mut self,
        mmproj_override: Option<&Path>,
        mtp_override: Option<&Path>,
        sample_buf: &mut [u8],
    ) -> Result<()> {
        let base_params = self.extract_params()?;

        // 1. MTP sidecar (`mtp-*.gguf`): attach when explicitly provided or when main GGUF does
        //    not embed a native MXFP4 `nextn` layer.
        if let Some(mtp_path) = mtp_override {
            self.try_attach_mtp_sidecar(mtp_path, &base_params, sample_buf, true)
                .with_context(|| {
                    format!("failed to load MTP sidecar GGUF '{}'", mtp_path.display())
                })?;
        } else if self.mtp_block_id.is_none() {
            let candidates =
                discover_sidecar_candidates(&self.primary_path, is_mtp_gguf_name, mtp_name_rank);
            for cand in candidates {
                match self.try_attach_mtp_sidecar(&cand, &base_params, sample_buf, false) {
                    Ok(true) => break,
                    Ok(false) => continue,
                    Err(_) => continue,
                }
            }
        }

        // 2. Vision sidecar (`mmproj-*.gguf`): attach when explicitly provided or auto-discovered.
        if let Some(mmproj_path) = mmproj_override {
            self.try_attach_vision_sidecar(mmproj_path, &base_params, true)
                .with_context(|| {
                    format!(
                        "failed to load vision sidecar GGUF '{}'",
                        mmproj_path.display()
                    )
                })?;
        } else {
            let candidates = discover_sidecar_candidates(
                &self.primary_path,
                is_mmproj_gguf_name,
                mmproj_name_rank,
            );
            for cand in candidates {
                match self.try_attach_vision_sidecar(&cand, &base_params, false) {
                    Ok(true) => break,
                    Ok(false) => continue,
                    Err(_) => continue,
                }
            }
        }
        Ok(())
    }

    fn try_attach_mtp_sidecar(
        &mut self,
        path: &Path,
        base_params: &MistralParams,
        sample_buf: &mut [u8],
        explicit: bool,
    ) -> Result<bool> {
        let shard_idx = self.shard_files.len();
        let mut sidecar_fp = self.content_fingerprint;
        let parsed =
            parse_gguf_shard_file(path, shard_idx, false, Some((&mut sidecar_fp, sample_buf)))?;

        let arch = parsed
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("");
        if !arch.eq_ignore_ascii_case("nemochonk") {
            if explicit {
                bail!("MTP sidecar architecture '{arch}' != 'nemochonk'");
            }
            return Ok(false);
        }
        if let Some(dim) = parsed
            .metadata
            .get("nemochonk.embedding_length")
            .and_then(GgufValue::as_usize)
        {
            if dim != base_params.dim {
                if explicit {
                    bail!(
                        "MTP sidecar embedding_length ({dim}) != main model dim ({})",
                        base_params.dim
                    );
                }
                return Ok(false);
            }
        }
        if let Some(ne) = parsed
            .metadata
            .get("nemochonk.expert_count")
            .and_then(GgufValue::as_usize)
        {
            if ne != base_params.moe.num_experts {
                if explicit {
                    bail!(
                        "MTP sidecar expert_count ({ne}) != main model expert_count ({})",
                        base_params.moe.num_experts
                    );
                }
                return Ok(false);
            }
        }
        if let Some(lat) = parsed
            .metadata
            .get("nemochonk.moe_latent_size")
            .and_then(GgufValue::as_usize)
        {
            if lat != base_params.moe.expert_latent_dim {
                if explicit {
                    bail!(
                        "MTP sidecar moe_latent_size ({lat}) != main model expert_latent_dim ({})",
                        base_params.moe.expert_latent_dim
                    );
                }
                return Ok(false);
            }
        }

        let trunk_blocks = self.block_is_gdp.len();
        let expected_eh = format!("blk.{trunk_blocks}.nextn.eh_proj.weight");
        let src_bid = if parsed.tensors.contains_key(&expected_eh) {
            Some(trunk_blocks)
        } else {
            parsed.tensors.keys().find_map(|name| {
                let rest = name.strip_prefix("blk.")?;
                let (idx_s, tail) = rest.split_once('.')?;
                if tail == "nextn.eh_proj.weight" {
                    idx_s.parse::<usize>().ok()
                } else {
                    None
                }
            })
        };
        let Some(src_bid) = src_bid else {
            if explicit {
                bail!("MTP sidecar missing 'blk.<id>.nextn.eh_proj.weight'");
            }
            return Ok(false);
        };

        let up_name = format!("blk.{src_bid}.ffn_up_exps.weight");
        let dn_name = format!("blk.{src_bid}.ffn_down_exps.weight");
        let (Some(up), Some(dn)) = (parsed.tensors.get(&up_name), parsed.tensors.get(&dn_name))
        else {
            if explicit {
                bail!("MTP sidecar missing routed expert tensors '{up_name}' / '{dn_name}'");
            }
            return Ok(false);
        };
        if up.ggml_type != GgmlType::MXFP4 || dn.ggml_type != GgmlType::MXFP4 {
            if explicit {
                bail!(
                    "MTP sidecar routed experts use '{}'/'{}', expected native MXFP4",
                    up.ggml_type.name(),
                    dn.ggml_type.name()
                );
            }
            return Ok(false);
        }
        let eh_name = format!("blk.{src_bid}.nextn.eh_proj.weight");
        let eh = &parsed.tensors[&eh_name];
        if !eh.shape_matches(&[base_params.dim, base_params.dim * 2]) {
            if explicit {
                bail!(
                    "MTP sidecar '{eh_name}' shape {:?} != [{}, {}]",
                    eh.shape,
                    base_params.dim,
                    base_params.dim * 2
                );
            }
            return Ok(false);
        }

        // Attach only the MTP block's tensors (never overwrite main `token_embd` / `output`).
        let src_prefix = format!("blk.{src_bid}.");
        let dst_prefix = format!("blk.{trunk_blocks}.");
        for (name, tensor) in parsed.tensors {
            if let Some(rest) = name.strip_prefix(&src_prefix) {
                self.tensors.insert(format!("{dst_prefix}{rest}"), tensor);
            }
        }
        self.content_fingerprint = sidecar_fp;
        self.shard_names.push(parsed.file_name);
        self.shard_lens.push(parsed.file_len);
        self.shard_files.push(parsed.file);
        self.mtp_block_id = Some(trunk_blocks);
        self.mtp_sidecar_path = Some(path.to_path_buf());
        Ok(true)
    }

    fn lookup_special_token_id(&self, needle: &str, fallback: u32) -> u32 {
        if let Some(GgufValue::StringArray(tokens)) = self.metadata.get("tokenizer.ggml.tokens") {
            if let Some(idx) = tokens.iter().position(|t| t == needle) {
                if let Ok(id) = u32::try_from(idx) {
                    return id;
                }
            }
        }
        fallback
    }

    fn try_attach_vision_sidecar(
        &mut self,
        path: &Path,
        base_params: &MistralParams,
        explicit: bool,
    ) -> Result<bool> {
        let shard_idx = self.shard_files.len();
        let parsed = parse_gguf_shard_file(path, shard_idx, false, None)?;

        let arch = parsed
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("");
        if !arch.eq_ignore_ascii_case("clip") {
            if explicit {
                bail!("vision sidecar architecture '{arch}' != 'clip'");
            }
            return Ok(false);
        }
        let has_vis = parsed
            .metadata
            .get("clip.has_vision_encoder")
            .and_then(GgufValue::as_bool)
            .unwrap_or(true);
        if !has_vis {
            if explicit {
                bail!("vision sidecar has clip.has_vision_encoder=false");
            }
            return Ok(false);
        }
        let proj_type = parsed
            .metadata
            .get("clip.projector_type")
            .and_then(GgufValue::as_str)
            .unwrap_or("");
        if !proj_type.eq_ignore_ascii_case("pixtral") {
            if explicit {
                bail!("unsupported vision sidecar clip.projector_type '{proj_type}' (expected 'pixtral')");
            }
            return Ok(false);
        }
        let proj_dim = parsed
            .metadata
            .get("clip.vision.projection_dim")
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        if proj_dim != base_params.dim {
            if explicit {
                bail!(
                    "vision sidecar clip.vision.projection_dim ({proj_dim}) != main model dim ({})",
                    base_params.dim
                );
            }
            return Ok(false);
        }

        let hidden_size = match parsed
            .metadata
            .get("clip.vision.embedding_length")
            .and_then(GgufValue::as_usize)
        {
            Some(v) if v > 0 => v,
            _ => {
                if explicit {
                    bail!("vision sidecar missing clip.vision.embedding_length");
                }
                return Ok(false);
            }
        };
        let intermediate_size = match parsed
            .metadata
            .get("clip.vision.feed_forward_length")
            .and_then(GgufValue::as_usize)
        {
            Some(v) if v > 0 => v,
            _ => {
                if explicit {
                    bail!("vision sidecar missing clip.vision.feed_forward_length");
                }
                return Ok(false);
            }
        };
        let num_hidden_layers = match parsed
            .metadata
            .get("clip.vision.block_count")
            .and_then(GgufValue::as_usize)
        {
            Some(v) if v > 0 => v,
            _ => {
                if explicit {
                    bail!("vision sidecar missing clip.vision.block_count");
                }
                return Ok(false);
            }
        };
        let num_attention_heads = match parsed
            .metadata
            .get("clip.vision.attention.head_count")
            .and_then(GgufValue::as_usize)
        {
            Some(v) if v > 0 => v,
            _ => {
                if explicit {
                    bail!("vision sidecar missing clip.vision.attention.head_count");
                }
                return Ok(false);
            }
        };
        let patch_size = match parsed
            .metadata
            .get("clip.vision.patch_size")
            .and_then(GgufValue::as_usize)
        {
            Some(v) if v > 0 => v,
            _ => {
                if explicit {
                    bail!("vision sidecar missing clip.vision.patch_size");
                }
                return Ok(false);
            }
        };
        let image_size = parsed
            .metadata
            .get("clip.vision.image_size")
            .and_then(GgufValue::as_usize)
            .unwrap_or(1540);
        let max_image_size = parsed
            .metadata
            .get("clip.vision.preproc_image_size")
            .and_then(GgufValue::as_usize)
            .unwrap_or(image_size);
        let spatial_merge_size = parsed
            .metadata
            .get("clip.vision.spatial_merge_size")
            .and_then(GgufValue::as_usize)
            .unwrap_or(2);
        let rope_theta = parsed
            .metadata
            .get("clip.rope.freq_base")
            .and_then(GgufValue::as_f32)
            .unwrap_or(10000.0);

        let Some(patch_t) = parsed.tensors.get("v.patch_embd.weight") else {
            if explicit {
                bail!("vision sidecar missing 'v.patch_embd.weight'");
            }
            return Ok(false);
        };
        let num_channels = match patch_t.shape.as_slice() {
            [d, ch, ph, pw] if *d == hidden_size && *ph == patch_size && *pw == patch_size => *ch,
            _ => {
                if explicit {
                    bail!(
                        "vision sidecar 'v.patch_embd.weight' shape {:?} != [{hidden_size}, 3, {patch_size}, {patch_size}]",
                        patch_t.shape
                    );
                }
                return Ok(false);
            }
        };

        let has_required = parsed.tensors.contains_key("v.pre_ln.weight")
            && parsed.tensors.contains_key("mm.patch_merger.weight")
            && parsed.tensors.contains_key("v.blk.0.attn_q.weight")
            && ((parsed.tensors.contains_key("mm.1.weight")
                && parsed.tensors.contains_key("mm.2.weight"))
                || (parsed.tensors.contains_key("mm.0.weight")
                    && parsed.tensors.contains_key("mm.2.weight")));
        if !has_required {
            if explicit {
                bail!("vision sidecar is missing required Pixtral vision/projector tensors");
            }
            return Ok(false);
        }

        let vision_cfg = VisionEncoderConfig {
            image_token_id: self.lookup_special_token_id("[IMG]", 10),
            image_break_token_id: self.lookup_special_token_id("[IMG_BREAK]", 12),
            image_end_token_id: self.lookup_special_token_id("[IMG_END]", 13),
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            mm_projector_id: "patch_merge".to_string(),
            spatial_merge_size,
            hidden_size,
            num_channels,
            image_size,
            max_image_size,
            patch_size,
            rope_theta,
            add_pre_mm_projector_layer_norm: parsed.tensors.contains_key("mm.input_norm.weight"),
            adapter_bias: false,
            projector_gelu_tanh_approximate: true,
        };

        // Keep `mmproj` file handle in `shard_files` for on-demand reads without polluting
        // `shard_names`/`content_fingerprint` (so adding mmproj never invalidates the 1-blob cache).
        for (name, tensor) in parsed.tensors {
            if name.starts_with("v.") || name.starts_with("mm.") {
                self.tensors.insert(name, tensor);
            }
        }
        self.shard_files.push(parsed.file);
        self.vision_config = Some(vision_cfg);
        self.vision_sidecar_path = Some(path.to_path_buf());
        Ok(true)
    }

    pub fn vision_sidecar_path(&self) -> Option<&Path> {
        self.vision_sidecar_path.as_deref()
    }

    pub fn mtp_sidecar_path(&self) -> Option<&Path> {
        self.mtp_sidecar_path.as_deref()
    }

    /// Best-effort Hugging Face repository ID hint (e.g. `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`)
    /// derived from either the HF cache path or GGUF metadata, for actionable download warnings.
    pub fn suggested_hf_repo(&self) -> Option<String> {
        // 1. Check HF Hub cache directory naming (`.../models--<org>--<repo>/snapshots/...`).
        for comp in self.primary_path.components() {
            let s = comp.as_os_str().to_str()?;
            if let Some(rest) = s.strip_prefix("models--") {
                if let Some((org, repo)) = rest.split_once("--") {
                    if !org.is_empty() && !repo.is_empty() {
                        return Some(format!("{org}/{repo}"));
                    }
                }
            }
        }
        // 2. Infer from GGUF metadata (`general.quantized_by` / `general.repo_url` + `general.name`).
        let name = self
            .metadata
            .get("general.name")
            .and_then(GgufValue::as_str)?;
        let org = self
            .metadata
            .get("general.repo_url")
            .and_then(GgufValue::as_str)
            .and_then(|u| u.trim_end_matches('/').rsplit('/').next())
            .filter(|s| !s.is_empty() && *s != "huggingface.co")
            .or_else(|| {
                self.metadata
                    .get("general.quantized_by")
                    .and_then(GgufValue::as_str)
                    .map(|q| {
                        if q.eq_ignore_ascii_case("unsloth") {
                            "unsloth"
                        } else {
                            q
                        }
                    })
            })?;
        let repo = if name.ends_with("-GGUF") {
            name.to_string()
        } else {
            format!("{name}-GGUF")
        };
        Some(format!("{org}/{repo}"))
    }

    /// Directory where sidecar `mmproj`/`mtp` GGUFs should be placed for auto-discovery.
    pub fn sidecar_download_dir(&self) -> Option<&Path> {
        let shard_dir = self.primary_path.parent()?;
        // Unsloth quant subdirectories (`.../UD-Q4_K_XL/*.gguf`) keep shared sidecars one level up.
        let dir_name = shard_dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if dir_name.starts_with("UD-") || dir_name.starts_with("IQ") || dir_name.starts_with("Q") {
            if let Some(parent) = shard_dir.parent() {
                if !parent.as_os_str().is_empty() {
                    return Some(parent);
                }
            }
        }
        Some(shard_dir)
    }

    pub fn shard_count(&self) -> usize {
        self.shard_names.len()
    }
    pub fn total_shard_bytes(&self) -> u64 {
        self.shard_lens.iter().copied().sum()
    }
    pub fn shard_names(&self) -> &[String] {
        &self.shard_names
    }
    pub fn content_fingerprint(&self) -> u64 {
        self.content_fingerprint
    }
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
    pub fn metadata(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn read_range_into(&self, shard_idx: usize, start: u64, dst: &mut [u8]) -> Result<()> {
        #[cfg(unix)]
        {
            self.shard_files[shard_idx].read_exact_at(dst, start)?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (shard_idx, start, dst);
            bail!("GGUF pread requires Unix targets");
        }
    }

    fn require_usize(&self, key: &str) -> Result<usize> {
        self.metadata
            .get(key)
            .and_then(GgufValue::as_usize)
            .ok_or_else(|| anyhow!("GGUF missing required integer metadata '{key}'"))
    }

    fn require_f32(&self, key: &str) -> Result<f32> {
        self.metadata
            .get(key)
            .and_then(GgufValue::as_f32)
            .ok_or_else(|| anyhow!("GGUF missing required float metadata '{key}'"))
    }

    /// Reconstruct `MistralParams` directly from `nemochonk.*` GGUF metadata.
    pub fn extract_params(&self) -> Result<MistralParams> {
        let arch = self
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .unwrap_or("");
        ensure!(
            arch.eq_ignore_ascii_case("nemochonk"),
            "unsupported GGUF architecture '{arch}': mist only supports the NemoChonk architecture"
        );

        let total_blocks = self.require_usize("nemochonk.block_count")?;
        let n_nextn = self
            .metadata
            .get("nemochonk.nextn_predict_layers")
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        ensure!(
            n_nextn <= 1 && total_blocks > n_nextn && total_blocks <= MAX_GGUF_BLOCKS,
            "invalid NemoChonk GGUF block_count={total_blocks}, nextn_predict_layers={n_nextn}"
        );
        let trunk_blocks = total_blocks - n_nextn;

        let dim = self.require_usize("nemochonk.embedding_length")?;
        let head_dim = self
            .metadata
            .get("nemochonk.attention.key_length")
            .and_then(GgufValue::as_usize)
            .unwrap_or(256);
        if let Some(vlen) = self
            .metadata
            .get("nemochonk.attention.value_length")
            .and_then(GgufValue::as_usize)
        {
            ensure!(
                vlen == head_dim,
                "unsupported GGUF nemochonk.attention.value_length ({vlen}) != key_length ({head_dim})"
            );
        }
        if let Some(gating) = self
            .metadata
            .get("nemochonk.expert_gating_func")
            .and_then(GgufValue::as_usize)
        {
            ensure!(
                gating == 2,
                "unsupported GGUF nemochonk.expert_gating_func={gating} (expected 2 / SIGMOID)"
            );
        }

        let head_counts = self
            .metadata
            .get("nemochonk.attention.head_count")
            .and_then(|v| v.as_u32_vec(total_blocks))
            .ok_or_else(|| anyhow!("GGUF missing nemochonk.attention.head_count"))?;
        let head_count_kv = self
            .metadata
            .get("nemochonk.attention.head_count_kv")
            .and_then(|v| v.as_u32_vec(total_blocks))
            .ok_or_else(|| anyhow!("GGUF missing nemochonk.attention.head_count_kv"))?;
        let ff_lens = self
            .metadata
            .get("nemochonk.feed_forward_length")
            .and_then(|v| v.as_u32_vec(total_blocks))
            .ok_or_else(|| anyhow!("GGUF missing nemochonk.feed_forward_length"))?;
        let exp_ff_lens = self
            .metadata
            .get("nemochonk.expert_feed_forward_length")
            .and_then(|v| v.as_u32_vec(total_blocks))
            .ok_or_else(|| anyhow!("GGUF missing nemochonk.expert_feed_forward_length"))?;

        ensure!(
            head_counts.len() >= trunk_blocks
                && head_count_kv.len() >= trunk_blocks
                && ff_lens.len() >= trunk_blocks
                && exp_ff_lens.len() >= trunk_blocks,
            "GGUF per-layer metadata arrays shorter than block_count ({trunk_blocks})"
        );

        let uniform_nonzero = |key: &str, vals: &[u32]| -> Result<Option<usize>> {
            let mut found: Option<u32> = None;
            for &v in vals {
                if v == 0 {
                    continue;
                }
                if let Some(prev) = found {
                    ensure!(
                        v == prev,
                        "unsupported heterogeneous GGUF '{key}' across blocks ({prev} vs {v})"
                    );
                } else {
                    found = Some(v);
                }
            }
            Ok(found.map(|v| v as usize))
        };

        let n_heads = uniform_nonzero(
            "nemochonk.attention.head_count",
            &head_counts[..trunk_blocks],
        )?
        .ok_or_else(|| anyhow!("GGUF nemochonk.attention.head_count has no non-zero entries"))?;
        let n_kv_heads = uniform_nonzero(
            "nemochonk.attention.head_count_kv",
            &head_count_kv[..trunk_blocks],
        )?
        .unwrap_or(1);
        let exp_ff_is_array = matches!(
            self.metadata.get("nemochonk.expert_feed_forward_length"),
            Some(GgufValue::U32Array(_) | GgufValue::I32Array(_))
        );
        let ff_is_array = matches!(
            self.metadata.get("nemochonk.feed_forward_length"),
            Some(GgufValue::U32Array(_) | GgufValue::I32Array(_))
        );
        let _ = uniform_nonzero("nemochonk.feed_forward_length", &ff_lens[..trunk_blocks])?;
        let _ = uniform_nonzero(
            "nemochonk.expert_feed_forward_length",
            &exp_ff_lens[..trunk_blocks],
        )?;

        let mut pattern = String::with_capacity(trunk_blocks * 2);
        let mut hidden_dim = 0usize;
        let mut expert_hidden_dim = 0usize;
        for bid in 0..trunk_blocks {
            if head_count_kv[bid] == 0 {
                pattern.push('M');
            } else {
                pattern.push('*');
            }
            let is_moe = if exp_ff_is_array {
                exp_ff_lens[bid] > 0
            } else {
                exp_ff_lens[bid] > 0
                    && self
                        .tensors
                        .contains_key(&format!("blk.{bid}.ffn_up_exps.weight"))
            };
            let is_dense = !is_moe
                && if ff_is_array {
                    ff_lens[bid] > 0
                } else {
                    ff_lens[bid] > 0
                        && self
                            .tensors
                            .contains_key(&format!("blk.{bid}.ffn_up.weight"))
                };
            if is_moe {
                pattern.push('E');
                expert_hidden_dim = exp_ff_lens[bid] as usize;
            } else if is_dense {
                pattern.push('-');
                hidden_dim = ff_lens[bid] as usize;
            }
        }
        if hidden_dim == 0 {
            hidden_dim = dim * 4;
        }
        ensure!(
            expert_hidden_dim > 0,
            "GGUF nemochonk.expert_feed_forward_length has no MoE layers"
        );

        let vocab_size = self
            .metadata
            .get("nemochonk.vocab_size")
            .and_then(GgufValue::as_usize)
            .or_else(|| {
                self.metadata.get("tokenizer.ggml.tokens").and_then(|v| {
                    if let GgufValue::StringArray(a) = v {
                        Some(a.len())
                    } else {
                        None
                    }
                })
            })
            .or_else(|| {
                self.tensors
                    .get("token_embd.weight")
                    .and_then(|t| match t.shape.as_slice() {
                        [rows, _cols] => Some(*rows),
                        [_cols] => Some(1),
                        _ => None,
                    })
            })
            .ok_or_else(|| anyhow!("GGUF missing vocab_size / token_embd.weight"))?;

        let norm_eps = self.require_f32("nemochonk.attention.layer_norm_rms_epsilon")?;
        let dsa_norm_eps = self
            .metadata
            .get("nemochonk.attention.layer_norm_epsilon")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1e-6);
        let max_position_embeddings = self
            .metadata
            .get("nemochonk.context_length")
            .and_then(GgufValue::as_usize)
            .unwrap_or(1_048_576);

        let dsa = DsaConfig {
            topk: self.require_usize("nemochonk.attention.indexer.top_k")?,
            n_heads: self.require_usize("nemochonk.attention.indexer.head_count")?,
            head_dim: self.require_usize("nemochonk.attention.indexer.key_length")?,
            rope_head_dim: 0,
            norm_eps: dsa_norm_eps,
        };

        let num_experts = self.require_usize("nemochonk.expert_count")?;
        let num_experts_per_tok = self.require_usize("nemochonk.expert_used_count")?;
        let num_shared_experts = self
            .metadata
            .get("nemochonk.expert_shared_count")
            .and_then(GgufValue::as_usize)
            .unwrap_or(1);
        let routed_scale = self
            .metadata
            .get("nemochonk.expert_weights_scale")
            .and_then(GgufValue::as_f32)
            .unwrap_or(1.0);
        let expert_latent_dim = self.require_usize("nemochonk.moe_latent_size")?;
        let renorm = self
            .metadata
            .get("nemochonk.expert_weights_norm")
            .and_then(GgufValue::as_bool)
            .unwrap_or(true);
        let router_bias_space = self
            .metadata
            .get("nemochonk.router_bias_space")
            .and_then(GgufValue::as_str)
            .unwrap_or("score")
            .to_string();

        let moe = MoeConfig {
            num_experts,
            num_experts_per_tok,
            routed_scale,
            expert_hidden_dim,
            num_shared_experts,
            expert_latent_dim,
            expert_latent_rms_norm: true,
            shortcut_moe_pos1: true,
            experts_fake_quant: "mxfp4".to_string(),
            renorm_strategy: if renorm {
                "NORMALIZED_SIGMOID".to_string()
            } else {
                "SIGMOID".to_string()
            },
            use_load_balancing_bias: true,
            router_bias_space,
        };

        let n_qk_heads = self.require_usize("nemochonk.ssm.group_count")?;
        let n_v_heads = self
            .metadata
            .get("nemochonk.ssm.time_step_rank")
            .and_then(GgufValue::as_usize)
            .unwrap_or(n_qk_heads);
        let qk_head_dim = self.require_usize("nemochonk.ssm.state_size")?;
        let ssm_inner = self.require_usize("nemochonk.ssm.inner_size")?;
        ensure!(
            n_v_heads > 0 && ssm_inner.is_multiple_of(n_v_heads),
            "invalid GGUF ssm.inner_size={ssm_inner} / time_step_rank={n_v_heads}"
        );
        let v_head_dim = ssm_inner / n_v_heads;
        let conv_kernel_size = self
            .metadata
            .get("nemochonk.ssm.conv_kernel")
            .and_then(GgufValue::as_usize)
            .unwrap_or(4);
        let lower_bound = self
            .metadata
            .get("nemochonk.ssm.decay_min")
            .and_then(GgufValue::as_f32);

        let gdp = GdpConfig {
            n_qk_heads,
            n_v_heads,
            qk_head_dim,
            v_head_dim,
            conv_kernel_size,
            output_gate: "mamba2".to_string(),
            decay: GdpDecayConfig {
                activation: "softplus".to_string(),
                lower_bound,
            },
            num_householder: 3,
        };

        let num_residuals = self
            .metadata
            .get("nemochonk.hyper_connection.count")
            .and_then(GgufValue::as_usize)
            .unwrap_or(3);
        let residual = ResidualConfig {
            wide_residual: WideResidualConfig {
                num_residuals,
                wide_embedding: false,
                retention: RetentionConfig { max_forget: 0.1 },
            },
        };

        let mtp_bid = self.mtp_block_id.or((n_nextn >= 1).then_some(trunk_blocks));
        let mtp = if let Some(bid) = mtp_bid {
            if self.mtp_experts_are_mxfp4(bid) {
                let shortcut_moe = self
                    .tensors
                    .contains_key(&format!("blk.{bid}.ffn_pre_exp_norm.weight"));
                Some(MtpConfig {
                    depth: 3,
                    shortcut_moe,
                })
            } else {
                None
            }
        } else {
            None
        };

        let params = MistralParams {
            dim,
            n_layers: pattern.len(),
            head_dim,
            hidden_dim,
            n_heads,
            n_kv_heads,
            norm_eps,
            vocab_size,
            tied_embeddings: false,
            max_position_embeddings,
            nope: Some("nope".to_string()),
            dsa,
            moe,
            hybrid_layer_pattern: pattern,
            ffn_type: "squared_relu".to_string(),
            squared_relu_tanh_clamp_scale: 16.0,
            unemb_logits_in_fp32: true,
            gdp,
            residual,
            vision_encoder: self.vision_config.clone(),
            mtp,
            converted: Some(ConvertedConfig {
                pack_mxfp4_routed_experts: true,
            }),
        };
        params.validate()?;
        Ok(params)
    }

    fn build_nemochonk_index(&mut self) -> Result<()> {
        let params = self.extract_params()?;
        let blocks = params.parse_blocks()?;
        self.layer_to_block.clear();
        self.block_is_gdp.clear();
        for b in &blocks {
            self.layer_to_block.insert(b.mixer_layer_idx, b.block_idx);
            if let Some(fl) = b.ffn_layer_idx {
                self.layer_to_block.insert(fl, b.block_idx);
            }
            self.block_is_gdp
                .push(b.mixer == crate::config::MixerKind::Gdp);
        }
        self.mtp_block_id = if params.mtp.is_some() {
            Some(blocks.len())
        } else {
            None
        };
        self.gdp_heads = params.gdp.n_qk_heads;
        self.gdp_householder = params.gdp.num_householder;
        Ok(())
    }

    fn mtp_experts_are_mxfp4(&self, mtp_bid: usize) -> bool {
        for suffix in ["ffn_up_exps.weight", "ffn_down_exps.weight"] {
            let name = format!("blk.{mtp_bid}.{suffix}");
            if let Some(t) = self.tensors.get(&name) {
                if t.ggml_type != GgmlType::MXFP4 {
                    return false;
                }
            }
        }
        true
    }

    /// Return sorted unique quantized trunk dtypes (excluding `F32`/`F16`/`BF16`/`F64`, routed
    /// MXFP4 experts, and on-demand `mmproj` vision weights) so startup can report transparently
    /// when trunk tensors are expanded to BF16.
    pub fn quantized_trunk_dtypes(&self) -> Vec<&'static str> {
        let mut set: BTreeSet<&'static str> = BTreeSet::new();
        for (name, t) in &self.tensors {
            if name.ends_with("ffn_up_exps.weight")
                || name.ends_with("ffn_down_exps.weight")
                || name.starts_with("v.")
                || name.starts_with("mm.")
            {
                continue;
            }
            if t.ggml_type.is_quantized_trunk() {
                set.insert(t.ggml_type.name());
            }
        }
        set.into_iter().collect()
    }

    /// Enforce upfront that every trunk routed MoE expert tensor in this GGUF uses native `MXFP4`.
    /// If only an optional `nextn` (MTP) layer uses non-MXFP4 experts (common in dynamic GGUF
    /// recipes like Unsloth `UD-*_XL`), disable embedded MTP with a notice instead of rejecting
    /// the entire checkpoint.
    fn validate_mxfp4_experts(&self) -> Result<()> {
        let n_nextn = self
            .metadata
            .get("nemochonk.nextn_predict_layers")
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        let mtp_prefix = if n_nextn >= 1 {
            Some(format!("blk.{}.", self.block_is_gdp.len()))
        } else {
            None
        };
        let mut logged_mtp_skip = false;
        for (name, t) in &self.tensors {
            if (name.ends_with("ffn_up_exps.weight") || name.ends_with("ffn_down_exps.weight"))
                && t.ggml_type != GgmlType::MXFP4
            {
                if let Some(ref prefix) = mtp_prefix {
                    if name.starts_with(prefix) {
                        if !logged_mtp_skip {
                            eprintln!(
                                "[mist] note: disabling embedded GGUF MTP layer ({name} uses '{}', expected native MXFP4); trunk inference continues normally",
                                t.ggml_type.name()
                            );
                            logged_mtp_skip = true;
                        }
                        continue;
                    }
                }
                bail!(
                    "GGUF tensor '{name}' uses unsupported expert quantization '{}': mist only supports GGUF checkpoints whose routed experts are native MXFP4 (no lossy re-quantization)",
                    t.ggml_type.name()
                );
            }
        }
        Ok(())
    }

    pub fn block_id_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.layer_to_block.get(&layer_idx).copied()
    }

    pub fn mtp_block_id(&self) -> Option<usize> {
        self.mtp_block_id
    }

    /// Map a canonical Mistral tensor name to the corresponding GGUF tensor name.
    pub fn map_mistral_name(&self, name: &str) -> Option<String> {
        if self.tensors.contains_key(name) {
            return Some(name.to_string());
        }
        match name {
            "tok_embeddings.weight" => return Some("token_embd.weight".to_string()),
            "output.weight" => return Some("output.weight".to_string()),
            "norm.weight" => return Some("output_norm.weight".to_string()),
            "wide_residual_readout.read_logit" => return Some("hc_head_read.weight".to_string()),
            "mtp_linear.weight" => {
                return self
                    .mtp_block_id
                    .map(|b| format!("blk.{b}.nextn.eh_proj.weight"));
            }
            "mtp_norm_e.weight" => {
                return self
                    .mtp_block_id
                    .map(|b| format!("blk.{b}.nextn.enorm.weight"));
            }
            "mtp_norm_h.weight" => {
                return self
                    .mtp_block_id
                    .map(|b| format!("blk.{b}.nextn.hnorm.weight"));
            }
            "mtp_norm.weight" => {
                return self
                    .mtp_block_id
                    .map(|b| format!("blk.{b}.nextn.shared_head_norm.weight"));
            }
            "vision_encoder.patch_conv.weight" => return Some("v.patch_embd.weight".to_string()),
            "vision_encoder.ln_pre.weight" => return Some("v.pre_ln.weight".to_string()),
            "pre_mm_projector_norm.weight" => return Some("mm.input_norm.weight".to_string()),
            "patch_merger.merging_layer.weight" => {
                return Some("mm.patch_merger.weight".to_string());
            }
            "vision_language_adapter.w_in.weight" => {
                if self.tensors.contains_key("mm.1.weight") {
                    return Some("mm.1.weight".to_string());
                }
                return Some("mm.0.weight".to_string());
            }
            "vision_language_adapter.w_out.weight" => {
                if self.tensors.contains_key("mm.2.weight") {
                    return Some("mm.2.weight".to_string());
                }
                return Some("mm.1.weight".to_string());
            }
            _ => {}
        }

        if let Some(after) = name.strip_prefix("vision_encoder.transformer.layers.") {
            let (idx_str, rest) = after.split_once('.')?;
            let layer_idx: usize = idx_str.parse().ok()?;
            let suffix = match rest {
                "attention_norm.weight" => "ln1.weight",
                "attention.wq.weight" => "attn_q.weight",
                "attention.wk.weight" => "attn_k.weight",
                "attention.wv.weight" => "attn_v.weight",
                "attention.wo.weight" => "attn_out.weight",
                "ffn_norm.weight" => "ln2.weight",
                "feed_forward.w1.weight" => "ffn_gate.weight",
                "feed_forward.w2.weight" => "ffn_down.weight",
                "feed_forward.w3.weight" => "ffn_up.weight",
                _ => return None,
            };
            return Some(format!("v.blk.{layer_idx}.{suffix}"));
        }

        let (bid, rest) = if let Some(after) = name.strip_prefix("layers.") {
            let (idx_str, rest) = after.split_once('.')?;
            let layer_idx: usize = idx_str.parse().ok()?;
            (*self.layer_to_block.get(&layer_idx)?, rest)
        } else {
            let rest = name.strip_prefix("mtp_layers.0.")?;
            (self.mtp_block_id?, rest)
        };

        // `llama.cpp` serializes `LLM_TENSOR_SSM_A` without a `.weight` suffix (`blk.{bid}.ssm_a`);
        // fall back to `blk.{bid}.ssm_a.weight` only if a custom export uses it.
        if rest == "attention.decay.A_log" {
            let canonical = format!("blk.{bid}.ssm_a");
            if self.tensors.contains_key(&canonical) {
                return Some(canonical);
            }
            let legacy = format!("blk.{bid}.ssm_a.weight");
            if self.tensors.contains_key(&legacy) {
                return Some(legacy);
            }
            return Some(canonical);
        }

        let suffix = match rest {
            "attention_connection.reader.read_logit" => "hc_attn_read.weight",
            "attention_connection.writer.write_logit" => "hc_attn_write.weight",
            "attention_connection.writer.discount.retention_logit" => "hc_attn_mix.weight",
            "ffn_connection.reader.read_logit" => "hc_ffn_read.weight",
            "ffn_connection.writer.write_logit" => "hc_ffn_write.weight",
            "ffn_connection.writer.discount.retention_logit" => "hc_ffn_mix.weight",
            "shortcut_moe_reader.read_logit" => "hc_moe_read.weight",
            "shortcut_moe_pre_norm.weight" => "ffn_pre_exp_norm.weight",
            "attention_norm.weight" => "attn_norm.weight",
            "ffn_norm.weight" => "ffn_norm.weight",
            "attention.wq.weight" => "attn_q.weight",
            "attention.wk.weight" => "attn_k.weight",
            "attention.wv.weight" => "attn_v.weight",
            "attention.wo.weight" => "attn_output.weight",
            "attention.wo_gate.weight" => "attn_gate.weight",
            "attention.w_decay.weight" => "ssm_alpha.weight",
            "attention.w_beta.weight" => "ssm_beta.weight",
            "attention.decay.dt_bias" => "ssm_dt.bias",
            "attention.o_norm.weight" => "ssm_norm.weight",
            "attention.indexer.q_input_norm.weight" => "indexer.q_norm.weight",
            "attention.indexer.q_input_norm.bias" => "indexer.q_norm.bias",
            "attention.indexer.k_norm.weight" => "indexer.k_norm.weight",
            "attention.indexer.k_norm.bias" => "indexer.k_norm.bias",
            "attention.indexer.wq_b.weight" => "indexer.attn_q_b.weight",
            "attention.indexer.wk.weight" => "indexer.attn_k.weight",
            "attention.indexer.weights_proj.weight" => "indexer.proj.weight",
            "ffn.ffn.w1.weight" => "ffn_up.weight",
            "ffn.ffn.w2.weight" => "ffn_down.weight",
            "gate.weight" => "ffn_gate_inp.weight",
            "router_biases" => "exp_probs_b.bias",
            "routed_expert_down_proj.weight" => "ffn_latent_down.weight",
            "routed_expert_up_proj.weight" => "ffn_latent_up.weight",
            "routed_expert_norm.weight" => "ffn_routed_norm.weight",
            "shared_experts.w1.weight" => "ffn_up_shexp.weight",
            "shared_experts.w2.weight" => "ffn_down_shexp.weight",
            _ => return None,
        };
        Some(format!("blk.{bid}.{suffix}"))
    }

    pub fn has_mistral_tensor(&self, name: &str) -> bool {
        if let Some(mapped) = self.map_mistral_name(name) {
            if self.tensors.contains_key(&mapped) {
                return true;
            }
        }
        // Check stacked 3D expert presence for `mtp_layers.0.experts.0.w1.weight` etc.
        if let Some(rest) = name.strip_prefix("mtp_layers.0.experts.") {
            if rest.ends_with(".w1.weight") {
                if let Some(bid) = self.mtp_block_id {
                    return self
                        .tensors
                        .contains_key(&format!("blk.{bid}.ffn_up_exps.weight"));
                }
            }
        }
        false
    }

    pub fn get_tensor(&self, gguf_name: &str) -> Result<&GgufTensor> {
        self.tensors
            .get(gguf_name)
            .ok_or_else(|| anyhow!("missing GGUF tensor '{gguf_name}'"))
    }

    pub fn get_mistral_tensor(&self, mistral_name: &str) -> Result<&GgufTensor> {
        let gguf_name = self
            .map_mistral_name(mistral_name)
            .ok_or_else(|| anyhow!("no GGUF mapping for tensor '{mistral_name}'"))?;
        self.get_tensor(&gguf_name)
            .with_context(|| format!("mapped from '{mistral_name}'"))
    }

    /// Whether a canonical Mistral tensor name refers to a GDP `wk`/`wv`/`w_beta` matrix that
    /// `llama.cpp`'s converter reordered from `(h, r, sub, cols)` to `(r, h, sub, cols)`.
    fn needs_gdp_update_unreorder(&self, mistral_name: &str) -> bool {
        let Some(after) = mistral_name.strip_prefix("layers.") else {
            return false;
        };
        let Some((idx_str, rest)) = after.split_once('.') else {
            return false;
        };
        let Ok(layer_idx) = idx_str.parse::<usize>() else {
            return false;
        };
        let Some(&bid) = self.layer_to_block.get(&layer_idx) else {
            return false;
        };
        if !self.block_is_gdp.get(bid).copied().unwrap_or(false) {
            return false;
        }
        matches!(
            rest,
            "attention.wk.weight" | "attention.wv.weight" | "attention.w_beta.weight"
        )
    }

    /// Invert `llama.cpp`'s `(h, r, sub, ...) -> (r, h, sub, ...)` transpose on row-major data.
    pub fn unreorder_updates_bytes(
        &self,
        src: &[u8],
        rows: usize,
        row_bytes: usize,
    ) -> Result<Vec<u8>> {
        let h = self.gdp_heads;
        let r = self.gdp_householder;
        ensure!(
            h > 0 && r > 0 && rows.is_multiple_of(h * r),
            "GDP unreorder rows ({rows}) not divisible by h*r ({h}*{r})"
        );
        let sub = rows / (h * r);
        let blk_bytes = sub * row_bytes;
        let mut out = memory::try_vec(src.len(), 0u8, "GDP unreorder matrix")?;
        for head in 0..h {
            for u in 0..r {
                let src_blk = u * h + head;
                let dst_blk = head * r + u;
                out[dst_blk * blk_bytes..(dst_blk + 1) * blk_bytes]
                    .copy_from_slice(&src[src_blk * blk_bytes..(src_blk + 1) * blk_bytes]);
            }
        }
        Ok(out)
    }

    /// Stream `rows` rows of `t` into `dst_bf16` (zero intermediate copy for `BF16`,
    /// bounded `<= 512 KiB` thread-local chunks for quantized/F16/F32 trunk tensors).
    fn read_rows_to_bf16(
        &self,
        t: &GgufTensor,
        rows: usize,
        cols: usize,
        dst_bf16: &mut [u8],
    ) -> Result<()> {
        ensure!(dst_bf16.len() == rows * cols * 2);
        if rows == 0 {
            return Ok(());
        }
        if t.ggml_type == GgmlType::BF16 {
            return self.read_range_into(t.shard_idx, t.offset, dst_bf16);
        }
        let row_src = t.ggml_type.row_bytes(cols)?;
        let rows_per_chunk = (GGUF_IO_CHUNK_BYTES / row_src.max(1)).max(1).min(rows);
        let mut scratch = Vec::with_capacity(cols);
        with_io_buf(rows_per_chunk * row_src, |raw| {
            let mut row = 0usize;
            while row < rows {
                let chunk_rows = (rows - row).min(rows_per_chunk);
                let chunk_bytes = chunk_rows * row_src;
                let off = t.offset + (row * row_src) as u64;
                self.read_range_into(t.shard_idx, off, &mut raw[..chunk_bytes])?;
                for r in 0..chunk_rows {
                    let dst_r = row + r;
                    super::quant::dequantize_row_to_bf16(
                        t.ggml_type,
                        &raw[r * row_src..(r + 1) * row_src],
                        &mut dst_bf16[dst_r * cols * 2..(dst_r + 1) * cols * 2],
                        &mut scratch,
                    )?;
                }
                row += chunk_rows;
            }
            Ok(())
        })
    }

    /// Load any 2D GGUF tensor mapped from `mistral_name`, dequantizing row-by-row to `BF16` bytes.
    pub fn load_bf16_raw(&self, mistral_name: &str, rows: usize, cols: usize) -> Result<Vec<u8>> {
        self.load_bf16_raw_shaped(mistral_name, &[rows, cols], rows, cols)
    }

    /// Load a shaped (e.g. 2D or 4D conv) GGUF tensor as flattened `[rows, cols]` `BF16` bytes.
    pub fn load_bf16_raw_shaped(
        &self,
        mistral_name: &str,
        expected_shape: &[usize],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<u8>> {
        let t = self.get_mistral_tensor(mistral_name)?;
        ensure!(
            t.shape_matches(expected_shape),
            "GGUF tensor '{mistral_name}' shape {:?} != {expected_shape:?}",
            t.shape
        );
        let expected_elems = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow!("GGUF tensor '{mistral_name}' reshape overflow"))?;
        let actual_elems: usize = t.shape.iter().product();
        ensure!(
            actual_elems == expected_elems,
            "GGUF tensor '{mistral_name}' element count ({actual_elems}) != {rows}*{cols} ({expected_elems})"
        );
        let mut bf16_bytes = memory::try_vec(rows * cols * 2, 0u8, "GGUF BF16 tensor")?;
        self.read_rows_to_bf16(t, rows, cols, &mut bf16_bytes)?;
        if self.needs_gdp_update_unreorder(mistral_name) {
            bf16_bytes = self.unreorder_updates_bytes(&bf16_bytes, rows, cols * 2)?;
        }
        Ok(bf16_bytes)
    }

    /// Read the first `prefix_rows` rows of a 2D GGUF tensor into `dst_bf16` (tiered embeddings).
    pub fn read_prefix_bf16(
        &self,
        mistral_name: &str,
        total_rows: usize,
        cols: usize,
        prefix_rows: usize,
        dst_bf16: &mut [u8],
    ) -> Result<()> {
        ensure!(prefix_rows <= total_rows && dst_bf16.len() == prefix_rows * cols * 2);
        let t = self.get_mistral_tensor(mistral_name)?;
        ensure!(
            t.shape_matches(&[total_rows, cols]),
            "GGUF tensor '{mistral_name}' shape {:?} != [{total_rows}, {cols}]",
            t.shape
        );
        self.read_rows_to_bf16(t, prefix_rows, cols, dst_bf16)
    }

    /// Load one row of a 2D GGUF tensor directly into `out_f32` (for tiered streaming embeddings).
    pub fn read_row_f32(
        &self,
        mistral_name: &str,
        row_idx: usize,
        cols: usize,
        out_f32: &mut [f32],
    ) -> Result<()> {
        let t = self.get_mistral_tensor(mistral_name)?;
        let (rows, t_cols) = match t.shape.as_slice() {
            [r, c] => (*r, *c),
            [c] => (1, *c),
            _ => bail!(
                "GGUF tensor '{mistral_name}' shape {:?} is not 2D for row read",
                t.shape
            ),
        };
        ensure!(
            row_idx < rows && t_cols == cols,
            "GGUF tensor '{mistral_name}' row {row_idx}/cols {cols} out of bounds for shape {:?}",
            t.shape
        );
        let row_src = t.ggml_type.row_bytes(cols)?;
        with_io_buf(row_src, |buf| {
            self.read_range_into(t.shard_idx, t.offset + (row_idx * row_src) as u64, buf)?;
            super::quant::dequantize_row(t.ggml_type, buf, out_f32)
        })
    }

    /// Load a 1D/2D GGUF tensor as `Vec<f32>` (handling diagonal `hc_*_mix` matrices cleanly).
    pub fn load_f32_vec(&self, mistral_name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.get_mistral_tensor(mistral_name)?;
        let n_elems: usize = expected_shape.iter().product();
        let total_t_elems: usize = t.shape.iter().product();

        // `hc_attn_mix` / `hc_ffn_mix` is stored as `[n_streams, n_streams]` diagonal!
        let is_diag_mix = expected_shape.len() == 1
            && expected_shape[0] > 1
            && t.shape_matches(&[expected_shape[0], expected_shape[0]]);
        ensure!(
            t.shape_matches(expected_shape) || is_diag_mix,
            "GGUF tensor '{mistral_name}' shape {:?} != {:?}",
            t.shape,
            expected_shape
        );

        let mut raw = memory::try_vec(t.byte_len, 0u8, "GGUF f32 vec read")?;
        self.read_range_into(t.shard_idx, t.offset, &mut raw)?;

        let mut all = memory::try_vec(total_t_elems, 0.0f32, "GGUF f32 vec dequant")?;
        let cols = *t.shape.last().unwrap_or(&1);
        let rows = total_t_elems / cols;
        let row_src = t.ggml_type.row_bytes(cols)?;
        for r in 0..rows {
            super::quant::dequantize_row(
                t.ggml_type,
                &raw[r * row_src..(r + 1) * row_src],
                &mut all[r * cols..(r + 1) * cols],
            )?;
        }

        if is_diag_mix {
            let n = expected_shape[0];
            let mut diag = Vec::with_capacity(n);
            for i in 0..n {
                for j in 0..n {
                    let val = all[i * n + j];
                    if i == j {
                        diag.push(val);
                    } else {
                        ensure!(
                            val.abs() <= 1e-6,
                            "GGUF tensor '{mistral_name}' has non-diagonal entry [{i}, {j}] = {val} (expected diagonal hyper-connection mix matrix)"
                        );
                    }
                }
            }
            return Ok(diag);
        }

        ensure!(all.len() == n_elems);
        Ok(all)
    }

    /// Load and split `blk.{bid}.ssm_conv1d.weight` (`[d + r*(d+v), k]`) into `(q, k, v)` conv1d
    /// weights in Mistral's native `[ch, k]` head-major layout (inverting `_reorder_updates` on k, v).
    pub fn load_gdp_conv1d_qkv(
        &self,
        layer_idx: usize,
        h: usize,
        d: usize,
        v: usize,
        r: usize,
        k: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let bid = self
            .block_id_for_layer(layer_idx)
            .ok_or_else(|| anyhow!("no GGUF block id for GDP layer {layer_idx}"))?;
        let name = format!("blk.{bid}.ssm_conv1d.weight");
        let t = self.get_tensor(&name)?;
        let q_ch = h * d;
        let k_ch = h * r * d;
        let v_ch = h * r * v;
        let total_ch = q_ch + k_ch + v_ch;
        ensure!(
            t.shape_matches(&[total_ch, k]),
            "GGUF '{name}' shape {:?} != [{total_ch}, {k}]",
            t.shape
        );
        let mut raw = memory::try_vec(t.byte_len, 0u8, "GGUF ssm_conv1d read")?;
        self.read_range_into(t.shard_idx, t.offset, &mut raw)?;
        let row_src = t.ggml_type.row_bytes(k)?;
        let mut all = memory::try_vec(total_ch * k, 0.0f32, "GGUF ssm_conv1d f32")?;
        for row in 0..total_ch {
            super::quant::dequantize_row(
                t.ggml_type,
                &raw[row * row_src..(row + 1) * row_src],
                &mut all[row * k..(row + 1) * k],
            )?;
        }

        let q = all[0..q_ch * k].to_vec();
        let k_reord = &all[q_ch * k..(q_ch + k_ch) * k];
        let v_reord = &all[(q_ch + k_ch) * k..total_ch * k];

        let unreorder_f32 = |src: &[f32], sub_dim: usize| -> Vec<f32> {
            let mut dst = vec![0.0f32; h * r * sub_dim * k];
            let blk = sub_dim * k;
            for head in 0..h {
                for u in 0..r {
                    let s_idx = u * h + head;
                    let d_idx = head * r + u;
                    dst[d_idx * blk..(d_idx + 1) * blk]
                        .copy_from_slice(&src[s_idx * blk..(s_idx + 1) * blk]);
                }
            }
            dst
        };

        Ok((q, unreorder_f32(k_reord, d), unreorder_f32(v_reord, v)))
    }

    /// Locate one expert slice `(w1_slice, w2_slice)` inside GGUF's stacked 3D expert tensors.
    pub fn expert_slice_loc(
        &self,
        bid: usize,
        expert_id: usize,
        num_experts: usize,
        latent_dim: usize,
        hidden_dim: usize,
    ) -> Result<(GgufExpertSlice, GgufExpertSlice)> {
        ensure!(
            expert_id < num_experts,
            "GGUF expert_id ({expert_id}) out of bounds for num_experts ({num_experts})"
        );
        let up_name = format!("blk.{bid}.ffn_up_exps.weight");
        let dn_name = format!("blk.{bid}.ffn_down_exps.weight");
        let up = self.get_tensor(&up_name)?;
        let dn = self.get_tensor(&dn_name)?;
        ensure!(
            up.shape_matches(&[num_experts, hidden_dim, latent_dim]),
            "GGUF '{up_name}' shape {:?} != [{num_experts}, {hidden_dim}, {latent_dim}]",
            up.shape
        );
        ensure!(
            dn.shape_matches(&[num_experts, latent_dim, hidden_dim]),
            "GGUF '{dn_name}' shape {:?} != [{num_experts}, {latent_dim}, {hidden_dim}]",
            dn.shape
        );
        ensure!(
            up.ggml_type == GgmlType::MXFP4,
            "GGUF '{up_name}' uses unsupported expert quantization '{}': expected native MXFP4",
            up.ggml_type.name()
        );
        ensure!(
            dn.ggml_type == GgmlType::MXFP4,
            "GGUF '{dn_name}' uses unsupported expert quantization '{}': expected native MXFP4",
            dn.ggml_type.name()
        );
        let w1_slice_bytes = hidden_dim * GgmlType::MXFP4.row_bytes(latent_dim)?;
        let w2_slice_bytes = latent_dim * GgmlType::MXFP4.row_bytes(hidden_dim)?;
        Ok((
            GgufExpertSlice {
                shard_idx: up.shard_idx,
                offset: up.offset + (expert_id * w1_slice_bytes) as u64,
                byte_len: w1_slice_bytes,
                rows: hidden_dim,
                cols: latent_dim,
            },
            GgufExpertSlice {
                shard_idx: dn.shard_idx,
                offset: dn.offset + (expert_id * w2_slice_bytes) as u64,
                byte_len: w2_slice_bytes,
                rows: latent_dim,
                cols: hidden_dim,
            },
        ))
    }

    /// Losslessly read and de-interleave one GGUF `MXFP4` expert slice into native split
    /// `(dst_w, dst_s)` using bounded `<= 512 KiB` thread-local chunked I/O (zero per-read
    /// heap allocation or zero-fill).
    pub fn read_expert_slice_mxfp4(
        &self,
        slice: &GgufExpertSlice,
        dst_w: &mut [u8],
        dst_s: &mut [u8],
    ) -> Result<()> {
        let row_src = GgmlType::MXFP4.row_bytes(slice.cols)?;
        let row_w = slice.cols / 2;
        let row_s = slice.cols / 32;
        ensure!(
            dst_w.len() == slice.rows * row_w && dst_s.len() == slice.rows * row_s,
            "GGUF MXFP4 slice output buffer mismatch (rows={}, cols={})",
            slice.rows,
            slice.cols
        );
        if slice.rows == 0 {
            return Ok(());
        }
        let rows_per_chunk = (GGUF_IO_CHUNK_BYTES / row_src.max(1))
            .max(1)
            .min(slice.rows);
        with_io_buf(rows_per_chunk * row_src, |raw| {
            let mut row = 0usize;
            while row < slice.rows {
                let chunk_rows = (slice.rows - row).min(rows_per_chunk);
                let chunk_bytes = chunk_rows * row_src;
                let off = slice.offset + (row * row_src) as u64;
                self.read_range_into(slice.shard_idx, off, &mut raw[..chunk_bytes])?;
                super::quant::unpack_ggml_mxfp4_matrix(
                    &raw[..chunk_bytes],
                    chunk_rows,
                    slice.cols,
                    &mut dst_w[row * row_w..(row + chunk_rows) * row_w],
                    &mut dst_s[row * row_s..(row + chunk_rows) * row_s],
                )?;
                row += chunk_rows;
            }
            Ok(())
        })
    }

    /// Extract embedded tokenizer vocabulary (`tokens`, `token_types`) from GGUF metadata.
    pub fn tokenizer_vocab(&self) -> Result<(&[String], Option<&[i32]>)> {
        let tokens = match self.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::StringArray(v)) if !v.is_empty() => v.as_slice(),
            _ => bail!("GGUF missing 'tokenizer.ggml.tokens' metadata"),
        };
        let types = match self.metadata.get("tokenizer.ggml.token_type") {
            Some(GgufValue::I32Array(v)) => Some(v.as_slice()),
            _ => None,
        };
        Ok((tokens, types))
    }
}

/// Lightweight single-file GGUF reader used for auxiliary GGUF artifacts (e.g. LoRA adapters)
/// that do not carry full NemoChonk base-model metadata or MXFP4 expert tensors.
pub(crate) struct RawGgufFile {
    pub file: File,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, GgufTensor>,
}

impl RawGgufFile {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let parsed = parse_gguf_shard_file(path, 0, false, None)?;
        Ok(Self {
            file: parsed.file,
            metadata: parsed.metadata,
            tensors: parsed.tensors,
        })
    }

    pub(crate) fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| anyhow!("missing GGUF tensor '{name}'"))?;
        let cols = *t.shape.last().unwrap_or(&1);
        let mut rows = 1usize;
        for &d in t.shape.iter().take(t.shape.len().saturating_sub(1)) {
            rows = rows
                .checked_mul(d)
                .ok_or_else(|| anyhow!("GGUF tensor '{name}' element count overflow"))?;
        }
        let total = rows
            .checked_mul(cols)
            .ok_or_else(|| anyhow!("GGUF tensor '{name}' element count overflow"))?;
        let row_src = t.ggml_type.row_bytes(cols)?;
        let mut out = memory::try_vec(total, 0.0f32, "GGUF LoRA tensor f32")?;
        if rows == 0 || cols == 0 {
            return Ok(out);
        }
        let rows_per_chunk = (GGUF_IO_CHUNK_BYTES / row_src.max(1)).max(1).min(rows);
        with_io_buf(rows_per_chunk * row_src, |raw| {
            let mut row = 0usize;
            while row < rows {
                let take = (rows - row).min(rows_per_chunk);
                let n_bytes = take * row_src;
                let off = t.offset + (row * row_src) as u64;
                #[cfg(unix)]
                self.file.read_exact_at(&mut raw[..n_bytes], off)?;
                #[cfg(not(unix))]
                {
                    let _ = (off, n_bytes);
                    bail!("GGUF LoRA reading requires Unix pread");
                }
                for r in 0..take {
                    let src_row = &raw[r * row_src..(r + 1) * row_src];
                    let dst_row = &mut out[(row + r) * cols..(row + r + 1) * cols];
                    super::quant::dequantize_row(t.ggml_type, src_row, dst_row)?;
                }
                row += take;
            }
            Ok(())
        })?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
