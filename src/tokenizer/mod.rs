//! Tekken v15 BPE tokenizer with chunk memoization, binary vocab cache and prompt formatting.

mod decode;
mod format;
mod pretokenize;
#[cfg(test)]
mod tests;
mod types;

pub use decode::TokenStreamDecoder;
pub use pretokenize::pretokenize_tekken_v15;
pub use types::*;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use anyhow::{ensure, Context, Result};
use base64::Engine;
use memmap2::Mmap;
use rayon::prelude::*;
use serde::Deserialize;

/// Fast non-cryptographic FxHash for BPE vocabulary and chunk memoization lookups.
#[derive(Default, Clone)]
struct FxHasher(u64);
impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut i = 0;
        while i + 8 <= bytes.len() {
            let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(0x517cc1b727220a95);
            i += 8;
        }
        while i < bytes.len() {
            h = (h.rotate_left(5) ^ (bytes[i] as u64)).wrapping_mul(0x517cc1b727220a95);
            i += 1;
        }
        self.0 = h;
    }
}
type FxMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

const CACHE_MAGIC: &[u8; 8] = b"MSTK15\0\x01";

#[derive(Debug, Deserialize)]
struct TekkenFile {
    config: TekkenConfig,
    vocab: Vec<TekkenVocabEntry>,
    special_tokens: Vec<TekkenSpecialToken>,
}

#[derive(Debug, Deserialize)]
struct TekkenConfig {
    default_vocab_size: usize,
    default_num_special_tokens: usize,
    version: String,
}

#[derive(Debug, Deserialize)]
struct TekkenVocabEntry {
    rank: u32,
    token_bytes: String,
}

#[derive(Debug, Deserialize)]
struct TekkenSpecialToken {
    rank: u32,
    token_str: String,
    #[serde(default)]
    is_control: bool,
}

/// High-performance, strictly bit-exact Tekken v15 BPE tokenizer (Stage 1 upgraded):
/// - Binary mmap vocab cache (skips JSON + Base64 decode after first run, ~8x faster load)
/// - Zero-allocation ASCII byte-level pre-tokenizer (exact UTF-8 fallback)
/// - FxHash vocab table + shared chunk memoization cache (fastokens v2 pattern)
/// - Intrusive doubly-linked list + min-heap O(L log L) BPE for chunks > 16 bytes
/// - Adaptive Rayon parallel chunk encoding for long prompts (>= 4096 chunks)
pub struct TekkenTokenizer {
    pub num_special_tokens: u32,
    pub vocab_size: usize,
    encoder: FxMap<Vec<u8>, u32>,
    decoder: Vec<Vec<u8>>,
    special_by_id: Vec<(String, bool)>,
    #[allow(dead_code)]
    special_by_str: FxMap<String, u32>,
    chunk_memo: RwLock<FxMap<Vec<u8>, Vec<u32>>>,
}

fn vocab_cache_path(model_dir: &Path) -> PathBuf {
    let mut h = FxHasher::default();
    h.write(model_dir.to_string_lossy().as_bytes());
    std::env::temp_dir().join(format!("mist_tekken_v15_{:016x}.bin", h.finish()))
}

fn gguf_vocab_cache_path(gguf: &crate::weights::GgufStore) -> PathBuf {
    let mut h = FxHasher::default();
    h.write(b"gguf:");
    h.write(gguf.primary_path.to_string_lossy().as_bytes());
    h.write(&gguf.content_fingerprint().to_le_bytes());
    if let Ok(md) = std::fs::metadata(&gguf.primary_path) {
        h.write(&md.len().to_le_bytes());
        if let Ok(mtime) = md.modified() {
            if let Ok(dur) = mtime.duration_since(std::time::UNIX_EPOCH) {
                h.write(&dur.as_nanos().to_le_bytes());
            }
        }
    }
    std::env::temp_dir().join(format!("mist_tekken_v15_{:016x}.bin", h.finish()))
}

impl TekkenTokenizer {
    /// Minimal byte-level Tekken tokenizer for offline unit tests (1000 special slots + 256 bytes).
    #[cfg(test)]
    pub(crate) fn for_unit_test() -> Self {
        let mut encoder: FxMap<Vec<u8>, u32> = HashMap::default();
        let mut decoder = Vec::with_capacity(256);
        for b in 0u8..=255 {
            encoder.insert(vec![b], b as u32);
            decoder.push(vec![b]);
        }
        let special_by_id = vec![(String::new(), true); 1000];
        Self {
            num_special_tokens: 1000,
            vocab_size: 1256,
            encoder,
            decoder,
            special_by_id,
            special_by_str: HashMap::default(),
            chunk_memo: RwLock::new(HashMap::default()),
        }
    }

    /// Load tokenizer from `tekken.json` when present (directory or sibling of a `.gguf` file),
    /// otherwise decode the embedded Tekken vocabulary from a GGUF checkpoint.
    pub fn from_source(source: &crate::weights::WeightSource, model_path: &Path) -> Result<Self> {
        let tekken_dir = if model_path.is_file() {
            model_path.parent().unwrap_or_else(|| Path::new("."))
        } else {
            model_path
        };
        if tekken_dir.join("tekken.json").is_file() {
            return Self::from_dir(tekken_dir);
        }
        if let Some(gguf) = source.gguf() {
            return Self::from_gguf(gguf);
        }
        Self::from_dir(tekken_dir)
    }

    /// Reconstruct a `TekkenTokenizer` directly from GGUF `tokenizer.ggml.tokens` / `token_type`.
    pub fn from_gguf(gguf: &crate::weights::GgufStore) -> Result<Self> {
        let cache_path = gguf_vocab_cache_path(gguf);
        if let Ok(tok) = Self::load_binary_cache(&cache_path) {
            return Ok(tok);
        }

        let (tokens, token_types) = gguf.tokenizer_vocab()?;
        let vocab_size = tokens.len();
        ensure!(vocab_size > 0, "GGUF tokenizer vocabulary is empty");

        // In Mistral Tekken GGUFs, leading non-NORMAL tokens (UNKNOWN=2, CONTROL=3,
        // USER_DEFINED=4, UNUSED=5) are the special tokens (1,000 for Tekken v15), followed by
        // byte-level GPT-2-encoded BPE tokens (type == 1 / NORMAL).
        let num_special = if let Some(types) = token_types {
            ensure!(
                types.len() == vocab_size,
                "GGUF tokenizer.ggml.token_type len ({}) != tokens len ({vocab_size})",
                types.len()
            );
            types.iter().take_while(|&&t| matches!(t, 2..=5)).count()
        } else {
            tokens
                .iter()
                .take_while(|s| s.starts_with('<') || s.starts_with('['))
                .count()
        };
        ensure!(
            num_special < vocab_size,
            "invalid GGUF Tekken special token count {num_special} (vocab_size={vocab_size})"
        );
        let bpe_vocab_size = vocab_size - num_special;

        let mut special_by_id = vec![(String::new(), true); num_special];
        let mut special_by_str: FxMap<String, u32> = HashMap::default();
        for (idx, tok_str) in tokens[..num_special].iter().enumerate() {
            if !tok_str.is_empty() && !tok_str.starts_with("<SPECIAL_") {
                special_by_str.insert(tok_str.clone(), idx as u32);
            }
            let is_user_defined = token_types.is_some_and(|types| types[idx] == 4);
            let is_think_tag = matches!(tok_str.as_str(), "[THINK]" | "[/THINK]");
            let is_control = !is_user_defined && !is_think_tag;
            special_by_id[idx] = (tok_str.clone(), is_control);
        }

        // Exact inverse of OpenAI GPT-2 `bytes_to_unicode()` used by `MistralVocab._tekken_tokens`.
        let mut unicode_to_byte: HashMap<char, u8> = HashMap::with_capacity(256);
        let mut next_extra = 256u32;
        for b in 0u8..=255u8 {
            let is_direct = matches!(b, 33..=126 | 161..=172 | 174..=255);
            let ch = if is_direct {
                char::from_u32(b as u32).unwrap()
            } else {
                let c = char::from_u32(next_extra).unwrap();
                next_extra += 1;
                c
            };
            unicode_to_byte.insert(ch, b);
        }

        let mut encoder: FxMap<Vec<u8>, u32> =
            HashMap::with_capacity_and_hasher(bpe_vocab_size, Default::default());
        let mut decoder = vec![Vec::new(); bpe_vocab_size];

        for (rank, tok_str) in tokens[num_special..].iter().enumerate() {
            let mut bytes = Vec::with_capacity(tok_str.len());
            for ch in tok_str.chars() {
                if let Some(&b) = unicode_to_byte.get(&ch) {
                    bytes.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            decoder[rank] = bytes.clone();
            encoder.insert(bytes, rank as u32);
        }

        let tok = Self {
            num_special_tokens: num_special as u32,
            vocab_size,
            encoder,
            decoder,
            special_by_id,
            special_by_str,
            chunk_memo: RwLock::new(HashMap::with_capacity_and_hasher(2048, Default::default())),
        };
        let _ = tok.save_binary_cache(&cache_path);
        Ok(tok)
    }

    pub fn from_dir(model_dir: &Path) -> Result<Self> {
        let cache_path = vocab_cache_path(model_dir);
        if let Ok(tok) = Self::load_binary_cache(&cache_path) {
            return Ok(tok);
        }

        let path = model_dir.join("tekken.json");
        let text = fs::read_to_string(&path)
            .with_context(|| format!("failed to read {}", path.display()))?;
        let tf: TekkenFile = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse {}", path.display()))?;

        ensure!(
            tf.config.version == "v15",
            "expected Tekken v15 tokenizer, got '{}'",
            tf.config.version
        );

        let num_special = tf.config.default_num_special_tokens;
        let vocab_size = tf.config.default_vocab_size;
        let bpe_vocab_size = vocab_size - num_special;

        let mut special_by_id = vec![(String::new(), true); num_special];
        let mut special_by_str: FxMap<String, u32> = HashMap::default();
        for st in tf.special_tokens {
            let idx = st.rank as usize;
            if idx < num_special {
                if !st.token_str.starts_with("<SPECIAL_") {
                    special_by_str.insert(st.token_str.clone(), st.rank);
                }
                special_by_id[idx] = (st.token_str, st.is_control);
            }
        }

        let b64 = base64::engine::general_purpose::STANDARD;
        let mut encoder: FxMap<Vec<u8>, u32> =
            HashMap::with_capacity_and_hasher(bpe_vocab_size, Default::default());
        let mut decoder = vec![Vec::new(); bpe_vocab_size];

        for entry in tf.vocab.into_iter().take(bpe_vocab_size) {
            let bytes = b64
                .decode(&entry.token_bytes)
                .with_context(|| format!("invalid base64 for rank {}", entry.rank))?;
            let r = entry.rank as usize;
            if r < bpe_vocab_size {
                decoder[r] = bytes.clone();
                encoder.insert(bytes, entry.rank);
            }
        }

        let tok = Self {
            num_special_tokens: num_special as u32,
            vocab_size,
            encoder,
            decoder,
            special_by_id,
            special_by_str,
            chunk_memo: RwLock::new(HashMap::with_capacity_and_hasher(2048, Default::default())),
        };
        let _ = tok.save_binary_cache(&cache_path);
        Ok(tok)
    }

    fn save_binary_cache(&self, path: &Path) -> Result<()> {
        let mut buf = Vec::with_capacity(6 * 1024 * 1024);
        buf.extend_from_slice(CACHE_MAGIC);
        buf.extend_from_slice(&(self.vocab_size as u32).to_le_bytes());
        buf.extend_from_slice(&self.num_special_tokens.to_le_bytes());
        buf.extend_from_slice(&(self.decoder.len() as u32).to_le_bytes());
        for (s, is_ctrl) in &self.special_by_id {
            let sb = s.as_bytes();
            buf.extend_from_slice(&(sb.len() as u16).to_le_bytes());
            buf.push(if *is_ctrl { 1 } else { 0 });
            buf.extend_from_slice(sb);
        }
        for bytes in &self.decoder {
            buf.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(bytes);
        }
        let tmp = path.with_extension("tmp");
        fs::write(&tmp, &buf)?;
        fs::rename(&tmp, path)?;
        Ok(())
    }

    fn load_binary_cache(path: &Path) -> Result<Self> {
        let f = fs::File::open(path)?;
        let mmap = unsafe { Mmap::map(&f)? };
        ensure!(mmap.len() >= 20 && &mmap[0..8] == CACHE_MAGIC);
        let vocab_size = u32::from_le_bytes(mmap[8..12].try_into()?) as usize;
        let num_special = u32::from_le_bytes(mmap[12..16].try_into()?) as usize;
        let bpe_len = u32::from_le_bytes(mmap[16..20].try_into()?) as usize;
        let mut pos = 20usize;

        let mut special_by_id = Vec::with_capacity(num_special);
        let mut special_by_str: FxMap<String, u32> = HashMap::default();
        for idx in 0..num_special {
            let slen = u16::from_le_bytes(mmap[pos..pos + 2].try_into()?) as usize;
            let is_ctrl = mmap[pos + 2] != 0;
            pos += 3;
            let s = std::str::from_utf8(&mmap[pos..pos + slen])?.to_string();
            pos += slen;
            if !s.is_empty() && !s.starts_with("<SPECIAL_") {
                special_by_str.insert(s.clone(), idx as u32);
            }
            special_by_id.push((s, is_ctrl));
        }

        let mut encoder: FxMap<Vec<u8>, u32> =
            HashMap::with_capacity_and_hasher(bpe_len, Default::default());
        let mut decoder = Vec::with_capacity(bpe_len);
        for rank in 0..bpe_len {
            let blen = u16::from_le_bytes(mmap[pos..pos + 2].try_into()?) as usize;
            pos += 2;
            let bytes = mmap[pos..pos + blen].to_vec();
            pos += blen;
            encoder.insert(bytes.clone(), rank as u32);
            decoder.push(bytes);
        }

        Ok(Self {
            num_special_tokens: num_special as u32,
            vocab_size,
            encoder,
            decoder,
            special_by_id,
            special_by_str,
            chunk_memo: RwLock::new(HashMap::with_capacity_and_hasher(2048, Default::default())),
        })
    }

    /// Encode plain text (no control token interpretation) into Tekken token IDs.
    /// Adaptive: single-threaded with chunk memoization for short/medium prompts (<4096 chunks),
    /// parallel Rayon chunk encoding for long prompts (>= 4096 chunks). 100% bit-exact.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let chunks = pretokenize_tekken_v15(text);
        if chunks.len() < 4096 {
            let mut out = Vec::with_capacity(chunks.len() + 8);
            let mut new_entries: Vec<(Vec<u8>, Vec<u32>)> = Vec::new();
            {
                let memo = self.chunk_memo.read().unwrap();
                for ch in chunks {
                    let cb = ch.as_bytes();
                    if let Some(&rank) = self.encoder.get(cb) {
                        out.push(rank + self.num_special_tokens);
                    } else if let Some(cached) = memo.get(cb) {
                        out.extend_from_slice(cached);
                    } else {
                        let start_len = out.len();
                        self.encode_chunk_bpe(cb, &mut out);
                        if memo.len() + new_entries.len() < 16384 && cb.len() <= 64 {
                            new_entries.push((cb.to_vec(), out[start_len..].to_vec()));
                        }
                    }
                }
            }
            if !new_entries.is_empty() {
                if let Ok(mut memo) = self.chunk_memo.write() {
                    for (k, v) in new_entries {
                        memo.entry(k).or_insert(v);
                    }
                }
            }
            return out;
        }

        // Long prompt (>= 4096 chunks): parallel Rayon chunk encoding with thread-local memoization.
        let block_sz = chunks.len().div_ceil(8);
        let parts: Vec<Vec<u32>> = chunks
            .par_chunks(block_sz)
            .map(|blk| {
                let mut local = Vec::with_capacity(blk.len() * 2);
                let mut local_memo: FxMap<&[u8], Vec<u32>> =
                    HashMap::with_capacity_and_hasher(512, Default::default());
                for &ch in blk {
                    let cb = ch.as_bytes();
                    if let Some(&rank) = self.encoder.get(cb) {
                        local.push(rank + self.num_special_tokens);
                    } else if let Some(cached) = local_memo.get(cb) {
                        local.extend_from_slice(cached);
                    } else {
                        let start_len = local.len();
                        self.encode_chunk_bpe(cb, &mut local);
                        if local_memo.len() < 4096 && cb.len() <= 64 {
                            local_memo.insert(cb, local[start_len..].to_vec());
                        }
                    }
                }
                local
            })
            .collect();
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let mut out = Vec::with_capacity(total);
        for p in parts {
            out.extend_from_slice(&p);
        }
        out
    }
    /// Encode a single pre-tokenized byte chunk using O(L log L) intrusive linked-list + min-heap BPE
    /// for chunks > 16 bytes (eliminates O(L^2) blowup) and fast stack scan for tiny chunks <= 16 B.
    fn encode_chunk_bpe(&self, bytes: &[u8], out: &mut Vec<u32>) {
        let n = bytes.len();
        if n == 0 {
            return;
        }
        if let Some(&rank) = self.encoder.get(bytes) {
            out.push(rank + self.num_special_tokens);
            return;
        }
        if n == 1 {
            out.push(bytes[0] as u32 + self.num_special_tokens);
            return;
        }

        if n <= 16 {
            let mut parts: Vec<(usize, u32)> = Vec::with_capacity(n + 1);
            for i in 0..n {
                let pair_rank = if i + 1 < n {
                    self.encoder
                        .get(&bytes[i..i + 2])
                        .copied()
                        .unwrap_or(u32::MAX)
                } else {
                    u32::MAX
                };
                parts.push((i, pair_rank));
            }
            parts.push((n, u32::MAX));
            loop {
                let mut min_rank = u32::MAX;
                let mut min_idx = usize::MAX;
                for (i, part) in parts.iter().enumerate().take(parts.len().saturating_sub(2)) {
                    let r = part.1;
                    if r < min_rank {
                        min_rank = r;
                        min_idx = i;
                    }
                }
                if min_rank == u32::MAX {
                    break;
                }
                parts.remove(min_idx + 1);
                if min_idx + 2 < parts.len() {
                    parts[min_idx].1 = self
                        .encoder
                        .get(&bytes[parts[min_idx].0..parts[min_idx + 2].0])
                        .copied()
                        .unwrap_or(u32::MAX);
                } else {
                    parts[min_idx].1 = u32::MAX;
                }
                if min_idx > 0 {
                    let prev = min_idx - 1;
                    parts[prev].1 = self
                        .encoder
                        .get(&bytes[parts[prev].0..parts[prev + 2].0])
                        .copied()
                        .unwrap_or(u32::MAX);
                }
            }
            for i in 0..parts.len() - 1 {
                let piece = &bytes[parts[i].0..parts[i + 1].0];
                if let Some(&rank) = self.encoder.get(piece) {
                    out.push(rank + self.num_special_tokens);
                } else {
                    for &b in piece {
                        out.push(b as u32 + self.num_special_tokens);
                    }
                }
            }
            return;
        }

        // Intrusive doubly-linked list + min-heap O(L log L) for long chunks.
        #[derive(Clone, Copy)]
        struct Node {
            start: usize,
            end: usize,
            prev: usize,
            next: usize,
            alive: bool,
        }
        const NONE: usize = usize::MAX;
        let mut nodes: Vec<Node> = (0..n)
            .map(|i| Node {
                start: i,
                end: i + 1,
                prev: if i == 0 { NONE } else { i - 1 },
                next: if i + 1 == n { NONE } else { i + 1 },
                alive: true,
            })
            .collect();

        let mut heap: BinaryHeap<Reverse<(u32, usize, usize)>> = BinaryHeap::with_capacity(n);
        for i in 0..n - 1 {
            if let Some(&r) = self.encoder.get(&bytes[i..i + 2]) {
                heap.push(Reverse((r, i, i + 2)));
            }
        }

        while let Some(Reverse((_rank, left, exp_end))) = heap.pop() {
            if !nodes[left].alive {
                continue;
            }
            let right = nodes[left].next;
            if right == NONE || !nodes[right].alive || nodes[right].end != exp_end {
                continue;
            }
            let rnext = nodes[right].next;
            nodes[left].end = nodes[right].end;
            nodes[left].next = rnext;
            nodes[right].alive = false;
            if rnext != NONE {
                nodes[rnext].prev = left;
                if let Some(&r) = self
                    .encoder
                    .get(&bytes[nodes[left].start..nodes[rnext].end])
                {
                    heap.push(Reverse((r, left, nodes[rnext].end)));
                }
            }
            let lprev = nodes[left].prev;
            if lprev != NONE {
                if let Some(&r) = self
                    .encoder
                    .get(&bytes[nodes[lprev].start..nodes[left].end])
                {
                    heap.push(Reverse((r, lprev, nodes[left].end)));
                }
            }
        }

        let mut cur = 0usize;
        while cur != NONE {
            let piece = &bytes[nodes[cur].start..nodes[cur].end];
            if let Some(&rank) = self.encoder.get(piece) {
                out.push(rank + self.num_special_tokens);
            } else {
                for &b in piece {
                    out.push(b as u32 + self.num_special_tokens);
                }
            }
            cur = nodes[cur].next;
        }
    }

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        if id < self.num_special_tokens {
            None
        } else {
            self.decoder
                .get((id - self.num_special_tokens) as usize)
                .map(|v| v.as_slice())
        }
    }

    pub fn special_token_str(&self, id: u32) -> Option<(&str, bool)> {
        self.special_by_id
            .get(id as usize)
            .map(|(s, c)| (s.as_str(), *c))
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(
        num_special_tokens: u32,
        specials: &[(u32, &str)],
        extra_merges: &[&[u8]],
    ) -> Self {
        let mut encoder: FxMap<Vec<u8>, u32> = HashMap::default();
        let mut decoder = Vec::with_capacity(256 + extra_merges.len());
        for b in 0u8..=255 {
            encoder.insert(vec![b], b as u32);
            decoder.push(vec![b]);
        }
        for &m in extra_merges {
            let rank = decoder.len() as u32;
            encoder.insert(m.to_vec(), rank);
            decoder.push(m.to_vec());
        }
        let mut special_by_id = vec![(String::new(), true); num_special_tokens as usize];
        let mut special_by_str: FxMap<String, u32> = HashMap::default();
        for &(id, s) in specials {
            if (id as usize) < special_by_id.len() {
                special_by_id[id as usize] = (s.to_string(), true);
                special_by_str.insert(s.to_string(), id);
            }
        }
        Self {
            num_special_tokens,
            vocab_size: (num_special_tokens as usize) + decoder.len(),
            encoder,
            decoder,
            special_by_id,
            special_by_str,
            chunk_memo: RwLock::new(HashMap::default()),
        }
    }

    #[allow(dead_code)]
    pub fn special_id(&self, s: &str) -> Option<u32> {
        self.special_by_str.get(s).copied()
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32], skip_control: bool) -> String {
        let mut dec = TokenStreamDecoder::new(skip_control);
        let mut out = String::new();
        for &id in ids {
            out.push_str(&dec.push(self, id));
        }
        out.push_str(&dec.flush());
        out
    }
}
