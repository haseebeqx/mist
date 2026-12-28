//! Deterministic, non-repetitive technical corpus generator for `mist bench`.
//!
//! Avoids both degenerate uniform-random token IDs (which collapse MTP acceptance and defeat
//! realistic MoE cache locality) and verbatim-repeated boilerplate (which artificially inflates
//! MTP acceptance to ~99%). Every token at index `i` depends solely on `i`, so benchmarking any
//! subset of context frontiers feeds the exact same token prefix at each shared depth.

use std::fs;
use std::path::Path;

use anyhow::{bail, Context, Result};

use crate::tokenizer::{TekkenTokenizer, TOK_BOS};

/// Deterministic SplitMix64 PRNG for repeatable section parameterization.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn pick<'a>(&mut self, items: &'a [&'a str]) -> &'a str {
        let idx = (self.next_u64() as usize) % items.len();
        items[idx]
    }
}

const SUBSYSTEMS: &[&str] = &[
    "paged_kv_arena",
    "metal_gemm_scheduler",
    "mxfp4_expert_router",
    "delta_product_mixer",
    "radix_prefix_index",
    "nvme_slab_prefetcher",
    "speculative_verifier",
    "uma_pressure_guard",
    "sparse_topk_select",
    "tekken_bpe_scanner",
    "http_sse_multiplexer",
    "lockfree_ring_queue",
];

const ADJECTIVES: &[&str] = &[
    "bounded",
    "deterministic",
    "cache_aligned",
    "zero_copy",
    "tiered",
    "coalesced",
    "monotonic",
    "strided",
    "lossless",
    "adaptive",
    "vectorized",
    "resilient",
];

const METRICS: &[&str] = &[
    "bandwidth_gbps",
    "latency_us",
    "hit_ratio_bps",
    "eviction_count",
    "page_faults",
    "queue_depth",
    "tile_occupancy",
    "dispatch_overhead_ns",
];

const INVARIANTS: &[&str] = &[
    "strict IEEE-754 accumulation order across threadgroups without fast-math contraction",
    "16 KiB APFS page alignment with F_NOCACHE direct reads to protect unified memory",
    "fair per-layer frequency eviction preventing late-layer cache starvation under cold fill",
    "O(1) recurrent state snapshots enabling sub-millisecond speculative verification rollback",
    "progressive super-slab allocation minimizing residency-set table entries up to 1M context",
    "register-shared multi-token scoring to cut DRAM traffic during batched verification",
    "lock-free epoch reclamation guaranteeing safe GPU command-buffer buffer recycling",
    "deterministic radix tie-breaking preserving exact token identity across M1 through M5",
];

/// Generate one deterministic technical documentation + Rust implementation block.
fn render_section(idx: usize, rng: &mut SplitMix64) -> String {
    let sub = SUBSYSTEMS[idx % SUBSYSTEMS.len()];
    let adj = rng.pick(ADJECTIVES);
    let metric_a = rng.pick(METRICS);
    let metric_b = rng.pick(METRICS);
    let inv = INVARIANTS[(idx + (rng.next_u64() as usize)) % INVARIANTS.len()];
    let page_sz = 1usize << (8 + (rng.next_u64() % 4));
    let stride = 16 + (rng.next_u64() % 113) as usize;
    let budget_mb = 64 + (rng.next_u64() % 960) as usize;
    let threshold = 100 + (rng.next_u64() % 899) as usize;
    let revision = 10 + (idx * 7) % 90;

    match idx % 3 {
        0 => format!(
            "\n## Section {idx}: {adj}_{sub} (rev {revision})\n\
             Design note: The `{adj}_{sub}` component governs {inv}. \
             Under sustained load with page_size={page_sz}, stride={stride}, and budget={budget_mb} MiB, \
             telemetry tracks `{metric_a}` against `{metric_b}` with alert threshold {threshold}.\n\
             ```rust\n\
             pub struct Config{idx} {{\n\
                 pub page_tokens: usize,\n\
                 pub stride_elems: usize,\n\
                 pub budget_mib: usize,\n\
                 pub threshold: u64,\n\
             }}\n\
             impl Config{idx} {{\n\
                 pub fn evaluate_{sub}(&self, count: usize, elapsed_ns: u64) -> f64 {{\n\
                     let pages = count.div_ceil(self.page_tokens.max(1));\n\
                     let work = (pages * self.stride_elems).min(self.budget_mib * 1024);\n\
                     if elapsed_ns == 0 {{ return 0.0; }}\n\
                     (work as f64) * 1.0e9 / (elapsed_ns as f64)\n\
                 }}\n\
             }}\n\
             ```\n"
        ),
        1 => format!(
            "\n### Telemetry Record #{idx} — `{sub}` ({adj})\n\
             Observed steady-state behavior while maintaining {inv}. \
             Sampled window: pages={page_sz}, stride={stride}, pool={budget_mb} MiB, limit={threshold}. \
             Primary indicator `{metric_a}` stayed within 1.4% of theoretical roofline while \
             secondary counter `{metric_b}` confirmed balanced scheduling across P-cores and GPU cores.\n\
             Key operational checklist for revision {revision}:\n\
             1. Verify buffer alignment at {page_sz}-byte boundaries before dispatching batch work.\n\
             2. Clamp transient scratch below {budget_mb} MiB and fall back to smaller chunks on pressure.\n\
             3. Record `{metric_a}` and `{metric_b}` snapshots after every {stride}-step interval.\n"
        ),
        _ => format!(
            "\n// Module {idx}: {adj} {sub} kernel verification harness (rev {revision})\n\
             // Invariant: {inv}\n\
             fn verify_{sub}_{idx}(input: &[f32], scale: f32) -> (f32, usize) {{\n\
                 let mut acc = 0.0f32;\n\
                 let mut hits = 0usize;\n\
                 for (pos, &val) in input.iter().enumerate() {{\n\
                     let shifted = val * scale + ((pos % {stride}) as f32) * 0.001;\n\
                     if shifted.abs() > ({threshold} as f32) * 1.0e-4 {{\n\
                         acc += shifted;\n\
                         hits += 1;\n\
                     }}\n\
                 }}\n\
                 (acc, hits.min({page_sz}))\n\
             }}\n\
             // Notes: track `{metric_a}` and `{metric_b}` with cap {budget_mb} MiB.\n"
        ),
    }
}

/// Build a deterministic token sequence of exact length `needed_tokens`.
///
/// Prefix property: for any `n <= m`, `build_bench_corpus(tok, n, file)` equals
/// `&build_bench_corpus(tok, m, file)[..n]`.
pub fn build_bench_corpus(
    tokenizer: &TekkenTokenizer,
    needed_tokens: usize,
    prompt_file: Option<&Path>,
) -> Result<Vec<u32>> {
    if needed_tokens == 0 {
        return Ok(Vec::new());
    }

    let mut tokens: Vec<u32> = Vec::with_capacity(needed_tokens + 256);
    tokens.push(TOK_BOS);

    if let Some(path) = prompt_file {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read --prompt-file '{}'", path.display()))?;
        if raw.trim().is_empty() {
            bail!("--prompt-file '{}' is empty", path.display());
        }
        let base_ids = tokenizer.encode_ordinary(&raw);
        if base_ids.is_empty() {
            bail!(
                "--prompt-file '{}' produced zero tokens after tokenization",
                path.display()
            );
        }
        tokens.extend_from_slice(&base_ids);
        let mut repeat_idx = 1usize;
        while tokens.len() < needed_tokens {
            let header = format!("\n--- Corpus Segment #{repeat_idx} ---\n");
            tokens.extend_from_slice(&tokenizer.encode_ordinary(&header));
            tokens.extend_from_slice(&base_ids);
            repeat_idx += 1;
        }
        tokens.truncate(needed_tokens);
        return Ok(tokens);
    }

    // Built-in deterministic technical corpus: realistic code + systems prose.
    let intro = "# Systems Architecture & Inference Engine Technical Reference\n\
                 This document records deterministic engineering notes, kernel specifications, \
                 and Rust implementations across memory management, Metal GPU compute, sparse \
                 attention indexing, and speculative verification.\n";
    tokens.extend_from_slice(&tokenizer.encode_ordinary(intro));

    let mut rng = SplitMix64::new(0x4D49_5354_4245_4E43); // "MISTBENC"
    let mut section_idx = 1usize;
    while tokens.len() < needed_tokens {
        // Batch ~8 sections per encode call so building a 128K-1M corpus stays fast while
        // preserving exact prefix determinism across any requested length!
        let mut chunk = String::with_capacity(8 * 768);
        for _ in 0..8 {
            chunk.push_str(&render_section(section_idx, &mut rng));
            section_idx += 1;
        }
        let chunk_ids = tokenizer.encode_ordinary(&chunk);
        tokens.extend_from_slice(&chunk_ids);
    }

    tokens.truncate(needed_tokens);
    Ok(tokens)
}

/// Deterministic helper exposed for unit testing without requiring a real `tekken.json`.
#[cfg(test)]
pub(crate) fn render_deterministic_sections(count: usize) -> Vec<String> {
    let mut rng = SplitMix64::new(0x4D49_5354_4245_4E43);
    (1..=count)
        .map(|i| render_section(i, &mut rng))
        .collect()
}
