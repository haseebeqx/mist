//! Unit tests for `mist::bench` parsing, formatting, corpus determinism, and regression diffs.

use super::corpus::render_deterministic_sections;
use super::format::{
    format_comparison_table, format_ctx_label, format_markdown, format_table_columns,
    format_table_header, format_table_row, format_table_summary,
};
use super::*;

fn sample_system(chip: &str, git_sha: &str, has_mtp: bool) -> BenchSystemInfo {
    BenchSystemInfo {
        mist_version: "0.2.0".to_string(),
        git_sha: git_sha.to_string(),
        chip: chip.to_string(),
        machine_model: "MacBookPro18,2".to_string(),
        os_version: "27.3".to_string(),
        os_build: "26C62".to_string(),
        perf_cores: 8,
        eff_cores: 2,
        total_cores: 10,
        gpu_cores: 32,
        total_ram_bytes: 64 * 1024 * 1024 * 1024,
        recommended_gpu_ws_bytes: 51 * 1024 * 1024 * 1024,
        backend: format!("metal3({chip})"),
        kv_dtype: "F32".to_string(),
        kv_ram_tier_tokens: Some(349_184),
        has_mtp,
        model_id: "mistralai/NemoChonk-Nano-95B-A7B-Preview".to_string(),
        headroom_bytes: 17 * 1024 * 1024 * 1024,
        trunk_bytes: 8 * 1024 * 1024 * 1024,
        expert_budget_bytes: 36 * 1024 * 1024 * 1024,
        est_cached_experts: 11_847,
        total_experts: 14_336,
        expert_residency_pct: 82.6,
        scale_mode: "raw-slab".to_string(),
        max_context: 1_048_576,
        load_secs: 0.66,
    }
}

fn sample_metric(depth: usize, pf_tps: f64, dc_tps: f64, spilled: bool) -> FrontierMetrics {
    FrontierMetrics {
        context_depth: depth,
        prefill_tokens: 1024,
        prefill_secs: 1024.0 / pf_tps,
        prefill_tps: pf_tps,
        prefill_ms_per_tok: 1000.0 / pf_tps,
        prefill_expert_hit_pct: 91.5,
        prefill_ssd_read_bytes: 600 * 1024 * 1024,
        decode_depth: depth + 1024,
        decode_tokens: 64,
        decode_secs: 64.0 / dc_tps,
        decode_tps: dc_tps,
        decode_tps_min: dc_tps - 0.3,
        decode_tps_max: dc_tps + 0.3,
        decode_ms_per_tok: 1000.0 / dc_tps,
        mtp_steps: 24,
        mtp_drafted: 60,
        mtp_accepted: 36,
        mtp_accept_pct: 60.0,
        decode_expert_hit_pct: 99.1,
        decode_ssd_read_bytes: 20 * 1024 * 1024,
        cumulative_prefill_tokens: depth + 1024,
        cumulative_prefill_secs: (depth + 1024) as f64 / pf_tps,
        cumulative_prefill_tps: pf_tps,
        state_bytes: 96 * 1024 * 1024,
        kv_spilled: spilled,
        kv_spilled_pages: if spilled { 12 } else { 0 },
        kv_cold_ssd_read_bytes: if spilled { 4 * 1024 * 1024 } else { 0 },
        phys_footprint_bytes: 44 * 1024 * 1024 * 1024,
        memory_pressure: 0,
        output_hash: hash_token_ids_hex(&[depth as u32, 101, 202, 303]),
    }
}

#[test]
fn parse_token_count_supports_plain_and_binary_suffixes() {
    assert_eq!(parse_token_count("0").unwrap(), 0);
    assert_eq!(parse_token_count("512").unwrap(), 512);
    assert_eq!(parse_token_count("32_768").unwrap(), 32_768);
    assert_eq!(parse_token_count("2k").unwrap(), 2048);
    assert_eq!(parse_token_count("32K").unwrap(), 32_768);
    assert_eq!(parse_token_count("1.5k").unwrap(), 1536);
    assert_eq!(parse_token_count("1m").unwrap(), 1_048_576);
    assert_eq!(parse_token_count("1M").unwrap(), 1_048_576);
    assert!(parse_token_count("").is_err());
    assert!(parse_token_count("k").is_err());
    assert!(parse_token_count("-5").is_err());
    assert!(parse_token_count("4g").is_err());
}

#[test]
fn parse_frontiers_sorts_deduplicates_and_rejects_empty() {
    assert_eq!(
        parse_frontiers("16k, 0, 2K, 4096, 2048, 32k").unwrap(),
        vec![0, 2048, 4096, 16384, 32768]
    );
    assert_eq!(
        parse_frontiers(DEFAULT_FRONTIERS).unwrap(),
        vec![0, 2048, 4096, 8192, 16384, 32768]
    );
    assert!(parse_frontiers("  , , ").is_err());
}

#[test]
fn build_full_context_frontiers_reaches_1m_ceiling_and_caps_cleanly() {
    // 1M context with default pp=1024, tg=64, mtp=3 -> ceiling at 1022K (1_046_528)
    let f = build_full_context_frontiers(1_048_576, 1024, 64, 3).unwrap();
    assert_eq!(
        f,
        vec![0, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288, 1_046_528]
    );
    assert!(f.last().unwrap() + 1024 + 64 + 3 <= 1_048_576);
    assert_eq!(format_ctx_label(*f.last().unwrap()), "1022K");

    // 1M context with pp=2048, tg=128, mtp=3 -> ceiling at 1021K (1_045_504)
    let f2 = build_full_context_frontiers(1_048_576, 2048, 128, 3).unwrap();
    assert_eq!(*f2.last().unwrap(), 1_045_504);
    assert!(f2.last().unwrap() + 2048 + 128 + 3 <= 1_048_576);

    // Smaller max_context caps cleanly without exceeding it
    let f_small = build_full_context_frontiers(131_072, 1024, 64, 3).unwrap();
    assert_eq!(
        f_small,
        vec![0, 2048, 4096, 8192, 16384, 32768, 65536, 129_024]
    );
    assert!(f_small.last().unwrap() + 1024 + 64 + 3 <= 131_072);

    // Impossible pp+tg > max_context errors cleanly
    assert!(build_full_context_frontiers(512, 1024, 64, 3).is_err());

    // State >= 1 GiB renders in GiB units
    let mut big = sample_metric(1_046_528, 180.0, 20.0, true);
    big.state_bytes = 10 * 1024 * 1024 * 1024 + 512 * 1024 * 1024;
    let row = format_table_row(&big, true);
    assert!(row.contains("1022K"));
    assert!(row.contains("10.5G*"));
}

#[test]
fn format_ctx_label_renders_compact_units() {
    assert_eq!(format_ctx_label(0), "0");
    assert_eq!(format_ctx_label(512), "512");
    assert_eq!(format_ctx_label(2048), "2K");
    assert_eq!(format_ctx_label(32768), "32K");
    assert_eq!(format_ctx_label(1_048_576), "1M");
    assert_eq!(format_ctx_label(3000), "3000");
}

#[test]
fn median_and_summary_handle_odd_and_even_lengths() {
    assert_eq!(median(&[]), 0.0);
    assert_eq!(median(&[10.0]), 10.0);
    assert_eq!(median(&[30.0, 10.0, 20.0]), 20.0);
    assert_eq!(median(&[40.0, 10.0, 30.0, 20.0]), 25.0);

    let metrics = vec![
        sample_metric(0, 300.0, 25.0, false),
        sample_metric(4096, 320.0, 23.0, false),
        sample_metric(16384, 310.0, 22.0, true),
    ];
    let s = compute_summary(&metrics, 90.5, 4.2);
    assert_eq!(s.prefill_min_tps, 300.0);
    assert_eq!(s.prefill_median_tps, 310.0);
    assert_eq!(s.prefill_max_tps, 320.0);
    assert_eq!(s.decode_min_tps, 22.0);
    assert_eq!(s.decode_median_tps, 23.0);
    assert_eq!(s.decode_max_tps, 25.0);
}

#[test]
fn deterministic_corpus_sections_are_repeatable_and_distinct() {
    let a = render_deterministic_sections(12);
    let b = render_deterministic_sections(12);
    assert_eq!(a, b);
    // Every section has distinct content (no verbatim duplication).
    for i in 0..a.len() {
        for j in (i + 1)..a.len() {
            assert_ne!(a[i], a[j], "sections {i} and {j} must be distinct");
        }
    }
}

#[test]
fn report_json_round_trip_and_formatters_work() {
    let cfg = BenchConfig::default();
    let base_metrics = vec![
        sample_metric(0, 300.0, 25.0, false),
        sample_metric(2048, 310.0, 23.0, false),
        sample_metric(8192, 305.0, 22.0, true),
    ];
    let cur_metrics = vec![
        sample_metric(0, 315.0, 26.0, false),
        sample_metric(2048, 325.5, 24.0, false),
        sample_metric(8192, 290.0, 21.5, true),
    ];

    let baseline = BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        timestamp_unix: 1_700_000_000,
        system: sample_system("Apple M1 Max", "aaa1111", true),
        config: cfg.clone(),
        summary: compute_summary(&base_metrics, 80.0, 3.0),
        frontiers: base_metrics,
    };
    let current = BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        timestamp_unix: 1_700_000_100,
        system: sample_system("Apple M1 Max", "bbb2222", true),
        config: cfg.clone(),
        summary: compute_summary(&cur_metrics, 78.0, 3.0),
        frontiers: cur_metrics,
    };

    let json = serde_json::to_string_pretty(&current).unwrap();
    let parsed: BenchReport = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.schema_version, BENCH_SCHEMA_VERSION);
    assert_eq!(parsed.frontiers.len(), 3);
    assert_eq!(parsed.system.chip, "Apple M1 Max");

    let header = format_table_header(&current.system, &cfg);
    assert!(header.contains("Apple M1 Max"));
    assert!(header.contains("32-core GPU"));
    assert!(header.contains("bbb2222"));

    let cols = format_table_columns(true);
    assert!(cols.contains("MTP Acc"));
    let row = format_table_row(&current.frontiers[2], true);
    assert!(row.contains("8K"));
    assert!(row.contains('*')); // spilled indicator

    let summary = format_table_summary(&current);
    assert!(summary.contains("Tier-2 NVMe KV spill"));
    assert!(summary.contains("digest="));

    let cmp = format_comparison_table(&current, &baseline);
    assert!(cmp.contains("+5.0%"));
    assert!(cmp.contains("aaa1111 -> bbb2222"));
    assert!(cmp.contains("parity:  EXACT (3/3"));

    let md = format_markdown(&current, Some(&baseline));
    assert!(md.contains("32-core GPU"));
    assert!(md.contains("| Context | Instant Prefill | Instant Decode |"));
    assert!(md.contains("Token digest:"));
    assert!(md.contains("#### Regression Diff"));
    assert!(md.contains("Token parity: **EXACT**"));
    assert!(md.contains("+5.0%"));
}

#[test]
fn token_digest_detects_parity_diffs_and_loads_legacy_json() {
    let h1 = hash_token_ids_hex(&[1, 2, 3, 4]);
    let h2 = hash_token_ids_hex(&[1, 2, 3, 4]);
    let h3 = hash_token_ids_hex(&[1, 2, 3, 5]);
    assert_eq!(h1.len(), 16);
    assert_eq!(h1, h2);
    assert_ne!(h1, h3);

    let cfg = BenchConfig::default();
    let base_metrics = vec![
        sample_metric(0, 300.0, 25.0, false),
        sample_metric(8192, 305.0, 22.0, false),
    ];
    let mut cur_metrics = base_metrics.clone();
    cur_metrics[1].output_hash = h3;

    let baseline = BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        timestamp_unix: 1_700_000_000,
        system: sample_system("Apple M1 Max", "aaa1111", true),
        config: cfg.clone(),
        summary: compute_summary(&base_metrics, 80.0, 3.0),
        frontiers: base_metrics,
    };
    let current = BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        timestamp_unix: 1_700_000_100,
        system: sample_system("Apple M5 Max", "bbb2222", true),
        config: cfg,
        summary: compute_summary(&cur_metrics, 40.0, 2.0),
        frontiers: cur_metrics,
    };

    let cmp = format_comparison_table(&current, &baseline);
    assert!(cmp.contains("parity:  DIFF (1/2 exact; differs at 8K)"));
    let md = format_markdown(&current, Some(&baseline));
    assert!(md.contains("Token parity: **DIFF** (1/2 exact; differs at `8K`)"));

    // Legacy JSON without `gpu_cores` or `output_hash` must still deserialize cleanly.
    let mut legacy_val = serde_json::to_value(&baseline).unwrap();
    legacy_val["system"]
        .as_object_mut()
        .unwrap()
        .remove("gpu_cores");
    for f in legacy_val["frontiers"].as_array_mut().unwrap() {
        f.as_object_mut().unwrap().remove("output_hash");
    }
    let legacy: BenchReport = serde_json::from_value(legacy_val).unwrap();
    assert_eq!(legacy.system.gpu_cores, 0);
    assert!(legacy.frontiers[0].output_hash.is_empty());
    assert!(compute_sweep_digest(&legacy.frontiers).is_none());
}

#[cfg(target_os = "macos")]
#[test]
fn host_hardware_detects_macos_metadata_cleanly() {
    let hw = super::sysinfo::detect_host_hardware();
    assert!(!hw.chip.is_empty());
    assert!(hw.total_cores > 0);
    // `gpu_cores` is populated on physical Apple Silicon hosts and gracefully returns `0`
    // in virtualized CI runners or sandboxes that restrict IOKit property reads.
    assert!(hw.gpu_cores < 4096);
}
