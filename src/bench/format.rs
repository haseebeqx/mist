//! Formatting for `mist bench`: live CLI table, GitHub-Flavored Markdown, and baseline diffs.

use std::collections::BTreeMap;

use super::{compute_sweep_digest, BenchConfig, BenchReport, BenchSystemInfo, FrontierMetrics};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: f64 = 1024.0 * 1024.0;

/// Format a token count compactly for display (`0`, `512`, `2K`, `32K`, `128K`, `1M`).
pub fn format_ctx_label(tokens: usize) -> String {
    if tokens == 0 {
        return "0".to_string();
    }
    if tokens.is_multiple_of(1_048_576) {
        return format!("{}M", tokens / 1_048_576);
    }
    if tokens.is_multiple_of(1024) {
        return format!("{}K", tokens / 1024);
    }
    tokens.to_string()
}

fn format_bytes_gib(bytes: u64) -> String {
    format!("{:.2}", bytes as f64 / GIB)
}

fn format_cores(sys: &BenchSystemInfo) -> String {
    let cpu = if sys.perf_cores > 0 && sys.eff_cores > 0 {
        format!("{}P+{}E CPU", sys.perf_cores, sys.eff_cores)
    } else if sys.total_cores > 0 {
        format!("{} CPU", sys.total_cores)
    } else {
        "CPU".to_string()
    };
    if sys.gpu_cores > 0 {
        format!("{cpu}, {}-core GPU", sys.gpu_cores)
    } else {
        cpu
    }
}

fn format_parity_status(
    rows: &[(&FrontierMetrics, &FrontierMetrics)],
) -> Option<(usize, usize, Vec<String>)> {
    let mut compared = 0usize;
    let mut matched = 0usize;
    let mut diffs = Vec::new();
    for &(cur, base) in rows {
        if !cur.output_hash.is_empty() && !base.output_hash.is_empty() {
            compared += 1;
            if cur.output_hash == base.output_hash {
                matched += 1;
            } else {
                diffs.push(format_ctx_label(cur.context_depth));
            }
        }
    }
    if compared == 0 {
        None
    } else {
        Some((matched, compared, diffs))
    }
}

fn format_kv_tier(sys: &BenchSystemInfo) -> String {
    match sys.kv_ram_tier_tokens {
        Some(cap) if cap >= 1_048_576 => format!(
            "{} (RAM ~{:.1}M tok)",
            sys.kv_dtype,
            cap as f64 / 1_048_576.0
        ),
        Some(cap) if cap >= 1024 => format!("{} (RAM ~{}K tok)", sys.kv_dtype, cap / 1024),
        Some(cap) => format!("{} (RAM ~{cap} tok)", sys.kv_dtype),
        None => format!("{} (all-RAM)", sys.kv_dtype),
    }
}

fn format_frontiers_list(frontiers: &[usize]) -> String {
    frontiers
        .iter()
        .map(|&f| format_ctx_label(f))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Render the multi-line hardware/runtime/config header printed before the live table.
pub fn format_table_header(sys: &BenchSystemInfo, cfg: &BenchConfig) -> String {
    let gpu_ws = if sys.recommended_gpu_ws_bytes > 0 {
        format!(
            " ({:.1} GiB GPU WS)",
            sys.recommended_gpu_ws_bytes as f64 / GIB
        )
    } else {
        String::new()
    };
    let os_str = if sys.os_build != "unknown" && !sys.os_build.is_empty() {
        format!("macOS {} ({})", sys.os_version, sys.os_build)
    } else {
        sys.os_version.clone()
    };
    let mtp_str = if sys.has_mtp {
        "MTP-3+Bayes-SVIP"
    } else {
        "off"
    };
    let sha_part = if sys.git_sha != "unknown" && !sys.git_sha.is_empty() {
        format!(" ({})", sys.git_sha)
    } else {
        String::new()
    };
    let warmup_str = if cfg.warmup_tokens == 0 {
        "cold".to_string()
    } else {
        format!("{}+{}", cfg.warmup_tokens, cfg.warmup_decode)
    };
    let reps_part = if cfg.reps > 1 {
        format!(" | reps={}", cfg.reps)
    } else {
        String::new()
    };

    format!(
        "mist bench v{}{sha_part} | {}\n\
         hardware: {} ({}) | {} | {:.1} GiB RAM{gpu_ws} | {os_str}\n\
         runtime:  {} | KV={} | MTP={mtp_str} | experts={}/{} ({:.1}%, {})\n\
         config:   frontiers=[{}] | pp={} | tg={} | temp={:.1} | warmup={warmup_str}{reps_part}",
        sys.mist_version,
        sys.model_id,
        sys.chip,
        sys.machine_model,
        format_cores(sys),
        sys.total_ram_bytes as f64 / GIB,
        sys.backend,
        format_kv_tier(sys),
        sys.est_cached_experts,
        sys.total_experts,
        sys.expert_residency_pct,
        sys.scale_mode,
        format_frontiers_list(&cfg.frontiers),
        cfg.pp,
        cfg.tg,
        cfg.temperature,
    )
}

/// Render the column headers and horizontal divider for the live CLI table.
pub fn format_table_columns(has_mtp: bool) -> String {
    if has_mtp {
        format!(
            "{:>6} | {:>15} | {:>14} | {:>7} | {:>8} | {:>6} | {:>6} | {:>13} | {:>8} | {:>7}\n\
             {:-<7}+{:-<17}+{:-<16}+{:-<9}+{:-<10}+{:-<8}+{:-<8}+{:-<15}+{:-<10}+{:-<8}",
            "Ctx",
            "Prefill (tok/s)",
            "Decode (tok/s)",
            "ms/tok",
            "MTP Acc",
            "PF Hit",
            "DC Hit",
            "SSD (PF/DC)",
            "State",
            "Footpr",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            ""
        )
    } else {
        format!(
            "{:>6} | {:>15} | {:>14} | {:>7} | {:>6} | {:>6} | {:>13} | {:>8} | {:>7}\n\
             {:-<7}+{:-<17}+{:-<16}+{:-<9}+{:-<8}+{:-<8}+{:-<15}+{:-<10}+{:-<8}",
            "Ctx",
            "Prefill (tok/s)",
            "Decode (tok/s)",
            "ms/tok",
            "PF Hit",
            "DC Hit",
            "SSD (PF/DC)",
            "State",
            "Footpr",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            ""
        )
    }
}

/// Render one frontier row for the live CLI table.
pub fn format_table_row(m: &FrontierMetrics, has_mtp: bool) -> String {
    let ctx = format_ctx_label(m.context_depth);
    let pf_ssd = format_bytes_gib(m.prefill_ssd_read_bytes);
    let dc_ssd = format_bytes_gib(m.decode_ssd_read_bytes);
    let ssd_col = format!("{pf_ssd}/{dc_ssd}G");
    let spill_tag = if m.kv_spilled { "*" } else { "" };
    let state_col = if m.state_bytes as f64 >= GIB {
        format!("{:.1}G{spill_tag}", m.state_bytes as f64 / GIB)
    } else {
        format!("{:.0}M{spill_tag}", m.state_bytes as f64 / MIB)
    };
    let foot_col = if m.phys_footprint_bytes > 0 {
        format!("{:.1}G", m.phys_footprint_bytes as f64 / GIB)
    } else {
        "-".to_string()
    };

    if has_mtp {
        let mtp_col = if m.mtp_drafted > 0 {
            format!("{:.1}%", m.mtp_accept_pct)
        } else {
            "-".to_string()
        };
        format!(
            "{ctx:>6} | {:>9.1} tok/s | {:>8.1} tok/s | {:>7.1} | {:>8} | {:>5.1}% | {:>5.1}% | {:>13} | {:>8} | {:>7}",
            m.prefill_tps,
            m.decode_tps,
            m.decode_ms_per_tok,
            mtp_col,
            m.prefill_expert_hit_pct,
            m.decode_expert_hit_pct,
            ssd_col,
            state_col,
            foot_col,
        )
    } else {
        format!(
            "{ctx:>6} | {:>9.1} tok/s | {:>8.1} tok/s | {:>7.1} | {:>5.1}% | {:>5.1}% | {:>13} | {:>8} | {:>7}",
            m.prefill_tps,
            m.decode_tps,
            m.decode_ms_per_tok,
            m.prefill_expert_hit_pct,
            m.decode_expert_hit_pct,
            ssd_col,
            state_col,
            foot_col,
        )
    }
}

/// Render the summary footer below the CLI table.
pub fn format_table_summary(report: &BenchReport) -> String {
    let s = &report.summary;
    let any_spill = report.frontiers.iter().any(|f| f.kv_spilled);
    let digest_part = compute_sweep_digest(&report.frontiers)
        .map(|d| format!(" | digest={d}"))
        .unwrap_or_default();
    let spill_note = if any_spill {
        "\nnote:    * indicates Tier-2 NVMe KV spill active at that frontier"
    } else {
        ""
    };
    format!(
        "summary: total={:.1}s (warmup={:.1}s) | prefill min/med/max = {:.1} / {:.1} / {:.1} tok/s | decode min/med/max = {:.1} / {:.1} / {:.1} tok/s{digest_part}{spill_note}",
        s.total_secs,
        s.warmup_secs,
        s.prefill_min_tps,
        s.prefill_median_tps,
        s.prefill_max_tps,
        s.decode_min_tps,
        s.decode_median_tps,
        s.decode_max_tps,
    )
}

/// Format a signed percentage delta (`+4.2%`, `-1.8%`, `0.0%`).
fn format_pct_delta(cur: f64, base: f64) -> String {
    if base <= 0.0 {
        return "-".to_string();
    }
    let pct = 100.0 * (cur - base) / base;
    if pct.abs() < 0.05 {
        "0.0%".to_string()
    } else {
        format!("{pct:+.1}%")
    }
}

/// Compare `current` against a saved `baseline` JSON report for regression tracking.
pub fn format_comparison_table(current: &BenchReport, baseline: &BenchReport) -> String {
    let mut out = String::new();
    let cur_sha = if current.system.git_sha == "unknown" {
        current.system.mist_version.as_str()
    } else {
        current.system.git_sha.as_str()
    };
    let base_sha = if baseline.system.git_sha == "unknown" {
        baseline.system.mist_version.as_str()
    } else {
        baseline.system.git_sha.as_str()
    };
    out.push_str(&format!(
        "comparison vs baseline ({} @ {base_sha} -> {cur_sha}):\n",
        baseline.system.chip
    ));

    // Surface config/model mismatches clearly so regressions are never misread.
    let mut warnings = Vec::new();
    if current.system.model_id != baseline.system.model_id {
        warnings.push(format!(
            "model differs ({} vs {})",
            current.system.model_id, baseline.system.model_id
        ));
    }
    if current.system.kv_dtype != baseline.system.kv_dtype {
        warnings.push(format!(
            "KV dtype differs ({} vs {})",
            current.system.kv_dtype, baseline.system.kv_dtype
        ));
    }
    if current.config.pp != baseline.config.pp || current.config.tg != baseline.config.tg {
        warnings.push(format!(
            "probe size differs (pp={}/tg={} vs pp={}/tg={})",
            current.config.pp, current.config.tg, baseline.config.pp, baseline.config.tg
        ));
    }
    if !warnings.is_empty() {
        out.push_str(&format!("warning: {}\n", warnings.join("; ")));
    }

    let base_by_ctx: BTreeMap<usize, &FrontierMetrics> = baseline
        .frontiers
        .iter()
        .map(|f| (f.context_depth, f))
        .collect();

    out.push_str(&format!(
        "{:>6} | {:>10} | {:>10} | {:>8} | {:>10} | {:>10} | {:>8}\n",
        "Ctx", "PF Base", "PF Cur", "PF Delta", "DC Base", "DC Cur", "DC Delta"
    ));
    out.push_str(&format!(
        "{:-<7}+{:-<12}+{:-<12}+{:-<10}+{:-<12}+{:-<12}+{:-<9}\n",
        "", "", "", "", "", "", ""
    ));

    let mut matched = 0usize;
    let mut paired = Vec::new();
    for cur in &current.frontiers {
        if let Some(base) = base_by_ctx.get(&cur.context_depth) {
            matched += 1;
            paired.push((cur, *base));
            out.push_str(&format!(
                "{:>6} | {:>10.1} | {:>10.1} | {:>8} | {:>10.1} | {:>10.1} | {:>8}\n",
                format_ctx_label(cur.context_depth),
                base.prefill_tps,
                cur.prefill_tps,
                format_pct_delta(cur.prefill_tps, base.prefill_tps),
                base.decode_tps,
                cur.decode_tps,
                format_pct_delta(cur.decode_tps, base.decode_tps),
            ));
        }
    }
    if matched == 0 {
        out.push_str("  (no overlapping context depths between current run and baseline)\n");
    } else if let Some((ok, total, diffs)) = format_parity_status(&paired) {
        if diffs.is_empty() {
            out.push_str(&format!(
                "parity:  EXACT ({ok}/{total} overlapping frontiers match token-for-token)\n"
            ));
        } else {
            out.push_str(&format!(
                "parity:  DIFF ({ok}/{total} exact; differs at {})\n",
                diffs.join(", ")
            ));
        }
    }
    out
}

/// Render a paste-ready GitHub-Flavored Markdown report for community M1–M5 tracking.
pub fn format_markdown(report: &BenchReport, baseline: Option<&BenchReport>) -> String {
    let sys = &report.system;
    let cfg = &report.config;
    let mut md = String::new();

    let sha_part = if sys.git_sha != "unknown" && !sys.git_sha.is_empty() {
        format!(" (`{}`)", sys.git_sha)
    } else {
        String::new()
    };
    md.push_str(&format!(
        "### `mist bench` v{}{sha_part} — `{}`\n\n",
        sys.mist_version, sys.model_id
    ));
    md.push_str(&format!(
        "- **Hardware:** {} (`{}`), {}, {:.1} GiB RAM, macOS {} (`{}`)\n",
        sys.chip,
        sys.machine_model,
        format_cores(sys),
        sys.total_ram_bytes as f64 / GIB,
        sys.os_version,
        sys.os_build,
    ));
    md.push_str(&format!(
        "- **Runtime:** `{}` · KV `{}` · MTP `{}` · Experts `{}/{}` ({:.1}%, `{}`)\n",
        sys.backend,
        format_kv_tier(sys),
        if sys.has_mtp {
            "MTP-3+Bayes-SVIP"
        } else {
            "off"
        },
        sys.est_cached_experts,
        sys.total_experts,
        sys.expert_residency_pct,
        sys.scale_mode,
    ));
    md.push_str(&format!(
        "- **Probe:** `pp={}` · `tg={}` · `temp={:.1}` · `warmup={}` · `reps={}`\n\n",
        cfg.pp, cfg.tg, cfg.temperature, cfg.warmup_tokens, cfg.reps,
    ));

    if sys.has_mtp {
        md.push_str("| Context | Instant Prefill | Instant Decode | ms/tok | MTP Acc | PF Hit | DC Hit | SSD (PF / DC) | State | Footprint |\n");
        md.push_str("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    } else {
        md.push_str("| Context | Instant Prefill | Instant Decode | ms/tok | PF Hit | DC Hit | SSD (PF / DC) | State | Footprint |\n");
        md.push_str("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    }

    for m in &report.frontiers {
        let ctx = format_ctx_label(m.context_depth);
        let ssd = format!(
            "{} / {} GiB",
            format_bytes_gib(m.prefill_ssd_read_bytes),
            format_bytes_gib(m.decode_ssd_read_bytes)
        );
        let spill = if m.kv_spilled { " (spill)" } else { "" };
        let state = if m.state_bytes as f64 >= GIB {
            format!("{:.2} GiB{spill}", m.state_bytes as f64 / GIB)
        } else {
            format!("{:.0} MiB{spill}", m.state_bytes as f64 / MIB)
        };
        let foot = if m.phys_footprint_bytes > 0 {
            format!("{:.1} GiB", m.phys_footprint_bytes as f64 / GIB)
        } else {
            "—".to_string()
        };
        if sys.has_mtp {
            let mtp = if m.mtp_drafted > 0 {
                format!("{:.1}%", m.mtp_accept_pct)
            } else {
                "—".to_string()
            };
            md.push_str(&format!(
                "| `{ctx}` | **{:.1} tok/s** | **{:.1} tok/s** | {:.1} | {mtp} | {:.1}% | {:.1}% | {ssd} | {state} | {foot} |\n",
                m.prefill_tps,
                m.decode_tps,
                m.decode_ms_per_tok,
                m.prefill_expert_hit_pct,
                m.decode_expert_hit_pct,
            ));
        } else {
            md.push_str(&format!(
                "| `{ctx}` | **{:.1} tok/s** | **{:.1} tok/s** | {:.1} | {:.1}% | {:.1}% | {ssd} | {state} | {foot} |\n",
                m.prefill_tps,
                m.decode_tps,
                m.decode_ms_per_tok,
                m.prefill_expert_hit_pct,
                m.decode_expert_hit_pct,
            ));
        }
    }

    let s = &report.summary;
    let digest_md = compute_sweep_digest(&report.frontiers)
        .map(|d| format!(" · Token digest: `{d}`"))
        .unwrap_or_default();
    md.push_str(&format!(
        "\n*Total {:.1}s · Prefill min/med/max: **{:.1} / {:.1} / {:.1} tok/s** · Decode min/med/max: **{:.1} / {:.1} / {:.1} tok/s***{digest_md}\n",
        s.total_secs,
        s.prefill_min_tps,
        s.prefill_median_tps,
        s.prefill_max_tps,
        s.decode_min_tps,
        s.decode_median_tps,
        s.decode_max_tps,
    ));

    if let Some(base) = baseline {
        let base_by_ctx: BTreeMap<usize, &FrontierMetrics> = base
            .frontiers
            .iter()
            .map(|f| (f.context_depth, f))
            .collect();
        let rows: Vec<_> = report
            .frontiers
            .iter()
            .filter_map(|cur| base_by_ctx.get(&cur.context_depth).map(|b| (cur, *b)))
            .collect();
        if !rows.is_empty() {
            md.push_str(&format!(
                "\n#### Regression Diff vs `{}` (`{}`)\n\n",
                base.system.chip, base.system.git_sha
            ));
            md.push_str("| Context | Prefill Base | Prefill Cur | Prefill Δ | Decode Base | Decode Cur | Decode Δ |\n");
            md.push_str("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
            for (cur, b) in &rows {
                md.push_str(&format!(
                    "| `{}` | {:.1} tok/s | {:.1} tok/s | **{}** | {:.1} tok/s | {:.1} tok/s | **{}** |\n",
                    format_ctx_label(cur.context_depth),
                    b.prefill_tps,
                    cur.prefill_tps,
                    format_pct_delta(cur.prefill_tps, b.prefill_tps),
                    b.decode_tps,
                    cur.decode_tps,
                    format_pct_delta(cur.decode_tps, b.decode_tps),
                ));
            }
            if let Some((ok, total, diffs)) = format_parity_status(&rows) {
                if diffs.is_empty() {
                    md.push_str(&format!(
                        "\n*Token parity: **EXACT** ({ok}/{total} overlapping frontiers match)*\n"
                    ));
                } else {
                    md.push_str(&format!(
                        "\n*Token parity: **DIFF** ({ok}/{total} exact; differs at `{}`)*\n",
                        diffs.join("`, `")
                    ));
                }
            }
        }
    }

    md
}
