//! Context-frontier benchmark runner executed on the dedicated high-QoS engine worker thread.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use tokio::sync::mpsc;

use crate::bench::corpus::build_bench_corpus;
use crate::bench::sysinfo::{detect_host_hardware, process_footprint_bytes};
use crate::bench::{
    build_full_context_frontiers, compute_summary, hash_token_ids_hex, median, BenchConfig,
    BenchEvent, BenchReport, BenchSystemInfo, FrontierMetrics, BENCH_SCHEMA_VERSION,
};
use crate::lora::LoraAdapter;
use crate::memory::{self, ClaimClass, MemoryManager};
use crate::model::NemoChonkModel;
use crate::sampler::{Sampler, SamplerConfig};
use crate::state::{GdpLayerState, MetalDsaState, ModelState};
use crate::tokenizer::TekkenTokenizer;
use crate::weights::{macos_memory_pressure_level, ExpertStore};

use super::generate::run_decode_core;
use super::{
    is_retryable_batch_scratch_error, ModelInfo, MAX_METAL_PREFILL_CHUNK, MAX_MTP_DEPTH,
    MIN_PREFILL_CHUNK,
};

#[inline]
fn is_bench_cancelled(tx: &mpsc::UnboundedSender<BenchEvent>, shutdown: &AtomicBool) -> bool {
    tx.is_closed() || shutdown.load(Ordering::Acquire)
}

/// Lightweight O(1) rollback checkpoint (GDP conv/SSM state + KV length cursors).
struct FrontierCheckpoint {
    pos: usize,
    gdp: Vec<GdpLayerState>,
    dsa_lens: Vec<usize>,
    mtp_dsa_len: usize,
    last_hidden: Vec<f32>,
}

impl FrontierCheckpoint {
    fn capture(state: &ModelState) -> Result<Self> {
        let gdp = state.snapshot_gdp_only()?;
        let last_hidden = memory::try_clone_slice(
            &state.scratch.last_hidden_pre_norm,
            "bench frontier hidden snapshot",
        )?;
        Ok(Self {
            pos: state.pos,
            gdp,
            dsa_lens: state.dsa_lens(),
            mtp_dsa_len: state.mtp_dsa_len(),
            last_hidden,
        })
    }

    fn restore(&self, state: &mut ModelState) {
        state.restore_gdp_only(&self.gdp);
        state.truncate_dsa(&self.dsa_lens);
        state.truncate_mtp_dsa(self.mtp_dsa_len);
        state.pos = self.pos;
        state
            .scratch
            .last_hidden_pre_norm
            .copy_from_slice(&self.last_hidden);
    }
}

fn preflight_bench_growth(
    state: &ModelState,
    final_tokens: usize,
    mem_mgr: &Arc<MemoryManager>,
    request_id: u64,
) -> Result<()> {
    let estimated_growth = state.estimate_growth_bytes(final_tokens);
    if estimated_growth == 0 {
        return Ok(());
    }
    match mem_mgr.reserve(
        ClaimClass::InService,
        request_id,
        estimated_growth,
        "bench KV growth",
    ) {
        Ok(preflight) => {
            drop(preflight);
            Ok(())
        }
        Err(err)
            if mem_mgr.has_logical_budget_for(estimated_growth)
                && mem_mgr.snapshot().pressure_level < 2 =>
        {
            if std::env::var_os("MIST_MEM_LOG").is_some() {
                eprintln!("[mist-mem] bench continuing despite soft preflight denial: {err:#}");
            }
            Ok(())
        }
        Err(err) => Err(err),
    }
}

fn resolve_chunk_max() -> usize {
    let mut chunk_max = MAX_METAL_PREFILL_CHUNK;
    if let Some(v) = std::env::var("MIST_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        chunk_max = v.clamp(MIN_PREFILL_CHUNK, 16_384);
    }
    chunk_max
}

fn flush_bench_mtp_hidden<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    tokens: &[u32],
    tok_end: usize,
    prefill_hidden: &mut Vec<Vec<f32>>,
    mtp_next_tok_idx: &mut usize,
    mtp_synced: &mut usize,
    state: &mut ModelState,
) -> Result<()> {
    if let Some(ref mtp) = model.mtp {
        let h_new = &prefill_hidden[*mtp_synced..];
        if !h_new.is_empty() {
            let avail = tok_end.saturating_sub(*mtp_next_tok_idx);
            let n = h_new.len().min(avail);
            if n > 0 {
                mtp.prefill_batch_kv(
                    &model.params,
                    &h_new[..n],
                    &tokens[*mtp_next_tok_idx..*mtp_next_tok_idx + n],
                    &model.tok_embeddings,
                    state,
                )?;
                *mtp_next_tok_idx += n;
                *mtp_synced += n;
            }
        }
        if *mtp_synced >= prefill_hidden.len() {
            prefill_hidden.clear();
            *mtp_synced = 0;
        }
    }
    Ok(())
}

/// Prefill `tokens[start..end]` onto `state` (which must currently be at `state.pos == start`),
/// keeping `state.pos`, `dsa_lens`, `mtp_dsa_len == end - 1`, and `last_hidden_pre_norm`
/// strictly synchronized. When `sampler` is `Some`, samples the next token on `tokens[end - 1]`.
#[allow(clippy::too_many_arguments)]
fn prefill_range<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    lora: Option<&LoraAdapter>,
    state: &mut ModelState,
    tokens: &[u32],
    start: usize,
    end: usize,
    mut sampler: Option<&mut Sampler>,
    emit_progress: bool,
    tx: &mpsc::UnboundedSender<BenchEvent>,
    shutdown: &AtomicBool,
) -> Result<Option<u32>> {
    debug_assert!(start < end && end <= tokens.len());
    debug_assert_eq!(state.pos, start);

    let sample_last = sampler.is_some();
    let batch_end = if sample_last { end - 1 } else { end };
    let want_mtp = model.mtp.is_some();
    let chunk_max = resolve_chunk_max();

    let batch_len = batch_end.saturating_sub(start);
    let hidden_chunk_max = if want_mtp && batch_len > 0 {
        batch_len.min(chunk_max).saturating_add(1)
    } else {
        0
    };
    let hidden_guard = if hidden_chunk_max > 0 {
        Some(memory::reserve_transient(
            hidden_chunk_max.saturating_mul(model.params.dim) as u64 * 4,
            "bench MTP prefill hidden buffer",
        )?)
    } else {
        None
    };

    let mut prefill_hidden: Vec<Vec<f32>> = Vec::new();
    let mut mtp_next_tok_idx = if start > 0 {
        if want_mtp {
            memory::try_push_f32_slice(
                &mut prefill_hidden,
                &state.scratch.last_hidden_pre_norm,
                "bench MTP carryover hidden",
            )?;
        }
        start
    } else {
        1usize
    };
    let mut mtp_synced = 0usize;

    let rem = &tokens[start..batch_end];
    if !rem.is_empty() {
        if rem.len() >= 4 {
            let n_chunks = rem.len().div_ceil(chunk_max.max(1)).max(1);
            let mut chunk_sz = rem.len().div_ceil(n_chunks).max(1);
            let mut offset = 0usize;
            while offset < rem.len() {
                if is_bench_cancelled(tx, shutdown) {
                    return Ok(None);
                }
                let take = chunk_sz.min(rem.len() - offset);
                let chunk = &rem[offset..offset + take];
                let t_chunk = Instant::now();
                match model.forward_batch_tokens_with_lora(
                    chunk,
                    None,
                    lora,
                    state,
                    false,
                    false,
                    if want_mtp {
                        Some(&mut prefill_hidden)
                    } else {
                        None
                    },
                ) {
                    Ok(_) => {}
                    Err(e) if is_retryable_batch_scratch_error(&e) && take > MIN_PREFILL_CHUNK => {
                        let new_sz = (take / 2).max(MIN_PREFILL_CHUNK);
                        if new_sz < take {
                            chunk_sz = new_sz;
                            continue;
                        }
                        return Err(e);
                    }
                    Err(e) => return Err(e),
                }
                offset += take;

                flush_bench_mtp_hidden(
                    model,
                    tokens,
                    end,
                    &mut prefill_hidden,
                    &mut mtp_next_tok_idx,
                    &mut mtp_synced,
                    state,
                )?;
                if emit_progress && offset < rem.len() {
                    let chunk_tps = take as f64 / t_chunk.elapsed().as_secs_f64().max(1e-9);
                    let _ = tx.send(BenchEvent::FillProgress {
                        pos: start + offset,
                        target: end,
                        chunk_tps,
                    });
                }
            }
        } else {
            for &tok in rem {
                if is_bench_cancelled(tx, shutdown) {
                    return Ok(None);
                }
                model.forward_token_with_lora(tok, None, lora, state, false, None)?;
                if want_mtp {
                    memory::try_push_f32_slice(
                        &mut prefill_hidden,
                        &state.scratch.last_hidden_pre_norm,
                        "bench MTP prefill hidden",
                    )?;
                }
            }
            flush_bench_mtp_hidden(
                model,
                tokens,
                end,
                &mut prefill_hidden,
                &mut mtp_next_tok_idx,
                &mut mtp_synced,
                state,
            )?;
        }
    } else if sample_last && start > 0 && want_mtp {
        // `pp == 1` at `start > 0`: sync the carryover `(h[start - 1], tokens[start])` pair
        // into `mtp_dsa` before `forward_token_and_sample` runs on `tokens[start]`.
        flush_bench_mtp_hidden(
            model,
            tokens,
            end,
            &mut prefill_hidden,
            &mut mtp_next_tok_idx,
            &mut mtp_synced,
            state,
        )?;
    }

    if is_bench_cancelled(tx, shutdown) {
        return Ok(None);
    }

    // For a non-sampling fill (`sample_last == false`), `prefill_hidden[mtp_synced]` holds the
    // final hidden vector `h[end - 1]` which pairs with `tokens[end]` on the next prefill call.
    if !sample_last && want_mtp && mtp_synced < prefill_hidden.len() {
        let last_h = &prefill_hidden[prefill_hidden.len() - 1];
        state.scratch.last_hidden_pre_norm.copy_from_slice(last_h);
    }
    prefill_hidden.clear();
    drop(hidden_guard);

    if let Some(s) = sampler.take() {
        let next_tok = model.forward_token_and_sample_with_lora(
            tokens[end - 1],
            None,
            lora,
            state,
            s,
            None,
        )?;
        Ok(Some(next_tok))
    } else {
        Ok(None)
    }
}

fn expert_hit_pct<E: ExpertStore>(model: &NemoChonkModel<'_, E>) -> (f64, u64) {
    let es = model.expert_store.stats();
    let hit = if es.fetches > 0 {
        100.0 * es.cache_hits as f64 / es.fetches as f64
    } else {
        100.0
    };
    (hit, es.bytes_ssd_read)
}

fn make_sampler(temp: f32, seed: u64) -> Sampler {
    Sampler::new(SamplerConfig {
        temperature: temp,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        seed,
        ..Default::default()
    })
}

fn build_system_info<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    info: &ModelInfo,
) -> BenchSystemInfo {
    let hw = detect_host_hardware();
    let kv_ram_tier_tokens = {
        let layers = model.n_dsa.saturating_add(usize::from(model.mtp.is_some()));
        let pages = crate::state::resolve_kv_ram_pages_per_layer(layers.max(1));
        if pages == usize::MAX {
            None
        } else {
            Some(pages.saturating_mul(MetalDsaState::PAGE_TOKENS))
        }
    };
    let expert_residency_pct = if info.total_experts > 0 {
        100.0 * info.est_cached_experts as f64 / info.total_experts as f64
    } else {
        100.0
    };
    BenchSystemInfo {
        mist_version: env!("CARGO_PKG_VERSION").to_string(),
        git_sha: option_env!("MIST_GIT_SHA").unwrap_or("unknown").to_string(),
        chip: hw.chip,
        machine_model: hw.machine_model,
        os_version: hw.os_version,
        os_build: hw.os_build,
        perf_cores: hw.perf_cores,
        eff_cores: hw.eff_cores,
        total_cores: hw.total_cores,
        gpu_cores: hw.gpu_cores,
        total_ram_bytes: info.total_ram_bytes,
        recommended_gpu_ws_bytes: hw.recommended_gpu_ws_bytes,
        backend: info.backend.clone(),
        kv_dtype: "F32".to_string(),
        kv_ram_tier_tokens,
        has_mtp: info.has_mtp,
        model_id: info.id.clone(),
        headroom_bytes: info.headroom_bytes,
        trunk_bytes: info.trunk_bytes,
        expert_budget_bytes: info.expert_budget_bytes,
        est_cached_experts: info.est_cached_experts,
        total_experts: info.total_experts,
        expert_residency_pct,
        scale_mode: info.scale_mode.clone(),
        max_context: info.max_context,
        load_secs: info.load_secs,
    }
}

struct DecodeRepSample {
    decode_secs: f64,
    decode_tps: f64,
    mtp_steps: u64,
    mtp_drafted: u64,
    mtp_accepted: u64,
    hit_pct: f64,
    ssd_bytes: u64,
    cold_kv_ssd_bytes: u64,
    output_hash: String,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_bench<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    tokenizer: &TekkenTokenizer,
    info: &ModelInfo,
    state: &mut ModelState,
    cfg: &BenchConfig,
    lora: Option<&LoraAdapter>,
    mem_mgr: &Arc<MemoryManager>,
    request_id: u64,
    tx: &mpsc::UnboundedSender<BenchEvent>,
    shutdown: &AtomicBool,
) -> Result<BenchReport> {
    if cfg.pp == 0 {
        bail!("--pp must be >= 1");
    }
    if cfg.tg == 0 {
        bail!("--tg must be >= 1");
    }
    if cfg.reps == 0 {
        bail!("--reps must be >= 1");
    }

    let sorted_frontiers = if cfg.full_context {
        build_full_context_frontiers(info.max_context, cfg.pp, cfg.tg, MAX_MTP_DEPTH)?
    } else {
        if cfg.frontiers.is_empty() {
            bail!("benchmark requires at least one context frontier");
        }
        let mut f = cfg.frontiers.clone();
        f.sort_unstable();
        f.dedup();
        f
    };
    let max_frontier = *sorted_frontiers.last().unwrap();
    let total_prompt_tokens = max_frontier.saturating_add(cfg.pp);
    let max_seq_len = total_prompt_tokens
        .saturating_add(cfg.tg)
        .saturating_add(MAX_MTP_DEPTH);
    if max_seq_len > info.max_context {
        let max_safe = info
            .max_context
            .saturating_sub(cfg.pp.saturating_add(cfg.tg).saturating_add(MAX_MTP_DEPTH));
        bail!(
            "frontier {} + pp={} + tg={} ({} tokens) exceeds max_context={} (use --1m / --full-context or frontiers <= {})",
            max_frontier,
            cfg.pp,
            cfg.tg,
            max_seq_len,
            info.max_context,
            max_safe
        );
    }

    let mut effective_cfg = cfg.clone();
    effective_cfg.frontiers = sorted_frontiers;

    let system = build_system_info(model, info);
    let _ = tx.send(BenchEvent::Started {
        system: Box::new(system.clone()),
        config: effective_cfg.clone(),
    });

    let corpus_len = total_prompt_tokens.max(effective_cfg.warmup_tokens);
    let tokens = build_bench_corpus(tokenizer, corpus_len, effective_cfg.prompt_file.as_deref())?;

    let t_total = Instant::now();
    state.reset();
    model.expert_store.reset_stats();

    // --- Optional warmup to stabilize Metal PSOs and expert cache before frontier 0 ---
    let mut warmup_secs = 0.0f64;
    if effective_cfg.warmup_tokens > 0 {
        if is_bench_cancelled(tx, shutdown) {
            bail!("benchmark cancelled");
        }
        let w_tok = effective_cfg.warmup_tokens.min(tokens.len()).max(1);
        let w_dec = effective_cfg.warmup_decode;
        let _ = tx.send(BenchEvent::WarmupStarted {
            tokens: w_tok,
            decode_tokens: w_dec,
        });
        preflight_bench_growth(
            state,
            w_tok.saturating_add(w_dec).saturating_add(MAX_MTP_DEPTH),
            mem_mgr,
            request_id,
        )?;
        let t_w = Instant::now();
        let mut w_sampler = make_sampler(effective_cfg.temperature, effective_cfg.seed);
        let first_tok = prefill_range(
            model,
            lora,
            state,
            &tokens,
            0,
            w_tok,
            Some(&mut w_sampler),
            false,
            tx,
            shutdown,
        )?;
        if is_bench_cancelled(tx, shutdown) {
            state.reset();
            bail!("benchmark cancelled");
        }
        if let (Some(tok), true) = (first_tok, w_dec > 0) {
            let outcome = run_decode_core(
                model,
                lora,
                state,
                &mut w_sampler,
                &[],
                tok,
                None,
                w_dec + 1,
                false,
                true,
                |_, _| (true, false),
                || is_bench_cancelled(tx, shutdown),
            )?;
            if outcome.cancelled {
                state.reset();
                bail!("benchmark cancelled");
            }
        }
        warmup_secs = t_w.elapsed().as_secs_f64();
        state.reset();
        model.expert_store.reset_stats();
        let _ = tx.send(BenchEvent::WarmupDone { secs: warmup_secs });
    }

    // --- Monotonic context-frontier sweep ---
    let mut results = Vec::with_capacity(effective_cfg.frontiers.len());
    let mut cumulative_prefill_tokens = 0usize;
    let mut cumulative_prefill_secs = 0.0f64;

    for (idx, &frontier) in effective_cfg.frontiers.iter().enumerate() {
        if is_bench_cancelled(tx, shutdown) {
            state.reset();
            bail!("benchmark cancelled");
        }

        let probe_end = frontier + effective_cfg.pp;
        let next_frontier = effective_cfg.frontiers.get(idx + 1).copied();
        let keep_prefill = next_frontier.is_none_or(|nf| nf >= probe_end);

        preflight_bench_growth(
            state,
            probe_end
                .saturating_add(effective_cfg.tg)
                .saturating_add(MAX_MTP_DEPTH),
            mem_mgr,
            request_id,
        )?;

        // 1. Advance state monotonically from `state.pos` to `frontier`.
        if state.pos < frontier {
            let fill_from = state.pos;
            let _ = tx.send(BenchEvent::Filling {
                from: fill_from,
                to: frontier,
            });
            let t_fill = Instant::now();
            let emit_progress = (frontier - fill_from) > MAX_METAL_PREFILL_CHUNK;
            prefill_range(
                model,
                lora,
                state,
                &tokens,
                fill_from,
                frontier,
                None,
                emit_progress,
                tx,
                shutdown,
            )?;
            if is_bench_cancelled(tx, shutdown) {
                state.reset();
                bail!("benchmark cancelled");
            }
            cumulative_prefill_tokens += frontier - fill_from;
            cumulative_prefill_secs += t_fill.elapsed().as_secs_f64();
        }
        debug_assert_eq!(state.pos, frontier);

        // Save pre-prefill rollback checkpoint only when the next frontier overlaps `[d, d+pp)`.
        let pre_prefill_ckpt = if !keep_prefill && frontier > 0 {
            Some(FrontierCheckpoint::capture(state)?)
        } else {
            None
        };

        // 2. Instantaneous prefill probe: `[frontier, frontier + pp)`.
        model.expert_store.reset_stats();
        let (_, _, cold_kv_before_pf) = state.kv_spill_stats();
        let mut pf_sampler = make_sampler(effective_cfg.temperature, effective_cfg.seed);
        let t_pf = Instant::now();
        let first_tok = match prefill_range(
            model,
            lora,
            state,
            &tokens,
            frontier,
            probe_end,
            Some(&mut pf_sampler),
            false,
            tx,
            shutdown,
        )? {
            Some(tok) => tok,
            None => {
                state.reset();
                bail!("benchmark cancelled");
            }
        };
        let prefill_secs = t_pf.elapsed().as_secs_f64();
        let (prefill_expert_hit_pct, prefill_ssd_read_bytes) = expert_hit_pct(model);
        let (_, _, cold_kv_after_pf) = state.kv_spill_stats();
        let pf_cold_kv_ssd = cold_kv_after_pf.saturating_sub(cold_kv_before_pf);

        let cur_cum_tokens = cumulative_prefill_tokens + effective_cfg.pp;
        let cur_cum_secs = cumulative_prefill_secs + prefill_secs;
        if keep_prefill {
            cumulative_prefill_tokens = cur_cum_tokens;
            cumulative_prefill_secs = cur_cum_secs;
        }

        // 3. Capture post-prefill checkpoint so decode tokens are cleanly rolled back.
        let need_post_ckpt = (keep_prefill && next_frontier.is_some()) || effective_cfg.reps > 1;
        let post_prefill_ckpt = if need_post_ckpt {
            Some(FrontierCheckpoint::capture(state)?)
        } else {
            None
        };

        // 4. Instantaneous decode probe: `tg` timed decode tokens at `decode_depth = frontier + pp`.
        let mut rep_samples: Vec<DecodeRepSample> = Vec::with_capacity(effective_cfg.reps);
        for rep in 0..effective_cfg.reps {
            if rep > 0 {
                if let Some(ref ckpt) = post_prefill_ckpt {
                    ckpt.restore(state);
                }
            }
            model.expert_store.reset_stats();
            let (_, _, cold_kv_before_dc) = state.kv_spill_stats();
            let mut dc_sampler = make_sampler(
                effective_cfg.temperature,
                effective_cfg.seed.wrapping_add(rep as u64),
            );
            let mut emitted_tokens: Vec<u32> = Vec::with_capacity(effective_cfg.tg + 1);
            // Seed SAM from prompt context when benchmarking a real user `--prompt-file`, while
            // keeping the built-in template corpus unseeded (`&[]`) so repeating synthetic phrases
            // do not artificially inflate SAM acceptance in cross-chip hardware comparisons.
            let sam_prompt = if effective_cfg.prompt_file.is_some() {
                &tokens[..probe_end]
            } else {
                &[]
            };
            let outcome = run_decode_core(
                model,
                lora,
                state,
                &mut dc_sampler,
                sam_prompt,
                first_tok,
                None,
                effective_cfg.tg + 1,
                false,
                true,
                |tok, _| {
                    emitted_tokens.push(tok);
                    (true, false)
                },
                || is_bench_cancelled(tx, shutdown),
            )?;
            if outcome.cancelled {
                state.reset();
                bail!("benchmark cancelled");
            }
            let output_hash = hash_token_ids_hex(&emitted_tokens);
            let timed_toks = outcome.generated.saturating_sub(1).max(1);
            let dc_tps = timed_toks as f64 / outcome.decode_secs.max(1e-9);
            let (hit_pct, ssd_bytes) = expert_hit_pct(model);
            let (_, _, cold_kv_after_dc) = state.kv_spill_stats();
            rep_samples.push(DecodeRepSample {
                decode_secs: outcome.decode_secs,
                decode_tps: dc_tps,
                mtp_steps: outcome.mtp_steps,
                mtp_drafted: outcome.mtp_drafted,
                mtp_accepted: outcome.mtp_accepted,
                hit_pct,
                ssd_bytes,
                cold_kv_ssd_bytes: cold_kv_after_dc.saturating_sub(cold_kv_before_dc),
                output_hash,
            });
        }

        if effective_cfg.temperature == 0.0 && rep_samples.len() > 1 {
            let ref_hash = &rep_samples[0].output_hash;
            if rep_samples.iter().any(|s| &s.output_hash != ref_hash) {
                eprintln!(
                    "[mist bench] WARNING: non-deterministic greedy output across reps at ctx={frontier} (ref={ref_hash})"
                );
            }
        }

        let tps_vals: Vec<f64> = rep_samples.iter().map(|s| s.decode_tps).collect();
        let decode_tps = median(&tps_vals);
        let decode_tps_min = tps_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let decode_tps_max = tps_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut order: Vec<usize> = (0..rep_samples.len()).collect();
        order.sort_by(|&a, &b| {
            rep_samples[a]
                .decode_tps
                .total_cmp(&rep_samples[b].decode_tps)
        });
        let med_rep = &rep_samples[order[order.len() / 2]];

        let (kv_spilled, kv_spilled_pages, _) = state.kv_spill_stats();
        let state_bytes = state.state_memory_bytes();
        let phys_footprint_bytes = process_footprint_bytes();
        let memory_pressure = macos_memory_pressure_level();

        let prefill_tps = effective_cfg.pp as f64 / prefill_secs.max(1e-9);
        let mtp_accept_pct = if med_rep.mtp_drafted > 0 {
            100.0 * med_rep.mtp_accepted as f64 / med_rep.mtp_drafted as f64
        } else {
            0.0
        };

        let metrics = FrontierMetrics {
            context_depth: frontier,
            prefill_tokens: effective_cfg.pp,
            prefill_secs,
            prefill_tps,
            prefill_ms_per_tok: 1000.0 / prefill_tps.max(1e-9),
            prefill_expert_hit_pct,
            prefill_ssd_read_bytes,
            decode_depth: probe_end,
            decode_tokens: effective_cfg.tg,
            decode_secs: med_rep.decode_secs,
            decode_tps,
            decode_tps_min,
            decode_tps_max,
            decode_ms_per_tok: 1000.0 / decode_tps.max(1e-9),
            mtp_steps: med_rep.mtp_steps,
            mtp_drafted: med_rep.mtp_drafted,
            mtp_accepted: med_rep.mtp_accepted,
            mtp_accept_pct,
            decode_expert_hit_pct: med_rep.hit_pct,
            decode_ssd_read_bytes: med_rep.ssd_bytes,
            cumulative_prefill_tokens: cur_cum_tokens,
            cumulative_prefill_secs: cur_cum_secs,
            cumulative_prefill_tps: cur_cum_tokens as f64 / cur_cum_secs.max(1e-9),
            state_bytes,
            kv_spilled,
            kv_spilled_pages,
            kv_cold_ssd_read_bytes: pf_cold_kv_ssd.saturating_add(med_rep.cold_kv_ssd_bytes),
            phys_footprint_bytes,
            memory_pressure,
            output_hash: med_rep.output_hash.clone(),
        };

        // 5. Roll back decode (or prefill+decode if overlapping) before advancing to next frontier.
        if next_frontier.is_some() {
            if !keep_prefill {
                if let Some(ref ckpt) = pre_prefill_ckpt {
                    ckpt.restore(state);
                } else {
                    state.reset();
                }
            } else if let Some(ref ckpt) = post_prefill_ckpt {
                ckpt.restore(state);
            }
        }

        let _ = tx.send(BenchEvent::FrontierDone(Box::new(metrics.clone())));
        results.push(metrics);
    }

    state.reset();
    let total_secs = t_total.elapsed().as_secs_f64();
    let summary = compute_summary(&results, total_secs, warmup_secs);
    let timestamp_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(BenchReport {
        schema_version: BENCH_SCHEMA_VERSION,
        timestamp_unix,
        system,
        config: effective_cfg,
        frontiers: results,
        summary,
    })
}
