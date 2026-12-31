//! Request execution: prompt formatting, prefix-cache prefill and decoding (standard / MTP-3).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Result};
use tokio::sync::mpsc;

use crate::lora::LoraAdapter;
use crate::memory::{self, ClaimClass, MemoryManager};
use crate::model::{EmbeddingOverrides, NemoChonkModel, VerifyOutput};
use crate::output::TokenOutputParser;
use crate::prompt::{build_chat_prompt, build_completion_prompt, encode_user_parts};
use crate::sampler::{RawTokenLogprob, Sampler, SamplerConfig, ToolChoice};
use crate::state::{HiStatePrefixCache, ModelState};
use crate::tokenizer::{ChatMessage, FormattedPrompt, ReasoningEffort, TekkenTokenizer, TOK_EOS};
use crate::weights::{ExpertStore, WeightSource};

use super::{
    is_retryable_batch_scratch_error, FinishReason, GenerateEvent, GenerateRequest,
    GenerateStartInfo, GenerateStats, PromptInput, SamplingParams, MAX_METAL_PREFILL_CHUNK,
    MAX_MTP_DEPTH, MIN_PREFILL_CHUNK,
};

struct PrefillReady {
    skipped: usize,
    next_token: u32,
    next_logprob: Option<RawTokenLogprob>,
    prefill_secs: f64,
    prefill_eval_secs: f64,
}

enum PrefillOutcome {
    Cancelled(GenerateStats),
    Ready(PrefillReady),
}

#[inline]
pub(super) fn is_cancelled(
    tx: &mpsc::UnboundedSender<GenerateEvent>,
    shutdown: &AtomicBool,
) -> bool {
    tx.is_closed() || shutdown.load(Ordering::Acquire)
}

/// Choose the next prefill chunk length. When disk radix caching is active (Exp 27), aligns
/// unaligned restores to the next `radix_page_tokens` boundary and snaps balanced 4K-8K chunks
/// to exact `radix_page_tokens` multiples so every chunk emits full 1K `_kv.bin` radix pages!
pub(super) fn next_prefill_chunk_len(
    chunk_start: usize,
    remaining: usize,
    chunk_sz: usize,
    align_radix: bool,
    radix_page_tokens: usize,
) -> usize {
    let mut take = chunk_sz.min(remaining);
    if align_radix && radix_page_tokens > 0 {
        let rem_mod = chunk_start % radix_page_tokens;
        if rem_mod != 0 {
            let to_boundary = radix_page_tokens - rem_mod;
            take = take.min(to_boundary);
        } else if take > radix_page_tokens {
            take = (take / radix_page_tokens) * radix_page_tokens;
        }
    }
    take
}

/// True when fewer than `radix_page_tokens` prefix tokens remain after the current chunk, so
/// any radix boundary reached by this chunk is the final page-aligned boundary for this prompt.
#[inline]
pub(super) fn is_final_radix_boundary(remaining_prefix: usize, radix_page_tokens: usize) -> bool {
    radix_page_tokens > 0 && remaining_prefix < radix_page_tokens
}

/// Compute the BLAKE3 chain key for the `skipped / radix_page_tokens` full radix pages
/// already covered by `prompt_ids[..skipped]`, regardless of whether `skipped` is page-aligned.
pub(super) fn compute_radix_prev_key(
    seed: &[u8; 32],
    prompt_ids: &[u32],
    skipped: usize,
    radix_page_tokens: usize,
) -> Result<[u8; 32]> {
    let mut prev = *seed;
    if radix_page_tokens == 0 || skipped < radix_page_tokens {
        return Ok(prev);
    }
    for p in 0..(skipped / radix_page_tokens) {
        prev = HiStatePrefixCache::chain_page_key(
            &prev,
            &prompt_ids[p * radix_page_tokens..(p + 1) * radix_page_tokens],
        )?;
    }
    Ok(prev)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn flush_mtp_prefill_hidden<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    prompt_ids: &[u32],
    emb_overrides: Option<EmbeddingOverrides<'_>>,
    prefill_hidden: &mut Vec<Vec<f32>>,
    mtp_next_tok_idx: &mut usize,
    mtp_synced: &mut usize,
    state: &mut ModelState,
) -> Result<()> {
    if let Some(ref mtp) = model.mtp {
        let h_new = &prefill_hidden[*mtp_synced..];
        if !h_new.is_empty() {
            let avail = prompt_ids.len().saturating_sub(*mtp_next_tok_idx);
            let n = h_new.len().min(avail);
            if n > 0 {
                let mtp_emb =
                    emb_overrides.map(|o| o.slice(*mtp_next_tok_idx, *mtp_next_tok_idx + n));
                mtp.prefill_batch_kv_with_emb(
                    &model.params,
                    &h_new[..n],
                    &prompt_ids[*mtp_next_tok_idx..*mtp_next_tok_idx + n],
                    mtp_emb,
                    &model.tok_embeddings,
                    state,
                )?;
                *mtp_next_tok_idx += n;
                *mtp_synced += n;
            }
        }
        // Release consumed prefill hidden rows immediately so long prompts never
        // accumulate one hidden vector per token across the whole conversation.
        if *mtp_synced >= prefill_hidden.len() {
            prefill_hidden.clear();
            *mtp_synced = 0;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_save_radix_boundary(
    prefix_cache: &HiStatePrefixCache,
    prompt_ids: &[u32],
    radix_saved_pos: &mut usize,
    radix_prev_key: &mut [u8; 32],
    state: &ModelState,
    pt: usize,
    force_gdp: bool,
    adapter_fp: Option<&[u8; 32]>,
) {
    let aligned_end = (state.pos / pt) * pt;
    if aligned_end > *radix_saved_pos && aligned_end < prompt_ids.len() {
        match prefix_cache.save_radix_chunk_range_scoped(
            &prompt_ids[..aligned_end],
            *radix_saved_pos,
            radix_prev_key,
            state,
            force_gdp,
            adapter_fp,
        ) {
            Ok(new_key) => {
                *radix_prev_key = new_key;
                *radix_saved_pos = aligned_end;
            }
            Err(e) => {
                for s in (*radix_saved_pos..aligned_end).step_by(pt) {
                    if let Ok(next_key) =
                        HiStatePrefixCache::chain_page_key(radix_prev_key, &prompt_ids[s..s + pt])
                    {
                        *radix_prev_key = next_key;
                    }
                }
                *radix_saved_pos = aligned_end;
                if std::env::var_os("MIST_MEM_LOG").is_some() {
                    eprintln!("[mist-mem] optional radix chunk save skipped: {e:#}");
                }
            }
        }
    }
}

/// Build a configured `Sampler` with identical penalties, logprobs, and `tool_choice` state
/// across single-session (`generate.rs`) and concurrent batched (`scheduler.rs`) execution paths.
pub(super) fn build_sampler_for_request(
    req: &GenerateRequest,
    tokenizer: &TekkenTokenizer,
    prompt_ids: &[u32],
) -> Sampler {
    let seed = req.sampling.seed.unwrap_or_else(|| {
        if req.sampling.temperature <= 0.0 {
            42
        } else {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42)
        }
    });
    let mut sampler = Sampler::new(SamplerConfig {
        temperature: req.sampling.temperature,
        top_p: req.sampling.top_p,
        min_p: req.sampling.min_p,
        top_k: req.sampling.top_k,
        seed,
        presence_penalty: req.sampling.presence_penalty,
        frequency_penalty: req.sampling.frequency_penalty,
        repetition_penalty: req.sampling.repetition_penalty,
        logprobs: req.sampling.logprobs,
        top_logprobs: req.sampling.top_logprobs,
    });
    let allow_thinking = match &req.input {
        PromptInput::Chat { settings, .. } | PromptInput::InteractiveTurn { settings, .. } => {
            settings.reasoning_effort != ReasoningEffort::None
        }
        PromptInput::Completion { .. } => false,
    };
    if let Some(ref compiled) = req.sampling.constraint {
        sampler.set_grammar(compiled.instantiate(allow_thinking));
    } else {
        let name_tokens = match &req.sampling.tool_choice {
            ToolChoice::Named(name) => tokenizer.encode_ordinary(name),
            _ => Vec::new(),
        };
        sampler.set_tool_choice(&req.sampling.tool_choice, allow_thinking, &name_tokens);
    }
    sampler.seed_prompt_tokens(prompt_ids);
    sampler
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_generate<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    store: &WeightSource,
    tokenizer: &TekkenTokenizer,
    state: &mut ModelState,
    prefix_cache: &mut HiStatePrefixCache,
    session_started: &mut bool,
    req: &GenerateRequest,
    mem_mgr: &Arc<MemoryManager>,
    request_id: u64,
    tx: &mpsc::UnboundedSender<GenerateEvent>,
    shutdown: &AtomicBool,
) -> Result<GenerateStats> {
    if is_cancelled(tx, shutdown) {
        return Ok(make_cancelled_stats(0, 0, 0, 0.0, 0.0, 0.0, model, state));
    }
    let (formatted, img_table) = match &req.input {
        PromptInput::Chat {
            messages,
            system,
            tools_json,
            settings,
        } => build_chat_prompt(
            &model.params,
            store,
            tokenizer,
            settings,
            system.as_deref(),
            tools_json.as_deref(),
            messages,
            req.log_vision,
        )?,
        PromptInput::Completion {
            prompt,
            suffix,
            images,
        } => build_completion_prompt(
            &model.params,
            store,
            tokenizer,
            prompt,
            suffix.as_deref(),
            images,
            req.log_vision,
        )?,
        PromptInput::InteractiveTurn {
            text,
            images,
            system,
            settings,
        } => {
            let (parts, img_table) =
                encode_user_parts(&model.params, store, text, images, req.log_vision)?;
            let prompt = if !*session_started {
                *session_started = true;
                tokenizer.format_chat_structured(
                    settings,
                    system.as_deref(),
                    None,
                    &[ChatMessage::user_parts(parts)],
                )
            } else {
                tokenizer.format_user_turn(&parts)
            };
            (prompt, img_table)
        }
    };

    let mut sampler = build_sampler_for_request(req, tokenizer, &formatted.token_ids);

    run_prefill_and_decode(
        model,
        tokenizer,
        state,
        &mut sampler,
        prefix_cache,
        &formatted,
        &img_table,
        req.lora.as_deref(),
        &req.sampling,
        req.use_session_state,
        mem_mgr,
        request_id,
        tx,
        shutdown,
    )
}

/// Prefill all not-yet-cached prompt tokens, sync MTP KV pages, and sample the first token.
#[allow(clippy::too_many_arguments)]
fn run_prefill<'a, E: ExpertStore>(
    model: &NemoChonkModel<'a, E>,
    state: &mut ModelState,
    prefix_cache: &mut HiStatePrefixCache,
    prompt: &FormattedPrompt,
    img_emb_table: &[f32],
    lora: Option<&LoraAdapter>,
    sampling: &SamplingParams,
    mem_mgr: &Arc<MemoryManager>,
    request_id: u64,
    sampler: &mut Sampler,
    tx: &mpsc::UnboundedSender<GenerateEvent>,
    shutdown: &AtomicBool,
) -> Result<PrefillOutcome> {
    let prompt_ids = &prompt.token_ids;
    if prompt_ids.is_empty() {
        bail!("prompt produced zero tokens");
    }
    if is_cancelled(tx, shutdown) {
        return Ok(PrefillOutcome::Cancelled(make_cancelled_stats(
            prompt_ids.len(),
            0,
            0,
            0.0,
            0.0,
            0.0,
            model,
            state,
        )));
    }

    let emb_overrides = if prompt.has_images() {
        Some(EmbeddingOverrides {
            table: img_emb_table,
            rows: &prompt.img_emb_rows,
            dim: model.params.dim,
        })
    } else {
        None
    };
    // Never reuse token-ID-only prefix snapshots across image embeddings.
    let use_prefix_cache = emb_overrides.is_none();

    model.expert_store.reset_stats();

    let adapter_fp = lora.map(|l| &l.fingerprint);
    let scope_seed = prefix_cache.scoped_fingerprint(adapter_fp);
    // --- Prefill with HiState v3 BLAKE3 Paged Radix Prefix Cache ---
    let t_prefill = Instant::now();
    let had_prior_state = state.pos > 0;
    let skipped = if use_prefix_cache && state.pos == 0 {
        prefix_cache.try_restore_longest_scoped(prompt_ids, state, adapter_fp)?
    } else {
        0
    };
    preflight_state_growth(state, prompt_ids, skipped, sampling, mem_mgr, request_id)?;

    let t_prefill_eval = Instant::now();
    let _ = tx.send(GenerateEvent::Started(GenerateStartInfo {
        prompt_tokens: prompt_ids.len(),
        cached_prompt_tokens: skipped,
    }));

    let rem_prefix = &prompt_ids[skipped..prompt_ids.len() - 1];
    let last_prompt_idx = prompt_ids.len() - 1;
    let last_prompt_tok = prompt_ids[last_prompt_idx];
    let mut prefill_hidden: Vec<Vec<f32>> = Vec::new();
    let want_mtp_prefill = model.mtp.is_some();
    // Experiment 17 + 27: Decoupled balanced 4K-8K prefill chunks snapped to 1,024-token
    // boundaries when disk radix caching is active -> 2.73x fewer MoE sweeps & 4.5x fewer GDP files!
    let chunk_env = std::env::var("MIST_PREFILL_CHUNK").ok();
    let align_radix = chunk_env.is_none()
        && use_prefix_cache
        && !had_prior_state
        && prefix_cache.has_disk_cache();
    let mut chunk_max = MAX_METAL_PREFILL_CHUNK;
    if let Some(v) = chunk_env.as_deref().and_then(|v| v.parse::<usize>().ok()) {
        chunk_max = v.clamp(MIN_PREFILL_CHUNK, 16_384);
    }
    let hidden_chunk_max = if want_mtp_prefill {
        if rem_prefix.len() >= 4 {
            rem_prefix.len().min(chunk_max).saturating_add(1)
        } else {
            rem_prefix.len().saturating_add(1)
        }
    } else {
        0
    };
    let hidden_guard = if hidden_chunk_max > 0 {
        Some(memory::reserve_transient(
            hidden_chunk_max.saturating_mul(model.params.dim) as u64 * 4,
            "MTP prefill hidden buffer",
        )?)
    } else {
        None
    };
    let mut mtp_next_tok_idx = if had_prior_state && skipped == 0 {
        if want_mtp_prefill {
            memory::try_push_f32_slice(
                &mut prefill_hidden,
                &state.scratch.last_hidden_pre_norm,
                "MTP prefill hidden",
            )?;
        }
        0usize
    } else if skipped > 0 && skipped < prompt_ids.len() - 1 {
        if want_mtp_prefill {
            state.truncate_mtp_dsa(skipped - 1);
            memory::try_push_f32_slice(
                &mut prefill_hidden,
                &state.scratch.last_hidden_pre_norm,
                "MTP prefill hidden",
            )?;
        }
        skipped
    } else {
        skipped + 1
    };
    let mut mtp_synced = 0usize;

    if !rem_prefix.is_empty() {
        let pt = HiStatePrefixCache::RADIX_PAGE_TOKENS;
        let mut radix_saved_pos = (skipped / pt) * pt;
        let mut radix_prev_key = if use_prefix_cache && !had_prior_state {
            compute_radix_prev_key(&scope_seed, prompt_ids, skipped, pt)?
        } else {
            scope_seed
        };

        if rem_prefix.len() >= 4 {
            // Balanced split avoids tiny tail chunks with poor GEMM tile fill.
            let n_chunks = rem_prefix.len().div_ceil(chunk_max.max(1)).max(1);
            let bal = rem_prefix.len().div_ceil(n_chunks).max(1);
            let mut chunk_sz = if align_radix && bal >= pt {
                bal.div_ceil(pt).saturating_mul(pt).min(chunk_max)
            } else {
                bal
            };
            let mut chunk_offset = 0usize;
            while chunk_offset < rem_prefix.len() {
                if is_cancelled(tx, shutdown) {
                    return Ok(PrefillOutcome::Cancelled(make_cancelled_stats(
                        prompt_ids.len(),
                        skipped,
                        0,
                        t_prefill.elapsed().as_secs_f64(),
                        t_prefill_eval.elapsed().as_secs_f64(),
                        0.0,
                        model,
                        state,
                    )));
                }
                let chunk_start = skipped + chunk_offset;
                let take = next_prefill_chunk_len(
                    chunk_start,
                    rem_prefix.len() - chunk_offset,
                    chunk_sz,
                    align_radix,
                    pt,
                );
                let chunk = &rem_prefix[chunk_offset..chunk_offset + take];
                let chunk_end = chunk_start + take;
                let chunk_emb = emb_overrides.map(|o| o.slice(chunk_start, chunk_end));
                match model.forward_batch_tokens_with_lora(
                    chunk,
                    chunk_emb,
                    lora,
                    state,
                    false,
                    false,
                    if want_mtp_prefill {
                        Some(&mut prefill_hidden)
                    } else {
                        None
                    },
                ) {
                    Ok(_) => {}
                    Err(e) if is_retryable_batch_scratch_error(&e) && take > MIN_PREFILL_CHUNK => {
                        let new_sz = (take / 2).max(MIN_PREFILL_CHUNK);
                        if new_sz < take {
                            if std::env::var_os("MIST_MEM_LOG").is_some() {
                                eprintln!(
                                    "[mist-mem] reducing prefill chunk {take} -> {new_sz}: {e:#}"
                                );
                            }
                            chunk_sz = new_sz;
                            continue;
                        }
                        return Err(e);
                    }
                    Err(e) => return Err(e),
                }
                chunk_offset += take;

                if is_cancelled(tx, shutdown) {
                    return Ok(PrefillOutcome::Cancelled(make_cancelled_stats(
                        prompt_ids.len(),
                        skipped,
                        0,
                        t_prefill.elapsed().as_secs_f64(),
                        t_prefill_eval.elapsed().as_secs_f64(),
                        0.0,
                        model,
                        state,
                    )));
                }

                flush_mtp_prefill_hidden(
                    model,
                    prompt_ids,
                    emb_overrides,
                    &mut prefill_hidden,
                    &mut mtp_next_tok_idx,
                    &mut mtp_synced,
                    state,
                )?;

                if use_prefix_cache && !had_prior_state {
                    let is_last_radix_boundary =
                        is_final_radix_boundary(rem_prefix.len() - chunk_offset, pt);
                    maybe_save_radix_boundary(
                        prefix_cache,
                        prompt_ids,
                        &mut radix_saved_pos,
                        &mut radix_prev_key,
                        state,
                        pt,
                        is_last_radix_boundary,
                        adapter_fp,
                    );
                }
            }
        } else {
            for (offset, &tok) in rem_prefix.iter().enumerate() {
                if is_cancelled(tx, shutdown) {
                    return Ok(PrefillOutcome::Cancelled(make_cancelled_stats(
                        prompt_ids.len(),
                        skipped,
                        0,
                        t_prefill.elapsed().as_secs_f64(),
                        t_prefill_eval.elapsed().as_secs_f64(),
                        0.0,
                        model,
                        state,
                    )));
                }
                let abs_pos = skipped + offset;
                let ov = emb_overrides.and_then(|o| o.get(abs_pos));
                model.forward_token_with_lora(tok, ov, lora, state, false, None)?;
                if want_mtp_prefill {
                    memory::try_push_f32_slice(
                        &mut prefill_hidden,
                        &state.scratch.last_hidden_pre_norm,
                        "MTP prefill hidden",
                    )?;
                }
                if use_prefix_cache
                    && !had_prior_state
                    && state.pos >= pt
                    && state.pos.is_multiple_of(pt)
                    && state.pos < prompt_ids.len()
                {
                    flush_mtp_prefill_hidden(
                        model,
                        prompt_ids,
                        emb_overrides,
                        &mut prefill_hidden,
                        &mut mtp_next_tok_idx,
                        &mut mtp_synced,
                        state,
                    )?;
                    maybe_save_radix_boundary(
                        prefix_cache,
                        prompt_ids,
                        &mut radix_saved_pos,
                        &mut radix_prev_key,
                        state,
                        pt,
                        true,
                        adapter_fp,
                    );
                }
            }
        }
    }

    if is_cancelled(tx, shutdown) {
        return Ok(PrefillOutcome::Cancelled(make_cancelled_stats(
            prompt_ids.len(),
            skipped,
            0,
            t_prefill.elapsed().as_secs_f64(),
            t_prefill_eval.elapsed().as_secs_f64(),
            0.0,
            model,
            state,
        )));
    }

    if let Some(ref mtp) = model.mtp {
        let h_rem = &prefill_hidden[mtp_synced..];
        if !h_rem.is_empty() {
            let avail = prompt_ids.len().saturating_sub(mtp_next_tok_idx);
            let n = h_rem.len().min(avail);
            if n > 0 {
                let mtp_emb =
                    emb_overrides.map(|o| o.slice(mtp_next_tok_idx, mtp_next_tok_idx + n));
                mtp.prefill_batch_kv_with_emb(
                    &model.params,
                    &h_rem[..n],
                    &prompt_ids[mtp_next_tok_idx..mtp_next_tok_idx + n],
                    mtp_emb,
                    &model.tok_embeddings,
                    state,
                )?;
            }
        }
    }
    prefill_hidden.clear();
    drop(hidden_guard);

    if use_prefix_cache
        && !had_prior_state
        && prompt_ids.len() >= 16
        && state.pos == prompt_ids.len() - 1
        && skipped < prompt_ids.len() - 1
    {
        if let Err(e) =
            prefix_cache.save_prefix_scoped(&prompt_ids[..prompt_ids.len() - 1], state, adapter_fp)
        {
            // Prefix caching is an optional accelerator; never fail an otherwise healthy
            // request because disk/RAM caching was skipped under memory pressure.
            if std::env::var_os("MIST_MEM_LOG").is_some() {
                eprintln!("[mist-mem] optional prefix snapshot save skipped: {e:#}");
            }
        }
    }

    let last_ov = emb_overrides.and_then(|o| o.get(last_prompt_idx));
    let next_token = model.forward_token_and_sample_with_lora(
        last_prompt_tok,
        last_ov,
        lora,
        state,
        sampler,
        None,
    )?;
    let next_logprob = sampler.take_last_logprob();
    let prefill_secs = t_prefill.elapsed().as_secs_f64();
    let prefill_eval_secs = t_prefill_eval.elapsed().as_secs_f64();
    Ok(PrefillOutcome::Ready(PrefillReady {
        skipped,
        next_token,
        next_logprob,
        prefill_secs,
        prefill_eval_secs,
    }))
}

/// Reserve enough KV/state growth for the largest request shape before emitting `Started`.
pub(super) fn preflight_state_growth(
    state: &ModelState,
    prompt_ids: &[u32],
    skipped: usize,
    sampling: &SamplingParams,
    mem_mgr: &Arc<MemoryManager>,
    request_id: u64,
) -> Result<()> {
    // Preflight the request's maximum state/KV growth against the central budget before
    // emitting Started. `reserve` reclaims expert/prefix caches and returns a clean error
    // rather than letting long-context prefill/decode fail mid-allocation.
    let final_tokens = state
        .pos
        .saturating_add(prompt_ids.len().saturating_sub(skipped))
        .saturating_add(sampling.max_tokens)
        .saturating_add(MAX_MTP_DEPTH);
    let estimated_growth = state.estimate_growth_bytes(final_tokens);
    if estimated_growth > 0 {
        match mem_mgr.reserve(
            ClaimClass::InService,
            request_id,
            estimated_growth,
            "request KV growth",
        ) {
            Ok(preflight) => {
                // The estimate only guards capacity up-front; actual growth is charged
                // incrementally as KV/state allocates, so drop the preflight reservation to
                // avoid double-counting.
                drop(preflight);
            }
            // A host/footprint-pressure denial on the worst-case estimate must not fail an
            // otherwise healthy request: reclaimable caches were already evicted by `reserve`
            // and the incremental KV/page charges still enforce the hard budget. Only a real
            // logical central-budget denial (or critical macOS pressure) fails the request early.
            Err(err)
                if mem_mgr.has_logical_budget_for(estimated_growth)
                    && mem_mgr.snapshot().pressure_level < 2 =>
            {
                if std::env::var_os("MIST_MEM_LOG").is_some() {
                    eprintln!("[mist-mem] continuing despite soft preflight denial: {err:#}");
                }
            }
            Err(err) => return Err(err),
        }
    }

    Ok(())
}

/// Raw metrics returned by the shared production decode core (MTP-3 + Bayes-SVIP or standard).
pub(super) struct DecodeCoreOutcome {
    pub generated: usize,
    pub decode_secs: f64,
    pub eos_emitted: bool,
    pub cancelled: bool,
    pub mtp_steps: u64,
    pub mtp_drafted: u64,
    pub mtp_accepted: u64,
}

/// Bounded-memory exact suffix / N-gram drafter (`SAM`, `min_match >= 3`).
///
/// Proposes up to `MAX_MTP_DEPTH` continuation tokens at ~0 ms CPU cost when the trailing
/// 3..=12 token suffix has an exact prior match in the recent prompt+output window, falling
/// back seamlessly to GPU MTP-3 on misses. Strictly output-neutral (`L-Exact`): only invoked
/// on greedy decoding and always verified by the exact target model (`verify_draft_batch`).
pub(super) struct SamDrafter {
    enabled: bool,
    hist: Vec<u32>,
}

impl SamDrafter {
    const MAX_WINDOW: usize = 8192;
    const MIN_MATCH: usize = 3;
    const MAX_MATCH: usize = 12;

    pub(super) fn new(prompt_ids: &[u32]) -> Self {
        let enabled = std::env::var("MIST_NO_SAM")
            .map(|v| v != "1")
            .unwrap_or(true);
        let mut hist = Vec::new();
        if enabled {
            let start = prompt_ids.len().saturating_sub(Self::MAX_WINDOW);
            let slice = &prompt_ids[start..];
            hist.reserve(slice.len().min(Self::MAX_WINDOW));
            hist.extend_from_slice(slice);
        }
        Self { enabled, hist }
    }

    #[inline]
    pub(super) fn push(&mut self, token: u32) {
        if !self.enabled {
            return;
        }
        if self.hist.len() >= Self::MAX_WINDOW {
            let drop_n = Self::MAX_WINDOW / 4;
            self.hist.drain(..drop_n);
        }
        self.hist.push(token);
    }

    /// Find the most recent exact match of the longest trailing suffix (`3..=12` tokens) and
    /// return up to `max_k` continuation tokens.
    pub(super) fn draft(&self, max_k: usize) -> Vec<u32> {
        if !self.enabled || max_k == 0 {
            return Vec::new();
        }
        let n = self.hist.len();
        if n < Self::MIN_MATCH + 1 {
            return Vec::new();
        }
        let max_len = Self::MAX_MATCH.min(n - 1);
        for mlen in (Self::MIN_MATCH..=max_len).rev() {
            let needle = &self.hist[n - mlen..n];
            let mut pos = n - mlen;
            while pos > 0 {
                pos -= 1;
                if &self.hist[pos..pos + mlen] == needle {
                    let cont = pos + mlen;
                    let avail = (n - cont).min(max_k);
                    if avail > 0 {
                        return self.hist[cont..cont + avail].to_vec();
                    }
                }
            }
        }
        Vec::new()
    }
}

/// Core decode loop shared by production generation (`ignore_eos = false`) and `mist bench`
/// (`ignore_eos = true`) so benchmarks execute the exact same Metal + MTP-3 path.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_decode_core<'a, E: ExpertStore, FEmit, FCancel>(
    model: &NemoChonkModel<'a, E>,
    lora: Option<&LoraAdapter>,
    state: &mut ModelState,
    sampler: &mut Sampler,
    prompt_ids: &[u32],
    mut next_token: u32,
    mut next_logprob: Option<RawTokenLogprob>,
    max_tokens: usize,
    keep_session_eos: bool,
    ignore_eos: bool,
    mut on_token: FEmit,
    is_cancelled_fn: FCancel,
) -> Result<DecodeCoreOutcome>
where
    FEmit: FnMut(u32, Option<RawTokenLogprob>) -> (bool, bool), // returns (still_connected, stop_hit)
    FCancel: Fn() -> bool,
{
    let t_decode = Instant::now();
    let mut generated = 0usize;
    let mut eos_emitted = false;
    let mut cancelled = false;
    let mut mtp_steps = 0u64;
    let mut mtp_drafted = 0u64;
    let mut mtp_accepted = 0u64;
    let mut sam = SamDrafter::new(prompt_ids);

    let mut ema_verify_ms = [52.0f32, 74.0f32, 96.0f32, 118.0f32];
    let mut ema_draft_ms = 3.2f32;
    let mut ema_pred_conf = [0.78f32, 0.75f32, 0.72f32];
    let mut ema_obs_acc = [0.72f32, 0.65f32, 0.58f32];
    let mut seen_depth = [false; 4];
    let mut depth_obs = [0u32; 4];
    let mut steps_since_k1 = 0usize;
    let mut verify_h: Vec<Vec<f32>> = Vec::with_capacity(4);

    while generated < max_tokens {
        if is_cancelled_fn() {
            cancelled = true;
            break;
        }
        if !ignore_eos && next_token == TOK_EOS {
            eos_emitted = true;
            if keep_session_eos {
                let h_prev_for_mtp = if model.mtp.is_some() {
                    Some(memory::try_clone_slice(
                        &state.scratch.last_hidden_pre_norm,
                        "MTP EOS previous hidden",
                    )?)
                } else {
                    None
                };
                model.forward_token_with_lora(TOK_EOS, None, lora, state, false, None)?;
                if let (Some(ref mtp), Some(h_prev)) = (&model.mtp, h_prev_for_mtp) {
                    mtp.prefill_batch_kv(
                        &model.params,
                        &[h_prev],
                        &[TOK_EOS],
                        &model.tok_embeddings,
                        state,
                    )?;
                }
            }
            break;
        }

        generated += 1;
        let (ok, stop_hit) = on_token(next_token, next_logprob.take());
        if !ok {
            cancelled = true;
            break;
        }
        if stop_hit || generated >= max_tokens {
            break;
        }
        sampler.record_generated_token(next_token);
        sam.push(next_token);

        let mut mtp_kv_already_synced = false;
        if sampler.mtp_allowed() {
            if let Some(ref mtp) = model.mtp {
                let remaining = max_tokens - generated;
                let req_depth = if !seen_depth[0] {
                    0
                } else {
                    MAX_MTP_DEPTH.min(remaining)
                };

                if req_depth >= 1 {
                    let base_pos = state.pos;
                    let base_dsa_lens = state.dsa_lens();
                    let base_mtp_len = state.mtp_dsa_len();

                    let cal = [
                        (ema_obs_acc[0] / ema_pred_conf[0].max(0.1)).clamp(0.55, 1.15),
                        (ema_obs_acc[1] / ema_pred_conf[1].max(0.1)).clamp(0.50, 1.15),
                        (ema_obs_acc[2] / ema_pred_conf[2].max(0.1)).clamp(0.45, 1.15),
                    ];
                    let gate = crate::mtp::ConfidenceGate {
                        ema_verify_ms,
                        ema_draft_ms,
                        cal,
                        force_probe_depth: if steps_since_k1 >= 10 { Some(1) } else { None },
                    };

                    let t_dr = Instant::now();
                    let h_init = memory::try_clone_slice(
                        &state.scratch.last_hidden_pre_norm,
                        "MTP draft hidden snapshot",
                    )?;
                    let mut used_sam = false;
                    let (proposals, drafts_run) = if sampler.can_use_fast_greedy_argmax() {
                        let sam_toks = sam.draft(req_depth);
                        if !sam_toks.is_empty() {
                            used_sam = true;
                            let mut props = memory::try_vec_with_capacity(
                                sam_toks.len(),
                                "SAM draft proposals",
                            )?;
                            for t in sam_toks {
                                props.push(crate::sampler::DraftProposal::greedy(t));
                            }
                            (props, 0usize)
                        } else {
                            mtp.draft_chain(
                                &model.params,
                                &h_init,
                                next_token,
                                req_depth,
                                Some(&gate),
                                &model.tok_embeddings,
                                &model.output,
                                state,
                                sampler,
                            )?
                        }
                    } else {
                        mtp.draft_chain(
                            &model.params,
                            &h_init,
                            next_token,
                            req_depth,
                            Some(&gate),
                            &model.tok_embeddings,
                            &model.output,
                            state,
                            sampler,
                        )?
                    };
                    if drafts_run > 0 {
                        let ms_per_d = t_dr.elapsed().as_secs_f32() * 1000.0 / drafts_run as f32;
                        ema_draft_ms = 0.85 * ema_draft_ms + 0.15 * ms_per_d;
                    }
                    if is_cancelled_fn() {
                        cancelled = true;
                        break;
                    }

                    let draft_k = proposals.len();
                    if draft_k == 0 {
                        steps_since_k1 += 1;
                        mtp_kv_already_synced = true;
                    } else {
                        steps_since_k1 = 0;
                        let mut drafts =
                            memory::try_vec_with_capacity(draft_k, "speculative draft tokens")?;
                        for pr in &proposals {
                            drafts.push(pr.token);
                        }

                        let t_vf = Instant::now();
                        let mut verify_batch =
                            memory::try_vec_with_capacity(1 + draft_k, "speculative verify batch")?;
                        verify_batch.push(next_token);
                        verify_batch.extend_from_slice(&drafts);
                        verify_h.clear();
                        let verify_out = model.verify_draft_batch_with_lora(
                            &verify_batch,
                            lora,
                            state,
                            sampler.can_use_fast_greedy_argmax(),
                            &mut verify_h,
                        )?;
                        let step_vf = t_vf.elapsed();

                        let mut accepted = 0usize;
                        let mut correction_or_bonus = 0u32;
                        let mut correction_or_bonus_lp: Option<RawTokenLogprob> = None;
                        let mut draft_logprobs: Vec<Option<RawTokenLogprob>> =
                            Vec::with_capacity(draft_k);
                        let mut rejected = false;
                        let mut stopped_at_eos = false;
                        match verify_out {
                            VerifyOutput::GreedyTokens(ref target_toks) => {
                                for &d_tok in &drafts {
                                    if target_toks[accepted] == d_tok {
                                        draft_logprobs.push(None);
                                        accepted += 1;
                                        if !ignore_eos && d_tok == TOK_EOS {
                                            stopped_at_eos = true;
                                            break;
                                        }
                                        sampler.record_generated_token(d_tok);
                                    } else {
                                        correction_or_bonus = target_toks[accepted];
                                        rejected = true;
                                        break;
                                    }
                                }
                                if !rejected && !stopped_at_eos {
                                    correction_or_bonus = target_toks[draft_k];
                                }
                            }
                            VerifyOutput::FullLogits(ref all_logits) => {
                                for i in 0..draft_k {
                                    match sampler
                                        .verify_draft_proposal(&proposals[i], &all_logits[i])
                                    {
                                        Ok(_) => {
                                            draft_logprobs.push(sampler.take_last_logprob());
                                            accepted += 1;
                                            if !ignore_eos && drafts[i] == TOK_EOS {
                                                stopped_at_eos = true;
                                                break;
                                            }
                                            sampler.record_generated_token(drafts[i]);
                                        }
                                        Err(corr_tok) => {
                                            correction_or_bonus = corr_tok;
                                            correction_or_bonus_lp = sampler.take_last_logprob();
                                            rejected = true;
                                            break;
                                        }
                                    }
                                }
                                if !rejected && !stopped_at_eos {
                                    correction_or_bonus = sampler.sample(&all_logits[draft_k]);
                                    correction_or_bonus_lp = sampler.take_last_logprob();
                                }
                            }
                        }

                        let t_rb = Instant::now();
                        if accepted < draft_k {
                            #[cfg(target_os = "macos")]
                            {
                                let restored = state.restore_gdp_from_metal_snap(accepted);
                                debug_assert!(
                                    restored,
                                    "Metal GDP verify snapshots must be present"
                                );
                            }
                            let mut new_lens = memory::try_vec_with_capacity(
                                base_dsa_lens.len(),
                                "DSA rollback lens",
                            )?;
                            for &l in &base_dsa_lens {
                                new_lens.push(l + accepted + 1);
                            }
                            state.truncate_dsa(&new_lens);
                            state.pos = base_pos + accepted + 1;
                            state
                                .scratch
                                .last_hidden_pre_norm
                                .copy_from_slice(&verify_h[accepted]);
                        }
                        let step_rb = t_rb.elapsed();

                        let t_kv = Instant::now();
                        if used_sam {
                            state.truncate_mtp_dsa(base_mtp_len);
                            let mut sync_h = memory::try_vec_with_capacity(
                                accepted + 1,
                                "SAM MTP KV sync hidden",
                            )?;
                            let mut sync_t = memory::try_vec_with_capacity(
                                accepted + 1,
                                "SAM MTP KV sync tokens",
                            )?;
                            sync_h.push(h_init);
                            sync_t.push(next_token);
                            for j in 0..accepted {
                                sync_h.push(memory::try_clone_slice(
                                    &verify_h[j],
                                    "SAM MTP KV sync step hidden",
                                )?);
                                sync_t.push(drafts[j]);
                            }
                            mtp.prefill_batch_kv(
                                &model.params,
                                &sync_h,
                                &sync_t,
                                &model.tok_embeddings,
                                state,
                            )?;
                        } else {
                            state.truncate_mtp_dsa(base_mtp_len + 1);
                            if accepted > 0 {
                                mtp.prefill_batch_kv(
                                    &model.params,
                                    &verify_h[..accepted],
                                    &drafts[..accepted],
                                    &model.tok_embeddings,
                                    state,
                                )?;
                            }
                        }
                        let step_kv = t_kv.elapsed();

                        mtp_steps += 1;
                        mtp_drafted += draft_k as u64;
                        mtp_accepted += accepted as u64;

                        let step_verify_ms = (step_vf + step_rb + step_kv).as_secs_f32() * 1000.0;
                        depth_obs[draft_k] += 1;
                        if !seen_depth[draft_k] {
                            ema_verify_ms[draft_k] =
                                0.65 * ema_verify_ms[draft_k] + 0.35 * step_verify_ms;
                            seen_depth[draft_k] = true;
                        } else {
                            let alpha = if depth_obs[draft_k] <= 6 { 0.30 } else { 0.18 };
                            ema_verify_ms[draft_k] =
                                (1.0 - alpha) * ema_verify_ms[draft_k] + alpha * step_verify_ms;
                        }
                        if depth_obs[0] <= 3 && depth_obs[1] >= 4 {
                            ema_verify_ms[0] = ema_verify_ms[0].min(ema_verify_ms[1] / 1.38);
                        }
                        for k in 1..=MAX_MTP_DEPTH {
                            let min_k = ema_verify_ms[k - 1] * 1.05;
                            if ema_verify_ms[k] < min_k {
                                ema_verify_ms[k] = min_k;
                            }
                        }

                        if !used_sam {
                            let tested = (accepted + 1).min(draft_k).min(3);
                            for d in 0..tested {
                                let obs = if d < accepted { 1.0 } else { 0.0 };
                                ema_pred_conf[d] =
                                    0.88 * ema_pred_conf[d] + 0.12 * proposals[d].confidence;
                                ema_obs_acc[d] = 0.88 * ema_obs_acc[d] + 0.12 * obs;
                            }
                        }

                        let mut stop_now = false;
                        for (i, &acc_tok) in drafts[..accepted].iter().enumerate() {
                            if !ignore_eos && acc_tok == TOK_EOS {
                                eos_emitted = true;
                                stop_now = true;
                                break;
                            }
                            generated += 1;
                            sam.push(acc_tok);
                            let lp = draft_logprobs.get_mut(i).and_then(Option::take);
                            let (ok, stop_hit) = on_token(acc_tok, lp);
                            if !ok {
                                cancelled = true;
                                stop_now = true;
                                break;
                            }
                            if stop_hit || generated >= max_tokens {
                                stop_now = true;
                                break;
                            }
                        }
                        if stop_now {
                            break;
                        }
                        next_token = correction_or_bonus;
                        next_logprob = correction_or_bonus_lp;
                        continue;
                    }
                }
            }
        }

        let h_prev_for_mtp = if mtp_kv_already_synced {
            None
        } else if model.mtp.is_some() {
            Some(memory::try_clone_slice(
                &state.scratch.last_hidden_pre_norm,
                "MTP previous hidden",
            )?)
        } else {
            None
        };
        let t_s1 = Instant::now();
        let emitted_tok = next_token;
        next_token = model.forward_token_and_sample_with_lora(
            emitted_tok,
            None,
            lora,
            state,
            sampler,
            None,
        )?;
        next_logprob = sampler.take_last_logprob();
        let s1_ms = t_s1.elapsed().as_secs_f32() * 1000.0;
        depth_obs[0] += 1;
        if !seen_depth[0] {
            ema_verify_ms[0] = s1_ms;
            let ratios = [1.0f32, 1.43, 1.82, 2.20];
            for k in 1..=MAX_MTP_DEPTH {
                if !seen_depth[k] {
                    ema_verify_ms[k] = s1_ms * ratios[k];
                }
            }
            seen_depth[0] = true;
        } else {
            ema_verify_ms[0] = 0.85 * ema_verify_ms[0] + 0.15 * s1_ms;
        }

        if let (Some(ref mtp), Some(h_prev)) = (&model.mtp, h_prev_for_mtp) {
            mtp.prefill_batch_kv(
                &model.params,
                &[h_prev],
                &[emitted_tok],
                &model.tok_embeddings,
                state,
            )?;
        }
    }

    Ok(DecodeCoreOutcome {
        generated,
        decode_secs: t_decode.elapsed().as_secs_f64(),
        eos_emitted,
        cancelled,
        mtp_steps,
        mtp_drafted,
        mtp_accepted,
    })
}

/// Decode up to `sampling.max_tokens`, using MTP-3 speculative steps when available.
#[allow(clippy::too_many_arguments)]
fn run_decode<'a, E: ExpertStore>(
    model: &NemoChonkModel<'a, E>,
    tokenizer: &TekkenTokenizer,
    lora: Option<&LoraAdapter>,
    state: &mut ModelState,
    sampler: &mut Sampler,
    prompt_ids: &[u32],
    skipped: usize,
    next_token: u32,
    next_logprob: Option<RawTokenLogprob>,
    prefill_secs: f64,
    prefill_eval_secs: f64,
    sampling: &SamplingParams,
    keep_session_eos: bool,
    tx: &mpsc::UnboundedSender<GenerateEvent>,
    shutdown: &AtomicBool,
) -> Result<GenerateStats> {
    let mut parser = TokenOutputParser::new(sampling.stop.clone());
    let outcome = run_decode_core(
        model,
        lora,
        state,
        sampler,
        prompt_ids,
        next_token,
        next_logprob,
        sampling.max_tokens,
        keep_session_eos,
        false,
        |tok, lp| {
            for delta in parser.push_token_with_logprob(tokenizer, tok, lp.as_ref()) {
                if tx.send(GenerateEvent::Delta(delta)).is_err() {
                    return (false, false);
                }
            }
            (true, parser.stop_hit())
        },
        || is_cancelled(tx, shutdown),
    )?;
    let mut cancelled = outcome.cancelled;

    if !cancelled {
        for delta in parser.finish() {
            if tx.send(GenerateEvent::Delta(delta)).is_err() {
                cancelled = true;
                break;
            }
        }
    }

    // Keep interactive session aligned on EOS when hitting max_tokens or stop sequence.
    if keep_session_eos && !outcome.eos_emitted && !cancelled {
        let h_before_eos = if model.mtp.is_some() {
            Some(memory::try_clone_slice(
                &state.scratch.last_hidden_pre_norm,
                "MTP EOS hidden",
            )?)
        } else {
            None
        };
        model.forward_token_with_lora(TOK_EOS, None, lora, state, false, None)?;
        if let (Some(ref mtp), Some(h_prev)) = (&model.mtp, h_before_eos) {
            mtp.prefill_batch_kv(
                &model.params,
                &[h_prev],
                &[TOK_EOS],
                &model.tok_embeddings,
                state,
            )?;
        }
    }

    let finish_reason = if cancelled {
        FinishReason::Cancelled
    } else if parser.has_tool_calls() {
        FinishReason::ToolCalls
    } else if outcome.eos_emitted || parser.stop_hit() {
        FinishReason::Stop
    } else {
        FinishReason::Length
    };

    let es = model.expert_store.stats();
    let expert_hit_pct = if es.fetches > 0 {
        100.0 * es.cache_hits as f64 / es.fetches as f64
    } else {
        100.0
    };

    Ok(GenerateStats {
        prompt_tokens: prompt_ids.len(),
        cached_prompt_tokens: skipped,
        completion_tokens: outcome.generated,
        finish_reason,
        stop_sequence: parser.stop_sequence().map(|s| s.to_string()),
        prefill_secs,
        prefill_eval_secs,
        decode_secs: outcome.decode_secs,
        mtp_steps: outcome.mtp_steps,
        mtp_drafted: outcome.mtp_drafted,
        mtp_accepted: outcome.mtp_accepted,
        expert_hit_pct,
        ssd_read_bytes: es.bytes_ssd_read,
        ssd_write_bytes: 0,
        state_bytes: state.state_memory_bytes(),
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_cancelled_stats<E: ExpertStore>(
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    completion_tokens: usize,
    prefill_secs: f64,
    prefill_eval_secs: f64,
    decode_secs: f64,
    model: &NemoChonkModel<'_, E>,
    state: &ModelState,
) -> GenerateStats {
    let es = model.expert_store.stats();
    let expert_hit_pct = if es.fetches > 0 {
        100.0 * es.cache_hits as f64 / es.fetches as f64
    } else {
        100.0
    };
    GenerateStats {
        prompt_tokens,
        cached_prompt_tokens,
        completion_tokens,
        finish_reason: FinishReason::Cancelled,
        stop_sequence: None,
        prefill_secs,
        prefill_eval_secs,
        decode_secs,
        mtp_steps: 0,
        mtp_drafted: 0,
        mtp_accepted: 0,
        expert_hit_pct,
        ssd_read_bytes: es.bytes_ssd_read,
        ssd_write_bytes: state.kv_spill_write_bytes(),
        state_bytes: state.state_memory_bytes(),
    }
}

/// Runs prefill followed by decode for a single generation request.
#[allow(clippy::too_many_arguments)]
fn run_prefill_and_decode<'a, E: ExpertStore>(
    model: &NemoChonkModel<'a, E>,
    tokenizer: &TekkenTokenizer,
    state: &mut ModelState,
    sampler: &mut Sampler,
    prefix_cache: &mut HiStatePrefixCache,
    prompt: &FormattedPrompt,
    img_emb_table: &[f32],
    lora: Option<&LoraAdapter>,
    sampling: &SamplingParams,
    keep_session_eos: bool,
    mem_mgr: &Arc<MemoryManager>,
    request_id: u64,
    tx: &mpsc::UnboundedSender<GenerateEvent>,
    shutdown: &AtomicBool,
) -> Result<GenerateStats> {
    let prefix_writes_start = prefix_cache.disk_writes_session_bytes();
    let kv_spill_writes_start = state.kv_spill_write_bytes();
    let mut stats = match run_prefill(
        model,
        state,
        prefix_cache,
        prompt,
        img_emb_table,
        lora,
        sampling,
        mem_mgr,
        request_id,
        sampler,
        tx,
        shutdown,
    )? {
        PrefillOutcome::Cancelled(stats) => stats,
        PrefillOutcome::Ready(p) => run_decode(
            model,
            tokenizer,
            lora,
            state,
            sampler,
            &prompt.token_ids,
            p.skipped,
            p.next_token,
            p.next_logprob,
            p.prefill_secs,
            p.prefill_eval_secs,
            sampling,
            keep_session_eos,
            tx,
            shutdown,
        )?,
    };
    let prefix_delta = prefix_cache
        .disk_writes_session_bytes()
        .saturating_sub(prefix_writes_start);
    let spill_delta = state
        .kv_spill_write_bytes()
        .saturating_sub(kv_spill_writes_start);
    stats.ssd_write_bytes = prefix_delta.saturating_add(spill_delta);
    Ok(stats)
}

#[cfg(test)]
mod sam_tests {
    use super::SamDrafter;

    #[test]
    fn sam_drafter_requires_min_match_3_and_picks_most_recent() {
        let mut sam = SamDrafter {
            enabled: true,
            hist: vec![10, 20, 30, 40, 50, 99, 10, 20, 30, 60, 70, 80, 10, 20],
        };
        // Only a 2-token suffix match [10, 20] -> must return empty (min_match = 3)!
        assert!(sam.draft(3).is_empty());
        // Push 30 -> trailing [10, 20, 30] matches most recent occurrence -> [60, 70, 80]!
        sam.push(30);
        assert_eq!(sam.draft(3), vec![60, 70, 80]);
        assert_eq!(sam.draft(2), vec![60, 70]);
    }
}
