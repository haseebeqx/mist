//! Iteration-level continuous batching scheduler for concurrent sessions.
//!
//! Locks in the empirically proven Sprint 8 architecture (Experiments 44–49):
//! - **`B == 1` fast path:** Zero-regression single-session execution with native MTP-3 + Bayes-SVIP,
//!   checking `cmd_rx.try_recv()` between steps so a 2nd arriving request joins immediately.
//! - **`B >= 2` continuous batched decode:** Unified Metal GPU step (`forward_decode_batch_and_sample`)
//!   with shared BF16 trunk GEMMs, concurrent GDP mixers, unified pre-mixer MoE routing + overlapped
//!   NVMe prefetch, and mixed greedy/stochastic sampling (MTP OFF at `B >= 2`).
//! - **Chunked interleaved prefill:** `1,024`-token radix-aligned chunks interleaved with active
//!   decode steps so incoming prefills never freeze streaming peers while preserving Sprint 7's
//!   prefill speed and `HiState v3` radix caching.
//! - **Single-flight shared-prefix coalescing:** Holds queued followers sharing a `>= 1,024`-token
//!   prefix while a leader is prefilling so followers hydrate from `HiState v3` RAM in `~14 ms`.
//! - **Strict `MemoryManager` admission control:** Checks live macOS memory pressure (`pressure == 0`)
//!   and reserves upfront slot + KV growth before allocating secondary slots, divides the global
//!   KV RAM cap across active sessions, and drops secondary slots + batch scratch immediately when
//!   idle so concurrent sessions never trigger macOS out-of-memory warnings.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use tokio::sync::mpsc;

use crate::lora::LoraAdapter;
use crate::memory::{self, ClaimClass, MemoryManager, ReservationGuard, TransientGuard};
use crate::model::{EmbeddingOverrides, NemoChonkModel, VerifyOutput};
use crate::output::TokenOutputParser;
use crate::prompt::{build_chat_prompt, build_completion_prompt, RawPart};
use crate::sampler::{RawTokenLogprob, Sampler};
use crate::state::{HiStatePrefixCache, MetalBatchDecodeScratch, ModelState};
use crate::tokenizer::{
    ChatMessage, ContentPart, FormattedPrompt, TekkenTokenizer, TOK_BOS, TOK_EOS,
};
use crate::weights::{ExpertStore, WeightSource};

use super::generate::{
    build_sampler_for_request, compute_radix_prev_key, flush_mtp_prefill_hidden, is_cancelled,
    is_final_radix_boundary, make_cancelled_stats, maybe_save_radix_boundary,
    next_prefill_chunk_len, preflight_state_growth,
};
use super::{
    is_retryable_batch_scratch_error, FinishReason, GenerateEvent, GenerateRequest,
    GenerateStartInfo, GenerateStats, PromptInput, MAX_METAL_PREFILL_CHUNK, MAX_MTP_DEPTH,
    MIN_PREFILL_CHUNK,
};

/// Default prefill chunk size when decoding peers are concurrently active (matches `HiState v3`
/// `1,024`-token radix page boundary; empirically fastest in Sprint 8 Exp 47).
const CONCURRENT_PREFILL_CHUNK: usize = 1024;
/// Number of batched decode steps interleaved after each concurrent prefill chunk.
const DECODE_STEPS_PER_PREFILL_CHUNK: usize = 2;
/// Default maximum concurrent sessions eligible for batched speculative decoding (`mtp_batch`).
/// Capped at `2` so `T_total = 2 * (1 + 1) = 4` stays inside a single 4-token `bf16_gemm_batch_k`
/// / `flash_sampling_lm_k` tile (`grid.y == 1`) without doubling BF16 trunk DRAM reads.
const DEFAULT_BATCH_MTP_MAX_SESSIONS: usize = 2;

/// Queued stateless request waiting for an active session slot (or single-flight prefix leader).
pub(super) struct PendingRequest {
    pub(super) req: GenerateRequest,
    pub(super) tx: mpsc::UnboundedSender<GenerateEvent>,
    /// Pre-computed `BLAKE3` hash of the first `1,024` prompt tokens for single-flight coalescing
    /// (populated for text-only requests without touching the vision tower).
    first_page_key: Option<[u8; 32]>,
    /// Pre-formatted prompt for text-only requests (avoids tokenizing twice).
    preformatted: Option<FormattedPrompt>,
}

impl PendingRequest {
    pub(super) fn new(
        req: GenerateRequest,
        tx: mpsc::UnboundedSender<GenerateEvent>,
        tokenizer: &TekkenTokenizer,
    ) -> Self {
        let adapter_fp = req
            .lora
            .as_ref()
            .map(|l| l.fingerprint)
            .unwrap_or([0u8; 32]);
        let (preformatted, first_page_key) =
            preformat_text_only(&req.input, tokenizer, &adapter_fp);
        Self {
            req,
            tx,
            first_page_key,
            preformatted,
        }
    }
}

fn input_has_images(input: &PromptInput) -> bool {
    match input {
        PromptInput::Chat { messages, .. } => messages
            .iter()
            .any(|m| m.parts.iter().any(|p| matches!(p, RawPart::ImageSource(_)))),
        PromptInput::Completion { images, .. } | PromptInput::InteractiveTurn { images, .. } => {
            !images.is_empty()
        }
    }
}

fn preformat_text_only(
    input: &PromptInput,
    tokenizer: &TekkenTokenizer,
    adapter_seed: &[u8; 32],
) -> (Option<FormattedPrompt>, Option<[u8; 32]>) {
    if input_has_images(input) {
        return (None, None);
    }
    let formatted = match input {
        PromptInput::Chat {
            messages,
            system,
            tools_json,
            settings,
        } => {
            let mut chat_msgs = Vec::with_capacity(messages.len());
            for m in messages {
                let mut parts = Vec::with_capacity(m.parts.len());
                for p in &m.parts {
                    if let RawPart::Text(t) = p {
                        parts.push(ContentPart::Text(t.clone()));
                    }
                }
                chat_msgs.push(ChatMessage {
                    role: m.role,
                    parts,
                    reasoning: m.reasoning.clone(),
                    tool_calls: m.tool_calls.clone(),
                    tool_call_id: m.tool_call_id.clone(),
                });
            }
            tokenizer.format_chat_structured(
                settings,
                system.as_deref(),
                tools_json.as_deref(),
                &chat_msgs,
            )
        }
        PromptInput::Completion { prompt, suffix, .. } => match suffix.as_deref() {
            Some(suf) => tokenizer.format_fim(prompt, suf),
            None => {
                let mut ids = vec![TOK_BOS];
                ids.extend(tokenizer.encode_ordinary(prompt));
                FormattedPrompt::text_only(ids)
            }
        },
        PromptInput::InteractiveTurn { .. } => return (None, None),
    };
    let pt = HiStatePrefixCache::RADIX_PAGE_TOKENS;
    let key = if formatted.token_ids.len() > pt {
        HiStatePrefixCache::chain_page_key(adapter_seed, &formatted.token_ids[..pt]).ok()
    } else {
        None
    };
    (Some(formatted), key)
}

/// Per-session adaptive Bayes-SVIP state used ONLY when a session executes on the `B == 1` MTP-3 path.
struct MtpAdaptiveState {
    ema_verify_ms: [f32; 4],
    ema_draft_ms: f32,
    ema_pred_conf: [f32; 3],
    ema_obs_acc: [f32; 3],
    seen_depth: [bool; 4],
    depth_obs: [u32; 4],
    steps_since_k1: usize,
    verify_h: Vec<Vec<f32>>,
    sam: super::generate::SamDrafter,
    /// True only while this session's `mtp_dsa` KV cache is strictly synchronized with `state.pos`.
    synced: bool,
    steps: u64,
    drafted: u64,
    accepted: u64,
}

impl MtpAdaptiveState {
    fn new(synced: bool, prompt_ids: &[u32]) -> Self {
        Self {
            ema_verify_ms: [52.0, 74.0, 96.0, 118.0],
            ema_draft_ms: 3.2,
            ema_pred_conf: [0.78, 0.75, 0.72],
            ema_obs_acc: [0.72, 0.65, 0.58],
            seen_depth: [false; 4],
            depth_obs: [0; 4],
            steps_since_k1: 0,
            verify_h: Vec::with_capacity(4),
            sam: super::generate::SamDrafter::new(prompt_ids),
            synced,
            steps: 0,
            drafted: 0,
            accepted: 0,
        }
    }
}

struct PrefillProgress {
    formatted: FormattedPrompt,
    img_table: Vec<f32>,
    skipped: usize,
    use_prefix_cache: bool,
    align_radix: bool,
    chunk_sz: usize,
    chunk_offset: usize,
    radix_saved_pos: usize,
    radix_prev_key: [u8; 32],
    prefill_hidden: Vec<Vec<f32>>,
    mtp_next_tok_idx: usize,
    mtp_synced_idx: usize,
    _hidden_guard: Option<TransientGuard>,
    t_prefill: Instant,
    t_prefill_eval: Instant,
}

struct DecodeProgress {
    prompt_len: usize,
    skipped: usize,
    prefill_secs: f64,
    prefill_eval_secs: f64,
    t_decode: Instant,
    next_token: u32,
    next_logprob: Option<RawTokenLogprob>,
    generated: usize,
    eos_emitted: bool,
    parser: TokenOutputParser,
}

enum SessionPhase {
    Prefilling(Box<PrefillProgress>),
    Decoding(Box<DecodeProgress>),
}

struct ActiveSession {
    #[allow(dead_code)]
    request_id: u64,
    is_primary: bool,
    first_page_key: Option<[u8; 32]>,
    req: GenerateRequest,
    tx: mpsc::UnboundedSender<GenerateEvent>,
    state: ModelState,
    sampler: Sampler,
    mtp: MtpAdaptiveState,
    phase: SessionPhase,
    _claim: ReservationGuard,
    ssd_bytes_start: u64,
    prefix_write_bytes: u64,
    fetches_start: u64,
    hits_start: u64,
}

/// Coordinates continuous batching, chunked prefill interleaving, single-flight prefix sharing,
/// and `MemoryManager`-gated admission across concurrent production sessions.
pub(super) struct ConcurrentScheduler {
    max_sessions: usize,
    batch_mtp_max_sessions: usize,
    batch_mtp_max_depth: usize,
    concurrent_prefill_chunk: usize,
    primary_state: Option<ModelState>,
    batch_scratch: Option<MetalBatchDecodeScratch>,
    pending: VecDeque<PendingRequest>,
    active: Vec<ActiveSession>,
    next_request_id: u64,
    decode_budget_remaining: usize,
    active_counter: Arc<AtomicUsize>,
    queued_counter: Arc<AtomicUsize>,
}

impl ConcurrentScheduler {
    pub(super) fn new(
        primary_state: ModelState,
        max_sessions: usize,
        active_counter: Arc<AtomicUsize>,
        queued_counter: Arc<AtomicUsize>,
    ) -> Self {
        let concurrent_prefill_chunk = std::env::var("MIST_CONCURRENT_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(256, 4096))
            .unwrap_or(CONCURRENT_PREFILL_CHUNK);
        let batch_mtp_disabled = std::env::var("MIST_NO_BATCH_MTP")
            .map(|v| v == "1")
            .unwrap_or(false);
        let batch_mtp_max_sessions = if batch_mtp_disabled {
            0
        } else {
            std::env::var("MIST_BATCH_MTP_MAX_SESSIONS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|v| v.clamp(0, 8))
                .unwrap_or(DEFAULT_BATCH_MTP_MAX_SESSIONS)
                .min(max_sessions.max(1))
        };
        let batch_mtp_max_depth = std::env::var("MIST_BATCH_MTP_MAX_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|v| v.clamp(1, MAX_MTP_DEPTH))
            .unwrap_or(1);
        Self {
            max_sessions: max_sessions.max(1),
            batch_mtp_max_sessions,
            batch_mtp_max_depth,
            concurrent_prefill_chunk,
            primary_state: Some(primary_state),
            batch_scratch: None,
            pending: VecDeque::new(),
            active: Vec::new(),
            next_request_id: 1,
            decode_budget_remaining: 0,
            active_counter,
            queued_counter,
        }
    }

    pub(super) fn is_idle(&self) -> bool {
        self.active.is_empty() && self.pending.is_empty()
    }

    pub(super) fn has_active_or_pending(&self) -> bool {
        !self.is_idle()
    }

    pub(super) fn take_primary_state(&mut self) -> Option<ModelState> {
        self.primary_state.take()
    }

    pub(super) fn restore_primary_state(&mut self, state: ModelState) {
        self.primary_state = Some(state);
    }

    pub(super) fn alloc_request_id(&mut self) -> u64 {
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        id
    }

    pub(super) fn enqueue(
        &mut self,
        req: GenerateRequest,
        tx: mpsc::UnboundedSender<GenerateEvent>,
        tokenizer: &TekkenTokenizer,
    ) {
        if tx.is_closed() {
            return;
        }
        self.pending
            .push_back(PendingRequest::new(req, tx, tokenizer));
        self.sync_counters();
    }

    fn sync_counters(&self) {
        self.active_counter
            .store(self.active.len(), Ordering::Relaxed);
        self.queued_counter
            .store(self.pending.len(), Ordering::Relaxed);
    }

    /// Release optional batch-decode scratch when idle or under macOS memory pressure.
    pub(super) fn release_idle_scratch(&mut self) {
        if self.batch_scratch.is_some() {
            self.batch_scratch = None;
            MemoryManager::release_free_pages();
        }
    }

    /// Drop disconnected clients from both `pending` and `active`, immediately reclaiming their
    /// `ModelState` slabs and `MemoryManager` claims.
    pub(super) fn prune_cancelled<E: ExpertStore>(
        &mut self,
        model: &NemoChonkModel<'_, E>,
        shutdown: &AtomicBool,
    ) {
        self.pending.retain(|p| !is_cancelled(&p.tx, shutdown));

        let mut retired_any = false;
        let mut i = 0;
        while i < self.active.len() {
            if is_cancelled(&self.active[i].tx, shutdown) {
                let sess = self.active.remove(i);
                self.retire_session_state(sess, model, None);
                retired_any = true;
            } else {
                i += 1;
            }
        }
        if retired_any {
            self.rebalance_kv_caps();
            if self.active.len() <= 1 && self.pending.is_empty() {
                self.release_idle_scratch();
            }
        }
        self.sync_counters();
    }

    fn retire_session_state<E: ExpertStore>(
        &mut self,
        mut sess: ActiveSession,
        _model: &NemoChonkModel<'_, E>,
        final_event: Option<GenerateEvent>,
    ) {
        if let Some(ev) = final_event {
            let _ = sess.tx.send(ev);
        }
        if sess.is_primary {
            sess.state.reset();
            self.primary_state = Some(sess.state);
        } else {
            drop(sess.state);
            MemoryManager::release_free_pages();
        }
        drop(sess._claim);
    }

    fn rebalance_kv_caps(&mut self) {
        let divisor = self.active.len().max(1);
        for s in &mut self.active {
            s.state.set_kv_ram_budget_divisor(divisor);
        }
        if let Some(ref mut ps) = self.primary_state {
            ps.set_kv_ram_budget_divisor(1);
        }
    }

    fn has_prefilling_prefix_leader(&self, key: [u8; 32]) -> bool {
        let pt = HiStatePrefixCache::RADIX_PAGE_TOKENS;
        self.active.iter().any(|s| {
            if s.first_page_key != Some(key) {
                return false;
            }
            match &s.phase {
                SessionPhase::Prefilling(pf) => {
                    let max_radix = (pf.formatted.token_ids.len().saturating_sub(1) / pt) * pt;
                    pf.radix_saved_pos < max_radix
                }
                SessionPhase::Decoding(_) => false,
            }
        })
    }

    /// Admit as many queued requests as fit within `max_sessions`, single-flight prefix rules,
    /// and strict `MemoryManager` + macOS memory-pressure guards.
    #[allow(clippy::too_many_arguments)]
    fn try_admit_pending<E: ExpertStore>(
        &mut self,
        model: &NemoChonkModel<'_, E>,
        store: &WeightSource,
        tokenizer: &TekkenTokenizer,
        prefix_cache: &mut HiStatePrefixCache,
        mem_mgr: &Arc<MemoryManager>,
        shutdown: &AtomicBool,
    ) {
        if self.pending.is_empty() || self.active.len() >= self.max_sessions {
            return;
        }

        mem_mgr.enforce_pressure();
        let snap = mem_mgr.snapshot();
        // Hard macOS memory-pressure safety gate: under WARN/CRITICAL pressure, refuse to grow
        // concurrency beyond B=1 (wait cleanly in queue instead of risking macOS OOM popup!).
        if !self.active.is_empty() && snap.pressure_level >= 1 {
            self.release_idle_scratch();
            return;
        }

        let mut scan_idx = 0usize;
        while scan_idx < self.pending.len() && self.active.len() < self.max_sessions {
            if is_cancelled(&self.pending[scan_idx].tx, shutdown) {
                self.pending.remove(scan_idx);
                continue;
            }

            // Single-flight shared-prefix coalescing (Exp 48): if an active leader is currently
            // prefilling the same 1,024-token prefix, let it finish & populate HiState v3 first!
            if let Some(fpk) = self.pending[scan_idx].first_page_key {
                if self.has_prefilling_prefix_leader(fpk) {
                    scan_idx += 1;
                    continue;
                }
            }

            let is_concurrent_add = !self.active.is_empty();
            if is_concurrent_add {
                let pressure_now = mem_mgr.snapshot().pressure_level;
                if pressure_now >= 1 {
                    break;
                }
            }

            // Check upfront memory headroom BEFORE popping or allocating a secondary slot!
            let request_id = self.alloc_request_id();
            if is_concurrent_add {
                let slot_est = ModelState::estimated_concurrent_slot_bytes(
                    &model.params,
                    model.n_gdp,
                    model.n_dsa,
                );
                let scratch_est = if self.batch_scratch.is_none() {
                    // Conservative upper bound for lazy MetalBatchDecodeScratch (max_batch <= 16).
                    48 * 1024 * 1024
                } else {
                    0
                };
                let prompt_est_toks = self.pending[scan_idx]
                    .preformatted
                    .as_ref()
                    .map(|f| f.token_ids.len())
                    .unwrap_or(512);
                let kv_per_tok = (model.n_dsa as u64)
                    * ((2 * model.params.head_dim * 4) + model.params.dsa.head_dim * 4) as u64;
                // Cap upfront KV growth reserve at 16K tokens (longer contexts spill via Tier-2 NVMe).
                let kv_est = (prompt_est_toks.min(16_384) as u64).saturating_mul(kv_per_tok);
                let total_est = slot_est.saturating_add(scratch_est).saturating_add(kv_est);

                match mem_mgr.reserve(
                    ClaimClass::InService,
                    request_id,
                    total_est,
                    "concurrent session admission",
                ) {
                    Ok(guard) => drop(guard),
                    Err(_) => {
                        // Not enough RAM for an additional concurrent slot right now: leave queued!
                        if std::env::var_os("MIST_MEM_LOG").is_some() {
                            eprintln!(
                                "[mist-sched] deferring concurrent admission (active={}, pending={}, need={} MiB)",
                                self.active.len(),
                                self.pending.len(),
                                total_est / (1024 * 1024)
                            );
                        }
                        break;
                    }
                }
            }

            let pending_req = self.pending.remove(scan_idx).unwrap();
            let claim = match mem_mgr.mark_claim(ClaimClass::InService, request_id) {
                Ok(c) => c,
                Err(err) => {
                    if is_concurrent_add {
                        // Put back in queue if transient pressure spiked between reserve & claim
                        self.pending.insert(scan_idx, pending_req);
                        break;
                    }
                    let _ = pending_req.tx.send(GenerateEvent::Error(format!(
                        "memory reservation denied: {err:#}"
                    )));
                    continue;
                }
            };

            // Acquire primary slot (reused, zero alloc) or allocate a lean concurrent slot.
            let (is_primary, mut state) = if let Some(mut ps) = self.primary_state.take() {
                ps.reset();
                (true, ps)
            } else {
                let target_active = self.active.len() + 1;
                match model.new_concurrent_state(target_active) {
                    Ok(s) => (false, s),
                    Err(err) => {
                        drop(claim);
                        if is_concurrent_add {
                            self.pending.insert(scan_idx, pending_req);
                            break;
                        }
                        let _ = pending_req.tx.send(GenerateEvent::Error(format!(
                            "failed to allocate session state: {err:#}"
                        )));
                        continue;
                    }
                }
            };

            let total_known_sessions = self.active.len() + 1 + self.pending.len();
            let want_mtp = model.mtp.is_some()
                && (is_primary
                    || (self.batch_mtp_max_sessions >= 2
                        && total_known_sessions <= self.batch_mtp_max_sessions
                        && mem_mgr.snapshot().pressure_level == 0));

            let init_res = self.init_active_session(
                request_id,
                is_primary,
                want_mtp,
                pending_req,
                &mut state,
                model,
                store,
                tokenizer,
                prefix_cache,
                mem_mgr,
                shutdown,
            );

            match init_res {
                Ok(Some((
                    req,
                    tx,
                    first_page_key,
                    sampler,
                    mtp,
                    phase,
                    ssd_start,
                    fetches_start,
                    hits_start,
                ))) => {
                    self.active.push(ActiveSession {
                        request_id,
                        is_primary,
                        first_page_key,
                        req,
                        tx,
                        state,
                        sampler,
                        mtp,
                        phase,
                        _claim: claim,
                        ssd_bytes_start: ssd_start,
                        prefix_write_bytes: 0,
                        fetches_start,
                        hits_start,
                    });
                    self.rebalance_kv_caps();
                    mem_mgr.maybe_log("session-admitted");
                }
                Ok(None) => {
                    // Cancelled during prompt formatting / prefill setup
                    if is_primary {
                        state.reset();
                        self.primary_state = Some(state);
                    } else {
                        drop(state);
                    }
                    drop(claim);
                }
                Err((tx, err)) => {
                    let _ = tx.send(GenerateEvent::Error(format!("{err:#}")));
                    if is_primary {
                        state.reset();
                        self.primary_state = Some(state);
                    } else {
                        drop(state);
                    }
                    drop(claim);
                }
            }
        }
        self.sync_counters();
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn init_active_session<E: ExpertStore>(
        &self,
        request_id: u64,
        _is_primary: bool,
        want_mtp: bool,
        pending: PendingRequest,
        state: &mut ModelState,
        model: &NemoChonkModel<'_, E>,
        store: &WeightSource,
        tokenizer: &TekkenTokenizer,
        prefix_cache: &mut HiStatePrefixCache,
        mem_mgr: &Arc<MemoryManager>,
        shutdown: &AtomicBool,
    ) -> std::result::Result<
        Option<(
            GenerateRequest,
            mpsc::UnboundedSender<GenerateEvent>,
            Option<[u8; 32]>,
            Sampler,
            MtpAdaptiveState,
            SessionPhase,
            u64,
            u64,
            u64,
        )>,
        (mpsc::UnboundedSender<GenerateEvent>, anyhow::Error),
    > {
        let PendingRequest {
            req,
            tx,
            first_page_key,
            preformatted,
        } = pending;
        if is_cancelled(&tx, shutdown) {
            return Ok(None);
        }

        let (formatted, img_table) = if let Some(pf) = preformatted {
            (pf, Vec::new())
        } else {
            let built = match &req.input {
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
                ),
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
                ),
                PromptInput::InteractiveTurn { .. } => Err(anyhow::anyhow!(
                    "interactive turn must run via primary session path"
                )),
            };
            match built {
                Ok(v) => v,
                Err(e) => return Err((tx, e)),
            }
        };

        if formatted.token_ids.is_empty() {
            return Err((tx, anyhow::anyhow!("prompt produced zero tokens")));
        }

        let sampler = build_sampler_for_request(&req, tokenizer, &formatted.token_ids);

        let adapter_fp = req.lora.as_ref().map(|l| &l.fingerprint);
        let scope_seed = prefix_cache.scoped_fingerprint(adapter_fp);
        let use_prefix_cache = !formatted.has_images();
        let es_start = model.expert_store.stats();
        let t_prefill = Instant::now();
        let skipped = if use_prefix_cache && state.pos == 0 {
            match prefix_cache.try_restore_longest_scoped(&formatted.token_ids, state, adapter_fp) {
                Ok(s) => s,
                Err(e) => return Err((tx, e)),
            }
        } else {
            0
        };

        if let Err(e) = preflight_state_growth(
            state,
            &formatted.token_ids,
            skipped,
            &req.sampling,
            mem_mgr,
            request_id,
        ) {
            return Err((tx, e));
        }

        let t_prefill_eval = Instant::now();
        if tx
            .send(GenerateEvent::Started(GenerateStartInfo {
                prompt_tokens: formatted.token_ids.len(),
                cached_prompt_tokens: skipped,
            }))
            .is_err()
        {
            return Ok(None);
        }

        let rem_prefix_len = formatted.token_ids.len().saturating_sub(1 + skipped);
        let chunk_env = std::env::var("MIST_PREFILL_CHUNK").ok();
        let align_radix = chunk_env.is_none()
            && use_prefix_cache
            && (prefix_cache.has_disk_cache()
                || (self.max_sessions > 1
                    && state.metal.is_some()
                    && std::env::var("MIST_NO_COW_KV").as_deref() != Ok("1")));
        let mut chunk_max = MAX_METAL_PREFILL_CHUNK;
        if let Some(v) = chunk_env.as_deref().and_then(|v| v.parse::<usize>().ok()) {
            chunk_max = v.clamp(MIN_PREFILL_CHUNK, 16_384);
        }

        let pt = HiStatePrefixCache::RADIX_PAGE_TOKENS;
        let radix_saved_pos = (skipped / pt) * pt;
        let radix_prev_key = if use_prefix_cache {
            match compute_radix_prev_key(&scope_seed, &formatted.token_ids, skipped, pt) {
                Ok(k) => k,
                Err(e) => return Err((tx, e)),
            }
        } else {
            scope_seed
        };

        let hidden_chunk_max = if want_mtp {
            rem_prefix_len.min(chunk_max).saturating_add(1)
        } else {
            0
        };
        let hidden_guard = if hidden_chunk_max > 0 {
            match memory::reserve_transient(
                hidden_chunk_max.saturating_mul(model.params.dim) as u64 * 4,
                "MTP prefill hidden buffer",
            ) {
                Ok(g) => Some(g),
                Err(e) => return Err((tx, e)),
            }
        } else {
            None
        };

        let mut prefill_hidden = Vec::new();
        let mtp_next_tok_idx = if skipped > 0 && skipped < formatted.token_ids.len() - 1 {
            if want_mtp {
                state.truncate_mtp_dsa(skipped - 1);
                if let Err(e) = memory::try_push_f32_slice(
                    &mut prefill_hidden,
                    &state.scratch.last_hidden_pre_norm,
                    "MTP prefill hidden",
                ) {
                    return Err((tx, e));
                }
            }
            skipped
        } else {
            skipped + 1
        };

        let chunk_sz = if rem_prefix_len >= 4 {
            let n_chunks = rem_prefix_len.div_ceil(chunk_max.max(1)).max(1);
            let bal = rem_prefix_len.div_ceil(n_chunks).max(1);
            if align_radix && bal >= pt {
                bal.div_ceil(pt).saturating_mul(pt).min(chunk_max)
            } else {
                bal
            }
        } else {
            chunk_max
        };

        let fpk = first_page_key.or_else(|| {
            if formatted.token_ids.len() > pt {
                let seed = req
                    .lora
                    .as_ref()
                    .map(|l| l.fingerprint)
                    .unwrap_or([0u8; 32]);
                HiStatePrefixCache::chain_page_key(&seed, &formatted.token_ids[..pt]).ok()
            } else {
                None
            }
        });

        let mtp_state = MtpAdaptiveState::new(want_mtp, &formatted.token_ids);
        Ok(Some((
            req,
            tx,
            fpk,
            sampler,
            mtp_state,
            SessionPhase::Prefilling(Box::new(PrefillProgress {
                formatted,
                img_table,
                skipped,
                use_prefix_cache,
                align_radix,
                chunk_sz,
                chunk_offset: 0,
                radix_saved_pos,
                radix_prev_key,
                prefill_hidden,
                mtp_next_tok_idx,
                mtp_synced_idx: 0,
                _hidden_guard: hidden_guard,
                t_prefill,
                t_prefill_eval,
            })),
            es_start.bytes_ssd_read,
            es_start.fetches,
            es_start.cache_hits,
        )))
    }

    /// Execute one iteration-level scheduler tick:
    /// 1. Prune cancelled clients & admit queued requests (respecting memory & single-flight rules).
    /// 2. Interleave chunked prefill (`1,024`-tok radix-aligned chunks when decoding peers exist)
    ///    with continuous batched decode (`B >= 2`) or zero-regression `B == 1` MTP-3 decode.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step<E: ExpertStore>(
        &mut self,
        model: &NemoChonkModel<'_, E>,
        store: &WeightSource,
        tokenizer: &TekkenTokenizer,
        prefix_cache: &mut HiStatePrefixCache,
        mem_mgr: &Arc<MemoryManager>,
        shutdown: &AtomicBool,
    ) {
        self.prune_cancelled(model, shutdown);
        self.try_admit_pending(model, store, tokenizer, prefix_cache, mem_mgr, shutdown);
        if self.active.is_empty() {
            self.release_idle_scratch();
            self.sync_counters();
            return;
        }

        let decoding_indices: Vec<usize> = self
            .active
            .iter()
            .enumerate()
            .filter_map(|(i, s)| matches!(s.phase, SessionPhase::Decoding(_)).then_some(i))
            .collect();
        let first_prefill_idx = self
            .active
            .iter()
            .position(|s| matches!(s.phase, SessionPhase::Prefilling(_)));

        // Interleave policy:
        // - If both Prefilling and Decoding sessions exist: run `DECODE_STEPS_PER_PREFILL_CHUNK`
        //   batched decode steps, then 1 bounded prefill chunk (1,024 tok), alternating smoothly!
        // - If only Prefilling exists: run 1 prefill chunk (full balanced chunk when solo).
        // - If only Decoding exists: run 1 decode step (MTP-3 when B==1 & synced, batched when B>=2).
        let run_prefill = match (first_prefill_idx, decoding_indices.is_empty()) {
            (Some(_), true) => true,
            (Some(_), false) => {
                if self.decode_budget_remaining > 0 {
                    self.decode_budget_remaining -= 1;
                    false
                } else {
                    self.decode_budget_remaining = DECODE_STEPS_PER_PREFILL_CHUNK;
                    true
                }
            }
            (None, _) => false,
        };

        if run_prefill {
            let pf_idx = first_prefill_idx.unwrap();
            let has_decoding_peers = !decoding_indices.is_empty();
            let res = self.step_prefill_chunk(pf_idx, has_decoding_peers, model, prefix_cache);
            if let Err(err) = res {
                let sess = self.active.remove(pf_idx);
                self.retire_session_state(
                    sess,
                    model,
                    Some(GenerateEvent::Error(format!("{err:#}"))),
                );
                self.rebalance_kv_caps();
            }
        } else if decoding_indices.len() == 1 {
            // Single decoding session (solo OR interleaved while another session prefills):
            // keep full MTP-3 + SAM active instead of permanently desyncing `mtp_dsa`!
            let idx = decoding_indices[0];
            let outcome = self.step_solo_decode(idx, model, tokenizer, shutdown);
            self.handle_decode_retirement(idx, outcome, model);
        } else if !decoding_indices.is_empty() {
            // Continuous batched decode / batched speculative verification across `B >= 2` sessions!
            self.step_batched_decode(&decoding_indices, model, tokenizer, mem_mgr, shutdown);
        }

        if self.active.len() <= 1 && self.pending.is_empty() {
            self.release_idle_scratch();
        }
        self.sync_counters();
    }

    fn step_prefill_chunk<E: ExpertStore>(
        &mut self,
        idx: usize,
        has_decoding_peers: bool,
        model: &NemoChonkModel<'_, E>,
        prefix_cache: &mut HiStatePrefixCache,
    ) -> Result<()> {
        let sess = &mut self.active[idx];
        let SessionPhase::Prefilling(ref mut pf) = sess.phase else {
            return Ok(());
        };
        let prompt_ids = &pf.formatted.token_ids;
        let rem_prefix = &prompt_ids[pf.skipped..prompt_ids.len() - 1];
        let emb_overrides = if pf.formatted.has_images() {
            Some(EmbeddingOverrides {
                table: &pf.img_table,
                rows: &pf.formatted.img_emb_rows,
                dim: model.params.dim,
            })
        } else {
            None
        };
        let pt = HiStatePrefixCache::RADIX_PAGE_TOKENS;

        if pf.chunk_offset < rem_prefix.len() {
            let remaining = rem_prefix.len() - pf.chunk_offset;
            if remaining >= 4 {
                let eff_chunk_sz = if has_decoding_peers {
                    pf.chunk_sz.min(self.concurrent_prefill_chunk)
                } else {
                    pf.chunk_sz
                };
                let chunk_start = pf.skipped + pf.chunk_offset;
                let mut take = next_prefill_chunk_len(
                    chunk_start,
                    remaining,
                    eff_chunk_sz,
                    pf.align_radix,
                    pt,
                );
                loop {
                    let chunk = &rem_prefix[pf.chunk_offset..pf.chunk_offset + take];
                    let chunk_end = chunk_start + take;
                    let chunk_emb = emb_overrides.map(|o| o.slice(chunk_start, chunk_end));
                    match model.forward_batch_tokens_with_lora(
                        chunk,
                        chunk_emb,
                        sess.req.lora.as_deref(),
                        &mut sess.state,
                        false,
                        false,
                        if sess.mtp.synced {
                            Some(&mut pf.prefill_hidden)
                        } else {
                            None
                        },
                    ) {
                        Ok(_) => break,
                        Err(e)
                            if is_retryable_batch_scratch_error(&e) && take > MIN_PREFILL_CHUNK =>
                        {
                            let new_sz = (take / 2).max(MIN_PREFILL_CHUNK);
                            if new_sz < take {
                                pf.chunk_sz = new_sz;
                                take = new_sz;
                                continue;
                            }
                            return Err(e);
                        }
                        Err(e) => return Err(e),
                    }
                }
                pf.chunk_offset += take;

                if sess.mtp.synced {
                    flush_mtp_prefill_hidden(
                        model,
                        prompt_ids,
                        emb_overrides,
                        &mut pf.prefill_hidden,
                        &mut pf.mtp_next_tok_idx,
                        &mut pf.mtp_synced_idx,
                        &mut sess.state,
                    )?;
                }

                if pf.use_prefix_cache {
                    let is_last_radix =
                        is_final_radix_boundary(rem_prefix.len() - pf.chunk_offset, pt);
                    let w0 = prefix_cache.disk_writes_session_bytes();
                    maybe_save_radix_boundary(
                        prefix_cache,
                        prompt_ids,
                        &mut pf.radix_saved_pos,
                        &mut pf.radix_prev_key,
                        &mut sess.state,
                        pt,
                        is_last_radix,
                        sess.req.lora.as_ref().map(|l| &l.fingerprint),
                    );
                    sess.prefix_write_bytes = sess.prefix_write_bytes.saturating_add(
                        prefix_cache.disk_writes_session_bytes().saturating_sub(w0),
                    );
                }

                // If more prefix tokens remain, yield back to scheduler so decoding peers step!
                if pf.chunk_offset < rem_prefix.len() {
                    return Ok(());
                }
            } else {
                // Short tail (< 4 tokens): finish remaining prefix tokens immediately
                while pf.chunk_offset < rem_prefix.len() {
                    let abs_pos = pf.skipped + pf.chunk_offset;
                    let tok = rem_prefix[pf.chunk_offset];
                    let ov = emb_overrides.and_then(|o| o.get(abs_pos));
                    model.forward_token_with_lora(
                        tok,
                        ov,
                        sess.req.lora.as_deref(),
                        &mut sess.state,
                        false,
                        None,
                    )?;
                    if sess.mtp.synced {
                        memory::try_push_f32_slice(
                            &mut pf.prefill_hidden,
                            &sess.state.scratch.last_hidden_pre_norm,
                            "MTP prefill hidden",
                        )?;
                    }
                    pf.chunk_offset += 1;
                    if pf.use_prefix_cache
                        && sess.state.pos >= pt
                        && sess.state.pos.is_multiple_of(pt)
                        && sess.state.pos < prompt_ids.len()
                    {
                        if sess.mtp.synced {
                            flush_mtp_prefill_hidden(
                                model,
                                prompt_ids,
                                emb_overrides,
                                &mut pf.prefill_hidden,
                                &mut pf.mtp_next_tok_idx,
                                &mut pf.mtp_synced_idx,
                                &mut sess.state,
                            )?;
                        }
                        let w0 = prefix_cache.disk_writes_session_bytes();
                        maybe_save_radix_boundary(
                            prefix_cache,
                            prompt_ids,
                            &mut pf.radix_saved_pos,
                            &mut pf.radix_prev_key,
                            &mut sess.state,
                            pt,
                            true,
                            sess.req.lora.as_ref().map(|l| &l.fingerprint),
                        );
                        sess.prefix_write_bytes = sess.prefix_write_bytes.saturating_add(
                            prefix_cache.disk_writes_session_bytes().saturating_sub(w0),
                        );
                    }
                }
            }
        }

        // Prefill prefix complete: flush remaining MTP hidden, save exact HiState v3 prefix,
        // sample first token, and transition to Decoding!
        if sess.mtp.synced {
            flush_mtp_prefill_hidden(
                model,
                prompt_ids,
                emb_overrides,
                &mut pf.prefill_hidden,
                &mut pf.mtp_next_tok_idx,
                &mut pf.mtp_synced_idx,
                &mut sess.state,
            )?;
        }
        pf.prefill_hidden.clear();
        pf._hidden_guard = None;

        if pf.use_prefix_cache
            && prompt_ids.len() >= 16
            && sess.state.pos == prompt_ids.len() - 1
            && pf.skipped < prompt_ids.len() - 1
        {
            let w0 = prefix_cache.disk_writes_session_bytes();
            if let Err(e) = prefix_cache.save_prefix_scoped(
                &prompt_ids[..prompt_ids.len() - 1],
                &mut sess.state,
                sess.req.lora.as_ref().map(|l| &l.fingerprint),
            ) {
                if std::env::var_os("MIST_MEM_LOG").is_some() {
                    eprintln!("[mist-mem] optional prefix snapshot save skipped: {e:#}");
                }
            }
            sess.prefix_write_bytes = sess
                .prefix_write_bytes
                .saturating_add(prefix_cache.disk_writes_session_bytes().saturating_sub(w0));
        }

        let last_idx = prompt_ids.len() - 1;
        let last_tok = prompt_ids[last_idx];
        let last_ov = emb_overrides.and_then(|o| o.get(last_idx));
        let next_token = model.forward_token_and_sample_with_lora(
            last_tok,
            last_ov,
            sess.req.lora.as_deref(),
            &mut sess.state,
            &mut sess.sampler,
            None,
        )?;
        let next_logprob = sess.sampler.take_last_logprob();
        let prefill_secs = pf.t_prefill.elapsed().as_secs_f64();
        let prefill_eval_secs = pf.t_prefill_eval.elapsed().as_secs_f64();
        let prompt_len = prompt_ids.len();
        let skipped = pf.skipped;
        let stop = sess.req.sampling.stop.clone();

        sess.phase = SessionPhase::Decoding(Box::new(DecodeProgress {
            prompt_len,
            skipped,
            prefill_secs,
            prefill_eval_secs,
            t_decode: Instant::now(),
            next_token,
            next_logprob,
            generated: 0,
            eos_emitted: false,
            parser: TokenOutputParser::new(stop),
        }));
        Ok(())
    }

    /// Single-session fast path (`B == 1`, zero other active or queued requests): runs ONE
    /// `MTP-3 + Bayes-SVIP` speculative step (when synced) or ONE standard decode step, then
    /// returns immediately to the scheduler loop so arriving requests experience `< 90 ms` latency.
    fn step_solo_decode<E: ExpertStore>(
        &mut self,
        idx: usize,
        model: &NemoChonkModel<'_, E>,
        tokenizer: &TekkenTokenizer,
        shutdown: &AtomicBool,
    ) -> Result<Option<FinishReason>> {
        let sess = &mut self.active[idx];
        let SessionPhase::Decoding(ref mut dec) = sess.phase else {
            return Ok(None);
        };
        let max_tokens = sess.req.sampling.max_tokens;
        if dec.generated >= max_tokens {
            return Ok(Some(FinishReason::Length));
        }
        if dec.next_token == TOK_EOS {
            dec.eos_emitted = true;
            return Ok(Some(FinishReason::Stop));
        }

        // Emit current `dec.next_token`
        dec.generated += 1;
        let cur_lp = dec.next_logprob.take();
        for delta in dec
            .parser
            .push_token_with_logprob(tokenizer, dec.next_token, cur_lp.as_ref())
        {
            if sess.tx.send(GenerateEvent::Delta(delta)).is_err() {
                return Ok(Some(FinishReason::Cancelled));
            }
        }
        if dec.parser.stop_hit() {
            return Ok(Some(FinishReason::Stop));
        }
        if dec.generated >= max_tokens {
            return Ok(Some(FinishReason::Length));
        }
        if is_cancelled(&sess.tx, shutdown) {
            return Ok(Some(FinishReason::Cancelled));
        }
        sess.sampler.record_generated_token(dec.next_token);
        sess.mtp.sam.push(dec.next_token);

        let mut mtp_kv_already_synced = false;
        if sess.mtp.synced && sess.sampler.mtp_allowed() {
            if let Some(ref mtp) = model.mtp {
                let remaining = max_tokens - dec.generated;
                let req_depth = if !sess.mtp.seen_depth[0] {
                    0
                } else {
                    MAX_MTP_DEPTH.min(remaining)
                };
                if req_depth >= 1 {
                    let base_pos = sess.state.pos;
                    let base_dsa_lens = sess.state.dsa_lens();
                    let base_mtp_len = sess.state.mtp_dsa_len();
                    let cal = [
                        (sess.mtp.ema_obs_acc[0] / sess.mtp.ema_pred_conf[0].max(0.1))
                            .clamp(0.55, 1.15),
                        (sess.mtp.ema_obs_acc[1] / sess.mtp.ema_pred_conf[1].max(0.1))
                            .clamp(0.50, 1.15),
                        (sess.mtp.ema_obs_acc[2] / sess.mtp.ema_pred_conf[2].max(0.1))
                            .clamp(0.45, 1.15),
                    ];
                    let gate = crate::mtp::ConfidenceGate {
                        ema_verify_ms: sess.mtp.ema_verify_ms,
                        ema_draft_ms: sess.mtp.ema_draft_ms,
                        cal,
                        force_probe_depth: if sess.mtp.steps_since_k1 >= 10 {
                            Some(1)
                        } else {
                            None
                        },
                    };
                    let t_dr = Instant::now();
                    let h_init = memory::try_clone_slice(
                        &sess.state.scratch.last_hidden_pre_norm,
                        "MTP draft hidden snapshot",
                    )?;
                    let mut used_sam = false;
                    let sam_props = sess.mtp.sam.draft_proposals(
                        &mut sess.sampler,
                        req_depth,
                        sess.mtp.ema_obs_acc[0],
                    )?;
                    let (proposals, drafts_run) = if !sam_props.is_empty() {
                        used_sam = true;
                        (sam_props, 0usize)
                    } else {
                        mtp.draft_chain(
                            &model.params,
                            &h_init,
                            dec.next_token,
                            req_depth,
                            Some(&gate),
                            &model.tok_embeddings,
                            &model.output,
                            &mut sess.state,
                            &mut sess.sampler,
                        )?
                    };
                    if drafts_run > 0 {
                        let ms_per_d = t_dr.elapsed().as_secs_f32() * 1000.0 / drafts_run as f32;
                        sess.mtp.ema_draft_ms = 0.85 * sess.mtp.ema_draft_ms + 0.15 * ms_per_d;
                    }
                    if is_cancelled(&sess.tx, shutdown) {
                        return Ok(Some(FinishReason::Cancelled));
                    }

                    let draft_k = proposals.len();
                    if draft_k == 0 {
                        sess.mtp.steps_since_k1 += 1;
                        mtp_kv_already_synced = true;
                    } else {
                        sess.mtp.steps_since_k1 = 0;
                        let mut drafts =
                            memory::try_vec_with_capacity(draft_k, "speculative draft tokens")?;
                        for pr in &proposals {
                            drafts.push(pr.token);
                        }
                        let t_vf = Instant::now();
                        let mut verify_batch =
                            memory::try_vec_with_capacity(1 + draft_k, "speculative verify batch")?;
                        verify_batch.push(dec.next_token);
                        verify_batch.extend_from_slice(&drafts);
                        sess.mtp.verify_h.clear();
                        let verify_out = model.verify_draft_batch_with_lora(
                            &verify_batch,
                            sess.req.lora.as_deref(),
                            &mut sess.state,
                            sess.sampler.can_use_fast_greedy_argmax(),
                            &mut sess.mtp.verify_h,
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
                                        if d_tok == TOK_EOS {
                                            stopped_at_eos = true;
                                            break;
                                        }
                                        sess.sampler.record_generated_token(d_tok);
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
                                    match sess
                                        .sampler
                                        .verify_draft_proposal(&proposals[i], &all_logits[i])
                                    {
                                        Ok(_) => {
                                            draft_logprobs.push(sess.sampler.take_last_logprob());
                                            accepted += 1;
                                            if drafts[i] == TOK_EOS {
                                                stopped_at_eos = true;
                                                break;
                                            }
                                            sess.sampler.record_generated_token(drafts[i]);
                                        }
                                        Err(corr_tok) => {
                                            correction_or_bonus = corr_tok;
                                            correction_or_bonus_lp =
                                                sess.sampler.take_last_logprob();
                                            rejected = true;
                                            break;
                                        }
                                    }
                                }
                                if !rejected && !stopped_at_eos {
                                    correction_or_bonus = sess.sampler.sample(&all_logits[draft_k]);
                                    correction_or_bonus_lp = sess.sampler.take_last_logprob();
                                }
                            }
                        }

                        let t_rb = Instant::now();
                        if accepted < draft_k {
                            #[cfg(target_os = "macos")]
                            {
                                let restored = sess.state.restore_gdp_from_metal_snap(accepted);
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
                            sess.state.truncate_dsa(&new_lens);
                            sess.state.pos = base_pos + accepted + 1;
                            sess.state
                                .scratch
                                .last_hidden_pre_norm
                                .copy_from_slice(&sess.mtp.verify_h[accepted]);
                        }
                        let step_rb = t_rb.elapsed();

                        let t_kv = Instant::now();
                        if used_sam {
                            sess.state.truncate_mtp_dsa(base_mtp_len);
                            let mut sync_h = memory::try_vec_with_capacity(
                                accepted + 1,
                                "SAM MTP KV sync hidden",
                            )?;
                            let mut sync_t = memory::try_vec_with_capacity(
                                accepted + 1,
                                "SAM MTP KV sync tokens",
                            )?;
                            sync_h.push(h_init);
                            sync_t.push(dec.next_token);
                            for j in 0..accepted {
                                sync_h.push(memory::try_clone_slice(
                                    &sess.mtp.verify_h[j],
                                    "SAM MTP KV sync step hidden",
                                )?);
                                sync_t.push(drafts[j]);
                            }
                            mtp.prefill_batch_kv(
                                &model.params,
                                &sync_h,
                                &sync_t,
                                &model.tok_embeddings,
                                &mut sess.state,
                            )?;
                        } else {
                            sess.state.truncate_mtp_dsa(base_mtp_len + 1);
                            if accepted > 0 {
                                mtp.prefill_batch_kv(
                                    &model.params,
                                    &sess.mtp.verify_h[..accepted],
                                    &drafts[..accepted],
                                    &model.tok_embeddings,
                                    &mut sess.state,
                                )?;
                            }
                        }
                        let step_kv = t_kv.elapsed();

                        sess.mtp.steps += 1;
                        sess.mtp.drafted += draft_k as u64;
                        sess.mtp.accepted += accepted as u64;

                        let step_verify_ms = (step_vf + step_rb + step_kv).as_secs_f32() * 1000.0;
                        sess.mtp.depth_obs[draft_k] += 1;
                        if !sess.mtp.seen_depth[draft_k] {
                            sess.mtp.ema_verify_ms[draft_k] =
                                0.65 * sess.mtp.ema_verify_ms[draft_k] + 0.35 * step_verify_ms;
                            sess.mtp.seen_depth[draft_k] = true;
                        } else {
                            let alpha = if sess.mtp.depth_obs[draft_k] <= 6 {
                                0.30
                            } else {
                                0.18
                            };
                            sess.mtp.ema_verify_ms[draft_k] = (1.0 - alpha)
                                * sess.mtp.ema_verify_ms[draft_k]
                                + alpha * step_verify_ms;
                        }
                        if sess.mtp.depth_obs[0] <= 3 && sess.mtp.depth_obs[1] >= 4 {
                            sess.mtp.ema_verify_ms[0] =
                                sess.mtp.ema_verify_ms[0].min(sess.mtp.ema_verify_ms[1] / 1.38);
                        }
                        for k in 1..=MAX_MTP_DEPTH {
                            let min_k = sess.mtp.ema_verify_ms[k - 1] * 1.05;
                            if sess.mtp.ema_verify_ms[k] < min_k {
                                sess.mtp.ema_verify_ms[k] = min_k;
                            }
                        }
                        if used_sam {
                            sess.mtp.sam.record_outcome(
                                sess.sampler.cfg.temperature > 0.0,
                                draft_k,
                                accepted,
                            );
                        } else {
                            let tested = (accepted + 1).min(draft_k).min(3);
                            for d in 0..tested {
                                let obs = if d < accepted { 1.0 } else { 0.0 };
                                sess.mtp.ema_pred_conf[d] = 0.88 * sess.mtp.ema_pred_conf[d]
                                    + 0.12 * proposals[d].confidence;
                                sess.mtp.ema_obs_acc[d] =
                                    0.88 * sess.mtp.ema_obs_acc[d] + 0.12 * obs;
                            }
                        }

                        for (i, &acc_tok) in drafts[..accepted].iter().enumerate() {
                            if acc_tok == TOK_EOS {
                                dec.eos_emitted = true;
                                return Ok(Some(FinishReason::Stop));
                            }
                            dec.generated += 1;
                            sess.mtp.sam.push(acc_tok);
                            let lp = draft_logprobs.get_mut(i).and_then(Option::take);
                            for delta in
                                dec.parser
                                    .push_token_with_logprob(tokenizer, acc_tok, lp.as_ref())
                            {
                                if sess.tx.send(GenerateEvent::Delta(delta)).is_err() {
                                    return Ok(Some(FinishReason::Cancelled));
                                }
                            }
                            if dec.parser.stop_hit() {
                                return Ok(Some(FinishReason::Stop));
                            }
                            if dec.generated >= max_tokens {
                                return Ok(Some(FinishReason::Length));
                            }
                        }
                        dec.next_token = correction_or_bonus;
                        dec.next_logprob = correction_or_bonus_lp;
                        return Ok(None);
                    }
                }
            }
        }

        // Standard 1-token step (either MTP disabled, depth=0 calibration, or confidence-gated k=0)
        let h_prev_for_mtp = if !mtp_kv_already_synced && sess.mtp.synced && model.mtp.is_some() {
            Some(memory::try_clone_slice(
                &sess.state.scratch.last_hidden_pre_norm,
                "MTP previous hidden",
            )?)
        } else {
            None
        };
        let t_s1 = Instant::now();
        let emitted_tok = dec.next_token;
        dec.next_token = model.forward_token_and_sample_with_lora(
            emitted_tok,
            None,
            sess.req.lora.as_deref(),
            &mut sess.state,
            &mut sess.sampler,
            None,
        )?;
        dec.next_logprob = sess.sampler.take_last_logprob();
        let s1_ms = t_s1.elapsed().as_secs_f32() * 1000.0;
        if sess.mtp.synced {
            sess.mtp.depth_obs[0] += 1;
            if !sess.mtp.seen_depth[0] {
                sess.mtp.ema_verify_ms[0] = s1_ms;
                let ratios = [1.0f32, 1.43, 1.82, 2.20];
                for k in 1..=MAX_MTP_DEPTH {
                    if !sess.mtp.seen_depth[k] {
                        sess.mtp.ema_verify_ms[k] = s1_ms * ratios[k];
                    }
                }
                sess.mtp.seen_depth[0] = true;
            } else {
                sess.mtp.ema_verify_ms[0] = 0.85 * sess.mtp.ema_verify_ms[0] + 0.15 * s1_ms;
            }
            if let (Some(ref mtp), Some(h_prev)) = (&model.mtp, h_prev_for_mtp) {
                mtp.prefill_batch_kv(
                    &model.params,
                    &[h_prev],
                    &[emitted_tok],
                    &model.tok_embeddings,
                    &mut sess.state,
                )?;
            }
        }
        Ok(None)
    }

    /// Continuous batched decode across all `Decoding` sessions (`B >= 2`), upgrading
    /// automatically to unified batched speculative verification (`mtp_batch`: `MTP-3 + SAM`)
    /// whenever `B <= batch_mtp_max_sessions`, `model.mtp.is_some()`, and memory pressure is 0.
    fn step_batched_decode<E: ExpertStore>(
        &mut self,
        decoding_indices: &[usize],
        model: &NemoChonkModel<'_, E>,
        tokenizer: &TekkenTokenizer,
        mem_mgr: &Arc<MemoryManager>,
        shutdown: &AtomicBool,
    ) {
        // 1. Emit each decoding session's current `next_token` and filter out finished/cancelled ones.
        let mut to_retire: Vec<(usize, FinishReason)> = Vec::new();
        let mut live_indices: Vec<usize> = Vec::with_capacity(decoding_indices.len());
        let mut step_tokens: Vec<u32> = Vec::with_capacity(decoding_indices.len());

        for &idx in decoding_indices {
            let sess = &mut self.active[idx];
            let SessionPhase::Decoding(ref mut dec) = sess.phase else {
                continue;
            };
            let max_tokens = sess.req.sampling.max_tokens;
            if dec.generated >= max_tokens {
                to_retire.push((idx, FinishReason::Length));
                continue;
            }
            if dec.next_token == TOK_EOS {
                dec.eos_emitted = true;
                to_retire.push((idx, FinishReason::Stop));
                continue;
            }
            dec.generated += 1;
            let cur_lp = dec.next_logprob.take();
            let mut disconnected = false;
            for delta in
                dec.parser
                    .push_token_with_logprob(tokenizer, dec.next_token, cur_lp.as_ref())
            {
                if sess.tx.send(GenerateEvent::Delta(delta)).is_err() {
                    disconnected = true;
                    break;
                }
            }
            if disconnected {
                to_retire.push((idx, FinishReason::Cancelled));
                continue;
            }
            if dec.parser.stop_hit() {
                to_retire.push((idx, FinishReason::Stop));
                continue;
            }
            if dec.generated >= max_tokens {
                to_retire.push((idx, FinishReason::Length));
                continue;
            }
            sess.sampler.record_generated_token(dec.next_token);
            sess.mtp.sam.push(dec.next_token);
            live_indices.push(idx);
            step_tokens.push(dec.next_token);
        }

        // 2. Ensure shared `MetalBatchDecodeScratch` (sized to cover `mtp_batch` verify rows).
        if !live_indices.is_empty() {
            let target_scratch_rows = self
                .max_sessions
                .max(
                    self.batch_mtp_max_sessions
                        .saturating_mul(self.batch_mtp_max_depth + 1),
                )
                .clamp(2, 32);
            if live_indices.len() >= 2 && self.batch_scratch.is_none() {
                match MetalBatchDecodeScratch::new(&model.params, target_scratch_rows) {
                    Ok(sc) => self.batch_scratch = Some(sc),
                    Err(err) => {
                        if std::env::var_os("MIST_MEM_LOG").is_some() {
                            eprintln!(
                                "[mist-sched] batch scratch alloc skipped ({err:#}); falling back to sequential step"
                            );
                        }
                    }
                }
            }

            // 2a. Batched Speculative Verification (`mtp_batch`: greedy B <= 2 by default so
            //     `T_total <= 4` stays inside 1 BF16/FlashLM 4-token tile without doubling DRAM).
            #[cfg(target_os = "macos")]
            let try_batch_mtp = live_indices.len() >= 2
                && self.active.len() <= self.batch_mtp_max_sessions
                && self.pending.is_empty()
                && model.mtp.is_some()
                && self.batch_scratch.is_some()
                && mem_mgr.snapshot().pressure_level == 0
                && live_indices.iter().all(|&i| {
                    self.active[i].state.metal.is_some()
                        && self.active[i].sampler.can_use_fast_greedy_argmax()
                        && !self.active[i]
                            .req
                            .lora
                            .as_deref()
                            .is_some_and(LoraAdapter::has_lm_head)
                })
                && live_indices
                    .iter()
                    .any(|&i| self.active[i].mtp.synced && self.active[i].sampler.mtp_allowed());
            #[cfg(not(target_os = "macos"))]
            let try_batch_mtp = false;

            if try_batch_mtp {
                #[cfg(target_os = "macos")]
                {
                    let mtp_res = self.run_batched_mtp_step(
                        &live_indices,
                        &step_tokens,
                        model,
                        tokenizer,
                        shutdown,
                        &mut to_retire,
                    );
                    if let Err(err) = mtp_res {
                        let msg = format!("{err:#}");
                        let mut all_fail: Vec<(usize, Result<Option<FinishReason>>)> = live_indices
                            .into_iter()
                            .map(|i| (i, Err(anyhow::anyhow!(msg.clone()))))
                            .collect();
                        for (idx, reason) in to_retire {
                            all_fail.push((idx, Ok(Some(reason))));
                        }
                        all_fail.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                        for (idx, outcome) in all_fail {
                            self.handle_decode_retirement(idx, outcome, model);
                        }
                        return;
                    }
                }
            } else {
                // 2b. Standard upgraded B >= 2 continuous batched decode (zero-sync GpuFullLayer
                //     + Mixer || MoE overlap + concurrent DSA).
                for &idx in &live_indices {
                    self.active[idx].mtp.synced = false;
                }

                // Collect disjoint mutable references to `state`, `sampler`, and per-session `lora`
                // for `live_indices` (`live_indices` is strictly ascending).
                let mut states_refs: Vec<&mut ModelState> = Vec::with_capacity(live_indices.len());
                let mut sampler_refs: Vec<&mut Sampler> = Vec::with_capacity(live_indices.len());
                let mut lora_refs: Vec<Option<&LoraAdapter>> =
                    Vec::with_capacity(live_indices.len());
                let mut cursor = 0usize;
                let mut rest = self.active.as_mut_slice();
                for &target_idx in &live_indices {
                    let rel = target_idx - cursor;
                    let (_, tail) = rest.split_at_mut(rel);
                    let (head, after) = tail.split_first_mut().unwrap();
                    states_refs.push(&mut head.state);
                    sampler_refs.push(&mut head.sampler);
                    lora_refs.push(head.req.lora.as_deref());
                    rest = after;
                    cursor = target_idx + 1;
                }

                let batch_res = model.forward_decode_batch_and_sample_with_lora(
                    &mut states_refs,
                    &step_tokens,
                    &mut sampler_refs,
                    &lora_refs,
                    self.batch_scratch.as_mut(),
                );
                drop(lora_refs);
                drop(states_refs);
                drop(sampler_refs);

                match batch_res {
                    Ok(next_toks) => {
                        for (&idx, nt) in live_indices.iter().zip(next_toks) {
                            let sess = &mut self.active[idx];
                            let lp = sess.sampler.take_last_logprob();
                            if let SessionPhase::Decoding(ref mut dec) = sess.phase {
                                dec.next_token = nt;
                                dec.next_logprob = lp;
                            }
                        }
                    }
                    Err(err) => {
                        let msg = format!("{err:#}");
                        let mut all_fail: Vec<(usize, Result<Option<FinishReason>>)> = live_indices
                            .into_iter()
                            .map(|i| (i, Err(anyhow::anyhow!(msg.clone()))))
                            .collect();
                        for (idx, reason) in to_retire {
                            all_fail.push((idx, Ok(Some(reason))));
                        }
                        all_fail.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
                        for (idx, outcome) in all_fail {
                            self.handle_decode_retirement(idx, outcome, model);
                        }
                        return;
                    }
                }
            }
        }

        // 3. Retire completed/cancelled sessions in descending index order so indices stay valid.
        to_retire.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
        for (idx, reason) in to_retire {
            self.handle_decode_retirement(idx, Ok(Some(reason)), model);
        }
    }

    /// Unified batched speculative decode (`mtp_batch`) across `B >= 2` concurrent sessions:
    /// 1. Each synced session drafts `0..=MAX_MTP_DEPTH` tokens via `SAM` (~0 ms) or GPU `MTP-3`
    ///    (confidence-gated via `Bayes-SVIP`).
    /// 2. All `T_total = sum(1 + k_i)` tokens execute in ONE unified Metal forward pass
    ///    (`verify_multi_draft_batch_with_lora`), amortizing trunk weights & routed MoE experts
    ///    across every concurrent session and draft step simultaneously.
    /// 3. Each session independently verifies (`L-Exact` / `L-Dist`), rolls back GPU GDP snaps
    ///    + DSA lens if rejected, and syncs its `mtp_dsa` KV cache.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn run_batched_mtp_step<E: ExpertStore>(
        &mut self,
        live_indices: &[usize],
        step_tokens: &[u32],
        model: &NemoChonkModel<'_, E>,
        tokenizer: &TekkenTokenizer,
        shutdown: &AtomicBool,
        to_retire: &mut Vec<(usize, FinishReason)>,
    ) -> Result<()> {
        let mtp = model
            .mtp
            .as_ref()
            .expect("run_batched_mtp_step requires model.mtp");
        let max_rows = self.batch_scratch.as_ref().map_or(0, |sc| sc.max_batch);
        let b = live_indices.len();

        struct SessionDraftPrep {
            base_pos: usize,
            base_dsa_lens: Vec<usize>,
            base_mtp_len: usize,
            h_init: Vec<f32>,
            proposals: Vec<crate::sampler::DraftProposal>,
            used_sam: bool,
            mtp_kv_already_synced: bool,
            verify_batch: Vec<u32>,
        }

        let mut preps: Vec<SessionDraftPrep> = Vec::with_capacity(b);
        let mut used_rows = 0usize;

        for (bi, &idx) in live_indices.iter().enumerate() {
            let sess = &mut self.active[idx];
            let max_tokens = sess.req.sampling.max_tokens;
            let generated = match &sess.phase {
                SessionPhase::Decoding(dec) => dec.generated,
                _ => max_tokens,
            };
            let remaining = max_tokens.saturating_sub(generated);
            let base_pos = sess.state.pos;
            let base_dsa_lens = sess.state.dsa_lens();
            let base_mtp_len = sess.state.mtp_dsa_len();
            let h_init = memory::try_clone_slice(
                &sess.state.scratch.last_hidden_pre_norm,
                "mtp_batch draft hidden",
            )?;

            let sessions_left = b - bi - 1;
            let row_budget = max_rows.min(b.saturating_mul(self.batch_mtp_max_depth + 1));
            let max_rows_for_me = row_budget.saturating_sub(used_rows + sessions_left).max(1);
            let max_k_for_me = max_rows_for_me
                .saturating_sub(1)
                .min(self.batch_mtp_max_depth)
                .min(MAX_MTP_DEPTH);

            let mut proposals = Vec::new();
            let mut used_sam = false;
            let mut mtp_kv_already_synced = false;

            if sess.mtp.synced && sess.sampler.mtp_allowed() && remaining >= 1 && max_k_for_me >= 1
            {
                let req_depth = if !sess.mtp.seen_depth[0] {
                    0
                } else {
                    max_k_for_me.min(remaining)
                };
                if req_depth >= 1 {
                    let cal = [
                        (sess.mtp.ema_obs_acc[0] / sess.mtp.ema_pred_conf[0].max(0.1))
                            .clamp(0.55, 1.15),
                        (sess.mtp.ema_obs_acc[1] / sess.mtp.ema_pred_conf[1].max(0.1))
                            .clamp(0.50, 1.15),
                        (sess.mtp.ema_obs_acc[2] / sess.mtp.ema_pred_conf[2].max(0.1))
                            .clamp(0.45, 1.15),
                    ];
                    let gate = crate::mtp::ConfidenceGate {
                        ema_verify_ms: sess.mtp.ema_verify_ms,
                        ema_draft_ms: sess.mtp.ema_draft_ms,
                        cal,
                        force_probe_depth: if sess.mtp.steps_since_k1 >= 10 {
                            Some(1)
                        } else {
                            None
                        },
                    };
                    let t_dr = Instant::now();
                    let sam_props = sess.mtp.sam.draft_proposals(
                        &mut sess.sampler,
                        req_depth,
                        sess.mtp.ema_obs_acc[0],
                    )?;
                    let (props, drafts_run) = if !sam_props.is_empty() {
                        used_sam = true;
                        (sam_props, 0usize)
                    } else {
                        mtp.draft_chain(
                            &model.params,
                            &h_init,
                            step_tokens[bi],
                            req_depth,
                            Some(&gate),
                            &model.tok_embeddings,
                            &model.output,
                            &mut sess.state,
                            &mut sess.sampler,
                        )?
                    };
                    if drafts_run > 0 {
                        let ms_per_d = t_dr.elapsed().as_secs_f32() * 1000.0 / drafts_run as f32;
                        sess.mtp.ema_draft_ms = 0.85 * sess.mtp.ema_draft_ms + 0.15 * ms_per_d;
                    }
                    if props.is_empty() {
                        sess.mtp.steps_since_k1 += 1;
                        mtp_kv_already_synced = true;
                    } else {
                        sess.mtp.steps_since_k1 = 0;
                        proposals = props;
                    }
                }
            }

            let mut verify_batch = Vec::with_capacity(1 + proposals.len());
            verify_batch.push(step_tokens[bi]);
            for pr in &proposals {
                verify_batch.push(pr.token);
            }
            used_rows += verify_batch.len();
            preps.push(SessionDraftPrep {
                base_pos,
                base_dsa_lens,
                base_mtp_len,
                h_init,
                proposals,
                used_sam,
                mtp_kv_already_synced,
                verify_batch,
            });
        }

        if shutdown.load(Ordering::Acquire) {
            for &idx in live_indices {
                to_retire.push((idx, FinishReason::Cancelled));
            }
            return Ok(());
        }

        let all_greedy = live_indices.iter().all(|&i| {
            self.active[i].sampler.can_use_fast_greedy_argmax()
                && !self.active[i]
                    .req
                    .lora
                    .as_deref()
                    .is_some_and(LoraAdapter::has_lm_head)
        });

        let token_group_slices: Vec<&[u32]> =
            preps.iter().map(|p| p.verify_batch.as_slice()).collect();
        let mut verify_h_all: Vec<Vec<Vec<f32>>> = (0..b)
            .map(|_| Vec::with_capacity(MAX_MTP_DEPTH + 1))
            .collect();

        // Collect disjoint mutable state refs + LoRA refs for all `live_indices`.
        let mut states_refs: Vec<&mut ModelState> = Vec::with_capacity(b);
        let mut lora_refs: Vec<Option<&LoraAdapter>> = Vec::with_capacity(b);
        let mut cursor = 0usize;
        let mut rest = self.active.as_mut_slice();
        for &target_idx in live_indices {
            let rel = target_idx - cursor;
            let (_, tail) = rest.split_at_mut(rel);
            let (head, after) = tail.split_first_mut().unwrap();
            states_refs.push(&mut head.state);
            lora_refs.push(head.req.lora.as_deref());
            rest = after;
            cursor = target_idx + 1;
        }

        let t_vf = Instant::now();
        let verify_out = model.verify_multi_draft_batch_with_lora(
            &mut states_refs,
            &token_group_slices,
            &lora_refs,
            all_greedy,
            self.batch_scratch
                .as_mut()
                .expect("batch_scratch verified present"),
            &mut verify_h_all,
        )?;
        let step_vf = t_vf.elapsed();
        drop(lora_refs);
        drop(states_refs);

        // Per-session independent verification, rollback, MTP KV sync, and token emission!
        let mut row_cursor = 0usize;
        for (bi, (&idx, prep)) in live_indices.iter().zip(preps).enumerate() {
            let t_i = prep.verify_batch.len();
            let r0 = row_cursor;
            row_cursor += t_i;
            let draft_k = prep.proposals.len();
            let sess = &mut self.active[idx];
            let SessionPhase::Decoding(ref mut dec) = sess.phase else {
                continue;
            };
            let max_tokens = sess.req.sampling.max_tokens;

            if draft_k == 0 {
                // Single-token row inside batched step (depth=0 calibration or confidence-gated k=0)
                let (next_tok, next_lp) = match &verify_out {
                    VerifyOutput::GreedyTokens(toks) => (toks[r0], None),
                    VerifyOutput::FullLogits(logits) => {
                        let tok = sess.sampler.sample(&logits[r0]);
                        (tok, sess.sampler.take_last_logprob())
                    }
                };
                dec.next_token = next_tok;
                dec.next_logprob = next_lp;

                let s1_ms = step_vf.as_secs_f32() * 1000.0;
                if sess.mtp.synced {
                    sess.mtp.depth_obs[0] += 1;
                    if !sess.mtp.seen_depth[0] {
                        sess.mtp.ema_verify_ms[0] = s1_ms;
                        let ratios = [1.0f32, 1.43, 1.82, 2.20];
                        for k in 1..=MAX_MTP_DEPTH {
                            if !sess.mtp.seen_depth[k] {
                                sess.mtp.ema_verify_ms[k] = s1_ms * ratios[k];
                            }
                        }
                        sess.mtp.seen_depth[0] = true;
                    } else {
                        sess.mtp.ema_verify_ms[0] = 0.85 * sess.mtp.ema_verify_ms[0] + 0.15 * s1_ms;
                    }
                    if !prep.mtp_kv_already_synced {
                        mtp.prefill_batch_kv(
                            &model.params,
                            &[prep.h_init],
                            &[step_tokens[bi]],
                            &model.tok_embeddings,
                            &mut sess.state,
                        )?;
                    }
                }
                continue;
            }

            // Speculative verification for this session (`draft_k >= 1`)
            let drafts: Vec<u32> = prep.proposals.iter().map(|p| p.token).collect();
            let mut accepted = 0usize;
            let mut correction_or_bonus = 0u32;
            let mut correction_or_bonus_lp: Option<RawTokenLogprob> = None;
            let mut draft_logprobs: Vec<Option<RawTokenLogprob>> = Vec::with_capacity(draft_k);
            let mut rejected = false;
            let mut stopped_at_eos = false;

            match &verify_out {
                VerifyOutput::GreedyTokens(target_toks) => {
                    let row_toks = &target_toks[r0..r0 + t_i];
                    for &d_tok in &drafts {
                        if row_toks[accepted] == d_tok {
                            draft_logprobs.push(None);
                            accepted += 1;
                            if d_tok == TOK_EOS {
                                stopped_at_eos = true;
                                break;
                            }
                            sess.sampler.record_generated_token(d_tok);
                        } else {
                            correction_or_bonus = row_toks[accepted];
                            rejected = true;
                            break;
                        }
                    }
                    if !rejected && !stopped_at_eos {
                        correction_or_bonus = row_toks[draft_k];
                    }
                }
                VerifyOutput::FullLogits(all_logits) => {
                    let row_logits = &all_logits[r0..r0 + t_i];
                    for i in 0..draft_k {
                        match sess
                            .sampler
                            .verify_draft_proposal(&prep.proposals[i], &row_logits[i])
                        {
                            Ok(_) => {
                                draft_logprobs.push(sess.sampler.take_last_logprob());
                                accepted += 1;
                                if drafts[i] == TOK_EOS {
                                    stopped_at_eos = true;
                                    break;
                                }
                                sess.sampler.record_generated_token(drafts[i]);
                            }
                            Err(corr_tok) => {
                                correction_or_bonus = corr_tok;
                                correction_or_bonus_lp = sess.sampler.take_last_logprob();
                                rejected = true;
                                break;
                            }
                        }
                    }
                    if !rejected && !stopped_at_eos {
                        correction_or_bonus = sess.sampler.sample(&row_logits[draft_k]);
                        correction_or_bonus_lp = sess.sampler.take_last_logprob();
                    }
                }
            }

            let t_rb = Instant::now();
            if accepted < draft_k {
                let restored = sess.state.restore_gdp_from_metal_snap(accepted);
                debug_assert!(restored, "Metal GDP verify snapshots must be present");
                let mut new_lens =
                    memory::try_vec_with_capacity(prep.base_dsa_lens.len(), "DSA rollback lens")?;
                for &l in &prep.base_dsa_lens {
                    new_lens.push(l + accepted + 1);
                }
                sess.state.truncate_dsa(&new_lens);
                sess.state.pos = prep.base_pos + accepted + 1;
                sess.state
                    .scratch
                    .last_hidden_pre_norm
                    .copy_from_slice(&verify_h_all[bi][accepted]);
            }
            let step_rb = t_rb.elapsed();

            let t_kv = Instant::now();
            if prep.used_sam {
                sess.state.truncate_mtp_dsa(prep.base_mtp_len);
                let mut sync_h =
                    memory::try_vec_with_capacity(accepted + 1, "SAM MTP KV sync hidden")?;
                let mut sync_t =
                    memory::try_vec_with_capacity(accepted + 1, "SAM MTP KV sync tokens")?;
                sync_h.push(prep.h_init);
                sync_t.push(step_tokens[bi]);
                for j in 0..accepted {
                    sync_h.push(memory::try_clone_slice(
                        &verify_h_all[bi][j],
                        "SAM MTP KV sync step hidden",
                    )?);
                    sync_t.push(drafts[j]);
                }
                mtp.prefill_batch_kv(
                    &model.params,
                    &sync_h,
                    &sync_t,
                    &model.tok_embeddings,
                    &mut sess.state,
                )?;
            } else {
                sess.state.truncate_mtp_dsa(prep.base_mtp_len + 1);
                if accepted > 0 {
                    mtp.prefill_batch_kv(
                        &model.params,
                        &verify_h_all[bi][..accepted],
                        &drafts[..accepted],
                        &model.tok_embeddings,
                        &mut sess.state,
                    )?;
                }
            }
            let step_kv = t_kv.elapsed();

            sess.mtp.steps += 1;
            sess.mtp.drafted += draft_k as u64;
            sess.mtp.accepted += accepted as u64;

            let step_verify_ms = (step_vf + step_rb + step_kv).as_secs_f32() * 1000.0;
            sess.mtp.depth_obs[draft_k] += 1;
            if !sess.mtp.seen_depth[draft_k] {
                sess.mtp.ema_verify_ms[draft_k] =
                    0.65 * sess.mtp.ema_verify_ms[draft_k] + 0.35 * step_verify_ms;
                sess.mtp.seen_depth[draft_k] = true;
            } else {
                let alpha = if sess.mtp.depth_obs[draft_k] <= 6 {
                    0.30
                } else {
                    0.18
                };
                sess.mtp.ema_verify_ms[draft_k] =
                    (1.0 - alpha) * sess.mtp.ema_verify_ms[draft_k] + alpha * step_verify_ms;
            }
            if sess.mtp.depth_obs[0] <= 3 && sess.mtp.depth_obs[1] >= 4 {
                sess.mtp.ema_verify_ms[0] =
                    sess.mtp.ema_verify_ms[0].min(sess.mtp.ema_verify_ms[1] / 1.38);
            }
            for k in 1..=MAX_MTP_DEPTH {
                let min_k = sess.mtp.ema_verify_ms[k - 1] * 1.05;
                if sess.mtp.ema_verify_ms[k] < min_k {
                    sess.mtp.ema_verify_ms[k] = min_k;
                }
            }
            if prep.used_sam {
                sess.mtp
                    .sam
                    .record_outcome(sess.sampler.cfg.temperature > 0.0, draft_k, accepted);
            } else {
                let tested = (accepted + 1).min(draft_k).min(3);
                for d in 0..tested {
                    let obs = if d < accepted { 1.0 } else { 0.0 };
                    sess.mtp.ema_pred_conf[d] =
                        0.88 * sess.mtp.ema_pred_conf[d] + 0.12 * prep.proposals[d].confidence;
                    sess.mtp.ema_obs_acc[d] = 0.88 * sess.mtp.ema_obs_acc[d] + 0.12 * obs;
                }
            }

            let mut retired_reason: Option<FinishReason> = None;
            for (i, &acc_tok) in drafts[..accepted].iter().enumerate() {
                if acc_tok == TOK_EOS {
                    dec.eos_emitted = true;
                    retired_reason = Some(FinishReason::Stop);
                    break;
                }
                dec.generated += 1;
                sess.mtp.sam.push(acc_tok);
                let lp = draft_logprobs.get_mut(i).and_then(Option::take);
                let mut disconnected = false;
                for delta in dec
                    .parser
                    .push_token_with_logprob(tokenizer, acc_tok, lp.as_ref())
                {
                    if sess.tx.send(GenerateEvent::Delta(delta)).is_err() {
                        disconnected = true;
                        break;
                    }
                }
                if disconnected {
                    retired_reason = Some(FinishReason::Cancelled);
                    break;
                }
                if dec.parser.stop_hit() {
                    retired_reason = Some(FinishReason::Stop);
                    break;
                }
                if dec.generated >= max_tokens {
                    retired_reason = Some(FinishReason::Length);
                    break;
                }
            }

            if let Some(reason) = retired_reason {
                to_retire.push((idx, reason));
            } else {
                dec.next_token = correction_or_bonus;
                dec.next_logprob = correction_or_bonus_lp;
            }
        }
        Ok(())
    }

    fn handle_decode_retirement<E: ExpertStore>(
        &mut self,
        idx: usize,
        outcome: Result<Option<FinishReason>>,
        model: &NemoChonkModel<'_, E>,
    ) {
        match outcome {
            Ok(None) => {}
            Ok(Some(mut reason)) => {
                let mut sess = self.active.remove(idx);
                if reason == FinishReason::Cancelled {
                    let mut stats = match &sess.phase {
                        SessionPhase::Decoding(dec) => make_cancelled_stats(
                            dec.prompt_len,
                            dec.skipped,
                            dec.generated,
                            dec.prefill_secs,
                            dec.prefill_eval_secs,
                            dec.t_decode.elapsed().as_secs_f64(),
                            model,
                            &sess.state,
                        ),
                        SessionPhase::Prefilling(pf) => make_cancelled_stats(
                            pf.formatted.token_ids.len(),
                            pf.skipped,
                            0,
                            pf.t_prefill.elapsed().as_secs_f64(),
                            pf.t_prefill_eval.elapsed().as_secs_f64(),
                            0.0,
                            model,
                            &sess.state,
                        ),
                    };
                    stats.ssd_write_bytes = stats
                        .ssd_write_bytes
                        .saturating_add(sess.prefix_write_bytes);
                    self.retire_session_state(sess, model, Some(GenerateEvent::Done(stats)));
                } else {
                    if let SessionPhase::Decoding(ref mut dec) = sess.phase {
                        for delta in dec.parser.finish() {
                            if sess.tx.send(GenerateEvent::Delta(delta)).is_err() {
                                reason = FinishReason::Cancelled;
                                break;
                            }
                        }
                        if reason != FinishReason::Cancelled && dec.parser.has_tool_calls() {
                            reason = FinishReason::ToolCalls;
                        }
                        let es = model.expert_store.stats();
                        let fetches = es.fetches.saturating_sub(sess.fetches_start);
                        let hits = es.cache_hits.saturating_sub(sess.hits_start);
                        let expert_hit_pct = if fetches > 0 {
                            100.0 * hits as f64 / fetches as f64
                        } else {
                            100.0
                        };
                        let stats = GenerateStats {
                            prompt_tokens: dec.prompt_len,
                            cached_prompt_tokens: dec.skipped,
                            completion_tokens: dec.generated,
                            finish_reason: reason,
                            stop_sequence: dec.parser.stop_sequence().map(|s| s.to_string()),
                            prefill_secs: dec.prefill_secs,
                            prefill_eval_secs: dec.prefill_eval_secs,
                            decode_secs: dec.t_decode.elapsed().as_secs_f64(),
                            mtp_steps: sess.mtp.steps,
                            mtp_drafted: sess.mtp.drafted,
                            mtp_accepted: sess.mtp.accepted,
                            expert_hit_pct,
                            ssd_read_bytes: es.bytes_ssd_read.saturating_sub(sess.ssd_bytes_start),
                            ssd_write_bytes: sess
                                .prefix_write_bytes
                                .saturating_add(sess.state.kv_spill_write_bytes()),
                            state_bytes: sess.state.state_memory_bytes(),
                            cow_shared_kv_bytes: sess.state.cow_shared_kv_bytes(),
                        };
                        self.retire_session_state(sess, model, Some(GenerateEvent::Done(stats)));
                    } else {
                        self.retire_session_state(sess, model, None);
                    }
                }
                self.rebalance_kv_caps();
            }
            Err(err) => {
                let sess = self.active.remove(idx);
                self.retire_session_state(
                    sess,
                    model,
                    Some(GenerateEvent::Error(format!("{err:#}"))),
                );
                self.rebalance_kv_caps();
            }
        }
    }

    /// Force-drain all active/pending stateless sessions (used only before exclusive `Bench`,
    /// interactive `use_session_state`, or `ResetSession` commands).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn drain_all<E: ExpertStore>(
        &mut self,
        model: &NemoChonkModel<'_, E>,
        store: &WeightSource,
        tokenizer: &TekkenTokenizer,
        prefix_cache: &mut HiStatePrefixCache,
        mem_mgr: &Arc<MemoryManager>,
        shutdown: &AtomicBool,
    ) {
        while !self.is_idle() && !shutdown.load(Ordering::Acquire) {
            self.step(model, store, tokenizer, prefix_cache, mem_mgr, shutdown);
        }
        self.release_idle_scratch();
    }
}

/// Auto-calibrate `max_sessions` from hardware RAM and MoE expert residency regime (Sprint 8 Exp 49):
/// - Deep-NVMe (`< 15%` expert residency, e.g. Flash-422B on 64 GiB): `4`
/// - `<= 40 GiB` total RAM (e.g. 32–36 GiB Mac): `4`
/// - `48–96 GiB` total RAM (e.g. 64 GiB Mac + Nano-95B): `8`
/// - `128+ GiB` total RAM: `16`
pub(super) fn resolve_max_sessions(
    configured: Option<usize>,
    total_ram_bytes: u64,
    est_cached_experts: usize,
    total_experts: usize,
) -> usize {
    if let Some(n) = configured {
        return n.clamp(1, 32);
    }
    if let Ok(raw) = std::env::var("MIST_MAX_SESSIONS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            return n.clamp(1, 32);
        }
    }
    let deep_nvme =
        total_experts > 0 && est_cached_experts.saturating_mul(100) < total_experts * 15;
    let gib = 1024u64 * 1024 * 1024;
    if deep_nvme || total_ram_bytes <= 40 * gib {
        4
    } else if total_ram_bytes < 112 * gib {
        8
    } else {
        16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_max_sessions_respects_regimes_and_overrides() {
        let gib = 1024u64 * 1024 * 1024;
        // Explicit override always wins (clamped to 1..=32)
        assert_eq!(resolve_max_sessions(Some(6), 64 * gib, 11_000, 14_336), 6);
        assert_eq!(resolve_max_sessions(Some(0), 64 * gib, 11_000, 14_336), 1);
        assert_eq!(resolve_max_sessions(Some(99), 64 * gib, 11_000, 14_336), 32);

        // Auto-calibration by RAM & Deep-NVMe residency
        assert_eq!(resolve_max_sessions(None, 32 * gib, 5_000, 14_336), 4);
        assert_eq!(resolve_max_sessions(None, 64 * gib, 11_800, 14_336), 8);
        assert_eq!(resolve_max_sessions(None, 128 * gib, 14_336, 14_336), 16);
        // Flash-422B on 64 GiB (<15% residency) auto-caps at 4
        assert_eq!(resolve_max_sessions(None, 64 * gib, 1_700, 18_432), 4);
    }
}
