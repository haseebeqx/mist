//! Greedy / top-p / min-p sampling, repetition penalties, tool-choice constraints,
//! exact logprobs, and Bayes-SVIP speculative rejection verification.

use std::collections::{HashMap, HashSet};

use rand::Rng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::constrained::GrammarConstraint;
use crate::tokenizer::{TOK_END_THINK, TOK_EOS, TOK_THINK, TOK_TOOL_CALLS};

/// Tool-calling constraint applied during generation (`tool_choice`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// Model may freely choose between text and tool calls (default).
    #[default]
    Auto,
    /// Model must not call tools (`[AVAILABLE_TOOLS]` omitted and `[TOOL_CALLS]` masked out).
    None,
    /// Model must emit at least one tool call (`[TOOL_CALLS]` forced after optional `[THINK]...[/THINK]`).
    Required,
    /// Model must call the specific named tool (`[TOOL_CALLS]` + encoded tool name tokens forced).
    Named(String),
}

/// Raw per-token log-probability record before detokenization.
#[derive(Debug, Clone, PartialEq)]
pub struct RawTokenLogprob {
    pub token_id: u32,
    pub logprob: f32,
    pub top_logprobs: Vec<(u32, f32)>,
}

#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub logprobs: bool,
    pub top_logprobs: usize,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            seed: 42,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            logprobs: false,
            top_logprobs: 0,
        }
    }
}

/// Exact draft proposal returned by MTP for mathematically lossless (`L-Dist`) speculative
/// rejection sampling (Leviathan et al., ICML '23).
#[derive(Debug, Clone)]
pub struct DraftProposal {
    pub token: u32,
    /// Exact probability `q(token)` under the proposal distribution `q`.
    pub prob: f32,
    /// Exact peak probability `max_x q(x)` of the draft distribution `q` (a deterministic function
    /// of the draft logits BEFORE sampling `token` — safe for strictly `L-Dist` confidence gating).
    pub confidence: f32,
    /// Sparse normalized support `(token_id, q(token_id))` sorted by `token_id` (empty for greedy
    /// Dirac-delta proposal where `q(x) = 1[x == token]`).
    pub support: Vec<(u32, f32)>,
}

impl DraftProposal {
    #[inline]
    pub fn greedy(token: u32) -> Self {
        Self {
            token,
            prob: 1.0,
            confidence: 1.0,
            support: Vec::new(),
        }
    }

    /// Greedy argmax proposal with exact softmax peak probability `q_max = 1 / sum(exp(v - max))`
    /// computed over all tokens within 8.0 logits of `max` (`exp(-8) < 3.4e-4`, ~15 us on 32K vocab).
    #[inline]
    pub fn greedy_from_logits(logits: &[f32]) -> Self {
        debug_assert!(!logits.is_empty());
        let max_v = max_f32(logits);
        let floor = max_v - 8.0;
        let mut best_id = 0u32;
        let mut found = false;
        let mut sum_exp = 0.0f32;
        for (i, &v) in logits.iter().enumerate() {
            if v >= floor {
                if !found && v == max_v {
                    best_id = i as u32;
                    found = true;
                }
                sum_exp += (v - max_v).exp();
            }
        }
        let conf = (1.0 / sum_exp.max(1.0)).clamp(0.0, 1.0);
        Self {
            token: best_id,
            prob: 1.0,
            confidence: conf,
            support: Vec::new(),
        }
    }

    #[inline]
    pub fn prob_of(&self, id: u32) -> f32 {
        if self.support.is_empty() {
            if id == self.token {
                1.0
            } else {
                0.0
            }
        } else {
            self.support
                .binary_search_by_key(&id, |&(tid, _)| tid)
                .map(|idx| self.support[idx].1)
                .unwrap_or(0.0)
        }
    }
}

#[derive(Debug, Clone)]
enum ToolConstraintState {
    Inactive,
    ForbidTools,
    BeforeToolCall {
        allow_thinking: bool,
        forced_name_tokens: Vec<u32>,
    },
    InThinking {
        forced_name_tokens: Vec<u32>,
    },
    MustEmitToolCalls {
        forced_name_tokens: Vec<u32>,
    },
    EmittingToolName {
        tokens: Vec<u32>,
        pos: usize,
    },
}

pub struct Sampler {
    pub cfg: SamplerConfig,
    rng: ChaCha8Rng,
    candidates: Vec<(u32, f32)>,
    prompt_tokens: HashSet<u32>,
    gen_counts: HashMap<u32, u32>,
    work_logits: Vec<f32>,
    tool_constraint: ToolConstraintState,
    grammar: Option<GrammarConstraint>,
    last_logprob: Option<RawTokenLogprob>,
}

/// NEON-accelerated max over f32 slice (Stage 7: 3x faster than scalar scan on 262K vocab).
#[inline]
pub fn max_f32(slice: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let n = slice.len();
        let p = slice.as_ptr();
        let (mut m0, mut m1, mut m2, mut m3) = (
            vdupq_n_f32(f32::NEG_INFINITY),
            vdupq_n_f32(f32::NEG_INFINITY),
            vdupq_n_f32(f32::NEG_INFINITY),
            vdupq_n_f32(f32::NEG_INFINITY),
        );
        let mut i = 0;
        while i + 16 <= n {
            m0 = vmaxq_f32(m0, vld1q_f32(p.add(i)));
            m1 = vmaxq_f32(m1, vld1q_f32(p.add(i + 4)));
            m2 = vmaxq_f32(m2, vld1q_f32(p.add(i + 8)));
            m3 = vmaxq_f32(m3, vld1q_f32(p.add(i + 12)));
            i += 16;
        }
        m0 = vmaxq_f32(vmaxq_f32(m0, m1), vmaxq_f32(m2, m3));
        while i + 4 <= n {
            m0 = vmaxq_f32(m0, vld1q_f32(p.add(i)));
            i += 4;
        }
        let mut best = vmaxvq_f32(m0);
        while i < n {
            let v = *p.add(i);
            if v > best {
                best = v;
            }
            i += 1;
        }
        best
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        slice.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    }
}

fn compute_raw_logprob(logits: &[f32], chosen: u32, top_n: usize) -> RawTokenLogprob {
    let max_v = max_f32(logits);
    if !max_v.is_finite() {
        return RawTokenLogprob {
            token_id: chosen,
            logprob: 0.0,
            top_logprobs: Vec::new(),
        };
    }
    let max64 = max_v as f64;
    let mut sum_exp = 0.0f64;
    let mut top: Vec<(u32, f32)> = if top_n > 0 {
        Vec::with_capacity(top_n + 1)
    } else {
        Vec::new()
    };
    let mut min_top = f32::NEG_INFINITY;

    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        sum_exp += ((v as f64) - max64).exp();
        if top_n > 0 && (top.len() < top_n || v > min_top) {
            let tid = i as u32;
            let pos = top
                .binary_search_by(|a| v.total_cmp(&a.1).then_with(|| a.0.cmp(&tid)))
                .unwrap_or_else(|p| p);
            if pos < top_n {
                top.insert(pos, (tid, v));
                if top.len() > top_n {
                    top.pop();
                }
                if top.len() == top_n {
                    min_top = top[top_n - 1].1;
                }
            }
        }
    }

    let log_z = max64 + sum_exp.max(1e-300).ln();
    let chosen_v = logits
        .get(chosen as usize)
        .copied()
        .unwrap_or(f32::NEG_INFINITY);
    let chosen_lp = if chosen_v.is_finite() {
        ((chosen_v as f64) - log_z) as f32
    } else {
        0.0
    };
    let top_logprobs = top
        .into_iter()
        .map(|(tid, v)| (tid, ((v as f64) - log_z) as f32))
        .collect();
    RawTokenLogprob {
        token_id: chosen,
        logprob: chosen_lp,
        top_logprobs,
    }
}

fn exact_screen_margin_for(cfg: &SamplerConfig) -> f32 {
    if cfg.temperature <= 0.0 {
        0.0
    } else if cfg.min_p > 0.0 && cfg.min_p < 1.0 {
        -cfg.min_p.ln() * cfg.temperature
    } else {
        f32::INFINITY
    }
}

fn normalize_candidates_into(cfg: &SamplerConfig, candidates: &mut Vec<(u32, f32)>) {
    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if cfg.top_k > 0 && candidates.len() > cfg.top_k {
        candidates.truncate(cfg.top_k);
    }
    let mut sum: f32 = candidates.iter().map(|c| c.1).sum();
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let cutoff = cfg.top_p * sum;
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for c in candidates.iter() {
            cum += c.1;
            keep += 1;
            if cum >= cutoff {
                break;
            }
        }
        candidates.truncate(keep.max(1));
        sum = cum;
    }
    let inv_sum = 1.0 / sum.max(1e-12);
    for c in candidates.iter_mut() {
        c.1 *= inv_sum;
    }
}

fn build_filtered_dist_into(cfg: &SamplerConfig, candidates: &mut Vec<(u32, f32)>, logits: &[f32]) {
    let inv_temp = 1.0 / cfg.temperature;
    let max_logit = max_f32(logits);
    let logit_floor = max_logit - exact_screen_margin_for(cfg);

    candidates.clear();
    for (i, &v) in logits.iter().enumerate() {
        if v >= logit_floor && v.is_finite() {
            candidates.push((i as u32, ((v - max_logit) * inv_temp).exp()));
        }
    }
    if candidates.is_empty() {
        let mut best_id = 0u32;
        for (i, &v) in logits.iter().enumerate() {
            if v == max_logit {
                best_id = i as u32;
                break;
            }
        }
        candidates.push((best_id, 1.0));
        return;
    }
    normalize_candidates_into(cfg, candidates);
}

fn sample_from_slice(
    cfg: &SamplerConfig,
    candidates: &mut Vec<(u32, f32)>,
    rng: &mut ChaCha8Rng,
    logits: &[f32],
) -> u32 {
    debug_assert!(!logits.is_empty());

    if cfg.temperature <= 0.0 {
        let max_v = max_f32(logits);
        for (i, &v) in logits.iter().enumerate() {
            if v == max_v {
                return i as u32;
            }
        }
        return 0;
    }

    let inv_temp = 1.0 / cfg.temperature;
    let max_logit = max_f32(logits);
    let logit_floor = max_logit - exact_screen_margin_for(cfg);

    candidates.clear();
    for (i, &v) in logits.iter().enumerate() {
        if v >= logit_floor && v.is_finite() {
            candidates.push((i as u32, ((v - max_logit) * inv_temp).exp()));
        }
    }
    if candidates.is_empty() {
        let max_v = max_f32(logits);
        for (i, &v) in logits.iter().enumerate() {
            if v == max_v {
                return i as u32;
            }
        }
        return 0;
    }
    candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    if cfg.top_k > 0 && candidates.len() > cfg.top_k {
        candidates.truncate(cfg.top_k);
    }
    let mut sum: f32 = candidates.iter().map(|c| c.1).sum();
    if cfg.top_p > 0.0 && cfg.top_p < 1.0 {
        let cutoff = cfg.top_p * sum;
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for c in candidates.iter() {
            cum += c.1;
            keep += 1;
            if cum >= cutoff {
                break;
            }
        }
        candidates.truncate(keep.max(1));
        sum = cum;
    }
    let r: f32 = rng.gen::<f32>() * sum;
    let mut cum = 0.0f32;
    for &(id, p) in candidates.iter() {
        cum += p;
        if cum >= r {
            return id;
        }
    }
    candidates.last().map(|c| c.0).unwrap_or(0)
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        Self {
            cfg,
            rng: ChaCha8Rng::seed_from_u64(cfg.seed),
            candidates: Vec::with_capacity(4096),
            prompt_tokens: HashSet::new(),
            gen_counts: HashMap::new(),
            work_logits: Vec::new(),
            tool_constraint: ToolConstraintState::Inactive,
            grammar: None,
            last_logprob: None,
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.cfg.temperature <= 0.0
    }

    /// True if any repetition/presence/frequency penalty is enabled.
    pub fn has_penalties(&self) -> bool {
        self.cfg.presence_penalty != 0.0
            || self.cfg.frequency_penalty != 0.0
            || (self.cfg.repetition_penalty - 1.0).abs() > f32::EPSILON
    }

    /// True if log-probability extraction is requested.
    pub fn wants_logprobs(&self) -> bool {
        self.cfg.logprobs
    }

    /// True if a `tool_choice` logit mask is currently active.
    pub fn has_active_tool_choice_constraint(&self) -> bool {
        !matches!(self.tool_constraint, ToolConstraintState::Inactive)
    }

    /// True if an `llguidance` grammar mask is currently active for this decode step.
    /// Returns `false` during unconstrained text in `tool_choice: auto` until `[TOOL_CALLS]`.
    pub fn has_active_grammar_mask(&self) -> bool {
        self.grammar
            .as_ref()
            .is_some_and(GrammarConstraint::needs_logit_mask)
    }

    /// True when in unconstrained `tool_choice: auto` mode watching for `[TOOL_CALLS]` to
    /// engage the strict tool-call grammar.
    pub fn is_watching_for_tool_trigger(&self) -> bool {
        self.grammar
            .as_ref()
            .is_some_and(GrammarConstraint::is_watching_for_tool_trigger)
    }

    /// Attach a per-session `llguidance` grammar constraint (strictly subsumes `tool_choice`
    /// masking when present).
    pub fn set_grammar(&mut self, grammar: GrammarConstraint) {
        self.grammar = Some(grammar);
        self.tool_constraint = ToolConstraintState::Inactive;
    }

    /// Save a speculative grammar checkpoint before an MTP-3 `draft_chain` rollout.
    pub fn begin_speculative_grammar(&mut self) {
        if let Some(ref mut g) = self.grammar {
            g.begin_speculative();
        }
    }

    /// Advance the grammar speculatively during an MTP-3 draft step.
    /// Returns `false` when drafting should stop after this token (EOS or grammar end).
    pub fn speculative_advance_grammar(&mut self, tok: u32) -> bool {
        match self.grammar {
            Some(ref mut g) => g.speculative_advance(tok),
            None => tok != TOK_EOS,
        }
    }

    /// Check whether a single candidate draft token is allowed by active tool-choice and
    /// `llguidance` grammar constraints.
    pub fn is_draft_token_allowed(&mut self, tok: u32) -> bool {
        if matches!(self.tool_constraint, ToolConstraintState::ForbidTools) && tok == TOK_TOOL_CALLS
        {
            return false;
        }
        if let Some(ref mut g) = self.grammar {
            return g.is_token_allowed(tok);
        }
        true
    }

    /// Roll back all speculative grammar advances after an MTP-3 `draft_chain` completes.
    pub fn rollback_speculative_grammar(&mut self) {
        if let Some(ref mut g) = self.grammar {
            g.rollback_speculative();
        }
    }

    /// True when MTP-3 speculative drafting can safely run for the current decode step.
    /// Forced tool-choice prefixes run 1-token steps until `[TOOL_CALLS]` (+ tool name) is emitted,
    /// then MTP-3 automatically resumes at full speed for the arguments.
    pub fn mtp_allowed(&self) -> bool {
        matches!(
            self.tool_constraint,
            ToolConstraintState::Inactive | ToolConstraintState::ForbidTools
        )
    }

    /// True when the zero-writeback GPU FlashSampling greedy argmax path is bit-exact.
    pub fn can_use_fast_greedy_argmax(&self) -> bool {
        self.cfg.temperature <= 0.0
            && !self.has_penalties()
            && !self.cfg.logprobs
            && !self.has_active_tool_choice_constraint()
            && !self.has_active_grammar_mask()
    }

    /// Configure an optional `tool_choice` logit constraint for this generation.
    pub fn set_tool_choice(
        &mut self,
        choice: &ToolChoice,
        allow_thinking: bool,
        name_tokens: &[u32],
    ) {
        self.tool_constraint = match choice {
            ToolChoice::Auto => ToolConstraintState::Inactive,
            ToolChoice::None => ToolConstraintState::ForbidTools,
            ToolChoice::Required => ToolConstraintState::BeforeToolCall {
                allow_thinking,
                forced_name_tokens: Vec::new(),
            },
            ToolChoice::Named(_) => ToolConstraintState::BeforeToolCall {
                allow_thinking,
                forced_name_tokens: name_tokens.to_vec(),
            },
        };
    }

    /// Record prompt tokens for `repetition_penalty` (no-op when `repetition_penalty == 1.0`).
    pub fn seed_prompt_tokens(&mut self, prompt_ids: &[u32]) {
        if (self.cfg.repetition_penalty - 1.0).abs() <= f32::EPSILON {
            return;
        }
        self.prompt_tokens.clear();
        self.prompt_tokens.reserve(prompt_ids.len().min(65_536));
        for &tok in prompt_ids {
            self.prompt_tokens.insert(tok);
        }
    }

    /// Record one committed/emitted output token for penalties and tool-choice state transitions.
    pub fn record_generated_token(&mut self, tok: u32) {
        if self.has_penalties() {
            *self.gen_counts.entry(tok).or_insert(0) += 1;
        }
        let next_state = match &mut self.tool_constraint {
            ToolConstraintState::Inactive | ToolConstraintState::ForbidTools => None,
            ToolConstraintState::BeforeToolCall {
                forced_name_tokens, ..
            } => {
                if tok == TOK_THINK {
                    Some(ToolConstraintState::InThinking {
                        forced_name_tokens: std::mem::take(forced_name_tokens),
                    })
                } else if tok == TOK_TOOL_CALLS {
                    if forced_name_tokens.is_empty() {
                        Some(ToolConstraintState::Inactive)
                    } else {
                        Some(ToolConstraintState::EmittingToolName {
                            tokens: std::mem::take(forced_name_tokens),
                            pos: 0,
                        })
                    }
                } else {
                    None
                }
            }
            ToolConstraintState::InThinking { forced_name_tokens } => {
                if tok == TOK_END_THINK {
                    Some(ToolConstraintState::MustEmitToolCalls {
                        forced_name_tokens: std::mem::take(forced_name_tokens),
                    })
                } else {
                    None
                }
            }
            ToolConstraintState::MustEmitToolCalls { forced_name_tokens } => {
                if tok == TOK_TOOL_CALLS {
                    if forced_name_tokens.is_empty() {
                        Some(ToolConstraintState::Inactive)
                    } else {
                        Some(ToolConstraintState::EmittingToolName {
                            tokens: std::mem::take(forced_name_tokens),
                            pos: 0,
                        })
                    }
                } else {
                    None
                }
            }
            ToolConstraintState::EmittingToolName { tokens, pos } => {
                *pos += 1;
                if *pos >= tokens.len() {
                    Some(ToolConstraintState::Inactive)
                } else {
                    None
                }
            }
        };
        if let Some(st) = next_state {
            self.tool_constraint = st;
        }
        if let Some(ref mut g) = self.grammar {
            g.consume_token(tok);
        }
    }

    /// Take the `RawTokenLogprob` computed during the most recent `sample` / `verify_draft_proposal`.
    pub fn take_last_logprob(&mut self) -> Option<RawTokenLogprob> {
        self.last_logprob.take()
    }

    /// Logit margin below max_logit needed for exact filtered sampling (`0.0` for greedy,
    /// `-min_p.ln() * temp` when `min_p in (0, 1)`, or `INFINITY` when no min_p truncation is active).
    pub fn exact_screen_margin(&self) -> f32 {
        exact_screen_margin_for(&self.cfg)
    }

    /// Populate `self.work_logits` with penalized/masked logits when any transform is active.
    /// Returns `(used_work_logits, any_allowed_in_range)`.
    fn prepare_work_logits(&mut self, logits: &[f32], apply_masks: bool) -> (bool, bool) {
        let do_pen = self.has_penalties();
        let do_tool_mask = apply_masks && self.has_active_tool_choice_constraint();
        let do_grammar_mask = apply_masks && self.has_active_grammar_mask();
        if !do_pen && !do_tool_mask && !do_grammar_mask {
            return (false, true);
        }
        self.work_logits.clear();
        self.work_logits.extend_from_slice(logits);
        let n = self.work_logits.len();

        if do_pen {
            let rep = self.cfg.repetition_penalty;
            if (rep - 1.0).abs() > f32::EPSILON && rep > 0.0 {
                // Apply repetition_penalty once to every distinct token in prompt ∪ generated.
                for &tid in &self.prompt_tokens {
                    let idx = tid as usize;
                    if idx < n {
                        let v = &mut self.work_logits[idx];
                        if *v > 0.0 {
                            *v /= rep;
                        } else {
                            *v *= rep;
                        }
                    }
                }
                for &tid in self.gen_counts.keys() {
                    if !self.prompt_tokens.contains(&tid) {
                        let idx = tid as usize;
                        if idx < n {
                            let v = &mut self.work_logits[idx];
                            if *v > 0.0 {
                                *v /= rep;
                            } else {
                                *v *= rep;
                            }
                        }
                    }
                }
            }

            let pres = self.cfg.presence_penalty;
            let freq = self.cfg.frequency_penalty;
            if pres != 0.0 || freq != 0.0 {
                for (&tid, &cnt) in &self.gen_counts {
                    let idx = tid as usize;
                    if idx < n && cnt > 0 {
                        self.work_logits[idx] -= pres + freq * (cnt as f32);
                    }
                }
            }
        }

        if do_tool_mask {
            match &self.tool_constraint {
                ToolConstraintState::Inactive => {}
                ToolConstraintState::ForbidTools => {
                    let idx = TOK_TOOL_CALLS as usize;
                    if idx < n {
                        self.work_logits[idx] = f32::NEG_INFINITY;
                    }
                }
                ToolConstraintState::BeforeToolCall { allow_thinking, .. } => {
                    let tc_idx = TOK_TOOL_CALLS as usize;
                    let th_idx = TOK_THINK as usize;
                    let tc_val = self.work_logits.get(tc_idx).copied();
                    let th_val = if *allow_thinking {
                        self.work_logits.get(th_idx).copied()
                    } else {
                        None
                    };
                    self.work_logits.fill(f32::NEG_INFINITY);
                    if let Some(v) = tc_val {
                        self.work_logits[tc_idx] = v;
                    }
                    if let Some(v) = th_val {
                        self.work_logits[th_idx] = v;
                    }
                }
                ToolConstraintState::InThinking { .. } => {
                    let idx = TOK_EOS as usize;
                    if idx < n {
                        self.work_logits[idx] = f32::NEG_INFINITY;
                    }
                }
                ToolConstraintState::MustEmitToolCalls { .. } => {
                    let idx = TOK_TOOL_CALLS as usize;
                    if let Some(&v) = self.work_logits.get(idx) {
                        self.work_logits.fill(f32::NEG_INFINITY);
                        self.work_logits[idx] = v;
                    }
                }
                ToolConstraintState::EmittingToolName { tokens, pos } => {
                    if let Some(&tid) = tokens.get(*pos) {
                        let idx = tid as usize;
                        if let Some(&v) = self.work_logits.get(idx) {
                            self.work_logits.fill(f32::NEG_INFINITY);
                            self.work_logits[idx] = v;
                        }
                    }
                }
            }
        }

        let any_allowed = if do_grammar_mask {
            if let Some(ref mut g) = self.grammar {
                g.apply_mask_to_logits(&mut self.work_logits)
            } else {
                true
            }
        } else {
            true
        };

        (true, any_allowed)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        debug_assert!(!logits.is_empty());
        let (used_work, _) = self.prepare_work_logits(logits, true);
        let eff = if used_work {
            &self.work_logits[..]
        } else {
            logits
        };
        let tok = sample_from_slice(&self.cfg, &mut self.candidates, &mut self.rng, eff);
        self.last_logprob = if self.cfg.logprobs {
            Some(compute_raw_logprob(eff, tok, self.cfg.top_logprobs))
        } else {
            None
        };
        tok
    }

    /// Sample an exact draft proposal `(token, q(token), sparse q support)` from `draft_logits`
    /// for mathematically lossless (`L-Dist`) speculative decoding at any temperature!
    ///
    /// Returns `None` when a grammar mask is active and zero allowed tokens fall inside
    /// `0..draft_logits.len()` (e.g., FR-Spec 32K doesn't cover a required rare token), so
    /// callers can stop speculative drafting cleanly and let the full-vocab target pick it.
    pub fn try_sample_draft(&mut self, draft_logits: &[f32]) -> Option<DraftProposal> {
        debug_assert!(!draft_logits.is_empty());
        let (used_work, any_allowed) = self.prepare_work_logits(draft_logits, true);
        if !any_allowed {
            return None;
        }
        let eff = if used_work {
            &self.work_logits[..]
        } else {
            draft_logits
        };
        if self.cfg.temperature <= 0.0 {
            return Some(DraftProposal::greedy_from_logits(eff));
        }
        build_filtered_dist_into(&self.cfg, &mut self.candidates, eff);
        let q_max = self.candidates.first().map(|c| c.1).unwrap_or(1.0);
        let r: f32 = self.rng.gen::<f32>();
        let mut cum = 0.0f32;
        let mut chosen = self.candidates.last().copied().unwrap_or((0, 1.0));
        for &(id, p) in &self.candidates {
            cum += p;
            if cum >= r {
                chosen = (id, p);
                break;
            }
        }
        let mut support = self.candidates.clone();
        support.sort_unstable_by_key(|&(id, _)| id);
        Some(DraftProposal {
            token: chosen.0,
            prob: chosen.1,
            confidence: q_max,
            support,
        })
    }

    /// Sample an exact draft proposal `(token, q(token), sparse q support)` from `draft_logits`
    /// for mathematically lossless (`L-Dist`) speculative decoding at any temperature!
    pub fn sample_draft(&mut self, draft_logits: &[f32]) -> DraftProposal {
        self.try_sample_draft(draft_logits)
            .unwrap_or_else(|| DraftProposal::greedy_from_logits(draft_logits))
    }

    /// Stage 6: Strictly lossless speculative rejection sampling (Leviathan et al., ICML '23).
    /// - When `temp <= 0` (greedy): accepts iff `draft.token == argmax(target_logits)`.
    /// - When `temp > 0` (stochastic): computes exact filtered target distribution `p(x)`,
    ///   accepts `draft.token` with `min(1, p(d) / q(d))`, and on rejection samples from the
    ///   EXACT residual distribution `norm(max(0, p(x) - q(x)))` -> provably identical to
    ///   sampling directly from `p(x)`!
    pub fn verify_draft_proposal(
        &mut self,
        draft: &DraftProposal,
        target_logits: &[f32],
    ) -> Result<u32, u32> {
        if self.cfg.temperature <= 0.0 {
            let target_tok = self.sample(target_logits);
            if target_tok == draft.token {
                return Ok(draft.token);
            } else {
                return Err(target_tok);
            }
        }

        let (used_work, _) = self.prepare_work_logits(target_logits, true);
        let eff = if used_work {
            &self.work_logits[..]
        } else {
            target_logits
        };

        // Exact normalized target distribution `p(x)` over filtered support.
        build_filtered_dist_into(&self.cfg, &mut self.candidates, eff);
        let p_draft = self
            .candidates
            .iter()
            .find(|&&(id, _)| id == draft.token)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);

        let q_draft = draft.prob;
        let accept_prob = if q_draft <= 0.0 {
            if p_draft > 0.0 {
                1.0
            } else {
                0.0
            }
        } else {
            (p_draft / q_draft).min(1.0)
        };

        let result = if self.rng.gen::<f32>() < accept_prob {
            Ok(draft.token)
        } else {
            // Exact residual distribution: r(x) = max(0, p(x) - q(x)) / sum_y max(0, p(y) - q(y))
            let mut res_sum = 0.0f32;
            for &(id, p_val) in &self.candidates {
                let q_val = draft.prob_of(id);
                let diff = p_val - q_val;
                if diff > 0.0 {
                    res_sum += diff;
                }
            }
            if res_sum > 1e-12 {
                let r: f32 = self.rng.gen::<f32>() * res_sum;
                let mut cum = 0.0f32;
                let mut last_pos = self.candidates[0].0;
                let mut picked = None;
                for &(id, p_val) in &self.candidates {
                    let q_val = draft.prob_of(id);
                    let diff = p_val - q_val;
                    if diff > 0.0 {
                        last_pos = id;
                        cum += diff;
                        if cum >= r {
                            picked = Some(id);
                            break;
                        }
                    }
                }
                Err(picked.unwrap_or(last_pos))
            } else {
                // Degenerate float-rounding fallback when p == q everywhere
                let r: f32 = self.rng.gen::<f32>();
                let mut cum = 0.0f32;
                let mut picked = None;
                for &(id, p_val) in &self.candidates {
                    cum += p_val;
                    if cum >= r {
                        picked = Some(id);
                        break;
                    }
                }
                Err(picked.unwrap_or_else(|| self.candidates.last().map(|c| c.0).unwrap_or(0)))
            }
        };

        let chosen = match result {
            Ok(t) | Err(t) => t,
        };
        self.last_logprob = if self.cfg.logprobs {
            Some(compute_raw_logprob(eff, chosen, self.cfg.top_logprobs))
        } else {
            None
        };
        result
    }

    #[allow(dead_code)]
    pub fn next_seed(&mut self) -> u32 {
        self.rng.gen::<u32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        assert_eq!(s.sample(&[-1.0, 2.5, 2.4, 0.0]), 1);
    }

    #[test]
    fn min_p_filters_tail() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_p: 1.0,
            min_p: 0.1,
            top_k: 0,
            seed: 7,
            ..Default::default()
        });
        for _ in 0..20 {
            assert_eq!(s.sample(&[0.0, 0.0, 10.0, 0.0]), 2);
        }
    }

    #[test]
    fn speculative_rejection_sampling_is_distributionally_exact() {
        // Test BOTH a mismatched stochastic drafter (q != p) AND a Dirac-delta drafter!
        // Under exact Leviathan et al. residual sampling, the empirical output distribution
        // must match target p(x) within Monte Carlo error (< 0.008 over 120k draws).
        let target_logits = [2.0f32, 1.5, 0.8, 0.1, -0.5, -2.0];
        let draft_logits = [0.2f32, 2.4, -0.3, 1.6, 0.5, -1.0];
        let cfg = SamplerConfig {
            temperature: 0.85,
            top_p: 0.95,
            min_p: 0.01,
            top_k: 0,
            seed: 12345,
            ..Default::default()
        };
        let mut ref_cands = Vec::new();
        build_filtered_dist_into(&cfg, &mut ref_cands, &target_logits);
        let mut expected = [0.0f64; 6];
        for &(id, p) in &ref_cands {
            expected[id as usize] = p as f64;
        }

        // Case 1: Stochastic drafter q != p
        let mut s = Sampler::new(cfg);
        let n = 120_000usize;
        let mut counts = [0usize; 6];
        for _ in 0..n {
            let prop = s.sample_draft(&draft_logits);
            let out = match s.verify_draft_proposal(&prop, &target_logits) {
                Ok(t) | Err(t) => t,
            };
            counts[out as usize] += 1;
        }
        for i in 0..6 {
            let emp = counts[i] as f64 / n as f64;
            assert!(
                (emp - expected[i]).abs() < 0.008,
                "stochastic mismatch at tok {i}: emp={emp:.5} vs expected={:.5}",
                expected[i]
            );
        }

        // Case 2: Deterministic Dirac-delta drafter (proposes token 0 always!)
        let mut counts2 = [0usize; 6];
        let dirac = DraftProposal::greedy(0);
        for _ in 0..n {
            let out = match s.verify_draft_proposal(&dirac, &target_logits) {
                Ok(t) | Err(t) => t,
            };
            counts2[out as usize] += 1;
        }
        for i in 0..6 {
            let emp = counts2[i] as f64 / n as f64;
            assert!(
                (emp - expected[i]).abs() < 0.008,
                "dirac mismatch at tok {i}: emp={emp:.5} vs expected={:.5}",
                expected[i]
            );
        }
    }

    #[test]
    fn presence_and_frequency_penalties_adjust_logits_deterministically() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            presence_penalty: 0.5,
            frequency_penalty: 0.75,
            ..Default::default()
        });
        assert!(s.has_penalties());
        assert!(!s.can_use_fast_greedy_argmax());

        // Initially no generated tokens -> picks argmax (token 0, logit 3.0)
        let logits = [3.0f32, 2.6, 1.5, 0.0];
        assert_eq!(s.sample(&logits), 0);
        s.record_generated_token(0);

        // After 1 occurrence of token 0: logit[0] = 3.0 - (0.5 + 0.75*1) = 1.75 < logit[1] = 2.6
        assert_eq!(s.sample(&logits), 1);
        s.record_generated_token(1);

        // After 1 occurrence of token 1 too: logit[0]=1.75, logit[1]=1.35, logit[2]=1.5 -> picks 0
        assert_eq!(s.sample(&logits), 0);
        s.record_generated_token(0);

        // After 2 occurrences of token 0: logit[0] = 3.0 - (0.5 + 0.75*2) = 1.0 < logit[2] = 1.5
        assert_eq!(s.sample(&logits), 2);
    }

    #[test]
    fn repetition_penalty_handles_positive_and_negative_logits_without_double_applying() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..Default::default()
        });
        s.seed_prompt_tokens(&[0, 2]);
        // Token 0 seen in prompt AND generated must only be penalized once!
        s.record_generated_token(0);
        // logits: [2.0, 1.5, -1.0, -1.5]
        // penalized: [2.0/2.0=1.0, 1.5, -1.0*2.0=-2.0, -1.5]
        let logits = [2.0f32, 1.5, -1.0, -1.5];
        assert_eq!(s.sample(&logits), 1);

        // Check negative-logit penalty: token 2 (-1.0 -> -2.0) drops below token 3 (-1.5)
        let neg_logits = [-10.0f32, -10.0, -1.0, -1.5];
        assert_eq!(s.sample(&neg_logits), 3);
    }

    #[test]
    fn exact_logprobs_and_top_logprobs_match_log_softmax() {
        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 3,
            ..Default::default()
        });
        assert!(s.wants_logprobs());
        assert!(!s.can_use_fast_greedy_argmax());

        // Tie between token 1 and token 3 at logit 2.0 -> deterministic tie-break picks smaller ID 1
        let logits = [1.0f32, 2.0, 0.0, 2.0, -1.0];
        let tok = s.sample(&logits);
        assert_eq!(tok, 1);

        let lp = s.take_last_logprob().expect("logprob must be recorded");
        assert_eq!(lp.token_id, 1);
        assert_eq!(lp.top_logprobs.len(), 3);
        assert_eq!(lp.top_logprobs[0].0, 1);
        assert_eq!(lp.top_logprobs[1].0, 3);
        assert_eq!(lp.top_logprobs[2].0, 0);

        let log_z = logits.iter().map(|&v| (v as f64).exp()).sum::<f64>().ln();
        let expected_lp1 = (2.0f64 - log_z) as f32;
        assert!((lp.logprob - expected_lp1).abs() < 1e-6);
        assert!((lp.top_logprobs[0].1 - expected_lp1).abs() < 1e-6);
        assert!((lp.top_logprobs[1].1 - expected_lp1).abs() < 1e-6);
    }

    #[test]
    fn tool_choice_constraints_enforce_none_required_and_named() {
        let mut logits = vec![0.0f32; 64];
        logits[TOK_TOOL_CALLS as usize] = 10.0;
        logits[50] = 5.0;

        // 1. ToolChoice::None forbids TOK_TOOL_CALLS
        let mut s_none = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        s_none.set_tool_choice(&ToolChoice::None, false, &[]);
        assert!(!s_none.can_use_fast_greedy_argmax());
        assert!(s_none.mtp_allowed());
        assert_eq!(s_none.sample(&logits), 50);

        // 2. ToolChoice::Required without thinking forces TOK_TOOL_CALLS immediately, then releases
        let mut logits_text = vec![0.0f32; 64];
        logits_text[50] = 9.0;
        logits_text[TOK_TOOL_CALLS as usize] = 1.0;
        let mut s_req = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        s_req.set_tool_choice(&ToolChoice::Required, false, &[]);
        assert!(!s_req.mtp_allowed());
        assert_eq!(s_req.sample(&logits_text), TOK_TOOL_CALLS);
        s_req.record_generated_token(TOK_TOOL_CALLS);
        assert!(!s_req.has_active_tool_choice_constraint());
        assert!(s_req.mtp_allowed());
        assert_eq!(s_req.sample(&logits_text), 50);

        // 3. ToolChoice::Named with thinking: allows [THINK], forbids EOS inside thinking,
        // forces [TOOL_CALLS] after [/THINK], forces name tokens [40, 41], then releases!
        let mut s_named = Sampler::new(SamplerConfig {
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 2,
            ..Default::default()
        });
        s_named.set_tool_choice(&ToolChoice::Named("fn".into()), true, &[40, 41]);
        let mut l = vec![0.0f32; 64];
        l[50] = 10.0;
        l[TOK_THINK as usize] = 3.0;
        l[TOK_TOOL_CALLS as usize] = 1.0;
        assert_eq!(s_named.sample(&l), TOK_THINK);
        s_named.record_generated_token(TOK_THINK);

        // During thinking, TOK_EOS is forbidden
        let mut l_think = vec![0.0f32; 64];
        l_think[TOK_EOS as usize] = 12.0;
        l_think[TOK_END_THINK as usize] = 2.0;
        assert_eq!(s_named.sample(&l_think), TOK_END_THINK);
        s_named.record_generated_token(TOK_END_THINK);

        // Right after [/THINK], TOK_TOOL_CALLS is forced (and logprob is finite 0.0!)
        assert_eq!(s_named.sample(&logits_text), TOK_TOOL_CALLS);
        let lp = s_named.take_last_logprob().unwrap();
        assert!(lp.logprob.is_finite());
        assert!((lp.logprob - 0.0).abs() < 1e-6);
        s_named.record_generated_token(TOK_TOOL_CALLS);

        // Next two tokens forced to [40, 41]
        assert_eq!(s_named.sample(&logits_text), 40);
        s_named.record_generated_token(40);
        assert_eq!(s_named.sample(&logits_text), 41);
        s_named.record_generated_token(41);

        // Constraint is now released
        assert!(!s_named.has_active_tool_choice_constraint());
        assert!(s_named.mtp_allowed());
        assert_eq!(s_named.sample(&logits_text), 50);
    }

    #[test]
    fn speculative_verify_matches_sample_with_penalties_and_logprobs() {
        let cfg = SamplerConfig {
            temperature: 0.0,
            presence_penalty: 1.5,
            logprobs: true,
            top_logprobs: 2,
            ..Default::default()
        };
        let mut s_ref = Sampler::new(cfg);
        let mut s_mtp = Sampler::new(cfg);
        s_ref.record_generated_token(0);
        s_mtp.record_generated_token(0);

        let logits = [3.0f32, 2.2, 0.5, -1.0];
        let ref_tok = s_ref.sample(&logits);
        let ref_lp = s_ref.take_last_logprob().unwrap();
        assert_eq!(ref_tok, 1);

        // Draft proposes token 0 (wrong after penalty) -> rejected with exact correction token 1
        let bad_draft = DraftProposal::greedy(0);
        assert_eq!(s_mtp.verify_draft_proposal(&bad_draft, &logits), Err(1));
        assert_eq!(s_mtp.take_last_logprob().unwrap(), ref_lp);

        // Draft proposes token 1 (correct) -> accepted with identical logprob
        let good_draft = DraftProposal::greedy(1);
        assert_eq!(s_mtp.verify_draft_proposal(&good_draft, &logits), Ok(1));
        assert_eq!(s_mtp.take_last_logprob().unwrap(), ref_lp);
    }

    #[test]
    fn constrained_grammar_mtp3_speculative_verify_is_bit_exact_to_single_step() {
        use crate::constrained::{
            build_parser_factory, build_test_byte_tok_env, compile_with_factory, ConstrainedSpec,
        };

        let env = build_test_byte_tok_env();
        let factory = build_parser_factory(&env).expect("factory");
        let spec = ConstrainedSpec {
            json_schema: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "ok": { "type": "boolean" },
                    "n": { "type": "integer", "minimum": 1, "maximum": 9 }
                },
                "required": ["ok", "n"],
                "additionalProperties": false
            })),
            ..Default::default()
        };
        let compiled = compile_with_factory(&factory, &spec).expect("compile");
        let vocab = 38 + 256;

        // Deterministic synthetic target logits per token position (deliberately giving high
        // scores to invalid tokens too, so grammar masking actively steers every step).
        let target_logits_for = |step: usize| -> Vec<f32> {
            let mut l = vec![-2.0f32; vocab];
            for (i, slot) in l.iter_mut().enumerate() {
                let h = ((step as u64)
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add((i as u64).wrapping_mul(1442695040888963407)))
                    >> 32;
                *slot = ((h % 1000) as f32) / 100.0 - 5.0;
            }
            // Gently prefer ending cleanly once past the JSON body
            if step >= 18 {
                l[TOK_EOS as usize] = 9.0;
            }
            l
        };

        let cfg = SamplerConfig {
            temperature: 0.0,
            logprobs: true,
            top_logprobs: 3,
            ..Default::default()
        };

        // Path A: 1-token reference decode
        let mut s_ref = Sampler::new(cfg);
        s_ref.set_grammar(compiled.instantiate(false));
        assert!(!s_ref.can_use_fast_greedy_argmax());
        assert!(s_ref.mtp_allowed());

        let mut ref_toks = Vec::new();
        let mut ref_lps = Vec::new();
        for step in 0..64 {
            let logits = target_logits_for(step);
            let tok = s_ref.sample(&logits);
            ref_lps.push(s_ref.take_last_logprob().unwrap());
            ref_toks.push(tok);
            if tok == TOK_EOS {
                break;
            }
            s_ref.record_generated_token(tok);
        }
        assert_eq!(*ref_toks.last().unwrap(), TOK_EOS);
        let ref_bytes: Vec<u8> = ref_toks[..ref_toks.len() - 1]
            .iter()
            .map(|&t| (t - 38) as u8)
            .collect();
        let parsed: serde_json::Value =
            serde_json::from_slice(&ref_bytes).expect("must be strictly valid JSON");
        assert!(parsed["ok"].is_boolean());
        assert!(parsed["n"].is_i64());

        // Path B: MTP-3 speculative draft (with perturbed draft logits causing mix of accepts
        // & rejects) + speculative rollback + verify_draft_proposal!
        let mut s_mtp = Sampler::new(cfg);
        s_mtp.set_grammar(compiled.instantiate(false));

        let mut mtp_toks = Vec::new();
        let mut mtp_lps = Vec::new();
        let mut pos = 0usize;
        while pos < 64 {
            let mut proposals = Vec::new();
            s_mtp.begin_speculative_grammar();
            for d in 0..3 {
                let mut draft_logits = target_logits_for(pos + d);
                // Perturb every other draft step so we test BOTH accepts and rejects!
                if (pos + d) % 2 == 1 {
                    draft_logits.reverse();
                }
                let Some(prop) = s_mtp.try_sample_draft(&draft_logits) else {
                    break;
                };
                let tok = prop.token;
                proposals.push(prop);
                if !s_mtp.speculative_advance_grammar(tok) {
                    break;
                }
            }
            s_mtp.rollback_speculative_grammar();

            let mut rejected = false;
            let mut stopped = false;
            for prop in &proposals {
                let t_logits = target_logits_for(pos);
                match s_mtp.verify_draft_proposal(prop, &t_logits) {
                    Ok(tok) => {
                        mtp_lps.push(s_mtp.take_last_logprob().unwrap());
                        mtp_toks.push(tok);
                        pos += 1;
                        if tok == TOK_EOS {
                            stopped = true;
                            break;
                        }
                        s_mtp.record_generated_token(tok);
                    }
                    Err(corr) => {
                        mtp_lps.push(s_mtp.take_last_logprob().unwrap());
                        mtp_toks.push(corr);
                        pos += 1;
                        rejected = true;
                        if corr == TOK_EOS {
                            stopped = true;
                        } else {
                            s_mtp.record_generated_token(corr);
                        }
                        break;
                    }
                }
            }
            if stopped {
                break;
            }
            if !rejected {
                // Bonus token after full draft accept
                let t_logits = target_logits_for(pos);
                let bonus = s_mtp.sample(&t_logits);
                mtp_lps.push(s_mtp.take_last_logprob().unwrap());
                mtp_toks.push(bonus);
                pos += 1;
                if bonus == TOK_EOS {
                    break;
                }
                s_mtp.record_generated_token(bonus);
            }
        }

        // Bit-exact parity: identical token sequence AND identical logprobs!
        assert_eq!(mtp_toks, ref_toks);
        assert_eq!(mtp_lps, ref_lps);
    }

    #[test]
    fn auto_tools_grammar_keeps_fast_greedy_until_tool_calls_token() {
        use crate::constrained::{
            build_parser_factory, build_test_byte_tok_env, compile_with_factory, ConstrainedSpec,
            ToolGrammarSpec,
        };

        let env = build_test_byte_tok_env();
        let factory = build_parser_factory(&env).expect("factory");
        let spec = ConstrainedSpec {
            tools: vec![ToolGrammarSpec {
                name: "ping".into(),
                parameters: serde_json::json!({"type": "object", "properties": {}, "additionalProperties": false}),
                strict: true,
            }],
            tools_required: false,
            forbid_tools: false,
            allow_parallel_tools: false,
            json_schema: None,
        };
        let compiled = compile_with_factory(&factory, &spec).expect("compile");

        let mut s = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        s.set_grammar(compiled.instantiate(true));
        assert!(s.can_use_fast_greedy_argmax());
        assert!(s.is_watching_for_tool_trigger());

        s.record_generated_token(38 + b'H' as u32);
        assert!(s.can_use_fast_greedy_argmax());

        // Triggering [TOOL_CALLS] switches immediately to strict grammar masking
        s.record_generated_token(TOK_TOOL_CALLS);
        assert!(!s.can_use_fast_greedy_argmax());
        assert!(s.has_active_grammar_mask());
        assert!(!s.is_watching_for_tool_trigger());

        // First byte of tool name must be 'p'
        let mut logits = vec![0.0f32; 38 + 256];
        logits[38 + b'z' as usize] = 10.0;
        logits[38 + b'p' as usize] = 1.0;
        assert_eq!(s.sample(&logits), 38 + b'p' as u32);
    }

    #[test]
    fn sam_dirac_proposal_is_distributionally_exact_under_stochastic_sampling() {
        // Verify that a Dirac-delta SAM proposal (`DraftProposal::greedy(tok)`, where q(tok)=1)
        // produces the exact same target distribution P(x) under `verify_draft_proposal` at
        // temp > 0 as direct sampling from `target_logits` (L-Dist lossless guarantee).
        let target_logits = vec![2.1f32, 1.4, 0.7, 0.2, -0.5, -1.2];
        let cfg = SamplerConfig {
            temperature: 0.65,
            top_p: 0.95,
            min_p: 0.0,
            top_k: 0,
            seed: 777,
            ..Default::default()
        };
        let mut ref_dist = Vec::new();
        build_filtered_dist_into(&cfg, &mut ref_dist, &target_logits);
        let mut expected = [0.0f64; 6];
        for (id, p) in ref_dist {
            expected[id as usize] = p as f64;
        }

        // Test BOTH a high-probability SAM token (0) and a low-probability SAM token (3).
        for sam_tok in [0u32, 3u32] {
            let mut s = Sampler::new(cfg);
            let mut counts = [0u64; 6];
            let n_draws = 120_000u64;
            let prop = DraftProposal::greedy(sam_tok);
            for _ in 0..n_draws {
                let tok = match s.verify_draft_proposal(&prop, &target_logits) {
                    Ok(t) | Err(t) => t,
                };
                counts[tok as usize] += 1;
            }
            for i in 0..6 {
                let emp = counts[i] as f64 / n_draws as f64;
                assert!(
                    (emp - expected[i]).abs() < 0.008,
                    "SAM tok={sam_tok} bin {i}: empirical {emp:.4} vs expected {:.4}",
                    expected[i]
                );
            }
        }
    }
}
