//! Token-level constrained decoding powered by `llguidance` for Mistral 5 (Tekken v15).
//!
//! Enforces JSON Schema (`response_format`, `text.format`, `output_config.format`) and
//! Mistral 5 native tool calls (`[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}`) via
//! deterministic sampling-stage logit masks (`-inf` on disallowed tokens), while:
//! - Layering on top of Mistral's `[MODEL_SETTINGS]` prompt conditioning (never replacing it)
//! - Allowing optional `[THINK]...[/THINK]` reasoning before JSON or tool calls
//! - Keeping `tool_choice: auto` completely unconstrained (zero overhead, full FlashSampling)
//!   until `[TOOL_CALLS]` is emitted
//! - Supporting exact speculative rollback for bit-exact MTP-3 (`L-Exact` / `L-Dist`) parity
//! - Bounding parser memory/fuel via `ParserLimits` and lazy `TokTrie` initialization

use std::collections::HashSet;
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, bail, ensure, Context, Result};
use llguidance::api::{GrammarWithLexer, ParserLimits, TopLevelGrammar};
use llguidance::toktrie::{
    ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv,
};
use llguidance::{Matcher, ParserFactory};

use crate::tokenizer::{
    TekkenTokenizer, TOK_ARGS, TOK_BOS, TOK_CALL_ID, TOK_END_THINK, TOK_EOS, TOK_PAD, TOK_THINK,
    TOK_TOOL_CALLS, TOK_UNK,
};

/// Bounded `llguidance` parser limits calibrated for Apple Silicon unified-memory machines.
pub fn default_parser_limits() -> ParserLimits {
    ParserLimits {
        max_items_in_row: 2_000,
        initial_lexer_fuel: 1_000_000,
        step_lexer_fuel: 200_000,
        step_max_items: 50_000,
        max_lexer_states: 128_000,
        max_grammar_size: 500_000,
        precompute_large_lexemes: true,
        verbose_errors: false,
    }
}

/// `toktrie::TokenizerEnv` adapter over `mist`'s bit-exact Tekken v15 BPE tokenizer.
struct TekkenTokEnv {
    tokenizer: Arc<TekkenTokenizer>,
    trie: TokTrie,
}

impl TekkenTokEnv {
    fn new(tokenizer: Arc<TekkenTokenizer>) -> Self {
        let vocab_size = tokenizer.vocab_size;
        let mut words: Vec<Vec<u8>> = Vec::with_capacity(vocab_size);
        let mut seen_specials: HashSet<Vec<u8>> = HashSet::new();

        for id in 0..vocab_size {
            let tid = id as u32;
            if tid < tokenizer.num_special_tokens {
                let mut bytes = Vec::with_capacity(32);
                bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
                if let Some((s, _is_ctrl)) = tokenizer.special_token_str(tid) {
                    if !s.is_empty() {
                        bytes.extend_from_slice(s.as_bytes());
                    } else {
                        bytes.extend_from_slice(format!("<SPECIAL_{tid}>").as_bytes());
                    }
                } else {
                    bytes.extend_from_slice(format!("<SPECIAL_{tid}>").as_bytes());
                }
                if !seen_specials.insert(bytes.clone()) {
                    bytes.clear();
                    bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
                    bytes.extend_from_slice(format!("<SPECIAL_ID_{tid}>").as_bytes());
                    seen_specials.insert(bytes.clone());
                }
                words.push(bytes);
            } else if let Some(b) = tokenizer.token_bytes(tid) {
                words.push(b.to_vec());
            } else {
                // Unused tail slot (e.g., padded vocab): mark as unreachable special token.
                let mut bytes = Vec::with_capacity(24);
                bytes.push(TokTrie::SPECIAL_TOKEN_MARKER);
                bytes.extend_from_slice(format!("<UNUSED_{tid}>").as_bytes());
                words.push(bytes);
            }
        }

        let info = TokRxInfo {
            vocab_size: vocab_size as u32,
            tok_eos: TOK_EOS,
            tok_bos: Some(TOK_BOS),
            tok_pad: Some(TOK_PAD),
            tok_unk: Some(TOK_UNK),
            tok_end_of_turn: None,
        };
        let trie = TokTrie::from(&info, &words);
        Self { tokenizer, trie }
    }
}

impl TokenizerEnv for TekkenTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        if let Ok(text) = std::str::from_utf8(s) {
            self.tokenizer.encode_ordinary(text)
        } else {
            self.trie.greedy_tokenize(s)
        }
    }

    /// Return `false` so `llguidance` computes the full `TokTrie` valid-token mask rather than
    /// collapsing forced byte runs into a single canonical token via `tokenize_bytes`. This
    /// preserves Mistral 5's exact BPE logit distribution across all valid grammar-conforming
    /// tokenizations (even across context-dependent Tekken pretokenization boundaries).
    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

/// Build a `ParserFactory` configured with bounded limits and quiet logging.
pub fn build_parser_factory(tok_env: &TokEnv) -> Result<ParserFactory> {
    let mut factory = ParserFactory::new_simple(tok_env)?;
    factory.quiet();
    *factory.limits_mut() = default_parser_limits();
    Ok(factory)
}

/// Schema specification for one callable tool in a Mistral 5 tool-call grammar.
#[derive(Debug, Clone)]
pub struct ToolGrammarSpec {
    pub name: String,
    /// JSON Schema for the tool's `parameters` / `input_schema` object.
    pub parameters: serde_json::Value,
    /// If `true` (e.g. OpenAI/Anthropic `strict: true`), schema compilation failures reject
    /// the request (`400 Bad Request`). If `false`, uncompilable quirky schemas fall back
    /// per-tool to `{"type": "object"}` while still enforcing exact tool names and valid JSON.
    pub strict: bool,
}

/// High-level request constraint specification compiled into a `CompiledConstraint`.
#[derive(Debug, Clone, Default)]
pub struct ConstrainedSpec {
    /// Optional JSON Schema (`response_format`, `text.format`, `output_config.format`).
    pub json_schema: Option<serde_json::Value>,
    /// Allowed callable tools and their parameter schemas.
    pub tools: Vec<ToolGrammarSpec>,
    /// When `true` (`tool_choice: required` / `named` / `any` / `tool`), the model MUST emit
    /// at least one tool call (after optional `[THINK]...[/THINK]`).
    pub tools_required: bool,
    /// When `true` (`tool_choice: none`), `[TOOL_CALLS]` is forbidden.
    pub forbid_tools: bool,
    /// When `true`, allows multiple `[TOOL_CALLS]...` invocations in one turn.
    pub allow_parallel_tools: bool,
}

impl ConstrainedSpec {
    /// True when no `llguidance` grammar is needed (ordinary unconstrained generation or
    /// simple `ToolChoice::None` without a JSON schema).
    pub fn is_empty(&self) -> bool {
        self.json_schema.is_none() && self.tools.is_empty()
    }
}

/// Lazy, thread-safe `llguidance` compiler shared across all requests on one loaded model.
///
/// Costs zero RAM and zero startup time until the first constrained request arrives; then
/// builds Tekken's `TokTrie` + `ParserFactory` once and reuses it across concurrent sessions.
pub struct ConstrainedEngine {
    tokenizer: Arc<TekkenTokenizer>,
    factory: OnceLock<Result<Arc<ParserFactory>, String>>,
}

impl ConstrainedEngine {
    pub fn new(tokenizer: Arc<TekkenTokenizer>) -> Self {
        Self {
            tokenizer,
            factory: OnceLock::new(),
        }
    }

    fn factory(&self) -> Result<&Arc<ParserFactory>> {
        let res = self.factory.get_or_init(|| {
            let tok_env: TokEnv = Arc::new(TekkenTokEnv::new(Arc::clone(&self.tokenizer)));
            build_parser_factory(&tok_env)
                .map(Arc::new)
                .map_err(|e| format!("{e:#}"))
        });
        match res {
            Ok(f) => Ok(f),
            Err(msg) => bail!("failed to initialize constrained decoding engine: {msg}"),
        }
    }

    /// Compile and validate a `ConstrainedSpec` into a reusable `CompiledConstraint`.
    pub fn compile(&self, spec: &ConstrainedSpec) -> Result<Option<CompiledConstraint>> {
        if spec.is_empty() {
            return Ok(None);
        }
        let factory = self.factory()?;
        compile_with_factory(factory, spec).map(Some)
    }
}

/// Fallback single-byte `TokEnv` factory used by mock HTTP backends in unit tests when no
/// real Tekken checkpoint is loaded, so HTTP schema validation still runs real `llguidance`.
pub fn validate_with_fallback_factory(
    spec: &ConstrainedSpec,
) -> Result<Option<CompiledConstraint>> {
    if spec.is_empty() {
        return Ok(None);
    }
    static FALLBACK_FACTORY: OnceLock<Result<Arc<ParserFactory>, String>> = OnceLock::new();
    let res = FALLBACK_FACTORY.get_or_init(|| {
        let tok_env = build_test_byte_tok_env();
        build_parser_factory(&tok_env)
            .map(Arc::new)
            .map_err(|e| format!("{e:#}"))
    });
    let factory = match res {
        Ok(f) => f,
        Err(msg) => bail!("failed to initialize fallback constrained factory: {msg}"),
    };
    compile_with_factory(factory, spec).map(Some)
}

/// Build a tiny byte-level `TokEnv` with Mistral 5 special token IDs (`0..=37`) at their
/// exact Tekken IDs, useful for lightweight unit tests and mock backends.
pub fn build_test_byte_tok_env() -> TokEnv {
    // IDs 0..=37: Mistral 5 special tokens; IDs 38..294: raw bytes 0x00..=0xFF.
    let mut words: Vec<Vec<u8>> = Vec::with_capacity(38 + 256);
    for id in 0..38u32 {
        let label = match id {
            TOK_UNK => "<unk>".to_string(),
            TOK_BOS => "<s>".to_string(),
            TOK_EOS => "</s>".to_string(),
            TOK_TOOL_CALLS => "[TOOL_CALLS]".to_string(),
            TOK_PAD => "<pad>".to_string(),
            TOK_ARGS => "[ARGS]".to_string(),
            TOK_CALL_ID => "[CALL_ID]".to_string(),
            TOK_THINK => "[THINK]".to_string(),
            TOK_END_THINK => "[/THINK]".to_string(),
            other => format!("<SPECIAL_{other}>"),
        };
        let mut b = Vec::with_capacity(1 + label.len());
        b.push(TokTrie::SPECIAL_TOKEN_MARKER);
        b.extend_from_slice(label.as_bytes());
        words.push(b);
    }
    for byte in 0..=255u8 {
        words.push(vec![byte]);
    }
    let info = TokRxInfo {
        vocab_size: words.len() as u32,
        tok_eos: TOK_EOS,
        tok_bos: Some(TOK_BOS),
        tok_pad: Some(TOK_PAD),
        tok_unk: Some(TOK_UNK),
        tok_end_of_turn: None,
    };
    Arc::new(ApproximateTokEnv::new(TokTrie::from(&info, &words)))
}

/// Prepare a JSON Schema copy for `llguidance` compilation:
/// - Optionally ensures object root type for tool parameter schemas (`ensure_object_root`).
/// - Injects `x-guidance: { "lenient": true, "coerce_one_of": true }` unless the caller
///   explicitly provided `x-guidance`, so real-world schemas with `oneOf`, custom `format`,
///   or annotation keywords compile cleanly while genuine schema errors are still rejected.
fn prepare_schema_for_llguidance(
    raw: &serde_json::Value,
    ensure_object_root: bool,
) -> Result<serde_json::Value> {
    match raw {
        serde_json::Value::Bool(_) => Ok(raw.clone()),
        serde_json::Value::Object(map) => {
            let mut obj = map.clone();
            if ensure_object_root {
                let has_constraint_root = obj.contains_key("type")
                    || obj.contains_key("anyOf")
                    || obj.contains_key("oneOf")
                    || obj.contains_key("allOf")
                    || obj.contains_key("$ref")
                    || obj.contains_key("enum")
                    || obj.contains_key("const");
                if !has_constraint_root {
                    obj.insert("type".into(), serde_json::Value::String("object".into()));
                }
            }
            if !obj.contains_key("x-guidance") {
                obj.insert(
                    "x-guidance".into(),
                    serde_json::json!({
                        "lenient": true,
                        "coerce_one_of": true,
                    }),
                );
            }
            Ok(serde_json::Value::Object(obj))
        }
        other => bail!(
            "JSON schema must be a JSON object or boolean, got {}",
            json_type_name(other)
        ),
    }
}

fn json_type_name(v: &serde_json::Value) -> &'static str {
    match v {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

fn compile_matcher(factory: &ParserFactory, grammar: TopLevelGrammar) -> Result<Matcher> {
    let parser = factory.create_parser(grammar)?;
    let mut matcher = Matcher::new(Ok(parser));
    if let Some(err) = matcher.get_error() {
        bail!("{err}");
    }
    // Validate initial mask computation eagerly so invalid/unsatisfiable schemas fail
    // immediately at request validation time (HTTP 400) rather than mid-generation.
    let _ = matcher
        .compute_mask_or_eos()
        .map_err(|e| anyhow!("grammar initialization failed: {e}"))?;
    Ok(matcher)
}

/// Build the Mistral 5 native tool-call grammar (starting immediately after `[TOOL_CALLS]`).
///
/// Format matched (see `src/output.rs` and `src/tokenizer/format.rs`):
///   `name` (`[CALL_ID]` id)? `[ARGS]` `<tool_parameters_json>`
/// repeated with `[TOOL_CALLS]` separators when `allow_parallel` is true.
fn build_tools_top_level_grammar(
    tools: &[(String, serde_json::Value)],
    allow_parallel: bool,
) -> Result<TopLevelGrammar> {
    ensure!(!tools.is_empty(), "tool grammar requires at least one tool");
    let mut lark = String::new();
    if allow_parallel {
        lark.push_str(&format!(
            "start: tool_call ( <[{TOK_TOOL_CALLS}]> tool_call )*\n"
        ));
    } else {
        lark.push_str("start: tool_call\n");
    }
    lark.push_str(&format!(
        "call_id: <[{TOK_CALL_ID}]> /[A-Za-z0-9_\\-]{{1,64}}/\n"
    ));

    let alts: Vec<String> = (0..tools.len()).map(|i| format!("tool_{i}")).collect();
    lark.push_str(&format!("tool_call: {}\n", alts.join(" | ")));

    let mut grammars = Vec::with_capacity(tools.len() + 1);
    // Placeholder at index 0; filled with the Lark start grammar below.
    grammars.push(GrammarWithLexer::default());

    for (i, (name, schema)) in tools.iter().enumerate() {
        let lit_name =
            serde_json::to_string(name).with_context(|| format!("invalid tool name '{name}'"))?;
        let schema_name = format!("tool_args_{i}");
        lark.push_str(&format!(
            "tool_{i}: {lit_name} call_id? <[{TOK_ARGS}]> @{schema_name}\n"
        ));
        grammars.push(GrammarWithLexer {
            name: Some(schema_name),
            json_schema: Some(schema.clone()),
            ..GrammarWithLexer::default()
        });
    }

    grammars[0] = GrammarWithLexer {
        name: Some("mistral_tools".to_string()),
        lark_grammar: Some(lark),
        ..GrammarWithLexer::default()
    };

    Ok(TopLevelGrammar {
        grammars,
        max_tokens: None,
    })
}

fn compile_tools_matcher(
    factory: &ParserFactory,
    tools: &[ToolGrammarSpec],
    allow_parallel: bool,
) -> Result<Matcher> {
    let mut prepared: Vec<(String, serde_json::Value)> = Vec::with_capacity(tools.len());
    for t in tools {
        let schema = match prepare_schema_for_llguidance(&t.parameters, true) {
            Ok(s) => s,
            Err(e) if !t.strict => {
                let _ = e;
                prepare_schema_for_llguidance(&serde_json::json!({"type": "object"}), true)?
            }
            Err(e) => {
                return Err(e).with_context(|| format!("invalid schema for tool '{}'", t.name));
            }
        };
        prepared.push((t.name.clone(), schema));
    }

    let grammar = build_tools_top_level_grammar(&prepared, allow_parallel)?;
    match compile_matcher(factory, grammar) {
        Ok(m) => Ok(m),
        Err(first_err) => {
            // If every tool is strict (or any strict tool fails individually), reject with 400.
            // For non-strict tools (e.g. arbitrary MCP definitions), gracefully fall back only
            // the offending tool's parameter schema to `{"type": "object"}` while preserving
            // exact tool name, `[ARGS]`, and JSON object validation.
            let any_non_strict = tools.iter().any(|t| !t.strict);
            if !any_non_strict {
                return Err(first_err).context("failed to compile strict tool schema grammar");
            }

            let fallback_obj =
                prepare_schema_for_llguidance(&serde_json::json!({"type": "object"}), true)?;
            let mut repaired = Vec::with_capacity(tools.len());
            let mut changed = false;

            for (t, (name, schema)) in tools.iter().zip(prepared) {
                let single = TopLevelGrammar::from_json_schema(schema.clone());
                match compile_matcher(factory, single) {
                    Ok(_) => repaired.push((name, schema)),
                    Err(e) if t.strict => {
                        return Err(e)
                            .with_context(|| format!("invalid strict schema for tool '{name}'"));
                    }
                    Err(_) => {
                        changed = true;
                        repaired.push((name, fallback_obj.clone()));
                    }
                }
            }

            if !changed {
                return Err(first_err).context("failed to compile tool grammar");
            }
            let retry_grammar = build_tools_top_level_grammar(&repaired, allow_parallel)?;
            compile_matcher(factory, retry_grammar)
                .context("failed to compile fallback tool grammar")
        }
    }
}

/// Compile a `ConstrainedSpec` using an explicit `ParserFactory`.
pub fn compile_with_factory(
    factory: &ParserFactory,
    spec: &ConstrainedSpec,
) -> Result<CompiledConstraint> {
    let json_matcher = match spec.json_schema.as_ref() {
        Some(schema) => {
            let prepared = prepare_schema_for_llguidance(schema, false)
                .context("invalid JSON schema in response format")?;
            let m = compile_matcher(factory, TopLevelGrammar::from_json_schema(prepared))
                .context("failed to compile JSON schema constraint")?;
            Some(Mutex::new(m))
        }
        None => None,
    };

    let tools_matcher = if !spec.tools.is_empty() && !spec.forbid_tools {
        let m = compile_tools_matcher(factory, &spec.tools, spec.allow_parallel_tools)?;
        Some(Mutex::new(m))
    } else {
        None
    };

    Ok(CompiledConstraint {
        inner: Arc::new(CompiledConstraintInner {
            json_matcher,
            tools_matcher,
            tools_required: spec.tools_required,
            forbid_tools: spec.forbid_tools,
        }),
    })
}

struct CompiledConstraintInner {
    json_matcher: Option<Mutex<Matcher>>,
    tools_matcher: Option<Mutex<Matcher>>,
    tools_required: bool,
    forbid_tools: bool,
}

/// Pre-compiled, clonable, thread-safe grammar constraint attached to a `GenerateRequest`.
///
/// Compilation happens once upfront during request validation so invalid schemas fail fast
/// with HTTP 400 and the inference worker spends zero time compiling grammars.
#[derive(Clone)]
pub struct CompiledConstraint {
    inner: Arc<CompiledConstraintInner>,
}

impl fmt::Debug for CompiledConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompiledConstraint")
            .field("has_json", &self.inner.json_matcher.is_some())
            .field("has_tools", &self.inner.tools_matcher.is_some())
            .field("tools_required", &self.inner.tools_required)
            .field("forbid_tools", &self.inner.forbid_tools)
            .finish()
    }
}

impl CompiledConstraint {
    pub fn has_json_schema(&self) -> bool {
        self.inner.json_matcher.is_some()
    }

    pub fn has_tools(&self) -> bool {
        self.inner.tools_matcher.is_some()
    }

    pub fn tools_required(&self) -> bool {
        self.inner.tools_required
    }

    /// Instantiate a per-session mutable `GrammarConstraint` for a `Sampler`.
    pub fn instantiate(&self, allow_thinking: bool) -> GrammarConstraint {
        let json_matcher = self.inner.json_matcher.as_ref().map(|m| {
            m.lock()
                .expect("compiled json matcher mutex poisoned")
                .deep_clone()
        });
        let tools_matcher = self.inner.tools_matcher.as_ref().map(|m| {
            m.lock()
                .expect("compiled tools matcher mutex poisoned")
                .deep_clone()
        });
        GrammarConstraint::new(
            json_matcher,
            tools_matcher,
            self.inner.tools_required,
            self.inner.forbid_tools,
            allow_thinking,
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Before primary output starts (thinking may still begin if `allow_thinking`).
    BeforeOutput,
    /// Inside `[THINK]...[/THINK]`: free reasoning except `TOK_EOS` (and `TOK_TOOL_CALLS`
    /// when tools are forbidden or required after thinking).
    InThinking,
    /// Immediately after `[/THINK]`: thinking is closed, waiting for JSON or `[TOOL_CALLS]`.
    AfterThinking,
    /// Unconstrained assistant text (`tool_choice: auto` with tools and no JSON schema).
    /// Zero overhead until `TOK_TOOL_CALLS` is emitted.
    FreeTextWatchTools,
    /// Actively constrained by `json_matcher` until `TOK_EOS`.
    InJson,
    /// Actively constrained by `tools_matcher` (after `TOK_TOOL_CALLS`) until `TOK_EOS`.
    InTools,
}

#[derive(Debug, Clone, Copy)]
struct SpeculativeCheckpoint {
    phase: Phase,
    json_consumed: usize,
    tools_consumed: usize,
}

/// Per-request stateful grammar driver owned by `Sampler`.
pub struct GrammarConstraint {
    phase: Phase,
    json_matcher: Option<Matcher>,
    tools_matcher: Option<Matcher>,
    tools_required: bool,
    forbid_tools: bool,
    allow_thinking: bool,
    cached_mask: Option<SimpleVob>,
    spec_cp: Option<SpeculativeCheckpoint>,
}

impl GrammarConstraint {
    fn new(
        json_matcher: Option<Matcher>,
        tools_matcher: Option<Matcher>,
        tools_required: bool,
        forbid_tools: bool,
        allow_thinking: bool,
    ) -> Self {
        let initial_phase = if tools_required {
            if allow_thinking {
                Phase::BeforeOutput
            } else {
                Phase::AfterThinking
            }
        } else if json_matcher.is_some() {
            if allow_thinking {
                Phase::BeforeOutput
            } else if tools_matcher.is_some() {
                Phase::AfterThinking
            } else {
                Phase::InJson
            }
        } else if tools_matcher.is_some() {
            // `tool_choice: auto` with tools and no JSON schema: zero overhead until `[TOOL_CALLS]`.
            Phase::FreeTextWatchTools
        } else {
            Phase::FreeTextWatchTools
        };

        Self {
            phase: initial_phase,
            json_matcher,
            tools_matcher,
            tools_required,
            forbid_tools,
            allow_thinking,
            cached_mask: None,
            spec_cp: None,
        }
    }

    /// True when the current decode step requires a logit mask.
    /// Returns `false` in `FreeTextWatchTools` so normal prose/thinking stays on the
    /// zero-writeback GPU FlashSampling fast path.
    #[inline]
    pub fn needs_logit_mask(&self) -> bool {
        self.phase != Phase::FreeTextWatchTools
    }

    /// True when in `FreeTextWatchTools` (watching for `TOK_TOOL_CALLS` to engage tool grammar).
    #[inline]
    pub fn is_watching_for_tool_trigger(&self) -> bool {
        self.phase == Phase::FreeTextWatchTools
    }

    /// Compute/fetch the active `SimpleVob` mask for the current phase when an `llguidance`
    /// matcher is needed (`BeforeOutput`/`AfterThinking` with JSON, `InJson`, `InTools`).
    fn ensure_matcher_mask(&mut self) -> Option<&SimpleVob> {
        if self.cached_mask.is_some() {
            return self.cached_mask.as_ref();
        }
        let mask = match self.phase {
            Phase::InJson => {
                let m = self.json_matcher.as_mut()?;
                compute_mask_or_eos_safe(m)
            }
            Phase::InTools => {
                let m = self.tools_matcher.as_mut()?;
                compute_mask_or_eos_safe(m)
            }
            Phase::BeforeOutput | Phase::AfterThinking if !self.tools_required => {
                let m = self.json_matcher.as_mut()?;
                let mut vob = compute_mask_or_eos_safe(m);
                if self.phase == Phase::BeforeOutput
                    && self.allow_thinking
                    && (TOK_THINK as usize) < vob.len()
                {
                    vob.allow_token(TOK_THINK);
                }
                if self.tools_matcher.is_some()
                    && !self.forbid_tools
                    && (TOK_TOOL_CALLS as usize) < vob.len()
                {
                    vob.allow_token(TOK_TOOL_CALLS);
                }
                vob
            }
            _ => return None,
        };
        self.cached_mask = Some(mask);
        self.cached_mask.as_ref()
    }

    /// Apply the current grammar constraint mask to `logits` in-place (setting disallowed
    /// token logits to `-inf`).
    ///
    /// Returns `true` if at least one token in `0..logits.len()` remains allowed (non-`-inf`
    /// after masking; useful for FR-Spec 32K draft checks where the only valid token might lie
    /// above `draft_v`).
    pub fn apply_mask_to_logits(&mut self, logits: &mut [f32]) -> bool {
        let n = logits.len();
        match self.phase {
            Phase::FreeTextWatchTools => true,
            Phase::InThinking => {
                if (TOK_EOS as usize) < n {
                    logits[TOK_EOS as usize] = f32::NEG_INFINITY;
                }
                if (self.forbid_tools || self.tools_required || self.json_matcher.is_some())
                    && (TOK_TOOL_CALLS as usize) < n
                {
                    logits[TOK_TOOL_CALLS as usize] = f32::NEG_INFINITY;
                }
                true
            }
            Phase::BeforeOutput if self.tools_required => {
                let tc_idx = TOK_TOOL_CALLS as usize;
                let th_idx = TOK_THINK as usize;
                let tc_val = logits.get(tc_idx).copied();
                let th_val = if self.allow_thinking {
                    logits.get(th_idx).copied()
                } else {
                    None
                };
                logits.fill(f32::NEG_INFINITY);
                let mut any = false;
                if let Some(v) = tc_val {
                    logits[tc_idx] = v;
                    any = true;
                }
                if let Some(v) = th_val {
                    logits[th_idx] = v;
                    any = true;
                }
                any
            }
            Phase::AfterThinking if self.tools_required => {
                let tc_idx = TOK_TOOL_CALLS as usize;
                if let Some(&v) = logits.get(tc_idx) {
                    logits.fill(f32::NEG_INFINITY);
                    logits[tc_idx] = v;
                    true
                } else {
                    logits.fill(f32::NEG_INFINITY);
                    false
                }
            }
            Phase::BeforeOutput | Phase::AfterThinking | Phase::InJson | Phase::InTools => {
                let Some(mask) = self.ensure_matcher_mask() else {
                    return true;
                };
                apply_vob_mask(mask, logits)
            }
        }
    }

    /// Check whether a single candidate token `tok` is permitted in the current grammar phase
    /// (used by zero-cost `SAM` suffix drafting to avoid proposing grammar-illegal tokens).
    pub fn is_token_allowed(&mut self, tok: u32) -> bool {
        match self.phase {
            Phase::FreeTextWatchTools => true,
            Phase::InThinking => {
                if tok == TOK_EOS {
                    return false;
                }
                if (self.forbid_tools || self.tools_required || self.json_matcher.is_some())
                    && tok == TOK_TOOL_CALLS
                {
                    return false;
                }
                true
            }
            Phase::BeforeOutput if self.tools_required => {
                tok == TOK_TOOL_CALLS || (self.allow_thinking && tok == TOK_THINK)
            }
            Phase::AfterThinking if self.tools_required => tok == TOK_TOOL_CALLS,
            Phase::BeforeOutput | Phase::AfterThinking | Phase::InJson | Phase::InTools => {
                let Some(mask) = self.ensure_matcher_mask() else {
                    return true;
                };
                (tok as usize) < mask.len() && mask.is_allowed(tok)
            }
        }
    }

    /// Advance the committed constraint state with one emitted token.
    pub fn consume_token(&mut self, tok: u32) {
        self.cached_mask = None;
        let _ = self.advance_inner(tok, false);
    }

    /// Save a speculative checkpoint before an MTP-3 `draft_chain` rollout.
    pub fn begin_speculative(&mut self) {
        debug_assert!(self.spec_cp.is_none(), "nested speculative checkpoints");
        self.spec_cp = Some(SpeculativeCheckpoint {
            phase: self.phase,
            json_consumed: 0,
            tools_consumed: 0,
        });
    }

    /// Advance the constraint state speculatively during an MTP-3 draft step.
    ///
    /// Returns `true` if further draft steps may proceed, or `false` if drafting should stop
    /// after this token (e.g., `TOK_EOS`, parser stopped, or error).
    pub fn speculative_advance(&mut self, tok: u32) -> bool {
        self.cached_mask = None;
        if tok == TOK_EOS {
            return false;
        }
        self.advance_inner(tok, true)
    }

    /// Roll back all speculative draft advances to the exact committed state saved by
    /// `begin_speculative()`.
    pub fn rollback_speculative(&mut self) {
        let Some(cp) = self.spec_cp.take() else {
            return;
        };
        self.cached_mask = None;
        self.phase = cp.phase;
        if cp.json_consumed > 0 {
            if let Some(ref mut m) = self.json_matcher {
                let _ = m.rollback(cp.json_consumed);
            }
        }
        if cp.tools_consumed > 0 {
            if let Some(ref mut m) = self.tools_matcher {
                let _ = m.rollback(cp.tools_consumed);
            }
        }
    }

    fn advance_inner(&mut self, tok: u32, speculative: bool) -> bool {
        match self.phase {
            Phase::FreeTextWatchTools => {
                if tok == TOK_TOOL_CALLS && self.tools_matcher.is_some() && !self.forbid_tools {
                    self.phase = Phase::InTools;
                }
                true
            }
            Phase::BeforeOutput => {
                if tok == TOK_THINK && self.allow_thinking {
                    self.phase = Phase::InThinking;
                    true
                } else if tok == TOK_TOOL_CALLS
                    && self.tools_matcher.is_some()
                    && !self.forbid_tools
                {
                    self.phase = Phase::InTools;
                    true
                } else if !self.tools_required && self.json_matcher.is_some() {
                    self.phase = Phase::InJson;
                    self.consume_in_json(tok, speculative)
                } else {
                    true
                }
            }
            Phase::InThinking => {
                if tok == TOK_END_THINK {
                    if self.tools_required
                        || (self.json_matcher.is_some() && self.tools_matcher.is_some())
                    {
                        self.phase = Phase::AfterThinking;
                    } else if self.json_matcher.is_some() {
                        self.phase = Phase::InJson;
                    } else {
                        self.phase = Phase::FreeTextWatchTools;
                    }
                }
                true
            }
            Phase::AfterThinking => {
                if tok == TOK_TOOL_CALLS && self.tools_matcher.is_some() && !self.forbid_tools {
                    self.phase = Phase::InTools;
                    true
                } else if !self.tools_required && self.json_matcher.is_some() {
                    self.phase = Phase::InJson;
                    self.consume_in_json(tok, speculative)
                } else {
                    true
                }
            }
            Phase::InJson => self.consume_in_json(tok, speculative),
            Phase::InTools => self.consume_in_tools(tok, speculative),
        }
    }

    fn consume_in_json(&mut self, tok: u32, speculative: bool) -> bool {
        let Some(ref mut m) = self.json_matcher else {
            return false;
        };
        if m.consume_token(tok).is_ok() {
            if speculative {
                if let Some(ref mut cp) = self.spec_cp {
                    cp.json_consumed += 1;
                }
            }
            !m.is_stopped()
        } else {
            false
        }
    }

    fn consume_in_tools(&mut self, tok: u32, speculative: bool) -> bool {
        let Some(ref mut m) = self.tools_matcher else {
            return false;
        };
        if m.consume_token(tok).is_ok() {
            if speculative {
                if let Some(ref mut cp) = self.spec_cp {
                    cp.tools_consumed += 1;
                }
            }
            !m.is_stopped()
        } else {
            false
        }
    }
}

fn compute_mask_or_eos_safe(m: &mut Matcher) -> SimpleVob {
    match m.compute_mask_or_eos() {
        Ok(vob) if !vob.is_zero() => vob,
        _ => {
            // Fail-safe: force EOS if the parser hit step limits or errored mid-generation.
            let mut eos = SimpleVob::alloc((TOK_EOS as usize) + 1);
            eos.allow_token(TOK_EOS);
            eos
        }
    }
}

/// Apply a `SimpleVob` allowed-token bitmask to `logits` in place.
/// Returns `true` iff at least one token in `0..logits.len()` is allowed by `mask`.
fn apply_vob_mask(mask: &SimpleVob, logits: &mut [f32]) -> bool {
    let n = logits.len().min(mask.len());
    let words = mask.as_slice();
    let full_words = n / 32;
    let mut any_allowed = false;

    for (wi, &word) in words[..full_words].iter().enumerate() {
        if word == u32::MAX {
            any_allowed = true;
            continue;
        }
        let base = wi * 32;
        if word == 0 {
            logits[base..base + 32].fill(f32::NEG_INFINITY);
        } else {
            any_allowed = true;
            let mut disallowed = !word;
            while disallowed != 0 {
                let bit = disallowed.trailing_zeros() as usize;
                logits[base + bit] = f32::NEG_INFINITY;
                disallowed &= disallowed - 1;
            }
        }
    }
    for (i, slot) in logits.iter_mut().enumerate().take(n).skip(full_words * 32) {
        if mask.is_allowed(i as u32) {
            any_allowed = true;
        } else {
            *slot = f32::NEG_INFINITY;
        }
    }
    if logits.len() > n {
        logits[n..].fill(f32::NEG_INFINITY);
    }
    any_allowed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::TokenOutputParser;

    fn test_factory() -> ParserFactory {
        let env = build_test_byte_tok_env();
        build_parser_factory(&env).expect("test factory")
    }

    /// Encode ASCII bytes into `build_test_byte_tok_env()` token IDs (`38 + byte`).
    fn byte_toks(s: &str) -> Vec<u32> {
        s.bytes().map(|b| 38 + b as u32).collect()
    }

    fn decode_byte_toks(toks: &[u32]) -> String {
        let bytes: Vec<u8> = toks
            .iter()
            .filter_map(|&t| (38..38 + 256).contains(&t).then_some((t - 38) as u8))
            .collect();
        String::from_utf8(bytes).expect("utf8")
    }

    /// Simulate greedy decoding where `preferred` tokens get a high logit (+10.0) while all
    /// other tokens get 0.0, verifying that the grammar enforces valid output even when the
    /// model tries to emit invalid tokens.
    fn drive_sequence(
        g: &mut GrammarConstraint,
        vocab: usize,
        intended: &[u32],
    ) -> Result<(), (usize, u32)> {
        let mut logits = vec![0.0f32; vocab];
        for (idx, &tok) in intended.iter().enumerate() {
            logits.fill(0.0);
            logits[tok as usize] = 10.0;
            assert!(g.apply_mask_to_logits(&mut logits));
            if !logits[tok as usize].is_finite() {
                return Err((idx, tok));
            }
            g.consume_token(tok);
        }
        Ok(())
    }

    #[test]
    fn json_schema_enforces_valid_json_and_rejects_invalid_tokens() {
        let factory = test_factory();
        let spec = ConstrainedSpec {
            json_schema: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "count": { "type": "integer", "minimum": 1, "maximum": 9 }
                },
                "required": ["name", "count"],
                "additionalProperties": false
            })),
            ..Default::default()
        };
        let compiled = compile_with_factory(&factory, &spec).expect("compile");
        let mut g = compiled.instantiate(false);

        let vocab = 38 + 256;
        // First token cannot be plain prose 'H'
        let mut logits = vec![0.0f32; vocab];
        logits[38 + b'H' as usize] = 10.0;
        assert!(g.apply_mask_to_logits(&mut logits));
        assert!(!logits[38 + b'H' as usize].is_finite());
        assert!(logits[38 + b'{' as usize].is_finite());

        // Valid JSON + EOS succeeds
        let mut seq = byte_toks(r#"{"name":"mist","count":5}"#);
        seq.push(TOK_EOS);
        assert_eq!(drive_sequence(&mut g, vocab, &seq), Ok(()));

        // Invalid count (0 violates minimum: 1) is blocked
        let mut g2 = compiled.instantiate(false);
        let bad_seq = byte_toks(r#"{"name":"mist","count":0}"#);
        assert!(drive_sequence(&mut g2, vocab, &bad_seq).is_err());

        // Extra property violates additionalProperties: false
        let mut g3 = compiled.instantiate(false);
        let bad_extra = byte_toks(r#"{"name":"mist","count":5,"extra":true}"#);
        assert!(drive_sequence(&mut g3, vocab, &bad_extra).is_err());
    }

    #[test]
    fn json_schema_allows_optional_thinking_before_json() {
        let factory = test_factory();
        let spec = ConstrainedSpec {
            json_schema: Some(serde_json::json!({
                "type": "object",
                "properties": { "ok": { "type": "boolean" } },
                "required": ["ok"],
                "additionalProperties": false
            })),
            ..Default::default()
        };
        let compiled = compile_with_factory(&factory, &spec).expect("compile");
        let vocab = 38 + 256;

        // Path A: [THINK] free reasoning [/THINK] {"ok":true} </s>
        let mut g = compiled.instantiate(true);
        let mut seq = vec![TOK_THINK];
        seq.extend(byte_toks("Let me think... {not valid json yet!}"));
        seq.push(TOK_END_THINK);
        seq.extend(byte_toks(r#"{"ok":true}"#));
        seq.push(TOK_EOS);
        assert_eq!(drive_sequence(&mut g, vocab, &seq), Ok(()));

        // Inside thinking, EOS is forbidden
        let mut g_think = compiled.instantiate(true);
        g_think.consume_token(TOK_THINK);
        let mut logits = vec![1.0f32; vocab];
        assert!(g_think.apply_mask_to_logits(&mut logits));
        assert!(!logits[TOK_EOS as usize].is_finite());
        assert!(logits[TOK_END_THINK as usize].is_finite());

        // Path B: skipping thinking directly into JSON also works
        let mut g_direct = compiled.instantiate(true);
        let mut direct = byte_toks(r#"{"ok":false}"#);
        direct.push(TOK_EOS);
        assert!(drive_sequence(&mut g_direct, vocab, &direct).is_ok());
    }

    #[test]
    fn tools_grammar_enforces_mistral_native_tool_calls_and_args_schema() {
        let factory = test_factory();
        let spec = ConstrainedSpec {
            tools: vec![
                ToolGrammarSpec {
                    name: "get_weather".into(),
                    parameters: serde_json::json!({
                        "type": "object",
                        "properties": {
                            "city": { "type": "string" },
                            "unit": { "type": "string", "enum": ["c", "f"] }
                        },
                        "required": ["city"],
                        "additionalProperties": false
                    }),
                    strict: true,
                },
                ToolGrammarSpec {
                    name: "ping".into(),
                    parameters: serde_json::json!({}),
                    strict: false,
                },
            ],
            tools_required: true,
            forbid_tools: false,
            allow_parallel_tools: true,
            json_schema: None,
        };
        let compiled = compile_with_factory(&factory, &spec).expect("compile tools");
        let vocab = 38 + 256;

        // Valid parallel tool calls with optional [CALL_ID]
        let mut g = compiled.instantiate(true);
        let mut seq = vec![TOK_THINK];
        seq.extend(byte_toks("checking weather and ping"));
        seq.push(TOK_END_THINK);
        seq.push(TOK_TOOL_CALLS);
        seq.extend(byte_toks("get_weather"));
        seq.push(TOK_CALL_ID);
        seq.extend(byte_toks("call_abc1"));
        seq.push(TOK_ARGS);
        seq.extend(byte_toks(r#"{"city":"Paris","unit":"c"}"#));
        seq.push(TOK_TOOL_CALLS);
        seq.extend(byte_toks("ping"));
        seq.push(TOK_ARGS);
        seq.extend(byte_toks("{}"));
        seq.push(TOK_EOS);
        assert_eq!(drive_sequence(&mut g, vocab, &seq), Ok(()));

        // Unknown tool name is blocked immediately
        let mut g_bad_name = compiled.instantiate(false);
        let mut bad_name = vec![TOK_TOOL_CALLS];
        bad_name.extend(byte_toks("delete_all"));
        assert!(drive_sequence(&mut g_bad_name, vocab, &bad_name).is_err());

        // Invalid enum value in arguments is blocked
        let mut g_bad_arg = compiled.instantiate(false);
        let mut bad_arg = vec![TOK_TOOL_CALLS];
        bad_arg.extend(byte_toks("get_weather"));
        bad_arg.push(TOK_ARGS);
        bad_arg.extend(byte_toks(r#"{"city":"Paris","unit":"k"}"#));
        assert!(drive_sequence(&mut g_bad_arg, vocab, &bad_arg).is_err());

        // Non-object argument for `ping` (`parameters: {}`) is blocked (normalized to object root)
        let mut g_bad_ping = compiled.instantiate(false);
        let mut bad_ping = vec![TOK_TOOL_CALLS];
        bad_ping.extend(byte_toks("ping"));
        bad_ping.push(TOK_ARGS);
        bad_ping.extend(byte_toks("123"));
        assert!(drive_sequence(&mut g_bad_ping, vocab, &bad_ping).is_err());
    }

    #[test]
    fn auto_tools_is_unconstrained_until_tool_calls_token() {
        let factory = test_factory();
        let spec = ConstrainedSpec {
            tools: vec![ToolGrammarSpec {
                name: "lookup".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "id": { "type": "integer" } },
                    "required": ["id"],
                    "additionalProperties": false
                }),
                strict: true,
            }],
            tools_required: false,
            forbid_tools: false,
            allow_parallel_tools: false,
            json_schema: None,
        };
        let compiled = compile_with_factory(&factory, &spec).expect("compile");
        let mut g = compiled.instantiate(true);
        let vocab = 38 + 256;

        assert!(!g.needs_logit_mask());
        assert!(g.is_watching_for_tool_trigger());

        // Ordinary prose runs completely unconstrained
        for t in byte_toks("Sure, let me check: ") {
            g.consume_token(t);
            assert!(!g.needs_logit_mask());
        }

        // Emitting [TOOL_CALLS] engages strict grammar immediately
        g.consume_token(TOK_TOOL_CALLS);
        assert!(g.needs_logit_mask());
        assert!(!g.is_watching_for_tool_trigger());

        let mut body = byte_toks("lookup");
        body.push(TOK_ARGS);
        body.extend(byte_toks(r#"{"id":42}"#));
        body.push(TOK_EOS);
        assert!(drive_sequence(&mut g, vocab, &body).is_ok());

        // Since allow_parallel_tools == false, a second [TOOL_CALLS] is disallowed!
        let mut g2 = compiled.instantiate(false);
        g2.consume_token(TOK_TOOL_CALLS);
        let mut two = byte_toks("lookup");
        two.push(TOK_ARGS);
        two.extend(byte_toks(r#"{"id":1}"#));
        two.push(TOK_TOOL_CALLS);
        assert!(drive_sequence(&mut g2, vocab, &two).is_err());
    }

    #[test]
    fn speculative_rollback_restores_bit_exact_masks() {
        let factory = test_factory();
        let spec = ConstrainedSpec {
            json_schema: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "a": { "type": "integer" },
                    "b": { "type": "string" }
                },
                "required": ["a", "b"],
                "additionalProperties": false
            })),
            ..Default::default()
        };
        let compiled = compile_with_factory(&factory, &spec).expect("compile");
        let mut g = compiled.instantiate(false);
        let vocab = 38 + 256;

        // Commit `{"a":`
        for t in byte_toks(r#"{"a":"#) {
            g.consume_token(t);
        }

        let mut mask_before = vec![1.0f32; vocab];
        assert!(g.apply_mask_to_logits(&mut mask_before));

        // Speculatively advance through `123,"b":"hi"}`
        g.begin_speculative();
        for t in byte_toks(r#"123,"b":"hi"}"#) {
            let mut m = vec![1.0f32; vocab];
            assert!(g.apply_mask_to_logits(&mut m));
            assert!(m[t as usize].is_finite());
            let _ = g.speculative_advance(t);
        }
        g.rollback_speculative();

        // After rollback, mask MUST be bit-exact to `mask_before`
        let mut mask_after = vec![1.0f32; vocab];
        assert!(g.apply_mask_to_logits(&mut mask_after));
        assert_eq!(mask_before, mask_after);

        // And committing a different branch `9,"b":"ok"}` + EOS succeeds cleanly!
        let mut alt = byte_toks(r#"9,"b":"ok"}"#);
        alt.push(TOK_EOS);
        assert!(drive_sequence(&mut g, vocab, &alt).is_ok());

        // Sanity: keep helper referenced in tests
        let _ = decode_byte_toks(&byte_toks("ok"));
        let _ = TokenOutputParser::new(vec![]);
    }

    #[test]
    fn non_strict_uncompilable_tool_falls_back_while_strict_rejects() {
        let factory = test_factory();
        // `properties: 123` is genuinely invalid JSON Schema even under lenient mode.
        let bad_schema = serde_json::json!({
            "type": "object",
            "properties": 123
        });

        let strict_spec = ConstrainedSpec {
            tools: vec![ToolGrammarSpec {
                name: "broken_strict".into(),
                parameters: bad_schema.clone(),
                strict: true,
            }],
            tools_required: true,
            ..Default::default()
        };
        assert!(compile_with_factory(&factory, &strict_spec).is_err());

        let non_strict_spec = ConstrainedSpec {
            tools: vec![ToolGrammarSpec {
                name: "broken_loose".into(),
                parameters: bad_schema,
                strict: false,
            }],
            tools_required: true,
            ..Default::default()
        };
        let compiled = compile_with_factory(&factory, &non_strict_spec)
            .expect("non-strict tool should fall back to object schema");
        let mut g = compiled.instantiate(false);
        let vocab = 38 + 256;
        let mut seq = vec![TOK_TOOL_CALLS];
        seq.extend(byte_toks("broken_loose"));
        seq.push(TOK_ARGS);
        seq.extend(byte_toks(r#"{"any":"obj"}"#));
        seq.push(TOK_EOS);
        assert_eq!(drive_sequence(&mut g, vocab, &seq), Ok(()));
    }

    #[test]
    fn invalid_response_format_schema_is_rejected_upfront() {
        let factory = test_factory();
        let bad = ConstrainedSpec {
            json_schema: Some(serde_json::json!({
                "type": "object",
                "properties": 123
            })),
            ..Default::default()
        };
        assert!(compile_with_factory(&factory, &bad).is_err());

        // `oneOf` and custom `format` succeed cleanly thanks to lenient + coerce_one_of
        let real_world = ConstrainedSpec {
            json_schema: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "format": "file-path" },
                    "val": { "oneOf": [{ "type": "string" }, { "type": "integer" }] }
                },
                "required": ["path", "val"]
            })),
            ..Default::default()
        };
        assert!(compile_with_factory(&factory, &real_world).is_ok());
    }

    #[test]
    fn tekken_tok_env_and_constrained_engine_work_with_bpe_merges_and_specials() {
        let tok = Arc::new(TekkenTokenizer::new_for_test(
            1000,
            &[
                (TOK_UNK, "<unk>"),
                (TOK_BOS, "<s>"),
                (TOK_EOS, "</s>"),
                (TOK_TOOL_CALLS, "[TOOL_CALLS]"),
                (TOK_ARGS, "[ARGS]"),
                (TOK_CALL_ID, "[CALL_ID]"),
                (TOK_THINK, "[THINK]"),
                (TOK_END_THINK, "[/THINK]"),
            ],
            &[b"get_weather", b"city", b"Paris", b"{\"city\":\"", b"\"}"],
        ));
        let engine = ConstrainedEngine::new(Arc::clone(&tok));
        let spec = ConstrainedSpec {
            tools: vec![ToolGrammarSpec {
                name: "get_weather".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "city": { "type": "string" } },
                    "required": ["city"],
                    "additionalProperties": false
                }),
                strict: true,
            }],
            tools_required: true,
            forbid_tools: false,
            allow_parallel_tools: false,
            json_schema: None,
        };
        let compiled = engine
            .compile(&spec)
            .expect("compile on TekkenTokEnv")
            .expect("non-empty constraint");
        let mut g = compiled.instantiate(true);
        let vocab = tok.vocab_size;

        // Multi-byte BPE tokens (1000 + 256 = "get_weather", etc.) work seamlessly!
        let mut seq = vec![TOK_TOOL_CALLS];
        seq.extend(tok.encode_ordinary("get_weather"));
        seq.push(TOK_ARGS);
        seq.extend(tok.encode_ordinary(r#"{"city":"Paris"}"#));
        seq.push(TOK_EOS);
        assert_eq!(drive_sequence(&mut g, vocab, &seq), Ok(()));

        // FR-Spec prefix check: when logits slice is truncated before regular tokens (< 1000),
        // `apply_mask_to_logits` returns false so MTP-3 stops drafting cleanly.
        let mut g_trunc = compiled.instantiate(false);
        g_trunc.consume_token(TOK_TOOL_CALLS);
        let mut short_logits = vec![1.0f32; 512];
        assert!(!g_trunc.apply_mask_to_logits(&mut short_logits));
    }

    #[test]
    fn combined_json_schema_and_auto_tools_allows_either_branch() {
        let factory = test_factory();
        let spec = ConstrainedSpec {
            json_schema: Some(serde_json::json!({
                "type": "object",
                "properties": { "answer": { "type": "string" } },
                "required": ["answer"],
                "additionalProperties": false
            })),
            tools: vec![ToolGrammarSpec {
                name: "search".into(),
                parameters: serde_json::json!({
                    "type": "object",
                    "properties": { "q": { "type": "string" } },
                    "required": ["q"],
                    "additionalProperties": false
                }),
                strict: true,
            }],
            tools_required: false,
            forbid_tools: false,
            allow_parallel_tools: true,
        };
        let compiled = compile_with_factory(&factory, &spec).expect("compile combined");
        let vocab = 38 + 256;

        // Branch 1: model outputs JSON matching response_format
        let mut g_json = compiled.instantiate(true);
        let mut seq_json = byte_toks(r#"{"answer":"42"}"#);
        seq_json.push(TOK_EOS);
        assert!(drive_sequence(&mut g_json, vocab, &seq_json).is_ok());

        // Branch 2: model thinks, then calls `search` tool with valid args
        let mut g_tool = compiled.instantiate(true);
        let mut seq_tool = vec![TOK_THINK];
        seq_tool.extend(byte_toks("need to search"));
        seq_tool.push(TOK_END_THINK);
        seq_tool.push(TOK_TOOL_CALLS);
        seq_tool.extend(byte_toks("search"));
        seq_tool.push(TOK_ARGS);
        seq_tool.extend(byte_toks(r#"{"q":"rust"}"#));
        seq_tool.push(TOK_EOS);
        assert!(drive_sequence(&mut g_tool, vocab, &seq_tool).is_ok());

        // Invalid plain text is still blocked
        let mut g_bad = compiled.instantiate(false);
        let bad = byte_toks("Hello world");
        assert!(drive_sequence(&mut g_bad, vocab, &bad).is_err());
    }
}
