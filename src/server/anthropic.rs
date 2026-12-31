//! Anthropic Messages API compatibility (`POST /v1/messages`, `POST /v1/messages/count_tokens`)
//! with streaming SSE (`message_start`, `content_block_*`, `message_delta`, `message_stop`),
//! extended thinking, native tool use, multimodal base64 images, structured JSON outputs, and
//! prefix-cache usage reporting.

use std::convert::Infallible;
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde::Deserialize;
use tokio::sync::{mpsc, watch};

use crate::constrained::{ConstrainedSpec, ToolGrammarSpec};
use crate::engine::{
    GenerateEvent, GenerateRequest, GenerateStartInfo, GenerateStats, PromptInput, SamplingParams,
};
use crate::lora::ModelResolution;
use crate::output::OutputDelta;
use crate::prompt::{parse_anthropic_messages_value, RawPart};
use crate::sampler::ToolChoice;
use crate::tokenizer::{ModelSettings, ReasoningEffort};

use super::format::{next_id, RequestLogMeta, RequestLogger};
use super::sse::cancellable_event_stream;
use super::types::{build_constrained_spec, compile_request_constraint, is_memory_error_message};
use super::{is_shutting_down, wait_for_shutdown, AppState};

// --- Error Handling ---

pub(super) struct AnthropicApiError {
    pub(super) status: StatusCode,
    pub(super) err_type: &'static str,
    pub(super) message: String,
}

impl AnthropicApiError {
    pub(super) fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            err_type: "invalid_request_error",
            message: msg.into(),
        }
    }

    pub(super) fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            err_type: "not_found_error",
            message: msg.into(),
        }
    }

    pub(super) fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            err_type: "api_error",
            message: msg.into(),
        }
    }

    pub(super) fn overloaded(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            err_type: "overloaded_error",
            message: msg.into(),
        }
    }

    pub(super) fn generation(msg: impl Into<String>) -> Self {
        let msg = msg.into();
        if is_memory_error_message(&msg) {
            Self {
                status: StatusCode::INSUFFICIENT_STORAGE,
                err_type: "overloaded_error",
                message: msg,
            }
        } else {
            Self::internal(msg)
        }
    }
}

impl IntoResponse for AnthropicApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "type": "error",
            "error": {
                "type": self.err_type,
                "message": self.message,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

// --- Request Schemas ---

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum AnthropicSystem {
    Text(String),
    Blocks(Vec<AnthropicSystemBlock>),
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicSystemBlock {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) text: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicThinking {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) budget_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicToolChoice {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) name: Option<String>,
    #[serde(default)]
    pub(super) disable_parallel_tool_use: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicOutputFormat {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) schema: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicOutputConfig {
    pub(super) effort: Option<String>,
    pub(super) format: Option<AnthropicOutputFormat>,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicMessagesRequest {
    pub(super) model: Option<String>,
    pub(super) lora: Option<String>,
    pub(super) messages: serde_json::Value,
    pub(super) max_tokens: Option<usize>,
    pub(super) system: Option<AnthropicSystem>,
    pub(super) tools: Option<serde_json::Value>,
    pub(super) tool_choice: Option<AnthropicToolChoice>,
    pub(super) thinking: Option<AnthropicThinking>,
    pub(super) output_config: Option<AnthropicOutputConfig>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub(super) stream: bool,
}

#[derive(Debug, Deserialize)]
pub(super) struct AnthropicCountTokensRequest {
    #[allow(dead_code)]
    pub(super) model: Option<String>,
    pub(super) messages: serde_json::Value,
    pub(super) system: Option<AnthropicSystem>,
    pub(super) tools: Option<serde_json::Value>,
    pub(super) tool_choice: Option<AnthropicToolChoice>,
    pub(super) thinking: Option<AnthropicThinking>,
    pub(super) output_config: Option<AnthropicOutputConfig>,
}

// --- Request Parsing & Normalization ---

fn parse_system(system: Option<AnthropicSystem>) -> Result<Option<String>, AnthropicApiError> {
    match system {
        None => Ok(None),
        Some(AnthropicSystem::Text(s)) => {
            if s.is_empty() {
                Ok(None)
            } else {
                Ok(Some(s))
            }
        }
        Some(AnthropicSystem::Blocks(blocks)) => {
            let mut chunks = Vec::with_capacity(blocks.len());
            for (idx, block) in blocks.into_iter().enumerate() {
                if block.kind != "text" {
                    return Err(AnthropicApiError::bad_request(format!(
                        "system[{idx}] has unsupported block type '{}' (expected 'text')",
                        block.kind
                    )));
                }
                if let Some(text) = block.text {
                    if !text.is_empty() {
                        chunks.push(text);
                    }
                }
            }
            if chunks.is_empty() {
                Ok(None)
            } else {
                Ok(Some(chunks.join("\n\n")))
            }
        }
    }
}

fn parse_effort(raw: &str) -> Result<ReasoningEffort, AnthropicApiError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => Ok(ReasoningEffort::Low),
        "medium" | "high" => Ok(ReasoningEffort::High),
        "max" => Ok(ReasoningEffort::Max),
        "none" | "off" => Ok(ReasoningEffort::None),
        other => Err(AnthropicApiError::bad_request(format!(
            "unsupported output_config.effort '{other}' (expected: low, medium, high, max)"
        ))),
    }
}

fn resolve_reasoning_effort(
    thinking: Option<&AnthropicThinking>,
    output_config: Option<&AnthropicOutputConfig>,
) -> Result<ReasoningEffort, AnthropicApiError> {
    let explicit_effort = output_config
        .and_then(|c| c.effort.as_deref())
        .map(parse_effort)
        .transpose()?;

    match thinking {
        Some(t) => match t.kind.trim().to_ascii_lowercase().as_str() {
            "disabled" => Ok(ReasoningEffort::None),
            "adaptive" => Ok(explicit_effort.unwrap_or(ReasoningEffort::Low)),
            "enabled" => {
                if let Some(effort) = explicit_effort {
                    return Ok(effort);
                }
                let effort = match t.budget_tokens {
                    Some(b) if b <= 2_048 => ReasoningEffort::Low,
                    Some(b) if b <= 16_384 => ReasoningEffort::High,
                    Some(_) => ReasoningEffort::Max,
                    None => ReasoningEffort::High,
                };
                Ok(effort)
            }
            other => Err(AnthropicApiError::bad_request(format!(
                "unsupported thinking.type '{other}' (expected: enabled, adaptive, disabled)"
            ))),
        },
        None => Ok(explicit_effort.unwrap_or(ReasoningEffort::Low)),
    }
}

fn extract_json_schema(
    output_config: Option<&AnthropicOutputConfig>,
) -> Result<Option<serde_json::Value>, AnthropicApiError> {
    let Some(fmt) = output_config.and_then(|c| c.format.as_ref()) else {
        return Ok(None);
    };
    if fmt.kind == "json_schema" {
        let schema = fmt.schema.clone().ok_or_else(|| {
            AnthropicApiError::bad_request("output_config.format 'json_schema' missing 'schema'")
        })?;
        Ok(Some(schema))
    } else {
        Err(AnthropicApiError::bad_request(format!(
            "unsupported output_config.format.type '{}' (expected 'json_schema')",
            fmt.kind
        )))
    }
}

/// Convert Anthropic `tools` definitions (`{name, description?, input_schema?}`) into the
/// OpenAI/Mistral function schema expected inside `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`.
fn convert_anthropic_tools(
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&AnthropicToolChoice>,
) -> Result<(Option<String>, usize, ToolChoice, Vec<ToolGrammarSpec>), AnthropicApiError> {
    let (choice, forced_name) = match tool_choice {
        None => (ToolChoice::Auto, None),
        Some(tc) => match tc.kind.trim().to_ascii_lowercase().as_str() {
            "auto" => (ToolChoice::Auto, None),
            "any" => (ToolChoice::Required, None),
            "none" => return Ok((None, 0, ToolChoice::None, Vec::new())),
            "tool" => {
                let name = tc.name.as_deref().map(str::trim).filter(|s| !s.is_empty());
                match name {
                    Some(n) => (ToolChoice::Named(n.to_string()), Some(n.to_string())),
                    None => {
                        return Err(AnthropicApiError::bad_request(
                            "tool_choice of type 'tool' requires non-empty 'name'",
                        ));
                    }
                }
            }
            other => {
                return Err(AnthropicApiError::bad_request(format!(
                    "unsupported tool_choice.type '{other}' (expected: auto, any, tool, none)"
                )));
            }
        },
    };

    let Some(tools_val) = tools else {
        if let Some(name) = forced_name {
            return Err(AnthropicApiError::bad_request(format!(
                "tool_choice requested tool '{name}', but no tools were provided"
            )));
        }
        if choice == ToolChoice::Required {
            return Err(AnthropicApiError::bad_request(
                "tool_choice of type 'any' requires non-empty 'tools'",
            ));
        }
        return Ok((None, 0, choice, Vec::new()));
    };

    let arr = tools_val
        .as_array()
        .ok_or_else(|| AnthropicApiError::bad_request("`tools` must be a JSON array"))?;

    let mut converted = Vec::with_capacity(arr.len());
    let mut tool_specs = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let obj = item.as_object().ok_or_else(|| {
            AnthropicApiError::bad_request(format!("tools[{idx}] must be an object"))
        })?;
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                AnthropicApiError::bad_request(format!(
                    "tools[{idx}] missing non-empty string field 'name'"
                ))
            })?;

        if let Some(ref target) = forced_name {
            if name != target {
                continue;
            }
        }

        let mut func = serde_json::Map::new();
        func.insert("name".into(), serde_json::Value::String(name.to_string()));
        if let Some(desc) = obj.get("description").and_then(|v| v.as_str()) {
            if !desc.is_empty() {
                func.insert(
                    "description".into(),
                    serde_json::Value::String(desc.to_string()),
                );
            }
        }
        let parameters = obj
            .get("input_schema")
            .or_else(|| obj.get("parameters"))
            .cloned()
            .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
        let strict = obj.get("strict").and_then(|v| v.as_bool()).unwrap_or(false);
        tool_specs.push(ToolGrammarSpec {
            name: name.to_string(),
            parameters: parameters.clone(),
            strict,
        });
        func.insert("parameters".into(), parameters);

        converted.push(serde_json::json!({
            "type": "function",
            "function": serde_json::Value::Object(func),
        }));
    }

    if let Some(ref target) = forced_name {
        if converted.is_empty() {
            return Err(AnthropicApiError::bad_request(format!(
                "tool_choice requested unknown tool '{target}'"
            )));
        }
    }

    if converted.is_empty() {
        if choice == ToolChoice::Required {
            return Err(AnthropicApiError::bad_request(
                "tool_choice of type 'any' requires non-empty 'tools'",
            ));
        }
        Ok((None, 0, choice, Vec::new()))
    } else {
        let num = converted.len();
        let json = serde_json::to_string(&converted)
            .map_err(|e| AnthropicApiError::bad_request(format!("invalid tools: {e}")))?;
        Ok((Some(json), num, choice, tool_specs))
    }
}

struct PreparedPrompt {
    input: PromptInput,
    reasoning_effort: ReasoningEffort,
    tool_choice: ToolChoice,
    constraint_spec: ConstrainedSpec,
    num_tools: usize,
    num_images: usize,
}

fn prepare_anthropic_prompt(
    messages_val: &serde_json::Value,
    system: Option<AnthropicSystem>,
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&AnthropicToolChoice>,
    thinking: Option<&AnthropicThinking>,
    output_config: Option<&AnthropicOutputConfig>,
) -> Result<PreparedPrompt, AnthropicApiError> {
    let messages = parse_anthropic_messages_value(messages_val)
        .map_err(|e| AnthropicApiError::bad_request(format!("invalid messages: {e}")))?;
    if messages.is_empty() {
        return Err(AnthropicApiError::bad_request(
            "`messages` array must not be empty",
        ));
    }

    let system = parse_system(system)?;
    let reasoning_effort = resolve_reasoning_effort(thinking, output_config)?;
    let json_schema = extract_json_schema(output_config)?;
    let allow_parallel = !tool_choice
        .and_then(|tc| tc.disable_parallel_tool_use)
        .unwrap_or(false);
    let (tools_json, num_tools, tool_choice, tool_specs) =
        convert_anthropic_tools(tools, tool_choice)?;
    let constraint_spec = build_constrained_spec(
        json_schema.as_ref(),
        &tool_specs,
        &tool_choice,
        allow_parallel,
    );
    let num_images = messages
        .iter()
        .flat_map(|m| m.parts.iter())
        .filter(|p| matches!(p, RawPart::ImageSource(_)))
        .count();

    Ok(PreparedPrompt {
        input: PromptInput::Chat {
            messages,
            system,
            tools_json,
            settings: ModelSettings {
                reasoning_effort,
                json_schema,
            },
        },
        reasoning_effort,
        tool_choice,
        constraint_spec,
        num_tools,
        num_images,
    })
}

// --- Response & Tool Formatting Helpers ---

fn sanitize_tool_id(id: &str, index: usize) -> String {
    if !id.is_empty()
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        id.to_string()
    } else {
        format!("toolu_{index}")
    }
}

fn parse_tool_input_object(raw_args: &str) -> serde_json::Value {
    let trimmed = raw_args.trim();
    if trimmed.is_empty() {
        return serde_json::json!({});
    }
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(serde_json::Value::Object(map)) => serde_json::Value::Object(map),
        Ok(serde_json::Value::Null) => serde_json::json!({}),
        Ok(other) => serde_json::json!({ "value": other }),
        Err(_) => serde_json::json!({ "raw": raw_args }),
    }
}

fn usage_payload_from_stats(stats: &GenerateStats) -> serde_json::Value {
    let uncached_input = stats
        .prompt_tokens
        .saturating_sub(stats.cached_prompt_tokens);
    serde_json::json!({
        "input_tokens": uncached_input,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": stats.cached_prompt_tokens,
        "output_tokens": stats.completion_tokens,
    })
}

fn usage_payload_from_start(info: Option<GenerateStartInfo>) -> serde_json::Value {
    let (uncached_input, cached) = match info {
        Some(i) => (
            i.prompt_tokens.saturating_sub(i.cached_prompt_tokens),
            i.cached_prompt_tokens,
        ),
        None => (0, 0),
    };
    serde_json::json!({
        "input_tokens": uncached_input,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached,
        "output_tokens": 0,
    })
}

/// Ordered builder for non-streaming Anthropic `content` blocks.
#[derive(Default)]
struct ContentBlocksBuilder {
    blocks: Vec<serde_json::Value>,
    cur_thinking: String,
    cur_text: String,
}

impl ContentBlocksBuilder {
    fn flush_thinking(&mut self) {
        if !self.cur_thinking.is_empty() {
            let thinking = std::mem::take(&mut self.cur_thinking);
            self.blocks.push(serde_json::json!({
                "type": "thinking",
                "thinking": thinking,
                "signature": "",
            }));
        }
    }

    fn flush_text(&mut self) {
        if !self.cur_text.is_empty() {
            let text = std::mem::take(&mut self.cur_text);
            self.blocks.push(serde_json::json!({
                "type": "text",
                "text": text,
            }));
        }
    }

    fn push(&mut self, delta: OutputDelta) {
        match delta {
            OutputDelta::Reasoning(s) => {
                if !s.is_empty() {
                    self.flush_text();
                    self.cur_thinking.push_str(&s);
                }
            }
            OutputDelta::Content(s) | OutputDelta::ContentLogprobs { text: s, .. } => {
                if !s.is_empty() {
                    self.flush_thinking();
                    self.cur_text.push_str(&s);
                }
            }
            OutputDelta::ToolCall(tc) => {
                self.flush_thinking();
                self.flush_text();
                self.blocks.push(serde_json::json!({
                    "type": "tool_use",
                    "id": sanitize_tool_id(&tc.id, tc.index),
                    "name": tc.name,
                    "input": parse_tool_input_object(&tc.arguments),
                }));
            }
        }
    }

    fn finish(mut self) -> Vec<serde_json::Value> {
        self.flush_thinking();
        self.flush_text();
        self.blocks
    }
}

// --- Handlers ---

pub(super) async fn messages_handler(
    State(state): State<AppState>,
    payload: Result<Json<AnthropicMessagesRequest>, JsonRejection>,
) -> Result<Response, AnthropicApiError> {
    let Json(body) = payload.map_err(|rej| AnthropicApiError::bad_request(rej.body_text()))?;

    if body.max_tokens == Some(0) {
        return Err(AnthropicApiError::bad_request("`max_tokens` must be >= 1"));
    }

    let prepared = prepare_anthropic_prompt(
        &body.messages,
        body.system,
        body.tools.as_ref(),
        body.tool_choice.as_ref(),
        body.thinking.as_ref(),
        body.output_config.as_ref(),
    )?;

    let constraint = compile_request_constraint(&state.backend, prepared.constraint_spec)
        .await
        .map_err(AnthropicApiError::bad_request)?;

    let sampling = SamplingParams {
        max_tokens: body.max_tokens.unwrap_or(4096),
        temperature: body.temperature.unwrap_or(0.0).max(0.0),
        top_p: body.top_p.unwrap_or(1.0).clamp(0.0, 1.0),
        min_p: 0.0,
        top_k: body.top_k.unwrap_or(0),
        seed: None,
        stop: body.stop_sequences.unwrap_or_default(),
        tool_choice: prepared.tool_choice,
        constraint,
        ..SamplingParams::default()
    };

    let lora = match state.resolve_model_request(body.model.as_deref(), body.lora.as_deref()) {
        Ok(ModelResolution::Base) => None,
        Ok(ModelResolution::Lora(a)) => Some(a),
        Err(e) => return Err(AnthropicApiError::not_found(format!("{e:#}"))),
    };

    let req = GenerateRequest {
        input: prepared.input,
        sampling,
        use_session_state: false,
        log_vision: false,
        lora,
    };

    let mut shutdown = state.shutdown.clone();
    if is_shutting_down(&shutdown) {
        return Err(AnthropicApiError::overloaded("server is shutting down"));
    }

    let model_name = body
        .model
        .unwrap_or_else(|| state.backend.model_info().id.clone());
    let mut rx = state
        .backend
        .generate(req)
        .map_err(|e| AnthropicApiError::internal(format!("engine unavailable: {e}")))?;

    let mut logger = RequestLogger::new(RequestLogMeta {
        is_completion: false,
        reasoning_effort: Some(prepared.reasoning_effort),
        num_tools: prepared.num_tools,
        num_images: prepared.num_images,
        stream: body.stream,
    });

    let msg_id = next_id("msg").replace('-', "_");

    if body.stream {
        return Ok(anthropic_sse_response(
            rx, shutdown, msg_id, model_name, logger,
        ));
    }

    let mut builder = ContentBlocksBuilder::default();
    let mut final_stats: Option<GenerateStats> = None;

    loop {
        let ev = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown) => {
                drop(rx);
                return Err(AnthropicApiError::overloaded("server is shutting down"));
            }
            maybe_ev = rx.recv() => match maybe_ev {
                Some(ev) => ev,
                None => break,
            }
        };
        match ev {
            GenerateEvent::Started(info) => logger.on_started(&info),
            GenerateEvent::Delta(d) => {
                logger.on_delta(&d);
                builder.push(d);
            }
            GenerateEvent::Done(stats) => {
                logger.on_done(&stats);
                final_stats = Some(stats);
                break;
            }
            GenerateEvent::Error(msg) => {
                logger.on_error(&msg);
                return Err(AnthropicApiError::generation(msg));
            }
        }
    }

    let stats = match final_stats {
        Some(s) => s,
        None => {
            logger.on_error("generation terminated early");
            return Err(AnthropicApiError::internal("generation terminated early"));
        }
    };

    let stop_reason = stats
        .finish_reason
        .as_anthropic_str(stats.stop_sequence.is_some());
    let response_body = serde_json::json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": builder.finish(),
        "stop_reason": stop_reason,
        "stop_sequence": stats.stop_sequence,
        "usage": usage_payload_from_stats(&stats),
    });

    Ok(Json(response_body).into_response())
}

pub(super) async fn count_tokens_handler(
    State(state): State<AppState>,
    payload: Result<Json<AnthropicCountTokensRequest>, JsonRejection>,
) -> Result<Response, AnthropicApiError> {
    let Json(body) = payload.map_err(|rej| AnthropicApiError::bad_request(rej.body_text()))?;

    let prepared = prepare_anthropic_prompt(
        &body.messages,
        body.system,
        body.tools.as_ref(),
        body.tool_choice.as_ref(),
        body.thinking.as_ref(),
        body.output_config.as_ref(),
    )?;

    let input_tokens = state
        .backend
        .count_tokens(&prepared.input)
        .map_err(|e| AnthropicApiError::bad_request(format!("failed to count tokens: {e}")))?;

    Ok(Json(serde_json::json!({ "input_tokens": input_tokens })).into_response())
}

// --- Streaming SSE ---

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OpenBlock {
    Thinking(usize),
    Text(usize),
}

fn sse_event(name: &'static str, payload: serde_json::Value) -> Result<Event, Infallible> {
    Ok(Event::default().event(name).data(payload.to_string()))
}

fn close_open_block(
    open_block: &mut Option<OpenBlock>,
    events: &mut Vec<Result<Event, Infallible>>,
) {
    let Some(block) = open_block.take() else {
        return;
    };
    match block {
        OpenBlock::Thinking(idx) => {
            events.push(sse_event(
                "content_block_delta",
                serde_json::json!({
                    "type": "content_block_delta",
                    "index": idx,
                    "delta": {
                        "type": "signature_delta",
                        "signature": "",
                    }
                }),
            ));
            events.push(sse_event(
                "content_block_stop",
                serde_json::json!({
                    "type": "content_block_stop",
                    "index": idx,
                }),
            ));
        }
        OpenBlock::Text(idx) => {
            events.push(sse_event(
                "content_block_stop",
                serde_json::json!({
                    "type": "content_block_stop",
                    "index": idx,
                }),
            ));
        }
    }
}

fn emit_message_start(
    started_emitted: &mut bool,
    msg_id: &str,
    model: &str,
    info: Option<GenerateStartInfo>,
    events: &mut Vec<Result<Event, Infallible>>,
) {
    if *started_emitted {
        return;
    }
    *started_emitted = true;
    events.push(sse_event(
        "message_start",
        serde_json::json!({
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": serde_json::Value::Null,
                "stop_sequence": serde_json::Value::Null,
                "usage": usage_payload_from_start(info),
            }
        }),
    ));
}

fn anthropic_sse_response(
    rx: mpsc::UnboundedReceiver<GenerateEvent>,
    shutdown: watch::Receiver<bool>,
    msg_id: String,
    model: String,
    mut logger: RequestLogger,
) -> Response {
    let mut started_emitted = false;
    let mut next_block_idx = 0usize;
    let mut open_block: Option<OpenBlock> = None;

    let stream = cancellable_event_stream(rx, shutdown).flat_map(move |ev| {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match ev {
            GenerateEvent::Started(info) => {
                logger.on_started(&info);
                emit_message_start(
                    &mut started_emitted,
                    &msg_id,
                    &model,
                    Some(info),
                    &mut events,
                );
            }
            GenerateEvent::Delta(delta) => {
                logger.on_delta(&delta);
                emit_message_start(&mut started_emitted, &msg_id, &model, None, &mut events);
                match delta {
                    OutputDelta::Reasoning(s) => {
                        if !s.is_empty() {
                            let idx = match open_block {
                                Some(OpenBlock::Thinking(idx)) => idx,
                                _ => {
                                    close_open_block(&mut open_block, &mut events);
                                    let idx = next_block_idx;
                                    next_block_idx += 1;
                                    open_block = Some(OpenBlock::Thinking(idx));
                                    events.push(sse_event(
                                        "content_block_start",
                                        serde_json::json!({
                                            "type": "content_block_start",
                                            "index": idx,
                                            "content_block": {
                                                "type": "thinking",
                                                "thinking": "",
                                            }
                                        }),
                                    ));
                                    idx
                                }
                            };
                            events.push(sse_event(
                                "content_block_delta",
                                serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "thinking_delta",
                                        "thinking": s,
                                    }
                                }),
                            ));
                        }
                    }
                    OutputDelta::Content(s) | OutputDelta::ContentLogprobs { text: s, .. } => {
                        if !s.is_empty() {
                            let idx = match open_block {
                                Some(OpenBlock::Text(idx)) => idx,
                                _ => {
                                    close_open_block(&mut open_block, &mut events);
                                    let idx = next_block_idx;
                                    next_block_idx += 1;
                                    open_block = Some(OpenBlock::Text(idx));
                                    events.push(sse_event(
                                        "content_block_start",
                                        serde_json::json!({
                                            "type": "content_block_start",
                                            "index": idx,
                                            "content_block": {
                                                "type": "text",
                                                "text": "",
                                            }
                                        }),
                                    ));
                                    idx
                                }
                            };
                            events.push(sse_event(
                                "content_block_delta",
                                serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": {
                                        "type": "text_delta",
                                        "text": s,
                                    }
                                }),
                            ));
                        }
                    }
                    OutputDelta::ToolCall(tc) => {
                        close_open_block(&mut open_block, &mut events);
                        let idx = next_block_idx;
                        next_block_idx += 1;
                        let tool_id = sanitize_tool_id(&tc.id, tc.index);
                        let args_obj = parse_tool_input_object(&tc.arguments);
                        let partial_json =
                            serde_json::to_string(&args_obj).unwrap_or_else(|_| "{}".to_string());
                        events.push(sse_event(
                            "content_block_start",
                            serde_json::json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": tool_id,
                                    "name": tc.name,
                                    "input": {},
                                }
                            }),
                        ));
                        events.push(sse_event(
                            "content_block_delta",
                            serde_json::json!({
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {
                                    "type": "input_json_delta",
                                    "partial_json": partial_json,
                                }
                            }),
                        ));
                        events.push(sse_event(
                            "content_block_stop",
                            serde_json::json!({
                                "type": "content_block_stop",
                                "index": idx,
                            }),
                        ));
                    }
                }
            }
            GenerateEvent::Done(stats) => {
                logger.on_done(&stats);
                emit_message_start(&mut started_emitted, &msg_id, &model, None, &mut events);
                close_open_block(&mut open_block, &mut events);
                let stop_reason = stats
                    .finish_reason
                    .as_anthropic_str(stats.stop_sequence.is_some());
                events.push(sse_event(
                    "message_delta",
                    serde_json::json!({
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason,
                            "stop_sequence": stats.stop_sequence,
                        },
                        "usage": usage_payload_from_stats(&stats),
                    }),
                ));
                events.push(sse_event(
                    "message_stop",
                    serde_json::json!({ "type": "message_stop" }),
                ));
            }
            GenerateEvent::Error(msg) => {
                logger.on_error(&msg);
                let err_type = if is_memory_error_message(&msg) {
                    "overloaded_error"
                } else {
                    "api_error"
                };
                events.push(sse_event(
                    "error",
                    serde_json::json!({
                        "type": "error",
                        "error": {
                            "type": err_type,
                            "message": msg,
                        }
                    }),
                ));
            }
        }
        futures_util::stream::iter(events)
    });

    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .event(Event::default().event("ping").data(r#"{"type":"ping"}"#)),
        )
        .into_response()
}
