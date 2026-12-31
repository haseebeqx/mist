//! OpenAI Responses API compatibility (`POST /v1/responses`, `GET /v1/responses/{id}`)
//! with non-streaming JSON, streaming SSE (`response.created`, `response.output_item.*`,
//! `response.output_text.*`, `response.reasoning_summary_*`, `response.function_call_arguments.*`,
//! `response.completed` / `response.incomplete`), flattened function tools, `tool_choice`,
//! structured JSON Schema (`text.format`), logprobs, repetition penalties, and bounded
//! `previous_response_id` conversation chaining.

use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::rejection::JsonRejection;
use axum::extract::{Path, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;
use serde::Deserialize;
use tokio::sync::{mpsc, watch};

use crate::engine::{
    FinishReason, GenerateEvent, GenerateRequest, GenerateStats, PromptInput, SamplingParams,
};
use crate::lora::ModelResolution;
use crate::output::{OutputDelta, ParsedCompletion, TokenLogprob};
use crate::prompt::{RawChatMessage, RawPart};
use crate::tokenizer::{ChatRole, ModelSettings, ToolCall};

use super::format::{next_id, unix_timestamp, RequestLogMeta, RequestLogger};
use super::sse::cancellable_event_stream;
use super::types::{
    build_constrained_spec, compile_request_constraint, is_memory_error_message,
    parse_openai_reasoning_effort, resolve_openai_tools_and_choice, validate_penalties, ApiError,
    StopParam,
};
use super::{is_shutting_down, wait_for_shutdown, AppState};

const MAX_STORED_RESPONSES: usize = 64;

// --- Bounded In-Memory Response Store ---

#[derive(Clone)]
struct StoredResponse {
    payload: serde_json::Value,
    history: Vec<RawChatMessage>,
}

#[derive(Default)]
pub(super) struct ResponseStore {
    order: VecDeque<String>,
    entries: HashMap<String, StoredResponse>,
}

impl ResponseStore {
    fn insert(&mut self, id: String, payload: serde_json::Value, history: Vec<RawChatMessage>) {
        if self.entries.contains_key(&id) {
            self.order.retain(|existing| existing != &id);
        }
        while self.order.len() >= MAX_STORED_RESPONSES {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.order.push_back(id.clone());
        self.entries.insert(id, StoredResponse { payload, history });
    }

    fn get(&self, id: &str) -> Option<&StoredResponse> {
        self.entries.get(id)
    }
}

// --- Request Schemas ---

#[derive(Debug, Deserialize)]
pub(super) struct ResponsesReasoning {
    pub(super) effort: Option<String>,
    #[allow(dead_code)]
    pub(super) summary: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(super) struct ResponsesTextFormat {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) schema: Option<serde_json::Value>,
    pub(super) json_schema: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(super) struct ResponsesTextConfig {
    pub(super) format: Option<ResponsesTextFormat>,
}

#[derive(Debug, Deserialize)]
pub(super) struct ResponsesRequest {
    pub(super) model: Option<String>,
    pub(super) lora: Option<String>,
    pub(super) input: Option<serde_json::Value>,
    pub(super) instructions: Option<String>,
    pub(super) previous_response_id: Option<String>,
    pub(super) tools: Option<serde_json::Value>,
    pub(super) tool_choice: Option<serde_json::Value>,
    pub(super) reasoning: Option<ResponsesReasoning>,
    pub(super) text: Option<ResponsesTextConfig>,
    pub(super) max_output_tokens: Option<usize>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) min_p: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) presence_penalty: Option<f32>,
    pub(super) frequency_penalty: Option<f32>,
    pub(super) repetition_penalty: Option<f32>,
    pub(super) top_logprobs: Option<usize>,
    pub(super) include: Option<Vec<String>>,
    pub(super) seed: Option<u64>,
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) store: Option<bool>,
    pub(super) metadata: Option<serde_json::Value>,
    pub(super) parallel_tool_calls: Option<bool>,
}

// --- Input Parsing ---

fn parse_content_parts(content: &serde_json::Value, ctx: &str) -> Result<Vec<RawPart>, ApiError> {
    let mut parts = Vec::new();
    match content {
        serde_json::Value::Null => {}
        serde_json::Value::String(s) => {
            if !s.is_empty() {
                parts.push(RawPart::Text(s.clone()));
            }
        }
        serde_json::Value::Array(items) => {
            for (pidx, p) in items.iter().enumerate() {
                let pctx = format!("{ctx}[{pidx}]");
                let pobj = p
                    .as_object()
                    .ok_or_else(|| ApiError::bad_request(format!("{pctx} must be an object")))?;
                let ptype = pobj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("input_text");
                match ptype {
                    "input_text" | "output_text" | "text" | "summary_text" | "reasoning_text" => {
                        if let Some(t) = pobj.get("text").and_then(|v| v.as_str()) {
                            if !t.is_empty() {
                                parts.push(RawPart::Text(t.to_string()));
                            }
                        }
                    }
                    "refusal" => {
                        if let Some(r) = pobj.get("refusal").and_then(|v| v.as_str()) {
                            if !r.is_empty() {
                                parts.push(RawPart::Text(r.to_string()));
                            }
                        }
                    }
                    "input_image" | "image_url" => {
                        let url = pobj
                            .get("image_url")
                            .and_then(|v| {
                                v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str()))
                            })
                            .or_else(|| pobj.get("url").and_then(|v| v.as_str()))
                            .ok_or_else(|| {
                                ApiError::bad_request(format!(
                                    "{pctx} image part missing 'image_url' or 'url'"
                                ))
                            })?;
                        parts.push(RawPart::ImageSource(url.to_string()));
                    }
                    other => {
                        return Err(ApiError::bad_request(format!(
                            "{pctx} has unsupported content part type '{other}'"
                        )));
                    }
                }
            }
        }
        other => parts.push(RawPart::Text(other.to_string())),
    }
    Ok(parts)
}

fn push_assistant_chunk(
    out: &mut Vec<RawChatMessage>,
    parts: Vec<RawPart>,
    reasoning: Option<String>,
    tool_calls: Vec<ToolCall>,
) {
    if let Some(last) = out.last_mut() {
        if last.role == ChatRole::Assistant {
            last.parts.extend(parts);
            if let Some(r) = reasoning {
                if !r.is_empty() {
                    match last.reasoning {
                        Some(ref mut existing) => {
                            if !existing.is_empty() {
                                existing.push('\n');
                            }
                            existing.push_str(&r);
                        }
                        None => last.reasoning = Some(r),
                    }
                }
            }
            last.tool_calls.extend(tool_calls);
            return;
        }
    }
    out.push(RawChatMessage {
        role: ChatRole::Assistant,
        parts,
        reasoning,
        tool_calls,
        tool_call_id: None,
    });
}

fn parse_responses_input(input: &serde_json::Value) -> Result<Vec<RawChatMessage>, ApiError> {
    match input {
        serde_json::Value::String(s) => {
            if s.is_empty() {
                return Err(ApiError::bad_request("`input` string must not be empty"));
            }
            Ok(vec![RawChatMessage::user(vec![RawPart::Text(s.clone())])])
        }
        serde_json::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let ctx = format!("input[{idx}]");
                let obj = item
                    .as_object()
                    .ok_or_else(|| ApiError::bad_request(format!("{ctx} must be an object")))?;
                let item_type = obj.get("type").and_then(|v| v.as_str());

                match item_type {
                    None | Some("message") => {
                        let role_str =
                            obj.get("role").and_then(|v| v.as_str()).ok_or_else(|| {
                                ApiError::bad_request(format!("{ctx} missing string field 'role'"))
                            })?;
                        let role = match role_str {
                            "system" | "developer" => ChatRole::System,
                            "user" => ChatRole::User,
                            "assistant" => ChatRole::Assistant,
                            "tool" => ChatRole::Tool,
                            other => {
                                return Err(ApiError::bad_request(format!(
                                    "{ctx} has unsupported role '{other}'"
                                )));
                            }
                        };
                        let parts = match obj.get("content") {
                            Some(c) => parse_content_parts(c, &format!("{ctx}.content"))?,
                            None => Vec::new(),
                        };
                        if role == ChatRole::Assistant {
                            push_assistant_chunk(&mut out, parts, None, Vec::new());
                        } else {
                            out.push(RawChatMessage {
                                role,
                                parts,
                                reasoning: None,
                                tool_calls: Vec::new(),
                                tool_call_id: obj
                                    .get("call_id")
                                    .or_else(|| obj.get("tool_call_id"))
                                    .and_then(|v| v.as_str())
                                    .map(String::from),
                            });
                        }
                    }
                    Some("function_call") => {
                        let name = obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| {
                                ApiError::bad_request(format!(
                                    "{ctx} function_call missing non-empty string 'name'"
                                ))
                            })?
                            .to_string();
                        let call_id = obj
                            .get("call_id")
                            .or_else(|| obj.get("id"))
                            .and_then(|v| v.as_str())
                            .map(String::from);
                        let arguments = match obj.get("arguments") {
                            Some(serde_json::Value::String(s)) => s.clone(),
                            Some(v) => serde_json::to_string(v).map_err(|e| {
                                ApiError::bad_request(format!("{ctx} invalid arguments: {e}"))
                            })?,
                            None => "{}".to_string(),
                        };
                        push_assistant_chunk(
                            &mut out,
                            Vec::new(),
                            None,
                            vec![ToolCall {
                                id: call_id,
                                name,
                                arguments,
                            }],
                        );
                    }
                    Some("function_call_output") => {
                        let call_id = obj
                            .get("call_id")
                            .and_then(|v| v.as_str())
                            .map(String::from);
                        let parts = match obj.get("output") {
                            Some(o) => parse_content_parts(o, &format!("{ctx}.output"))?,
                            None => Vec::new(),
                        };
                        out.push(RawChatMessage {
                            role: ChatRole::Tool,
                            parts,
                            reasoning: None,
                            tool_calls: Vec::new(),
                            tool_call_id: call_id,
                        });
                    }
                    Some("reasoning") => {
                        let mut chunks = Vec::new();
                        for key in ["content", "summary"] {
                            if let Some(arr) = obj.get(key).and_then(|v| v.as_array()) {
                                for entry in arr {
                                    if let Some(t) = entry.get("text").and_then(|v| v.as_str()) {
                                        if !t.is_empty() {
                                            chunks.push(t.to_string());
                                        }
                                    }
                                }
                            }
                        }
                        if !chunks.is_empty() {
                            push_assistant_chunk(
                                &mut out,
                                Vec::new(),
                                Some(chunks.join("\n")),
                                Vec::new(),
                            );
                        }
                    }
                    Some(other) => {
                        return Err(ApiError::bad_request(format!(
                            "{ctx} has unsupported item type '{other}'"
                        )));
                    }
                }
            }
            Ok(out)
        }
        _ => Err(ApiError::bad_request(
            "`input` must be a string or an array of input items",
        )),
    }
}

fn extract_responses_json_schema(
    text_cfg: Option<&ResponsesTextConfig>,
) -> Result<Option<serde_json::Value>, ApiError> {
    let Some(fmt) = text_cfg.and_then(|t| t.format.as_ref()) else {
        return Ok(None);
    };
    match fmt.kind.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(serde_json::json!({"type": "object"}))),
        "json_schema" => {
            if let Some(ref s) = fmt.schema {
                return Ok(Some(s.clone()));
            }
            if let Some(ref js) = fmt.json_schema {
                if let Some(inner) = js.get("schema") {
                    return Ok(Some(inner.clone()));
                }
                return Ok(Some(js.clone()));
            }
            Err(ApiError::bad_request(
                "`text.format` of type 'json_schema' requires 'schema'",
            ))
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported text.format.type '{other}' (expected: text, json_object, json_schema)"
        ))),
    }
}

// --- Response Payload Formatting ---

#[derive(Clone)]
struct ResponseEnvelopeMeta {
    id: String,
    created_at: u64,
    model: String,
    instructions: Option<String>,
    previous_response_id: Option<String>,
    temperature: f32,
    top_p: f32,
    max_output_tokens: usize,
    parallel_tool_calls: bool,
    metadata: serde_json::Value,
    want_logprobs: bool,
}

fn build_usage_json(stats: &GenerateStats) -> serde_json::Value {
    serde_json::json!({
        "input_tokens": stats.prompt_tokens,
        "input_tokens_details": {
            "cached_tokens": stats.cached_prompt_tokens,
        },
        "output_tokens": stats.completion_tokens,
        "output_tokens_details": {
            "reasoning_tokens": 0,
        },
        "total_tokens": stats.prompt_tokens + stats.completion_tokens,
    })
}

fn build_output_text_part(
    text: &str,
    logprobs: &[TokenLogprob],
    want_logprobs: bool,
) -> serde_json::Value {
    let mut part = serde_json::Map::new();
    part.insert("type".into(), serde_json::json!("output_text"));
    part.insert("text".into(), serde_json::json!(text));
    part.insert("annotations".into(), serde_json::json!([]));
    if want_logprobs {
        part.insert("logprobs".into(), serde_json::json!(logprobs));
    }
    serde_json::Value::Object(part)
}

fn build_response_object(
    meta: &ResponseEnvelopeMeta,
    status: &str,
    incomplete_details: serde_json::Value,
    error: serde_json::Value,
    output: Vec<serde_json::Value>,
    usage: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "id": meta.id,
        "object": "response",
        "created_at": meta.created_at,
        "status": status,
        "incomplete_details": incomplete_details,
        "error": error,
        "model": meta.model,
        "instructions": meta.instructions,
        "output": output,
        "parallel_tool_calls": meta.parallel_tool_calls,
        "temperature": meta.temperature,
        "top_p": meta.top_p,
        "max_output_tokens": meta.max_output_tokens,
        "previous_response_id": meta.previous_response_id,
        "metadata": meta.metadata,
        "usage": usage,
    })
}

fn assistant_message_from_completion(comp: &ParsedCompletion) -> RawChatMessage {
    let mut parts = Vec::new();
    if !comp.content.is_empty() {
        parts.push(RawPart::Text(comp.content.clone()));
    }
    let reasoning = if comp.reasoning_content.is_empty() {
        None
    } else {
        Some(comp.reasoning_content.clone())
    };
    let tool_calls = comp
        .tool_calls
        .iter()
        .map(|tc| ToolCall {
            id: Some(tc.id.clone()),
            name: tc.name.clone(),
            arguments: tc.arguments.clone(),
        })
        .collect();
    RawChatMessage {
        role: ChatRole::Assistant,
        parts,
        reasoning,
        tool_calls,
        tool_call_id: None,
    }
}

fn build_non_streaming_output(
    comp: &ParsedCompletion,
    want_logprobs: bool,
) -> Vec<serde_json::Value> {
    let mut output = Vec::new();
    if !comp.reasoning_content.is_empty() {
        output.push(serde_json::json!({
            "id": next_id("rs").replace('-', "_"),
            "type": "reasoning",
            "status": "completed",
            "summary": [{
                "type": "summary_text",
                "text": comp.reasoning_content,
            }],
            "content": [{
                "type": "reasoning_text",
                "text": comp.reasoning_content,
            }],
        }));
    }
    if !comp.content.is_empty() || comp.tool_calls.is_empty() {
        output.push(serde_json::json!({
            "id": next_id("msg").replace('-', "_"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [build_output_text_part(&comp.content, &comp.logprobs, want_logprobs)],
        }));
    }
    for tc in &comp.tool_calls {
        output.push(serde_json::json!({
            "id": next_id("fc").replace('-', "_"),
            "type": "function_call",
            "status": "completed",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments,
        }));
    }
    output
}

// --- Handlers ---

pub(super) async fn get_response_handler(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let store = state.response_store.lock().unwrap();
    match store.get(&id) {
        Some(entry) => Ok(Json(entry.payload.clone()).into_response()),
        None => Err(ApiError::not_found(
            format!("Response with id '{id}' not found"),
            Some("response_id"),
            Some("response_not_found"),
        )),
    }
}

pub(super) async fn responses_handler(
    State(state): State<AppState>,
    payload: Result<Json<ResponsesRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(body) = payload.map_err(|rej| ApiError::bad_request(rej.body_text()))?;

    if body.max_output_tokens == Some(0) {
        return Err(ApiError::bad_request("`max_output_tokens` must be >= 1"));
    }

    let mut messages: Vec<RawChatMessage> = Vec::new();
    if let Some(ref prev_id) = body.previous_response_id {
        let store = state.response_store.lock().unwrap();
        let prev = store.get(prev_id).ok_or_else(|| {
            ApiError::bad_request(format!("unknown `previous_response_id` '{prev_id}'"))
        })?;
        messages.extend(prev.history.iter().cloned());
    }

    if let Some(ref input_val) = body.input {
        let parsed = parse_responses_input(input_val)?;
        messages.extend(parsed);
    }
    if messages.is_empty() {
        return Err(ApiError::bad_request(
            "`input` must not be empty (or reference a valid `previous_response_id`)",
        ));
    }

    let reasoning_effort =
        parse_openai_reasoning_effort(body.reasoning.as_ref().and_then(|r| r.effort.as_deref()))?;
    let json_schema = extract_responses_json_schema(body.text.as_ref())?;
    let resolved_tools =
        resolve_openai_tools_and_choice(body.tools.as_ref(), body.tool_choice.as_ref())?;
    let (presence_penalty, frequency_penalty, repetition_penalty) = validate_penalties(
        body.presence_penalty,
        body.frequency_penalty,
        body.repetition_penalty,
    )?;

    let constraint_spec = build_constrained_spec(
        json_schema.as_ref(),
        &resolved_tools.tool_specs,
        &resolved_tools.tool_choice,
        body.parallel_tool_calls.unwrap_or(true),
    );
    let constraint = compile_request_constraint(&state.backend, constraint_spec)
        .await
        .map_err(ApiError::bad_request)?;

    let tools_json = resolved_tools.tools_json;
    let num_tools = resolved_tools.num_tools;
    let tool_choice = resolved_tools.tool_choice;

    if let Some(n) = body.top_logprobs {
        if n > 20 {
            return Err(ApiError::bad_request(
                "`top_logprobs` must be between 0 and 20",
            ));
        }
    }
    let include_logprobs = body
        .include
        .as_ref()
        .map(|inc| inc.iter().any(|s| s == "message.output_text.logprobs"))
        .unwrap_or(false);
    let want_logprobs = include_logprobs || body.top_logprobs.is_some();
    let top_logprobs = body.top_logprobs.unwrap_or(0);

    let num_images = messages
        .iter()
        .flat_map(|m| m.parts.iter())
        .filter(|p| matches!(p, RawPart::ImageSource(_)))
        .count();

    let max_output_tokens = body.max_output_tokens.unwrap_or(4096);
    let temperature = body.temperature.unwrap_or(0.0).max(0.0);
    let top_p = body.top_p.unwrap_or(1.0).clamp(0.0, 1.0);
    let sampling = SamplingParams {
        max_tokens: max_output_tokens,
        temperature,
        top_p,
        min_p: body.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        top_k: body.top_k.unwrap_or(0),
        seed: body.seed,
        stop: body.stop.map(StopParam::into_vec).unwrap_or_default(),
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        logprobs: want_logprobs,
        top_logprobs,
        tool_choice,
        constraint,
    };

    let should_store = body.store.unwrap_or(true);
    let stored_history_base = if should_store {
        messages.clone()
    } else {
        Vec::new()
    };

    let lora = match state.resolve_model_request(body.model.as_deref(), body.lora.as_deref()) {
        Ok(ModelResolution::Base) => None,
        Ok(ModelResolution::Lora(a)) => Some(a),
        Err(e) => {
            return Err(ApiError::not_found(
                format!("{e:#}"),
                Some("model"),
                Some("model_not_found"),
            ));
        }
    };

    let req = GenerateRequest {
        input: PromptInput::Chat {
            messages,
            system: body.instructions.clone().filter(|s| !s.is_empty()),
            tools_json,
            settings: ModelSettings {
                reasoning_effort,
                json_schema,
            },
        },
        sampling,
        use_session_state: false,
        log_vision: false,
        lora,
    };

    let mut shutdown = state.shutdown.clone();
    if is_shutting_down(&shutdown) {
        return Err(ApiError::service_unavailable("server is shutting down"));
    }

    let model_name = body
        .model
        .unwrap_or_else(|| state.backend.model_info().id.clone());
    let mut rx = state
        .backend
        .generate(req)
        .map_err(|e| ApiError::internal(format!("engine unavailable: {e}")))?;

    let mut logger = RequestLogger::new(RequestLogMeta {
        is_completion: false,
        reasoning_effort: Some(reasoning_effort),
        num_tools,
        num_images,
        stream: body.stream,
    });

    let meta = ResponseEnvelopeMeta {
        id: next_id("resp").replace('-', "_"),
        created_at: unix_timestamp(),
        model: model_name,
        instructions: body.instructions,
        previous_response_id: body.previous_response_id,
        temperature,
        top_p,
        max_output_tokens,
        parallel_tool_calls: body.parallel_tool_calls.unwrap_or(true),
        metadata: body.metadata.unwrap_or_else(|| serde_json::json!({})),
        want_logprobs,
    };

    if body.stream {
        return Ok(responses_sse_response(
            rx,
            shutdown,
            meta,
            should_store.then_some((Arc::clone(&state.response_store), stored_history_base)),
            logger,
        ));
    }

    let mut comp = ParsedCompletion::default();
    let mut final_stats: Option<GenerateStats> = None;

    loop {
        let ev = tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown) => {
                drop(rx);
                return Err(ApiError::service_unavailable("server is shutting down"));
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
                comp.push(d);
            }
            GenerateEvent::Done(stats) => {
                logger.on_done(&stats);
                final_stats = Some(stats);
                break;
            }
            GenerateEvent::Error(msg) => {
                logger.on_error(&msg);
                return Err(ApiError::generation(msg));
            }
        }
    }

    let stats = match final_stats {
        Some(s) => s,
        None => {
            logger.on_error("generation terminated early");
            return Err(ApiError::internal("generation terminated early"));
        }
    };

    let (status, incomplete_details) = if stats.finish_reason == FinishReason::Length {
        (
            "incomplete",
            serde_json::json!({ "reason": "max_output_tokens" }),
        )
    } else {
        ("completed", serde_json::Value::Null)
    };
    let output = build_non_streaming_output(&comp, meta.want_logprobs);
    let resp_json = build_response_object(
        &meta,
        status,
        incomplete_details,
        serde_json::Value::Null,
        output,
        build_usage_json(&stats),
    );

    if should_store {
        let mut full_history = stored_history_base;
        full_history.push(assistant_message_from_completion(&comp));
        state.response_store.lock().unwrap().insert(
            meta.id.clone(),
            resp_json.clone(),
            full_history,
        );
    }

    Ok(Json(resp_json).into_response())
}

// --- Streaming SSE ---

enum OpenItem {
    Reasoning {
        output_index: usize,
        item_id: String,
        text: String,
    },
    Message {
        output_index: usize,
        item_id: String,
        text: String,
        logprobs: Vec<TokenLogprob>,
    },
}

struct SseState {
    meta: ResponseEnvelopeMeta,
    seq: u64,
    started_emitted: bool,
    next_output_index: usize,
    open_item: Option<OpenItem>,
    completed_items: Vec<serde_json::Value>,
    comp: ParsedCompletion,
    store_ctx: Option<(Arc<Mutex<ResponseStore>>, Vec<RawChatMessage>)>,
}

impl SseState {
    fn emit(
        &mut self,
        event_type: &'static str,
        mut payload: serde_json::Value,
        events: &mut Vec<Result<Event, Infallible>>,
    ) {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("type".into(), serde_json::json!(event_type));
            obj.insert("sequence_number".into(), serde_json::json!(self.seq));
        }
        self.seq += 1;
        events.push(Ok(Event::default()
            .event(event_type)
            .data(payload.to_string())));
    }

    fn ensure_started(&mut self, events: &mut Vec<Result<Event, Infallible>>) {
        if self.started_emitted {
            return;
        }
        self.started_emitted = true;
        let base = build_response_object(
            &self.meta,
            "in_progress",
            serde_json::Value::Null,
            serde_json::Value::Null,
            Vec::new(),
            serde_json::Value::Null,
        );
        self.emit(
            "response.created",
            serde_json::json!({ "response": base }),
            events,
        );
        let in_prog = build_response_object(
            &self.meta,
            "in_progress",
            serde_json::Value::Null,
            serde_json::Value::Null,
            Vec::new(),
            serde_json::Value::Null,
        );
        self.emit(
            "response.in_progress",
            serde_json::json!({ "response": in_prog }),
            events,
        );
    }

    fn close_open_item(&mut self, events: &mut Vec<Result<Event, Infallible>>) {
        let Some(open) = self.open_item.take() else {
            return;
        };
        match open {
            OpenItem::Reasoning {
                output_index,
                item_id,
                text,
            } => {
                self.emit(
                    "response.reasoning_summary_text.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "text": text,
                    }),
                    events,
                );
                let part = serde_json::json!({
                    "type": "summary_text",
                    "text": text,
                });
                self.emit(
                    "response.reasoning_summary_part.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "summary_index": 0,
                        "part": part,
                    }),
                    events,
                );
                let item = serde_json::json!({
                    "id": item_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{ "type": "summary_text", "text": text }],
                    "content": [{ "type": "reasoning_text", "text": text }],
                });
                self.completed_items.push(item.clone());
                self.emit(
                    "response.output_item.done",
                    serde_json::json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                    events,
                );
            }
            OpenItem::Message {
                output_index,
                item_id,
                text,
                logprobs,
            } => {
                let mut text_done = serde_json::json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "text": text,
                });
                if self.meta.want_logprobs {
                    text_done["logprobs"] = serde_json::json!(logprobs);
                }
                self.emit("response.output_text.done", text_done, events);

                let part = build_output_text_part(&text, &logprobs, self.meta.want_logprobs);
                self.emit(
                    "response.content_part.done",
                    serde_json::json!({
                        "item_id": item_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "part": part,
                    }),
                    events,
                );
                let item = serde_json::json!({
                    "id": item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [part],
                });
                self.completed_items.push(item.clone());
                self.emit(
                    "response.output_item.done",
                    serde_json::json!({
                        "output_index": output_index,
                        "item": item,
                    }),
                    events,
                );
            }
        }
    }

    fn push_reasoning(&mut self, s: &str, events: &mut Vec<Result<Event, Infallible>>) {
        if s.is_empty() {
            return;
        }
        let need_new = !matches!(self.open_item, Some(OpenItem::Reasoning { .. }));
        if need_new {
            self.close_open_item(events);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = next_id("rs").replace('-', "_");
            self.emit(
                "response.output_item.added",
                serde_json::json!({
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                        "content": [],
                    },
                }),
                events,
            );
            self.emit(
                "response.reasoning_summary_part.added",
                serde_json::json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "part": { "type": "summary_text", "text": "" },
                }),
                events,
            );
            self.open_item = Some(OpenItem::Reasoning {
                output_index,
                item_id,
                text: String::new(),
            });
        }
        if let Some(OpenItem::Reasoning {
            output_index,
            item_id,
            text,
        }) = &mut self.open_item
        {
            text.push_str(s);
            let out_idx = *output_index;
            let id_clone = item_id.clone();
            self.emit(
                "response.reasoning_summary_text.delta",
                serde_json::json!({
                    "item_id": id_clone,
                    "output_index": out_idx,
                    "summary_index": 0,
                    "delta": s,
                }),
                events,
            );
        }
    }

    fn push_content(
        &mut self,
        s: &str,
        lps: Vec<TokenLogprob>,
        events: &mut Vec<Result<Event, Infallible>>,
    ) {
        if s.is_empty() && lps.is_empty() {
            return;
        }
        let need_new = !matches!(self.open_item, Some(OpenItem::Message { .. }));
        if need_new {
            self.close_open_item(events);
            let output_index = self.next_output_index;
            self.next_output_index += 1;
            let item_id = next_id("msg").replace('-', "_");
            self.emit(
                "response.output_item.added",
                serde_json::json!({
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                }),
                events,
            );
            let empty_part = build_output_text_part("", &[], self.meta.want_logprobs);
            self.emit(
                "response.content_part.added",
                serde_json::json!({
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": empty_part,
                }),
                events,
            );
            self.open_item = Some(OpenItem::Message {
                output_index,
                item_id,
                text: String::new(),
                logprobs: Vec::new(),
            });
        }
        if let Some(OpenItem::Message {
            output_index,
            item_id,
            text,
            logprobs,
        }) = &mut self.open_item
        {
            text.push_str(s);
            let out_idx = *output_index;
            let id_clone = item_id.clone();
            let mut delta_payload = serde_json::json!({
                "item_id": id_clone,
                "output_index": out_idx,
                "content_index": 0,
                "delta": s,
            });
            if self.meta.want_logprobs {
                delta_payload["logprobs"] = serde_json::json!(lps);
            }
            logprobs.extend(lps);
            self.emit("response.output_text.delta", delta_payload, events);
        }
    }
}

fn responses_sse_response(
    rx: mpsc::UnboundedReceiver<GenerateEvent>,
    shutdown: watch::Receiver<bool>,
    meta: ResponseEnvelopeMeta,
    store_ctx: Option<(Arc<Mutex<ResponseStore>>, Vec<RawChatMessage>)>,
    mut logger: RequestLogger,
) -> Response {
    let mut st = SseState {
        meta,
        seq: 0,
        started_emitted: false,
        next_output_index: 0,
        open_item: None,
        completed_items: Vec::new(),
        comp: ParsedCompletion::default(),
        store_ctx,
    };

    let stream = cancellable_event_stream(rx, shutdown).flat_map(move |ev| {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match ev {
            GenerateEvent::Started(info) => {
                logger.on_started(&info);
                st.ensure_started(&mut events);
            }
            GenerateEvent::Delta(delta) => {
                logger.on_delta(&delta);
                st.ensure_started(&mut events);
                st.comp.push(delta.clone());
                match delta {
                    OutputDelta::Reasoning(s) => st.push_reasoning(&s, &mut events),
                    OutputDelta::Content(s) => st.push_content(&s, Vec::new(), &mut events),
                    OutputDelta::ContentLogprobs { text, logprobs } => {
                        st.push_content(&text, logprobs, &mut events);
                    }
                    OutputDelta::ToolCall(tc) => {
                        st.close_open_item(&mut events);
                        let output_index = st.next_output_index;
                        st.next_output_index += 1;
                        let item_id = next_id("fc").replace('-', "_");
                        st.emit(
                            "response.output_item.added",
                            serde_json::json!({
                                "output_index": output_index,
                                "item": {
                                    "id": item_id,
                                    "type": "function_call",
                                    "status": "in_progress",
                                    "call_id": tc.id,
                                    "name": tc.name,
                                    "arguments": "",
                                },
                            }),
                            &mut events,
                        );
                        st.emit(
                            "response.function_call_arguments.delta",
                            serde_json::json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "delta": tc.arguments,
                            }),
                            &mut events,
                        );
                        st.emit(
                            "response.function_call_arguments.done",
                            serde_json::json!({
                                "item_id": item_id,
                                "output_index": output_index,
                                "name": tc.name,
                                "arguments": tc.arguments,
                            }),
                            &mut events,
                        );
                        let done_item = serde_json::json!({
                            "id": item_id,
                            "type": "function_call",
                            "status": "completed",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                        });
                        st.completed_items.push(done_item.clone());
                        st.emit(
                            "response.output_item.done",
                            serde_json::json!({
                                "output_index": output_index,
                                "item": done_item,
                            }),
                            &mut events,
                        );
                    }
                }
            }
            GenerateEvent::Done(stats) => {
                logger.on_done(&stats);
                st.ensure_started(&mut events);
                st.close_open_item(&mut events);
                let (event_name, status, incomplete_details) =
                    if stats.finish_reason == FinishReason::Length {
                        (
                            "response.incomplete",
                            "incomplete",
                            serde_json::json!({ "reason": "max_output_tokens" }),
                        )
                    } else {
                        ("response.completed", "completed", serde_json::Value::Null)
                    };
                let resp_json = build_response_object(
                    &st.meta,
                    status,
                    incomplete_details,
                    serde_json::Value::Null,
                    st.completed_items.clone(),
                    build_usage_json(&stats),
                );
                if let Some((store, mut history)) = st.store_ctx.take() {
                    history.push(assistant_message_from_completion(&st.comp));
                    store
                        .lock()
                        .unwrap()
                        .insert(st.meta.id.clone(), resp_json.clone(), history);
                }
                st.emit(
                    event_name,
                    serde_json::json!({ "response": resp_json }),
                    &mut events,
                );
            }
            GenerateEvent::Error(msg) => {
                logger.on_error(&msg);
                st.ensure_started(&mut events);
                st.close_open_item(&mut events);
                let code = if is_memory_error_message(&msg) {
                    "insufficient_memory"
                } else {
                    "server_error"
                };
                let err_val = serde_json::json!({
                    "code": code,
                    "message": msg,
                });
                let resp_json = build_response_object(
                    &st.meta,
                    "failed",
                    serde_json::Value::Null,
                    err_val,
                    st.completed_items.clone(),
                    serde_json::Value::Null,
                );
                st.emit(
                    "response.failed",
                    serde_json::json!({ "response": resp_json }),
                    &mut events,
                );
            }
        }
        futures_util::stream::iter(events)
    });

    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}
