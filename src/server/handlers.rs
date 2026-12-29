//! Axum route handlers for health, model discovery, chat completions and completions.

use axum::extract::State;
use axum::response::{IntoResponse, Response};
use axum::Json;

use crate::engine::{GenerateEvent, GenerateRequest, GenerateStats, PromptInput, SamplingParams};
use crate::memory;
use crate::output::{OutputDelta, ParsedCompletion};
use crate::prompt::{parse_openai_messages_value, RawPart};
use crate::tokenizer::{ModelSettings, ReasoningEffort};

use super::format::{next_id, unix_timestamp, RequestLogMeta, RequestLogger};
use super::sse::{chat_sse_response, completion_sse_response};
use super::types::{
    ApiError, ChatCompletionRequest, CompletionRequest, OpenAiToolCall, ResponseFormat, StopParam,
    UsagePayload,
};
use super::{is_shutting_down, wait_for_shutdown, AppState};

pub(super) async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    let info = state.backend.model_info();
    let concurrency = state.backend.concurrency_stats();
    let memory_snapshot = memory::global().map(|mgr| mgr.snapshot());
    let storage_snapshot = state.backend.storage_stats();
    Json(serde_json::json!({
        "status": "ok",
        "model": info.id,
        "backend": info.backend,
        "has_vision": info.has_vision,
        "has_mtp": info.has_mtp,
        "max_context": info.max_context,
        "max_sessions": info.max_sessions,
        "sessions": concurrency,
        "memory": memory_snapshot,
        "storage": storage_snapshot,
    }))
}

pub(super) async fn models_handler(State(state): State<AppState>) -> impl IntoResponse {
    let info = state.backend.model_info();
    Json(serde_json::json!({
        "object": "list",
        "data": [{
            "id": info.id,
            "object": "model",
            "created": unix_timestamp(),
            "owned_by": "mistral",
            "max_model_len": info.max_context,
        }]
    }))
}

fn parse_reasoning_effort(raw: Option<&str>) -> Result<ReasoningEffort, ApiError> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("low") => Ok(ReasoningEffort::Low),
        Some("high") => Ok(ReasoningEffort::High),
        Some("max") => Ok(ReasoningEffort::Max),
        Some("none") | Some("off") => Ok(ReasoningEffort::None),
        Some(other) => Err(ApiError::bad_request(format!(
            "unsupported reasoning_effort '{other}' (expected: low, high, max, none)"
        ))),
    }
}

fn extract_json_schema(rf: Option<&ResponseFormat>) -> Option<serde_json::Value> {
    let rf = rf?;
    if rf.kind == "json_schema" {
        if let Some(ref js) = rf.json_schema {
            if let Some(inner) = js.get("schema") {
                return Some(inner.clone());
            }
            return Some(js.clone());
        }
    } else if rf.kind == "json_object" {
        return Some(serde_json::json!({"type": "object"}));
    }
    None
}

pub(super) async fn chat_completions_handler(
    State(state): State<AppState>,
    Json(body): Json<ChatCompletionRequest>,
) -> Result<Response, ApiError> {
    let messages = parse_openai_messages_value(&body.messages)
        .map_err(|e| ApiError::bad_request(format!("invalid messages: {e}")))?;
    if messages.is_empty() {
        return Err(ApiError::bad_request("`messages` array must not be empty"));
    }

    let reasoning_effort = parse_reasoning_effort(body.reasoning_effort.as_deref())?;
    let json_schema = extract_json_schema(body.response_format.as_ref());
    let num_tools = body
        .tools
        .as_ref()
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    let num_images = messages
        .iter()
        .flat_map(|m| m.parts.iter())
        .filter(|p| matches!(p, RawPart::ImageSource(_)))
        .count();
    let tools_json = body
        .tools
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|e| ApiError::bad_request(format!("invalid tools: {e}")))?;

    let max_tokens = body
        .max_completion_tokens
        .or(body.max_tokens)
        .unwrap_or(2048)
        .max(1);
    let sampling = SamplingParams {
        max_tokens,
        temperature: body.temperature.unwrap_or(0.0).max(0.0),
        top_p: body.top_p.unwrap_or(1.0).clamp(0.0, 1.0),
        min_p: body.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        top_k: body.top_k.unwrap_or(0),
        seed: body.seed,
        stop: body.stop.map(StopParam::into_vec).unwrap_or_default(),
    };

    let req = GenerateRequest {
        input: PromptInput::Chat {
            messages,
            system: None,
            tools_json,
            settings: ModelSettings {
                reasoning_effort,
                json_schema,
            },
        },
        sampling,
        use_session_state: false,
        log_vision: false,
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

    let completion_id = next_id("chatcmpl");
    let created = unix_timestamp();

    if body.stream {
        let include_usage = body
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        return Ok(chat_sse_response(
            rx,
            shutdown,
            completion_id,
            created,
            model_name,
            include_usage,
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
    let mut msg_obj = serde_json::Map::new();
    msg_obj.insert("role".into(), serde_json::Value::String("assistant".into()));
    if comp.content.is_empty() && !comp.tool_calls.is_empty() {
        msg_obj.insert("content".into(), serde_json::Value::Null);
    } else {
        msg_obj.insert("content".into(), serde_json::Value::String(comp.content));
    }
    if !comp.reasoning_content.is_empty() {
        msg_obj.insert(
            "reasoning_content".into(),
            serde_json::Value::String(comp.reasoning_content),
        );
    }
    if !comp.tool_calls.is_empty() {
        let tcs: Vec<OpenAiToolCall> = comp.tool_calls.iter().map(OpenAiToolCall::from).collect();
        msg_obj.insert(
            "tool_calls".into(),
            serde_json::to_value(tcs).unwrap_or(serde_json::Value::Array(vec![])),
        );
    }

    let payload = serde_json::json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": serde_json::Value::Object(msg_obj),
            "finish_reason": stats.finish_reason.as_openai_str(),
        }],
        "usage": UsagePayload::from_stats(&stats),
    });

    Ok(Json(payload).into_response())
}

pub(super) async fn completions_handler(
    State(state): State<AppState>,
    Json(body): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    let sampling = SamplingParams {
        max_tokens: body.max_tokens.unwrap_or(512).max(1),
        temperature: body.temperature.unwrap_or(0.0).max(0.0),
        top_p: body.top_p.unwrap_or(1.0).clamp(0.0, 1.0),
        min_p: body.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        top_k: body.top_k.unwrap_or(0),
        seed: body.seed,
        stop: body.stop.map(StopParam::into_vec).unwrap_or_default(),
    };

    let req = GenerateRequest {
        input: PromptInput::Completion {
            prompt: body.prompt,
            suffix: body.suffix,
            images: Vec::new(),
        },
        sampling,
        use_session_state: false,
        log_vision: false,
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
        is_completion: true,
        reasoning_effort: None,
        num_tools: 0,
        num_images: 0,
        stream: body.stream,
    });

    let completion_id = next_id("cmpl");
    let created = unix_timestamp();

    if body.stream {
        let include_usage = body
            .stream_options
            .as_ref()
            .map(|o| o.include_usage)
            .unwrap_or(false);
        return Ok(completion_sse_response(
            rx,
            shutdown,
            completion_id,
            created,
            model_name,
            include_usage,
            logger,
        ));
    }

    let mut text = String::new();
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
                match d {
                    OutputDelta::Content(s) | OutputDelta::Reasoning(s) => text.push_str(&s),
                    OutputDelta::ToolCall(_) => {}
                }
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
    let payload = serde_json::json!({
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "text": text,
            "finish_reason": stats.finish_reason.as_openai_str(),
        }],
        "usage": UsagePayload::from_stats(&stats),
    });

    Ok(Json(payload).into_response())
}
