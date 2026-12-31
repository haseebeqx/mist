//! Axum route handlers for health, model discovery, memory release, chat completions and completions.

use std::collections::BTreeMap;

use axum::extract::{Path, State};
use axum::response::{IntoResponse, Response};
use axum::Json;

use crate::engine::{GenerateEvent, GenerateRequest, GenerateStats, PromptInput, SamplingParams};
use crate::lora::{infer_adapter_name, LoraInfo, ModelResolution};
use crate::memory;
use crate::output::{OutputDelta, ParsedCompletion, TokenLogprob};
use crate::prompt::{parse_openai_messages_value, RawPart};
use crate::tokenizer::ModelSettings;

use super::format::{next_id, unix_timestamp, RequestLogMeta, RequestLogger};
use super::sse::{chat_sse_response, completion_sse_response};
use super::types::{
    build_constrained_spec, chat_logprobs_json, compile_request_constraint,
    completion_logprobs_json, parse_openai_reasoning_effort, resolve_openai_tools_and_choice,
    validate_chat_logprobs, validate_penalties, ApiError, ChatCompletionRequest, CompletionRequest,
    LoadLoraRequest, OpenAiToolCall, ResponseFormat, StopParam, UnloadLoraRequest, UsagePayload,
};
use super::{is_shutting_down, wait_for_shutdown, AppState, ModelAliasTarget};

pub(super) async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    let info = state.backend.model_info();
    let concurrency = state.backend.concurrency_stats();
    let memory_snapshot = memory::global().map(|mgr| mgr.snapshot());
    let storage_snapshot = state.backend.storage_stats();
    let loras = state.backend.list_loras();
    let model_aliases: BTreeMap<&str, &str> = state
        .model_aliases
        .iter()
        .map(|(alias, target)| {
            let target_id = match target {
                ModelAliasTarget::Base => info.id.as_str(),
                ModelAliasTarget::Lora(name) => name.as_str(),
            };
            (alias.as_str(), target_id)
        })
        .collect();
    Json(serde_json::json!({
        "status": "ok",
        "model": info.id,
        "backend": info.backend,
        "has_vision": info.has_vision,
        "has_mtp": info.has_mtp,
        "max_context": info.max_context,
        "max_sessions": info.max_sessions,
        "sessions": concurrency,
        "loras": loras,
        "model_aliases": model_aliases,
        "memory": memory_snapshot,
        "storage": storage_snapshot,
    }))
}

fn model_object_json(info: &crate::engine::ModelInfo) -> serde_json::Value {
    serde_json::json!({
        "id": info.id,
        "object": "model",
        "created": unix_timestamp(),
        "owned_by": "mistral",
        "max_model_len": info.max_context,
    })
}

fn alias_base_model_object_json(alias: &str, info: &crate::engine::ModelInfo) -> serde_json::Value {
    serde_json::json!({
        "id": alias,
        "object": "model",
        "created": unix_timestamp(),
        "owned_by": "mistral",
        "max_model_len": info.max_context,
        "alias_for": info.id,
    })
}

fn lora_model_object_json(
    base_info: &crate::engine::ModelInfo,
    lora: &LoraInfo,
) -> serde_json::Value {
    serde_json::json!({
        "id": lora.name,
        "object": "model",
        "created": unix_timestamp(),
        "owned_by": "mistral",
        "parent": base_info.id,
        "root": lora.path,
        "max_model_len": base_info.max_context,
        "lora": lora,
    })
}

fn alias_lora_model_object_json(
    alias: &str,
    base_info: &crate::engine::ModelInfo,
    lora: &LoraInfo,
) -> serde_json::Value {
    serde_json::json!({
        "id": alias,
        "object": "model",
        "created": unix_timestamp(),
        "owned_by": "mistral",
        "parent": base_info.id,
        "root": lora.path,
        "max_model_len": base_info.max_context,
        "alias_for": lora.name,
        "lora": lora,
    })
}

pub(super) async fn models_handler(State(state): State<AppState>) -> impl IntoResponse {
    let info = state.backend.model_info();
    let mut data = vec![model_object_json(info)];
    let loras = state.backend.list_loras();
    for lora in &loras {
        data.push(lora_model_object_json(info, lora));
    }
    for (alias, target) in state.model_aliases.iter() {
        match target {
            ModelAliasTarget::Base => {
                data.push(alias_base_model_object_json(alias, info));
            }
            ModelAliasTarget::Lora(lora_name) => {
                if let Some(lora) = loras.iter().find(|l| l.name == *lora_name) {
                    data.push(alias_lora_model_object_json(alias, info, lora));
                }
            }
        }
    }
    Json(serde_json::json!({
        "object": "list",
        "data": data,
    }))
}

pub(super) async fn model_get_handler(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
) -> Result<Response, ApiError> {
    let requested = raw_id.trim_start_matches('/');
    let info = state.backend.model_info();
    if requested == info.id {
        return Ok(Json(model_object_json(info)).into_response());
    }
    if let Some(lora) = state.backend.find_lora_by_model_id(requested) {
        return Ok(Json(lora_model_object_json(info, &lora)).into_response());
    }
    if let Some(target) = state.model_aliases.get(requested) {
        match target {
            ModelAliasTarget::Base => {
                return Ok(Json(alias_base_model_object_json(requested, info)).into_response());
            }
            ModelAliasTarget::Lora(lora_name) => {
                if let Some(lora) = state.backend.find_lora_by_model_id(lora_name) {
                    return Ok(
                        Json(alias_lora_model_object_json(requested, info, &lora)).into_response()
                    );
                }
                return Err(ApiError::not_found(
                    format!(
                        "Model alias '{requested}' targets LoRA adapter '{lora_name}', which is not currently loaded"
                    ),
                    Some("model"),
                    Some("model_not_found"),
                ));
            }
        }
    }
    Err(ApiError::not_found(
        format!("The model '{requested}' does not exist"),
        Some("model"),
        Some("model_not_found"),
    ))
}

pub(super) async fn loras_list_handler(State(state): State<AppState>) -> impl IntoResponse {
    let data = state.backend.list_loras();
    Json(serde_json::json!({
        "object": "list",
        "data": data,
    }))
}

pub(super) async fn load_lora_handler(
    State(state): State<AppState>,
    Json(body): Json<LoadLoraRequest>,
) -> Result<Response, ApiError> {
    if is_shutting_down(&state.shutdown) {
        return Err(ApiError::service_unavailable("server is shutting down"));
    }
    let path_str = body.lora_path.trim().to_string();
    if path_str.is_empty() {
        return Err(ApiError::bad_request(
            "`lora_path` must be a non-empty path to a PEFT safetensors or GGUF LoRA adapter",
        ));
    }
    let scale = body.scale.unwrap_or(1.0);
    if !scale.is_finite() || scale < 0.0 {
        return Err(ApiError::bad_request(
            "`scale` must be a finite number >= 0.0",
        ));
    }
    let name = body
        .lora_name
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let candidate_name = match name.as_deref() {
        Some(n) => Some(n.to_string()),
        None => infer_adapter_name(std::path::Path::new(&path_str)).ok(),
    };
    if let Some(ref cname) = candidate_name {
        if state.model_aliases.contains_key(cname) {
            return Err(ApiError::conflict(format!(
                "LoRA adapter name '{cname}' conflicts with configured model alias"
            )));
        }
    }
    let backend = std::sync::Arc::clone(&state.backend);
    let loaded = tokio::task::spawn_blocking(move || {
        backend.load_lora(name, std::path::Path::new(&path_str), scale)
    })
    .await
    .map_err(|e| ApiError::internal(format!("LoRA load task failed: {e}")))?
    .map_err(|e| {
        let msg = format!("{e:#}");
        if msg.contains("already loaded") || msg.contains("conflicts with base model") {
            ApiError::conflict(msg)
        } else if msg.contains("does not exist")
            || msg.contains("invalid LoRA")
            || msg.contains("incompatible")
            || msg.contains("missing")
            || msg.contains("no matching")
            || msg.contains("unsupported")
        {
            ApiError::bad_request(msg)
        } else {
            ApiError::generation(msg)
        }
    })?;

    Ok(Json(serde_json::json!({
        "status": "ok",
        "lora": loaded,
    }))
    .into_response())
}

pub(super) async fn unload_lora_handler(
    State(state): State<AppState>,
    Json(body): Json<UnloadLoraRequest>,
) -> Result<Response, ApiError> {
    unload_lora_by_name(&state, body.lora_name.trim())
}

pub(super) async fn delete_lora_handler(
    State(state): State<AppState>,
    Path(raw_name): Path<String>,
) -> Result<Response, ApiError> {
    unload_lora_by_name(&state, raw_name.trim_start_matches('/').trim())
}

fn unload_lora_by_name(state: &AppState, name: &str) -> Result<Response, ApiError> {
    if is_shutting_down(&state.shutdown) {
        return Err(ApiError::service_unavailable("server is shutting down"));
    }
    if name.is_empty() {
        return Err(ApiError::bad_request("`lora_name` must not be empty"));
    }
    let unloaded = state.backend.unload_lora(name).map_err(|e| {
        let msg = format!("{e:#}");
        if msg.contains("not loaded") {
            ApiError::not_found(msg, Some("lora_name"), Some("lora_not_found"))
        } else {
            ApiError::internal(msg)
        }
    })?;
    Ok(Json(serde_json::json!({
        "status": "ok",
        "unloaded": unloaded,
    }))
    .into_response())
}

pub(super) async fn memory_release_handler(
    State(state): State<AppState>,
) -> Result<Response, ApiError> {
    if is_shutting_down(&state.shutdown) {
        return Err(ApiError::service_unavailable("server is shutting down"));
    }
    let backend = std::sync::Arc::clone(&state.backend);
    let release = tokio::task::spawn_blocking(move || backend.release_memory())
        .await
        .map_err(|e| ApiError::internal(format!("memory release task failed: {e}")))?
        .map_err(|e| ApiError::internal(format!("memory release failed: {e}")))?;

    Ok(Json(serde_json::json!({
        "status": "ok",
        "freed_bytes": release.freed_bytes,
        "before": release.before,
        "after": release.after,
    }))
    .into_response())
}

fn extract_json_schema(rf: Option<&ResponseFormat>) -> Result<Option<serde_json::Value>, ApiError> {
    let Some(rf) = rf else {
        return Ok(None);
    };
    match rf.kind.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(serde_json::json!({"type": "object"}))),
        "json_schema" => {
            let js = rf.json_schema.as_ref().ok_or_else(|| {
                ApiError::bad_request(
                    "`response_format` of type 'json_schema' missing 'json_schema'",
                )
            })?;
            if let Some(inner) = js.get("schema") {
                Ok(Some(inner.clone()))
            } else {
                Ok(Some(js.clone()))
            }
        }
        other => Err(ApiError::bad_request(format!(
            "unsupported response_format.type '{other}' (expected: text, json_object, json_schema)"
        ))),
    }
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

    let reasoning_effort = parse_openai_reasoning_effort(body.reasoning_effort.as_deref())?;
    let json_schema = extract_json_schema(body.response_format.as_ref())?;
    let resolved_tools =
        resolve_openai_tools_and_choice(body.tools.as_ref(), body.tool_choice.as_ref())?;
    let (presence_penalty, frequency_penalty, repetition_penalty) = validate_penalties(
        body.presence_penalty,
        body.frequency_penalty,
        body.repetition_penalty,
    )?;
    let (want_logprobs, top_logprobs) = validate_chat_logprobs(body.logprobs, body.top_logprobs)?;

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

    let num_images = messages
        .iter()
        .flat_map(|m| m.parts.iter())
        .filter(|p| matches!(p, RawPart::ImageSource(_)))
        .count();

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
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        logprobs: want_logprobs,
        top_logprobs,
        tool_choice,
        constraint,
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
            want_logprobs,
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

    let mut choice_obj = serde_json::Map::new();
    choice_obj.insert("index".into(), serde_json::json!(0));
    choice_obj.insert("message".into(), serde_json::Value::Object(msg_obj));
    if want_logprobs {
        choice_obj.insert("logprobs".into(), chat_logprobs_json(&comp.logprobs));
    } else {
        choice_obj.insert("logprobs".into(), serde_json::Value::Null);
    }
    choice_obj.insert(
        "finish_reason".into(),
        serde_json::json!(stats.finish_reason.as_openai_str()),
    );

    let payload = serde_json::json!({
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [serde_json::Value::Object(choice_obj)],
        "usage": UsagePayload::from_stats(&stats),
    });

    Ok(Json(payload).into_response())
}

pub(super) async fn completions_handler(
    State(state): State<AppState>,
    Json(body): Json<CompletionRequest>,
) -> Result<Response, ApiError> {
    let (presence_penalty, frequency_penalty, repetition_penalty) = validate_penalties(
        body.presence_penalty,
        body.frequency_penalty,
        body.repetition_penalty,
    )?;
    let (want_logprobs, top_logprobs) = match body.logprobs {
        Some(n) if n > 5 => {
            return Err(ApiError::bad_request(
                "`logprobs` for /v1/completions must be between 0 and 5",
            ));
        }
        Some(n) => (true, n),
        None => (false, 0),
    };

    let sampling = SamplingParams {
        max_tokens: body.max_tokens.unwrap_or(512).max(1),
        temperature: body.temperature.unwrap_or(0.0).max(0.0),
        top_p: body.top_p.unwrap_or(1.0).clamp(0.0, 1.0),
        min_p: body.min_p.unwrap_or(0.0).clamp(0.0, 1.0),
        top_k: body.top_k.unwrap_or(0),
        seed: body.seed,
        stop: body.stop.map(StopParam::into_vec).unwrap_or_default(),
        presence_penalty,
        frequency_penalty,
        repetition_penalty,
        logprobs: want_logprobs,
        top_logprobs,
        ..SamplingParams::default()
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
        input: PromptInput::Completion {
            prompt: body.prompt,
            suffix: body.suffix,
            images: Vec::new(),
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
            want_logprobs,
            logger,
        ));
    }

    let mut text = String::new();
    let mut logprobs: Vec<TokenLogprob> = Vec::new();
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
                    OutputDelta::ContentLogprobs {
                        text: s,
                        logprobs: lps,
                    } => {
                        text.push_str(&s);
                        logprobs.extend(lps);
                    }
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
    let lp_val = if want_logprobs {
        completion_logprobs_json(&logprobs, 0)
    } else {
        serde_json::Value::Null
    };
    let payload = serde_json::json!({
        "id": completion_id,
        "object": "text_completion",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "text": text,
            "logprobs": lp_val,
            "finish_reason": stats.finish_reason.as_openai_str(),
        }],
        "usage": UsagePayload::from_stats(&stats),
    });

    Ok(Json(payload).into_response())
}
