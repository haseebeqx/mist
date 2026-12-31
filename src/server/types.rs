//! Request/response schemas, validation, and API error mapping for the OpenAI-compatible server.

use std::collections::HashSet;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

use crate::constrained::{CompiledConstraint, ConstrainedSpec, ToolGrammarSpec};
use crate::engine::GenerateStats;
use crate::output::{ParsedToolCall, TokenLogprob};
use crate::sampler::ToolChoice;
use crate::server::InferenceBackend;
use crate::tokenizer::ReasoningEffort;

// --- Error Handling ---

pub(super) struct ApiError {
    pub(super) status: StatusCode,
    pub(super) message: String,
    pub(super) err_type: &'static str,
    pub(super) param: Option<&'static str>,
    pub(super) code: Option<&'static str>,
}

pub(super) fn is_memory_error_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("memory")
        || lower.contains("reservation denied")
        || lower.contains("alloc failed")
        || lower.contains("allocation failed")
        || lower.contains("out of memory")
}

impl ApiError {
    pub(super) fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
            err_type: "invalid_request_error",
            param: None,
            code: None,
        }
    }

    pub(super) fn not_found(
        msg: impl Into<String>,
        param: Option<&'static str>,
        code: Option<&'static str>,
    ) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
            err_type: "invalid_request_error",
            param,
            code,
        }
    }

    pub(super) fn conflict(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::CONFLICT,
            message: msg.into(),
            err_type: "invalid_request_error",
            param: None,
            code: Some("lora_already_loaded"),
        }
    }

    pub(super) fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
            err_type: "server_error",
            param: None,
            code: None,
        }
    }

    pub(super) fn service_unavailable(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: msg.into(),
            err_type: "server_error",
            param: None,
            code: None,
        }
    }

    pub(super) fn generation(msg: impl Into<String>) -> Self {
        let msg = msg.into();
        if is_memory_error_message(&msg) {
            Self {
                status: StatusCode::INSUFFICIENT_STORAGE,
                message: msg,
                err_type: "insufficient_memory",
                param: None,
                code: None,
            }
        } else {
            Self::internal(msg)
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "error": {
                "message": self.message,
                "type": self.err_type,
                "param": self.param,
                "code": self.code,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

// --- Shared Validation & Conversion Helpers ---

pub(super) fn parse_openai_reasoning_effort(
    raw: Option<&str>,
) -> Result<ReasoningEffort, ApiError> {
    match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        None | Some("low") | Some("minimal") => Ok(ReasoningEffort::Low),
        Some("medium") | Some("high") => Ok(ReasoningEffort::High),
        Some("max") | Some("xhigh") => Ok(ReasoningEffort::Max),
        Some("none") | Some("off") => Ok(ReasoningEffort::None),
        Some(other) => Err(ApiError::bad_request(format!(
            "unsupported reasoning_effort '{other}' (expected: low, medium, high, max, none)"
        ))),
    }
}

pub(super) fn validate_penalties(
    presence: Option<f32>,
    frequency: Option<f32>,
    repetition: Option<f32>,
) -> Result<(f32, f32, f32), ApiError> {
    let pres = presence.unwrap_or(0.0);
    if !pres.is_finite() || !(-2.0..=2.0).contains(&pres) {
        return Err(ApiError::bad_request(
            "`presence_penalty` must be a finite number between -2.0 and 2.0",
        ));
    }
    let freq = frequency.unwrap_or(0.0);
    if !freq.is_finite() || !(-2.0..=2.0).contains(&freq) {
        return Err(ApiError::bad_request(
            "`frequency_penalty` must be a finite number between -2.0 and 2.0",
        ));
    }
    let rep = repetition.unwrap_or(1.0);
    if !rep.is_finite() || rep <= 0.0 || rep > 100.0 {
        return Err(ApiError::bad_request(
            "`repetition_penalty` must be a finite number > 0.0 and <= 100.0",
        ));
    }
    Ok((pres, freq, rep))
}

pub(super) fn validate_chat_logprobs(
    logprobs: Option<bool>,
    top_logprobs: Option<usize>,
) -> Result<(bool, usize), ApiError> {
    if let Some(n) = top_logprobs {
        if n > 20 {
            return Err(ApiError::bad_request(
                "`top_logprobs` must be between 0 and 20",
            ));
        }
        if logprobs == Some(false) {
            return Err(ApiError::bad_request(
                "`top_logprobs` cannot be specified when `logprobs` is false",
            ));
        }
        return Ok((true, n));
    }
    Ok((logprobs.unwrap_or(false), 0))
}

/// Extract function name from either Chat Completions tool object (`{type:"function", function:{name}}`)
/// or Responses API flattened tool object (`{type:"function", name}`).
fn extract_tool_name<'a>(
    obj: &'a serde_json::Map<String, serde_json::Value>,
    ctx: &str,
) -> Result<&'a str, ApiError> {
    let kind = obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("function");
    if kind != "function" {
        return Err(ApiError::bad_request(format!(
            "{ctx} has unsupported tool type '{kind}' (only 'function' tools are supported)"
        )));
    }
    let name = obj
        .get("function")
        .and_then(|v| v.as_object())
        .and_then(|f| f.get("name"))
        .and_then(|v| v.as_str())
        .or_else(|| obj.get("name").and_then(|v| v.as_str()))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    name.ok_or_else(|| {
        ApiError::bad_request(format!("{ctx} missing non-empty string function 'name'"))
    })
}

/// Normalize an OpenAI Chat Completions or Responses API tool item into the canonical
/// `{"type": "function", "function": {"name", "description"?, "parameters"}}` shape.
fn normalize_openai_tool(
    item: &serde_json::Value,
    idx: usize,
) -> Result<(String, serde_json::Value), ApiError> {
    let ctx = format!("tools[{idx}]");
    let obj = item
        .as_object()
        .ok_or_else(|| ApiError::bad_request(format!("{ctx} must be an object")))?;
    let name = extract_tool_name(obj, &ctx)?.to_string();

    // Already in Chat Completions nested shape? Preserve cleanly.
    if let Some(func_obj) = obj.get("function").and_then(|v| v.as_object()) {
        let mut func = func_obj.clone();
        func.insert("name".into(), serde_json::Value::String(name.clone()));
        return Ok((
            name,
            serde_json::json!({
                "type": "function",
                "function": serde_json::Value::Object(func),
            }),
        ));
    }

    // Flattened Responses API shape: {type: "function", name, description?, parameters?, strict?}
    let mut func = serde_json::Map::new();
    func.insert("name".into(), serde_json::Value::String(name.clone()));
    if let Some(desc) = obj.get("description").and_then(|v| v.as_str()) {
        if !desc.is_empty() {
            func.insert(
                "description".into(),
                serde_json::Value::String(desc.to_string()),
            );
        }
    }
    let parameters = obj
        .get("parameters")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
    func.insert("parameters".into(), parameters);
    if let Some(strict) = obj.get("strict") {
        func.insert("strict".into(), strict.clone());
    }
    Ok((
        name,
        serde_json::json!({
            "type": "function",
            "function": serde_json::Value::Object(func),
        }),
    ))
}

enum ParsedToolChoice {
    Auto,
    None,
    Required,
    Named(String),
    AllowedTools { required: bool, names: Vec<String> },
}

fn parse_openai_tool_choice(val: Option<&serde_json::Value>) -> Result<ParsedToolChoice, ApiError> {
    let Some(v) = val else {
        return Ok(ParsedToolChoice::Auto);
    };
    match v {
        serde_json::Value::Null => Ok(ParsedToolChoice::Auto),
        serde_json::Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(ParsedToolChoice::Auto),
            "none" => Ok(ParsedToolChoice::None),
            "required" => Ok(ParsedToolChoice::Required),
            other => Err(ApiError::bad_request(format!(
                "unsupported tool_choice '{other}' (expected: none, auto, required, or function object)"
            ))),
        },
        serde_json::Value::Object(obj) => {
            let kind = obj
                .get("type")
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_ascii_lowercase())
                .ok_or_else(|| {
                    ApiError::bad_request("`tool_choice` object missing string field 'type'")
                })?;
            match kind.as_str() {
                "auto" => Ok(ParsedToolChoice::Auto),
                "none" => Ok(ParsedToolChoice::None),
                "required" => Ok(ParsedToolChoice::Required),
                "function" => {
                    let name = obj
                        .get("function")
                        .and_then(|f| f.as_object())
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .or_else(|| obj.get("name").and_then(|n| n.as_str()))
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            ApiError::bad_request(
                                "`tool_choice` of type 'function' requires non-empty function 'name'",
                            )
                        })?;
                    Ok(ParsedToolChoice::Named(name.to_string()))
                }
                "allowed_tools" => {
                    let mode = obj
                        .get("mode")
                        .and_then(|m| m.as_str())
                        .unwrap_or("auto")
                        .trim()
                        .to_ascii_lowercase();
                    let required = match mode.as_str() {
                        "auto" => false,
                        "required" => true,
                        other => {
                            return Err(ApiError::bad_request(format!(
                                "unsupported tool_choice.mode '{other}' (expected: auto, required)"
                            )));
                        }
                    };
                    let tools_arr = obj
                        .get("tools")
                        .and_then(|t| t.as_array())
                        .ok_or_else(|| {
                            ApiError::bad_request(
                                "`tool_choice` of type 'allowed_tools' requires array 'tools'",
                            )
                        })?;
                    let mut names = Vec::with_capacity(tools_arr.len());
                    for (idx, item) in tools_arr.iter().enumerate() {
                        let item_obj = item.as_object().ok_or_else(|| {
                            ApiError::bad_request(format!(
                                "tool_choice.tools[{idx}] must be an object"
                            ))
                        })?;
                        let name =
                            extract_tool_name(item_obj, &format!("tool_choice.tools[{idx}]"))?;
                        names.push(name.to_string());
                    }
                    Ok(ParsedToolChoice::AllowedTools { required, names })
                }
                other => Err(ApiError::bad_request(format!(
                    "unsupported tool_choice.type '{other}' (expected: function, allowed_tools)"
                ))),
            }
        }
        _ => Err(ApiError::bad_request(
            "`tool_choice` must be a string ('none', 'auto', 'required') or an object",
        )),
    }
}

/// Resolved OpenAI `tools` + `tool_choice` ready for both prompt formatting and `llguidance`.
pub(super) struct ResolvedTools {
    pub(super) tools_json: Option<String>,
    pub(super) num_tools: usize,
    pub(super) tool_choice: ToolChoice,
    pub(super) tool_specs: Vec<ToolGrammarSpec>,
}

fn tool_specs_from_normalized(vals: &[serde_json::Value]) -> Vec<ToolGrammarSpec> {
    vals.iter()
        .filter_map(|v| {
            let func = v.get("function")?.as_object()?;
            let name = func.get("name")?.as_str()?.to_string();
            let parameters = func
                .get("parameters")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
            let strict = func
                .get("strict")
                .and_then(|s| s.as_bool())
                .unwrap_or(false);
            Some(ToolGrammarSpec {
                name,
                parameters,
                strict,
            })
        })
        .collect()
}

/// Build a `ConstrainedSpec` from parsed request schema, tools, and `tool_choice`.
pub(super) fn build_constrained_spec(
    json_schema: Option<&serde_json::Value>,
    tool_specs: &[ToolGrammarSpec],
    tool_choice: &ToolChoice,
    allow_parallel_tools: bool,
) -> ConstrainedSpec {
    let forbid_tools = matches!(tool_choice, ToolChoice::None);
    let tools_required = matches!(tool_choice, ToolChoice::Required | ToolChoice::Named(_));
    ConstrainedSpec {
        json_schema: json_schema.cloned(),
        tools: if forbid_tools {
            Vec::new()
        } else {
            tool_specs.to_vec()
        },
        tools_required,
        forbid_tools,
        allow_parallel_tools,
    }
}

/// Compile a request's `ConstrainedSpec` off the async runtime (no-op when empty).
pub(super) async fn compile_request_constraint(
    backend: &std::sync::Arc<dyn InferenceBackend>,
    spec: ConstrainedSpec,
) -> Result<Option<CompiledConstraint>, String> {
    if spec.is_empty() {
        return Ok(None);
    }
    let backend = std::sync::Arc::clone(backend);
    tokio::task::spawn_blocking(move || backend.compile_constraint(&spec))
        .await
        .map_err(|e| format!("constraint compilation task failed: {e}"))?
        .map_err(|e| format!("{e:#}"))
}

/// Resolve OpenAI `tools` and `tool_choice` into `ResolvedTools`.
/// Works identically for both `/v1/chat/completions` and `/v1/responses`.
pub(super) fn resolve_openai_tools_and_choice(
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&serde_json::Value>,
) -> Result<ResolvedTools, ApiError> {
    let parsed_choice = parse_openai_tool_choice(tool_choice)?;

    if matches!(parsed_choice, ParsedToolChoice::None) {
        return Ok(ResolvedTools {
            tools_json: None,
            num_tools: 0,
            tool_choice: ToolChoice::None,
            tool_specs: Vec::new(),
        });
    }

    let Some(tools_val) = tools else {
        return match parsed_choice {
            ParsedToolChoice::Auto => Ok(ResolvedTools {
                tools_json: None,
                num_tools: 0,
                tool_choice: ToolChoice::Auto,
                tool_specs: Vec::new(),
            }),
            ParsedToolChoice::None => Ok(ResolvedTools {
                tools_json: None,
                num_tools: 0,
                tool_choice: ToolChoice::None,
                tool_specs: Vec::new(),
            }),
            ParsedToolChoice::Required => Err(ApiError::bad_request(
                "`tool_choice` is 'required', but no `tools` were provided",
            )),
            ParsedToolChoice::Named(name) => Err(ApiError::bad_request(format!(
                "`tool_choice` requested tool '{name}', but no `tools` were provided"
            ))),
            ParsedToolChoice::AllowedTools { required, names } => {
                if required || !names.is_empty() {
                    Err(ApiError::bad_request(
                        "`tool_choice` of type 'allowed_tools' requires matching `tools`",
                    ))
                } else {
                    Ok(ResolvedTools {
                        tools_json: None,
                        num_tools: 0,
                        tool_choice: ToolChoice::Auto,
                        tool_specs: Vec::new(),
                    })
                }
            }
        };
    };

    if tools_val.is_null() {
        return resolve_openai_tools_and_choice(None, tool_choice);
    }

    let arr = tools_val
        .as_array()
        .ok_or_else(|| ApiError::bad_request("`tools` must be a JSON array"))?;

    let mut normalized: Vec<(String, serde_json::Value)> = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        normalized.push(normalize_openai_tool(item, idx)?);
    }

    match parsed_choice {
        ParsedToolChoice::Auto => {
            if normalized.is_empty() {
                return Ok(ResolvedTools {
                    tools_json: None,
                    num_tools: 0,
                    tool_choice: ToolChoice::Auto,
                    tool_specs: Vec::new(),
                });
            }
            let vals: Vec<serde_json::Value> = normalized.into_iter().map(|(_, v)| v).collect();
            let tool_specs = tool_specs_from_normalized(&vals);
            let num = vals.len();
            let json = serde_json::to_string(&vals)
                .map_err(|e| ApiError::bad_request(format!("invalid tools: {e}")))?;
            Ok(ResolvedTools {
                tools_json: Some(json),
                num_tools: num,
                tool_choice: ToolChoice::Auto,
                tool_specs,
            })
        }
        ParsedToolChoice::None => Ok(ResolvedTools {
            tools_json: None,
            num_tools: 0,
            tool_choice: ToolChoice::None,
            tool_specs: Vec::new(),
        }),
        ParsedToolChoice::Required => {
            if normalized.is_empty() {
                return Err(ApiError::bad_request(
                    "`tool_choice` is 'required', but `tools` is empty",
                ));
            }
            let choice = if normalized.len() == 1 {
                ToolChoice::Named(normalized[0].0.clone())
            } else {
                ToolChoice::Required
            };
            let vals: Vec<serde_json::Value> = normalized.into_iter().map(|(_, v)| v).collect();
            let tool_specs = tool_specs_from_normalized(&vals);
            let num = vals.len();
            let json = serde_json::to_string(&vals)
                .map_err(|e| ApiError::bad_request(format!("invalid tools: {e}")))?;
            Ok(ResolvedTools {
                tools_json: Some(json),
                num_tools: num,
                tool_choice: choice,
                tool_specs,
            })
        }
        ParsedToolChoice::Named(target) => {
            let filtered: Vec<serde_json::Value> = normalized
                .into_iter()
                .filter(|(n, _)| n == &target)
                .map(|(_, v)| v)
                .collect();
            if filtered.is_empty() {
                return Err(ApiError::bad_request(format!(
                    "`tool_choice` requested unknown tool '{target}'"
                )));
            }
            let tool_specs = tool_specs_from_normalized(&filtered);
            let num = filtered.len();
            let json = serde_json::to_string(&filtered)
                .map_err(|e| ApiError::bad_request(format!("invalid tools: {e}")))?;
            Ok(ResolvedTools {
                tools_json: Some(json),
                num_tools: num,
                tool_choice: ToolChoice::Named(target),
                tool_specs,
            })
        }
        ParsedToolChoice::AllowedTools { required, names } => {
            let avail: HashSet<&str> = normalized.iter().map(|(n, _)| n.as_str()).collect();
            for name in &names {
                if !avail.contains(name.as_str()) {
                    return Err(ApiError::bad_request(format!(
                        "`tool_choice.tools` requested unknown tool '{name}'"
                    )));
                }
            }
            let allow_set: HashSet<&str> = names.iter().map(String::as_str).collect();
            let filtered: Vec<(String, serde_json::Value)> = normalized
                .into_iter()
                .filter(|(n, _)| allow_set.contains(n.as_str()))
                .collect();
            if filtered.is_empty() {
                if required {
                    return Err(ApiError::bad_request(
                        "`tool_choice` mode 'required' matched zero allowed tools",
                    ));
                }
                return Ok(ResolvedTools {
                    tools_json: None,
                    num_tools: 0,
                    tool_choice: ToolChoice::None,
                    tool_specs: Vec::new(),
                });
            }
            let choice = if required {
                if filtered.len() == 1 {
                    ToolChoice::Named(filtered[0].0.clone())
                } else {
                    ToolChoice::Required
                }
            } else {
                ToolChoice::Auto
            };
            let vals: Vec<serde_json::Value> = filtered.into_iter().map(|(_, v)| v).collect();
            let tool_specs = tool_specs_from_normalized(&vals);
            let num = vals.len();
            let json = serde_json::to_string(&vals)
                .map_err(|e| ApiError::bad_request(format!("invalid tools: {e}")))?;
            Ok(ResolvedTools {
                tools_json: Some(json),
                num_tools: num,
                tool_choice: choice,
                tool_specs,
            })
        }
    }
}

pub(super) fn chat_logprobs_json(logprobs: &[TokenLogprob]) -> serde_json::Value {
    serde_json::json!({
        "content": logprobs,
        "refusal": serde_json::Value::Null,
    })
}

pub(super) fn completion_logprobs_json(
    logprobs: &[TokenLogprob],
    base_offset: usize,
) -> serde_json::Value {
    let mut tokens = Vec::with_capacity(logprobs.len());
    let mut token_logprobs = Vec::with_capacity(logprobs.len());
    let mut top_logprobs = Vec::with_capacity(logprobs.len());
    let mut text_offset = Vec::with_capacity(logprobs.len());
    let mut cur_off = base_offset;

    for lp in logprobs {
        tokens.push(lp.token.clone());
        token_logprobs.push(lp.logprob);
        text_offset.push(cur_off);
        cur_off += lp.token.len();

        let mut map = serde_json::Map::new();
        for top in &lp.top_logprobs {
            map.insert(top.token.clone(), serde_json::json!(top.logprob));
        }
        if map.is_empty() {
            map.insert(lp.token.clone(), serde_json::json!(lp.logprob));
        }
        top_logprobs.push(serde_json::Value::Object(map));
    }

    serde_json::json!({
        "tokens": tokens,
        "token_logprobs": token_logprobs,
        "top_logprobs": top_logprobs,
        "text_offset": text_offset,
    })
}

// --- Request & Response Schemas ---

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum StopParam {
    Single(String),
    Multiple(Vec<String>),
}

impl StopParam {
    pub(super) fn into_vec(self) -> Vec<String> {
        match self {
            Self::Single(s) => vec![s],
            Self::Multiple(v) => v,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct StreamOptions {
    #[serde(default)]
    pub(super) include_usage: bool,
}

#[derive(Debug, Deserialize)]
pub(super) struct ResponseFormat {
    #[serde(rename = "type")]
    pub(super) kind: String,
    pub(super) json_schema: Option<serde_json::Value>,
}

#[derive(Debug, Deserialize)]
pub(super) struct ChatCompletionRequest {
    pub(super) model: Option<String>,
    pub(super) lora: Option<String>,
    pub(super) messages: serde_json::Value,
    pub(super) tools: Option<serde_json::Value>,
    pub(super) tool_choice: Option<serde_json::Value>,
    pub(super) parallel_tool_calls: Option<bool>,
    pub(super) response_format: Option<ResponseFormat>,
    pub(super) reasoning_effort: Option<String>,
    pub(super) max_tokens: Option<usize>,
    pub(super) max_completion_tokens: Option<usize>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) min_p: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) presence_penalty: Option<f32>,
    pub(super) frequency_penalty: Option<f32>,
    pub(super) repetition_penalty: Option<f32>,
    pub(super) logprobs: Option<bool>,
    pub(super) top_logprobs: Option<usize>,
    pub(super) seed: Option<u64>,
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) stream_options: Option<StreamOptions>,
}

#[derive(Debug, Deserialize)]
pub(super) struct CompletionRequest {
    pub(super) model: Option<String>,
    pub(super) lora: Option<String>,
    pub(super) prompt: String,
    pub(super) suffix: Option<String>,
    pub(super) max_tokens: Option<usize>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) min_p: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) presence_penalty: Option<f32>,
    pub(super) frequency_penalty: Option<f32>,
    pub(super) repetition_penalty: Option<f32>,
    pub(super) logprobs: Option<usize>,
    pub(super) seed: Option<u64>,
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) stream_options: Option<StreamOptions>,
}

#[derive(Debug, Deserialize)]
pub(super) struct LoadLoraRequest {
    #[serde(alias = "name")]
    pub(super) lora_name: Option<String>,
    #[serde(alias = "path")]
    pub(super) lora_path: String,
    pub(super) scale: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub(super) struct UnloadLoraRequest {
    #[serde(alias = "name")]
    pub(super) lora_name: String,
}

#[derive(Debug, Serialize)]
pub(super) struct UsagePayload {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
    prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Serialize)]
pub(super) struct PromptTokensDetails {
    cached_tokens: usize,
}

impl UsagePayload {
    pub(super) fn from_stats(s: &GenerateStats) -> Self {
        Self {
            prompt_tokens: s.prompt_tokens,
            completion_tokens: s.completion_tokens,
            total_tokens: s.prompt_tokens + s.completion_tokens,
            prompt_tokens_details: PromptTokensDetails {
                cached_tokens: s.cached_prompt_tokens,
            },
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct OpenAiToolCall {
    pub(super) id: String,
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) function: OpenAiToolFunction,
}

#[derive(Debug, Serialize)]
pub(super) struct OpenAiToolFunction {
    pub(super) name: String,
    pub(super) arguments: String,
}

impl From<&ParsedToolCall> for OpenAiToolCall {
    fn from(tc: &ParsedToolCall) -> Self {
        Self {
            id: tc.id.clone(),
            kind: "function",
            function: OpenAiToolFunction {
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
            },
        }
    }
}
