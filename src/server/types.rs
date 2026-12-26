//! Request/response schemas and API error mapping for the OpenAI-compatible server.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};

use crate::engine::GenerateStats;
use crate::output::ParsedToolCall;

// --- Error Handling ---

pub(super) struct ApiError {
    pub(super) status: StatusCode,
    pub(super) message: String,
    pub(super) err_type: &'static str,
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
        }
    }

    pub(super) fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
            err_type: "server_error",
        }
    }

    pub(super) fn service_unavailable(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: msg.into(),
            err_type: "server_error",
        }
    }

    pub(super) fn generation(msg: impl Into<String>) -> Self {
        let msg = msg.into();
        if is_memory_error_message(&msg) {
            Self {
                status: StatusCode::INSUFFICIENT_STORAGE,
                message: msg,
                err_type: "insufficient_memory",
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
                "param": serde_json::Value::Null,
                "code": serde_json::Value::Null
            }
        });
        (self.status, Json(body)).into_response()
    }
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
    pub(super) messages: serde_json::Value,
    pub(super) tools: Option<serde_json::Value>,
    pub(super) response_format: Option<ResponseFormat>,
    pub(super) reasoning_effort: Option<String>,
    pub(super) max_tokens: Option<usize>,
    pub(super) max_completion_tokens: Option<usize>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) min_p: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) seed: Option<u64>,
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) stream_options: Option<StreamOptions>,
}

#[derive(Debug, Deserialize)]
pub(super) struct CompletionRequest {
    pub(super) model: Option<String>,
    pub(super) prompt: String,
    pub(super) suffix: Option<String>,
    pub(super) max_tokens: Option<usize>,
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) min_p: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) seed: Option<u64>,
    pub(super) stop: Option<StopParam>,
    #[serde(default)]
    pub(super) stream: bool,
    pub(super) stream_options: Option<StreamOptions>,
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
