//! Server-Sent Events serialization for streaming chat completions and completions.

use std::convert::Infallible;
use std::time::Duration;

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use tokio::sync::{mpsc, watch};

use crate::engine::GenerateEvent;
use crate::output::OutputDelta;

use super::format::RequestLogger;
use super::types::{
    chat_logprobs_json, completion_logprobs_json, is_memory_error_message, UsagePayload,
};
use super::wait_for_shutdown;

pub(super) fn cancellable_event_stream(
    rx: mpsc::UnboundedReceiver<GenerateEvent>,
    shutdown: watch::Receiver<bool>,
) -> impl futures_util::Stream<Item = GenerateEvent> {
    futures_util::stream::unfold(Some((rx, shutdown)), |state| async move {
        let (mut rx, mut shutdown) = state?;
        tokio::select! {
            biased;
            _ = wait_for_shutdown(&mut shutdown) => {
                drop(rx);
                None
            }
            ev = rx.recv() => ev.map(|ev| (ev, Some((rx, shutdown)))),
        }
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn chat_sse_response(
    rx: mpsc::UnboundedReceiver<GenerateEvent>,
    shutdown: watch::Receiver<bool>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    want_logprobs: bool,
    mut logger: RequestLogger,
) -> Response {
    let init_chunk = serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant" },
            "logprobs": serde_json::Value::Null,
            "finish_reason": serde_json::Value::Null
        }]
    });

    let init_stream = futures_util::stream::once(async move {
        Ok::<Event, Infallible>(Event::default().data(init_chunk.to_string()))
    });

    let body_stream = cancellable_event_stream(rx, shutdown).flat_map(move |ev| {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match ev {
            GenerateEvent::Started(info) => {
                logger.on_started(&info);
            }
            GenerateEvent::Delta(delta) => {
                logger.on_delta(&delta);
                let (delta_json, lp_json) = match delta {
                    OutputDelta::Content(s) => {
                        (serde_json::json!({ "content": s }), serde_json::Value::Null)
                    }
                    OutputDelta::ContentLogprobs { text, logprobs } => {
                        let lp = if want_logprobs && !logprobs.is_empty() {
                            chat_logprobs_json(&logprobs)
                        } else {
                            serde_json::Value::Null
                        };
                        (serde_json::json!({ "content": text }), lp)
                    }
                    OutputDelta::Reasoning(s) => (
                        serde_json::json!({ "reasoning_content": s }),
                        serde_json::Value::Null,
                    ),
                    OutputDelta::ToolCall(tc) => (
                        serde_json::json!({
                            "tool_calls": [{
                                "index": tc.index,
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments
                                }
                            }]
                        }),
                        serde_json::Value::Null,
                    ),
                };
                let chunk = serde_json::json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": delta_json,
                        "logprobs": lp_json,
                        "finish_reason": serde_json::Value::Null
                    }]
                });
                events.push(Ok(Event::default().data(chunk.to_string())));
            }
            GenerateEvent::Done(stats) => {
                logger.on_done(&stats);
                let fin_chunk = serde_json::json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "logprobs": serde_json::Value::Null,
                        "finish_reason": stats.finish_reason.as_openai_str()
                    }]
                });
                events.push(Ok(Event::default().data(fin_chunk.to_string())));
                if include_usage {
                    let usage_chunk = serde_json::json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": UsagePayload::from_stats(&stats)
                    });
                    events.push(Ok(Event::default().data(usage_chunk.to_string())));
                }
                events.push(Ok(Event::default().data("[DONE]")));
            }
            GenerateEvent::Error(msg) => {
                logger.on_error(&msg);
                let err_type = if is_memory_error_message(&msg) {
                    "insufficient_memory"
                } else {
                    "server_error"
                };
                let err_chunk = serde_json::json!({
                    "error": { "message": msg, "type": err_type }
                });
                events.push(Ok(Event::default().data(err_chunk.to_string())));
                events.push(Ok(Event::default().data("[DONE]")));
            }
        }
        futures_util::stream::iter(events)
    });

    let stream = init_stream.chain(body_stream);
    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn completion_sse_response(
    rx: mpsc::UnboundedReceiver<GenerateEvent>,
    shutdown: watch::Receiver<bool>,
    id: String,
    created: u64,
    model: String,
    include_usage: bool,
    want_logprobs: bool,
    mut logger: RequestLogger,
) -> Response {
    let mut text_offset = 0usize;
    let stream = cancellable_event_stream(rx, shutdown).flat_map(move |ev| {
        let mut events: Vec<Result<Event, Infallible>> = Vec::new();
        match ev {
            GenerateEvent::Started(info) => {
                logger.on_started(&info);
            }
            GenerateEvent::Delta(delta) => {
                logger.on_delta(&delta);
                match delta {
                    OutputDelta::Content(s) | OutputDelta::Reasoning(s) => {
                        text_offset += s.len();
                        let chunk = serde_json::json!({
                            "id": id,
                            "object": "text_completion",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "text": s,
                                "logprobs": serde_json::Value::Null,
                                "finish_reason": serde_json::Value::Null
                            }]
                        });
                        events.push(Ok(Event::default().data(chunk.to_string())));
                    }
                    OutputDelta::ContentLogprobs { text, logprobs } => {
                        let lp = if want_logprobs && !logprobs.is_empty() {
                            completion_logprobs_json(&logprobs, text_offset)
                        } else {
                            serde_json::Value::Null
                        };
                        text_offset += text.len();
                        let chunk = serde_json::json!({
                            "id": id,
                            "object": "text_completion",
                            "created": created,
                            "model": model,
                            "choices": [{
                                "index": 0,
                                "text": text,
                                "logprobs": lp,
                                "finish_reason": serde_json::Value::Null
                            }]
                        });
                        events.push(Ok(Event::default().data(chunk.to_string())));
                    }
                    OutputDelta::ToolCall(_) => {}
                }
            }
            GenerateEvent::Done(stats) => {
                logger.on_done(&stats);
                let fin_chunk = serde_json::json!({
                    "id": id,
                    "object": "text_completion",
                    "created": created,
                    "model": model,
                    "choices": [{
                        "index": 0,
                        "text": "",
                        "logprobs": serde_json::Value::Null,
                        "finish_reason": stats.finish_reason.as_openai_str()
                    }]
                });
                events.push(Ok(Event::default().data(fin_chunk.to_string())));
                if include_usage {
                    let usage_chunk = serde_json::json!({
                        "id": id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [],
                        "usage": UsagePayload::from_stats(&stats)
                    });
                    events.push(Ok(Event::default().data(usage_chunk.to_string())));
                }
                events.push(Ok(Event::default().data("[DONE]")));
            }
            GenerateEvent::Error(msg) => {
                logger.on_error(&msg);
                let err_type = if is_memory_error_message(&msg) {
                    "insufficient_memory"
                } else {
                    "server_error"
                };
                let err_chunk = serde_json::json!({
                    "error": { "message": msg, "type": err_type }
                });
                events.push(Ok(Event::default().data(err_chunk.to_string())));
                events.push(Ok(Event::default().data("[DONE]")));
            }
        }
        futures_util::stream::iter(events)
    });

    Sse::new(stream)
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(15)))
        .into_response()
}
