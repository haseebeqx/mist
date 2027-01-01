//! End-to-end router and logging format tests.

use super::format::*;
use super::types::*;
use super::*;

use std::sync::Arc;

use anyhow::Result;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use tokio::sync::mpsc;
use tower::ServiceExt;

use crate::engine::{
    FinishReason, GenerateEvent, GenerateRequest, GenerateStartInfo, GenerateStats,
    MemoryReleaseResult, ModelInfo, PromptInput,
};
use crate::output::{OutputDelta, ParsedToolCall, TokenLogprob, TopLogprobItem};
use crate::sampler::ToolChoice;
use crate::state::{PrefixCacheWritePolicy, StorageStats};
use crate::tokenizer::ReasoningEffort;

struct MockBackend {
    info: ModelInfo,
    last_req: std::sync::Mutex<Option<GenerateRequest>>,
    release_calls: std::sync::atomic::AtomicUsize,
    loras: std::sync::RwLock<crate::lora::LoraRegistry>,
}

impl MockBackend {
    fn new() -> Self {
        Self {
            info: ModelInfo {
                id: "mistralai/NemoChonk-Nano-95B-A7B-Preview".into(),
                model_dir: "/tmp/mock".into(),
                backend: "metal3(Mock)".into(),
                vocab_size: 262_144,
                max_context: 1_048_576,
                max_sessions: 8,
                has_vision: true,
                has_mtp: true,
                total_ram_bytes: 64 * 1024 * 1024 * 1024,
                headroom_bytes: 16 * 1024 * 1024 * 1024,
                trunk_bytes: 11 * 1024 * 1024 * 1024,
                expert_budget_bytes: 36 * 1024 * 1024 * 1024,
                est_cached_experts: 11_000,
                total_experts: 14_336,
                scale_mode: "scales-raw".into(),
                load_secs: 0.5,
            },
            last_req: std::sync::Mutex::new(None),
            release_calls: std::sync::atomic::AtomicUsize::new(0),
            loras: std::sync::RwLock::new(crate::lora::LoraRegistry::new()),
        }
    }

    fn take_last_req(&self) -> Option<GenerateRequest> {
        self.last_req.lock().unwrap().take()
    }

    fn release_call_count(&self) -> usize {
        self.release_calls.load(std::sync::atomic::Ordering::SeqCst)
    }
}

impl InferenceBackend for MockBackend {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn storage_stats(&self) -> Option<StorageStats> {
        Some(StorageStats {
            disk_cache_enabled: true,
            disk_cache_encrypted: false,
            kv_spill_encrypted: false,
            encryption_mode: None,
            write_policy: PrefixCacheWritePolicy::WriteBack,
            ram_cache_cap_bytes: 256 * 1024 * 1024,
            ram_cache_bytes: 0,
            ram_cache_entries: 0,
            disk_quota_bytes: 32 * 1024 * 1024 * 1024,
            disk_write_budget_24h_bytes: Some(50 * 1024 * 1024 * 1024),
            disk_writes_24h_bytes: 0,
            disk_writes_session_bytes: 0,
            kv_spill_writes_session_bytes: 0,
            total_ssd_writes_session_bytes: 0,
            disk_writes_skipped_budget: 0,
            disk_writes_skipped_policy: 0,
            disk_tokens_reused: 0,
            ram_tokens_reused: 0,
            ttl_days: 14,
        })
    }

    fn count_tokens(&self, input: &PromptInput) -> Result<usize> {
        match input {
            PromptInput::Chat {
                messages,
                system,
                tools_json,
                ..
            } => {
                let mut total = 10usize;
                total += messages.len() * 7;
                if system.is_some() {
                    total += 5;
                }
                if tools_json.is_some() {
                    total += 12;
                }
                Ok(total)
            }
            _ => Ok(10),
        }
    }

    fn release_memory(&self) -> Result<MemoryReleaseResult> {
        self.release_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(MemoryReleaseResult {
            freed_bytes: 128 * 1024 * 1024,
            before: None,
            after: None,
        })
    }

    fn list_loras(&self) -> Vec<crate::lora::LoraInfo> {
        self.loras.read().unwrap().list_info()
    }

    fn resolve_model(
        &self,
        model_param: Option<&str>,
        explicit_lora: Option<&str>,
    ) -> Result<crate::lora::ModelResolution> {
        self.loras
            .read()
            .unwrap()
            .resolve_request(&self.info.id, model_param, explicit_lora)
    }

    fn find_lora_by_model_id(&self, requested: &str) -> Option<crate::lora::LoraInfo> {
        self.loras
            .read()
            .unwrap()
            .find_by_model_id(&self.info.id, requested)
    }

    fn load_lora(
        &self,
        name: Option<String>,
        path: &std::path::Path,
        scale: f32,
    ) -> Result<crate::lora::LoraInfo> {
        let resolved = match name {
            Some(n) if !n.trim().is_empty() => n.trim().to_string(),
            _ => crate::lora::infer_adapter_name(path)?,
        };
        let info = crate::lora::LoraInfo {
            name: resolved.clone(),
            path: path.display().to_string(),
            format: "safetensors".into(),
            max_rank: 16,
            alpha: Some(32.0),
            scale,
            num_modules: 4,
            has_embeddings: false,
            has_lm_head: false,
            memory_bytes: 1024 * 1024,
            fingerprint: format!("mockfp_{resolved}"),
        };
        let fp = crate::state::blake3_hash(resolved.as_bytes());
        let adapter = Arc::new(crate::lora::LoraAdapter {
            info: info.clone(),
            fingerprint: fp,
            max_rank: 16,
            tok_embeddings: None,
            blocks: Vec::new(),
            output: None,
            charged_bytes: 0,
        });
        self.loras.write().unwrap().insert(&self.info.id, adapter)?;
        Ok(info)
    }

    fn unload_lora(&self, name: &str) -> Result<crate::lora::LoraInfo> {
        self.loras
            .write()
            .unwrap()
            .remove(name)
            .map(|a| a.info.clone())
            .ok_or_else(|| anyhow::anyhow!("LoRA adapter '{name}' is not loaded"))
    }

    fn generate(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let is_tools = matches!(
            &req.input,
            PromptInput::Chat {
                tools_json: Some(_),
                ..
            }
        );
        let want_logprobs = req.sampling.logprobs;
        let first_stop = req.sampling.stop.first().cloned();
        *self.last_req.lock().unwrap() = Some(req);
        if is_tools {
            let _ = tx.send(GenerateEvent::Started(GenerateStartInfo {
                prompt_tokens: 40,
                cached_prompt_tokens: 20,
            }));
            let _ = tx.send(GenerateEvent::Delta(OutputDelta::Reasoning(
                "Need weather".into(),
            )));
            let _ = tx.send(GenerateEvent::Delta(OutputDelta::ToolCall(
                ParsedToolCall {
                    index: 0,
                    id: "call_0".into(),
                    name: "get_weather".into(),
                    arguments: r#"{"city":"Paris"}"#.into(),
                },
            )));
            let _ = tx.send(GenerateEvent::Done(GenerateStats {
                prompt_tokens: 40,
                cached_prompt_tokens: 20,
                completion_tokens: 12,
                finish_reason: FinishReason::ToolCalls,
                stop_sequence: None,
                prefill_secs: 0.05,
                prefill_eval_secs: 0.04,
                decode_secs: 0.1,
                mtp_steps: 4,
                mtp_drafted: 6,
                mtp_accepted: 5,
                expert_hit_pct: 95.0,
                ssd_read_bytes: 0,
                ssd_write_bytes: 0,
                state_bytes: 1024,
                cow_shared_kv_bytes: 0,
            }));
        } else {
            let _ = tx.send(GenerateEvent::Started(GenerateStartInfo {
                prompt_tokens: 18,
                cached_prompt_tokens: 0,
            }));
            let _ = tx.send(GenerateEvent::Delta(OutputDelta::Reasoning("2+2=4".into())));
            if want_logprobs {
                let _ = tx.send(GenerateEvent::Delta(OutputDelta::ContentLogprobs {
                    text: "4".into(),
                    logprobs: vec![TokenLogprob {
                        token: "4".into(),
                        logprob: -0.05,
                        bytes: Some(vec![b'4']),
                        top_logprobs: vec![
                            TopLogprobItem {
                                token: "4".into(),
                                logprob: -0.05,
                                bytes: Some(vec![b'4']),
                            },
                            TopLogprobItem {
                                token: "5".into(),
                                logprob: -3.2,
                                bytes: Some(vec![b'5']),
                            },
                        ],
                    }],
                }));
            } else {
                let _ = tx.send(GenerateEvent::Delta(OutputDelta::Content("4".into())));
            }
            let _ = tx.send(GenerateEvent::Done(GenerateStats {
                prompt_tokens: 18,
                cached_prompt_tokens: 0,
                completion_tokens: 5,
                finish_reason: FinishReason::Stop,
                stop_sequence: first_stop,
                prefill_secs: 0.02,
                prefill_eval_secs: 0.02,
                decode_secs: 0.05,
                mtp_steps: 2,
                mtp_drafted: 3,
                mtp_accepted: 2,
                expert_hit_pct: 100.0,
                ssd_read_bytes: 0,
                ssd_write_bytes: 0,
                state_bytes: 1024,
                cow_shared_kv_bytes: 0,
            }));
        }
        Ok(rx)
    }
}

#[test]
fn memory_errors_map_to_insufficient_storage() {
    let e = ApiError::generation("host memory reserve breached (available=1 extra=2 reserves=3)");
    assert_eq!(e.status, StatusCode::INSUFFICIENT_STORAGE);
    assert_eq!(e.err_type, "insufficient_memory");
    let e = ApiError::generation("unexpected kernel failure");
    assert_eq!(e.status, StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(e.err_type, "server_error");
}

#[tokio::test]
async fn health_and_models_endpoints_work() {
    let app = build_router(Arc::new(MockBackend::new()));

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["has_vision"], true);
    assert_eq!(v["max_sessions"], 8);
    assert_eq!(v["sessions"]["max_sessions"], 8);
    assert_eq!(v["storage"]["disk_cache_enabled"], true);
    assert_eq!(v["storage"]["write_policy"], "write-back");
    assert_eq!(
        v["storage"]["disk_write_budget_24h_bytes"],
        50u64 * 1024 * 1024 * 1024
    );
    assert_eq!(v["sessions"]["active_sessions"], 0);
    assert_eq!(v["sessions"]["queued_sessions"], 0);

    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["object"], "list");
    assert_eq!(
        v["data"][0]["id"],
        "mistralai/NemoChonk-Nano-95B-A7B-Preview"
    );
}

#[tokio::test]
async fn chat_completions_non_streaming_and_tool_calls() {
    let app = build_router(Arc::new(MockBackend::new()));

    let req_json = serde_json::json!({
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "temperature": 0.0
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(
        v["choices"][0]["message"]["reasoning_content"],
        "Need weather"
    );
    assert_eq!(
        v["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );
    assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"], 20);
}

#[tokio::test]
async fn chat_completions_streaming_sse_works() {
    let app = build_router(Arc::new(MockBackend::new()));

    let req_json = serde_json::json!({
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "stream": true,
        "stream_options": {"include_usage": true}
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(text.contains(r#""role":"assistant""#));
    assert!(text.contains(r#""reasoning_content":"2+2=4""#));
    assert!(text.contains(r#""content":"4""#));
    assert!(text.contains(r#""finish_reason":"stop""#));
    assert!(text.contains(r#""total_tokens":23"#));
    assert!(text.contains("data: [DONE]"));
}

#[tokio::test]
async fn completions_and_bad_request_handling() {
    let app = build_router(Arc::new(MockBackend::new()));

    // Valid /v1/completions
    let req_json = serde_json::json!({
        "prompt": "fn add(a: i32, b: i32) -> i32 {",
        "suffix": "}",
        "max_tokens": 32
    });
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["object"], "text_completion");

    // Invalid empty messages -> 400
    let bad_json = serde_json::json!({ "messages": [] });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(bad_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[test]
fn splash_style_speed_log_formatting() {
    assert_eq!(format_count(0), "0");
    assert_eq!(format_count(999), "999");
    assert_eq!(format_count(1_000), "1,000");
    assert_eq!(format_count(27_053), "27,053");
    assert_eq!(format_rate(31.74), "31.7");
    assert_eq!(format_rate(999.96), "1,000.0");
    assert_eq!(format_rate(1_240.52), "1,240.5");

    let chat_meta = RequestLogMeta {
        is_completion: false,
        reasoning_effort: Some(ReasoningEffort::Low),
        num_tools: 4,
        num_images: 1,
        stream: true,
    };
    let started = format_started_line(
        "12:16:59",
        &chat_meta,
        &GenerateStartInfo {
            prompt_tokens: 27_053,
            cached_prompt_tokens: 27_040,
        },
    );
    assert_eq!(
            started,
            "12:16:59 Started · input 27,053 · cached 27,040 · images 1 · effort low · tools 4 · stream"
        );

    let no_think_meta = RequestLogMeta {
        is_completion: false,
        reasoning_effort: Some(ReasoningEffort::None),
        num_tools: 0,
        num_images: 0,
        stream: false,
    };
    assert_eq!(
        format_started_line(
            "12:17:00",
            &no_think_meta,
            &GenerateStartInfo {
                prompt_tokens: 512,
                cached_prompt_tokens: 0,
            },
        ),
        "12:17:00 Started · input 512 · cached 0 · thinking off"
    );

    let stats = GenerateStats {
        prompt_tokens: 2_048,
        cached_prompt_tokens: 0,
        completion_tokens: 142,
        finish_reason: FinishReason::Stop,
        stop_sequence: None,
        prefill_secs: 1.85,
        prefill_eval_secs: 1.85,
        decode_secs: 5.73,
        mtp_steps: 60,
        mtp_drafted: 120,
        mtp_accepted: 94,
        expert_hit_pct: 96.4,
        ssd_read_bytes: 64 * 1024 * 1024,
        ssd_write_bytes: 0,
        state_bytes: 1024,
        cow_shared_kv_bytes: 0,
    };
    assert_eq!(
            format_done_line("12:17:04", &stats, 2),
            "12:17:04 Done · output 142 · tools 2 · TTFT 1.85s · prefill 1,107.0 tok/s · decode 24.6 tok/s · MTP 78% · experts 96.4%"
        );

    // Single-token output with 100% prefix cache hit (1 uncached token): omits noisy prefill/decode tok/s
    let cached_single = GenerateStats {
        prompt_tokens: 27_053,
        cached_prompt_tokens: 27_052,
        completion_tokens: 1,
        finish_reason: FinishReason::Length,
        stop_sequence: None,
        prefill_secs: 0.58,
        prefill_eval_secs: 0.05,
        decode_secs: 0.001,
        mtp_steps: 0,
        mtp_drafted: 0,
        mtp_accepted: 0,
        expert_hit_pct: 100.0,
        ssd_read_bytes: 0,
        ssd_write_bytes: 0,
        state_bytes: 1024,
        cow_shared_kv_bytes: 0,
    };
    assert_eq!(
        format_done_line("12:17:05", &cached_single, 0),
        "12:17:05 Done · output 1 · TTFT 0.58s · length"
    );

    assert_eq!(
        format_cancelled_line("12:17:06", Some(0.35), 1.42),
        "12:17:06 Cancelled · TTFT 0.35s · elapsed 1.42s"
    );
    assert_eq!(
        format_cancelled_line("12:17:06", None, 12.34),
        "12:17:06 Cancelled · elapsed 12.3s"
    );
    assert_eq!(
        format_error_line("12:17:07", "engine unavailable"),
        "12:17:07 Error · engine unavailable"
    );
}

struct HangingBackend {
    info: ModelInfo,
    started_tx: std::sync::Mutex<Option<oneshot::Sender<()>>>,
    shutdown_called: std::sync::atomic::AtomicBool,
    active_tx: std::sync::Mutex<Option<mpsc::UnboundedSender<GenerateEvent>>>,
}

impl HangingBackend {
    fn new() -> (Self, oneshot::Receiver<()>) {
        let (started_tx, started_rx) = oneshot::channel();
        (
            Self {
                info: MockBackend::new().info,
                started_tx: std::sync::Mutex::new(Some(started_tx)),
                shutdown_called: std::sync::atomic::AtomicBool::new(false),
                active_tx: std::sync::Mutex::new(None),
            },
            started_rx,
        )
    }

    fn is_shutdown_called(&self) -> bool {
        self.shutdown_called
            .load(std::sync::atomic::Ordering::Acquire)
    }

    fn is_receiver_closed(&self) -> bool {
        self.active_tx
            .lock()
            .unwrap()
            .as_ref()
            .map(|tx| tx.is_closed())
            .unwrap_or(false)
    }
}

impl InferenceBackend for HangingBackend {
    fn model_info(&self) -> &ModelInfo {
        &self.info
    }

    fn count_tokens(&self, _input: &PromptInput) -> Result<usize> {
        Ok(16)
    }

    fn generate(&self, _req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let _ = tx.send(GenerateEvent::Started(GenerateStartInfo {
            prompt_tokens: 16,
            cached_prompt_tokens: 0,
        }));
        let _ = tx.send(GenerateEvent::Delta(OutputDelta::Content("partial".into())));
        // Intentionally keep `tx` open without sending `Done` to simulate in-flight generation.
        *self.active_tx.lock().unwrap() = Some(tx);
        if let Some(notify) = self.started_tx.lock().unwrap().take() {
            let _ = notify.send(());
        }
        Ok(rx)
    }

    fn shutdown(&self) {
        self.shutdown_called
            .store(true, std::sync::atomic::Ordering::Release);
    }
}

#[tokio::test]
async fn shutdown_cancels_active_streaming_chat_response() {
    let (backend, started_rx) = HangingBackend::new();
    let backend = Arc::new(backend);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let app =
        build_router_with_shutdown(backend.clone(), shutdown_rx, RouterOptions::default()).unwrap();

    let req_json = serde_json::json!({
        "messages": [{"role": "user", "content": "Write a very long story"}],
        "stream": true
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    started_rx.await.unwrap();

    let mut body = res.into_body();
    // Read initial chunks while generation is still active.
    let first = tokio::time::timeout(Duration::from_secs(1), body.frame())
        .await
        .expect("timed out waiting for first SSE frame")
        .expect("stream ended prematurely")
        .unwrap();
    let first_bytes = first.into_data().unwrap();
    assert!(std::str::from_utf8(&first_bytes)
        .unwrap()
        .contains(r#""role":"assistant""#));

    // Trigger server shutdown while generation is still open.
    shutdown_tx.send(true).unwrap();

    // Stream must terminate promptly without waiting for `GenerateEvent::Done`.
    let drain = tokio::time::timeout(Duration::from_secs(1), async {
        while let Some(frame) = body.frame().await {
            let _ = frame.unwrap();
        }
    })
    .await;
    assert!(drain.is_ok(), "SSE stream hung after shutdown signal");
    assert!(
        backend.is_receiver_closed(),
        "engine receiver was not dropped on shutdown"
    );
}

#[tokio::test]
async fn shutdown_cancels_active_streaming_completion_response() {
    let (backend, started_rx) = HangingBackend::new();
    let backend = Arc::new(backend);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let app =
        build_router_with_shutdown(backend.clone(), shutdown_rx, RouterOptions::default()).unwrap();

    let req_json = serde_json::json!({
        "prompt": "Once upon a time",
        "stream": true
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    started_rx.await.unwrap();

    let mut body = res.into_body();
    let first = tokio::time::timeout(Duration::from_secs(1), body.frame())
        .await
        .expect("timed out waiting for first completion SSE frame")
        .expect("stream ended prematurely")
        .unwrap();
    let first_bytes = first.into_data().unwrap();
    assert!(std::str::from_utf8(&first_bytes)
        .unwrap()
        .contains(r#""text":"partial""#));

    shutdown_tx.send(true).unwrap();

    let drain = tokio::time::timeout(Duration::from_secs(1), async {
        while let Some(frame) = body.frame().await {
            let _ = frame.unwrap();
        }
    })
    .await;
    assert!(
        drain.is_ok(),
        "completion SSE stream hung after shutdown signal"
    );
    assert!(backend.is_receiver_closed());
}

#[tokio::test]
async fn shutdown_cancels_active_non_streaming_chat_request() {
    let (backend, started_rx) = HangingBackend::new();
    let backend = Arc::new(backend);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let app =
        build_router_with_shutdown(backend.clone(), shutdown_rx, RouterOptions::default()).unwrap();

    let req_json = serde_json::json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": false
    });
    let req_task = tokio::spawn(async move {
        app.oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
    });

    started_rx.await.unwrap();
    shutdown_tx.send(true).unwrap();

    let res = tokio::time::timeout(Duration::from_secs(1), req_task)
        .await
        .expect("non-streaming handler hung after shutdown signal")
        .unwrap();
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(backend.is_receiver_closed());
}

#[tokio::test]
async fn serve_exits_promptly_on_shutdown_during_active_sse_generation() {
    let listener = match tokio::net::TcpListener::bind("127.0.0.1:0").await {
        Ok(l) => l,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => return,
        Err(e) => panic!("failed to bind test listener: {e}"),
    };
    let addr = listener.local_addr().unwrap();

    let (backend, started_rx) = HangingBackend::new();
    let backend = Arc::new(backend);
    let (sig_tx, sig_rx) = oneshot::channel::<()>();

    let server_backend = backend.clone();
    let server_task = tokio::spawn(async move {
        serve_on_listener(
            listener,
            server_backend,
            RouterOptions::default(),
            async move {
                let _ = sig_rx.await;
            },
            std::future::pending(),
            Duration::from_secs(3),
        )
        .await
    });

    // Connect a real TCP HTTP client and start a streaming request.
    let stream = match tokio::net::TcpStream::connect(addr).await {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
            let _ = sig_tx.send(());
            let _ = server_task.await;
            return;
        }
        Err(e) => panic!("failed to connect test client: {e}"),
    };
    let body = r#"{"messages":[{"role":"user","content":"Hi"}],"stream":true}"#;
    let http_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut written = 0;
    let req_bytes = http_req.as_bytes();
    while written < req_bytes.len() {
        stream.writable().await.unwrap();
        match stream.try_write(&req_bytes[written..]) {
            Ok(n) => written += n,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
            Err(e) => panic!("write failed: {e}"),
        }
    }

    started_rx.await.unwrap();

    // Drain client socket in background while triggering server shutdown.
    let client_task = tokio::spawn(async move {
        let mut received = Vec::new();
        let mut buf = [0u8; 1024];
        loop {
            stream.readable().await.unwrap();
            match stream.try_read(&mut buf) {
                Ok(0) => break,
                Ok(n) => received.extend_from_slice(&buf[..n]),
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
                Err(_) => break,
            }
        }
        String::from_utf8_lossy(&received).into_owned()
    });

    // Simulate pressing Ctrl+C while generation is actively in-flight.
    sig_tx.send(()).unwrap();

    let server_res = tokio::time::timeout(Duration::from_secs(1), server_task)
        .await
        .expect("server hung on shutdown while generating")
        .unwrap();
    assert!(server_res.is_ok(), "server returned error: {server_res:?}");
    assert!(backend.is_shutdown_called());
    assert!(backend.is_receiver_closed());

    let response_text = tokio::time::timeout(Duration::from_secs(1), client_task)
        .await
        .expect("client stream did not close after server shutdown")
        .unwrap();
    assert!(response_text.contains("200 OK"));
}

#[tokio::test]
async fn anthropic_messages_non_streaming_text_thinking_and_stop_sequence() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(backend.clone());

    let req_json = serde_json::json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 512,
        "system": [
            {"type": "text", "text": "Be concise.", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "Always show math."}
        ],
        "thinking": {"type": "enabled", "budget_tokens": 8192},
        "output_config": {
            "format": {
                "type": "json_schema",
                "schema": {"type": "object", "properties": {"answer": {"type": "number"}}}
            }
        },
        "stop_sequences": ["DONE"],
        "messages": [{"role": "user", "content": "What is 2+2?"}]
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("anthropic-version", "2023-06-01")
                .header("x-api-key", "mist")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["type"], "message");
    assert_eq!(v["role"], "assistant");
    assert_eq!(v["model"], "claude-sonnet-4-5");
    assert!(v["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(v["stop_reason"], "stop_sequence");
    assert_eq!(v["stop_sequence"], "DONE");
    assert_eq!(v["content"][0]["type"], "thinking");
    assert_eq!(v["content"][0]["thinking"], "2+2=4");
    assert_eq!(v["content"][0]["signature"], "");
    assert_eq!(v["content"][1]["type"], "text");
    assert_eq!(v["content"][1]["text"], "4");
    assert_eq!(v["usage"]["input_tokens"], 18);
    assert_eq!(v["usage"]["cache_read_input_tokens"], 0);
    assert_eq!(v["usage"]["output_tokens"], 5);

    let captured = backend.take_last_req().unwrap();
    match captured.input {
        PromptInput::Chat {
            system, settings, ..
        } => {
            assert_eq!(system.as_deref(), Some("Be concise.\n\nAlways show math."));
            assert_eq!(settings.reasoning_effort, ReasoningEffort::High);
            assert!(settings.json_schema.is_some());
        }
        _ => panic!("expected Chat input"),
    }
    assert_eq!(captured.sampling.max_tokens, 512);
    assert_eq!(captured.sampling.stop, vec!["DONE"]);
}

#[tokio::test]
async fn anthropic_messages_non_streaming_tool_use_and_cache_usage() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(backend.clone());

    let req_json = serde_json::json!({
        "max_tokens": 1024,
        "system": "Use tools when asked.",
        "thinking": {"type": "disabled"},
        "tools": [
            {
                "name": "get_weather",
                "description": "Fetch weather",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            },
            {
                "name": "unused_tool",
                "input_schema": {"type": "object"}
            }
        ],
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [{"role": "user", "content": "Weather in Paris?"}]
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["stop_reason"], "tool_use");
    assert_eq!(v["stop_sequence"], serde_json::Value::Null);
    assert_eq!(v["content"][0]["type"], "thinking");
    assert_eq!(v["content"][0]["thinking"], "Need weather");
    assert_eq!(v["content"][1]["type"], "tool_use");
    assert_eq!(v["content"][1]["id"], "call_0");
    assert_eq!(v["content"][1]["name"], "get_weather");
    assert_eq!(v["content"][1]["input"]["city"], "Paris");
    // Total prompt tokens = 40, cached = 20 -> uncached input_tokens = 20, cache_read = 20.
    assert_eq!(v["usage"]["input_tokens"], 20);
    assert_eq!(v["usage"]["cache_read_input_tokens"], 20);
    assert_eq!(v["usage"]["cache_creation_input_tokens"], 0);
    assert_eq!(v["usage"]["output_tokens"], 12);

    // Verify tool_choice filtered tools and converted input_schema -> OpenAI function parameters.
    let captured = backend.take_last_req().unwrap();
    match captured.input {
        PromptInput::Chat {
            tools_json,
            settings,
            ..
        } => {
            assert_eq!(settings.reasoning_effort, ReasoningEffort::None);
            let parsed_tools: serde_json::Value =
                serde_json::from_str(tools_json.as_deref().unwrap()).unwrap();
            let arr = parsed_tools.as_array().unwrap();
            assert_eq!(arr.len(), 1);
            assert_eq!(arr[0]["type"], "function");
            assert_eq!(arr[0]["function"]["name"], "get_weather");
            assert_eq!(arr[0]["function"]["description"], "Fetch weather");
            assert_eq!(
                arr[0]["function"]["parameters"]["properties"]["city"]["type"],
                "string"
            );
        }
        _ => panic!("expected Chat input"),
    }
}

fn parse_sse_events(body: &str) -> Vec<(String, serde_json::Value)> {
    let mut out = Vec::new();
    for frame in body.split("\n\n") {
        let mut event_name = String::new();
        let mut data_lines = Vec::new();
        for line in frame.lines() {
            if let Some(ev) = line.strip_prefix("event:") {
                event_name = ev.trim().to_string();
            } else if let Some(d) = line.strip_prefix("data:") {
                data_lines.push(d.trim());
            }
        }
        if !data_lines.is_empty() {
            let joined = data_lines.join("\n");
            let val: serde_json::Value = serde_json::from_str(&joined)
                .unwrap_or_else(|e| panic!("invalid JSON in SSE frame `{joined}`: {e}"));
            out.push((event_name, val));
        }
    }
    out
}

#[tokio::test]
async fn anthropic_messages_streaming_sse_text_and_tools() {
    let app = build_router(Arc::new(MockBackend::new()));

    // 1. Streaming thinking + text
    let req_json = serde_json::json!({
        "model": "claude-sonnet-4-5",
        "max_tokens": 256,
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "stream": true
    });
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body.to_vec()).unwrap();
    assert!(!text.contains("[DONE]"));

    let events = parse_sse_events(&text);
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );
    assert_eq!(events[0].1["message"]["model"], "claude-sonnet-4-5");
    assert_eq!(events[0].1["message"]["usage"]["input_tokens"], 18);
    assert_eq!(events[1].1["index"], 0);
    assert_eq!(events[1].1["content_block"]["type"], "thinking");
    assert_eq!(events[2].1["delta"]["type"], "thinking_delta");
    assert_eq!(events[2].1["delta"]["thinking"], "2+2=4");
    assert_eq!(events[3].1["delta"]["type"], "signature_delta");
    assert_eq!(events[3].1["delta"]["signature"], "");
    assert_eq!(events[4].1["index"], 0);
    assert_eq!(events[5].1["index"], 1);
    assert_eq!(events[5].1["content_block"]["type"], "text");
    assert_eq!(events[6].1["delta"]["type"], "text_delta");
    assert_eq!(events[6].1["delta"]["text"], "4");
    assert_eq!(events[7].1["index"], 1);
    assert_eq!(events[8].1["delta"]["stop_reason"], "end_turn");
    assert_eq!(events[8].1["usage"]["output_tokens"], 5);
    assert_eq!(events[9].1["type"], "message_stop");

    // 2. Streaming tool_use
    let tool_req = serde_json::json!({
        "max_tokens": 256,
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "stream": true
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(tool_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8(body.to_vec()).unwrap();
    let events = parse_sse_events(&text);
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );
    assert_eq!(events[0].1["message"]["usage"]["input_tokens"], 20);
    assert_eq!(
        events[0].1["message"]["usage"]["cache_read_input_tokens"],
        20
    );
    assert_eq!(events[5].1["index"], 1);
    assert_eq!(events[5].1["content_block"]["type"], "tool_use");
    assert_eq!(events[5].1["content_block"]["id"], "call_0");
    assert_eq!(events[5].1["content_block"]["name"], "get_weather");
    assert_eq!(events[6].1["delta"]["type"], "input_json_delta");
    let partial: serde_json::Value =
        serde_json::from_str(events[6].1["delta"]["partial_json"].as_str().unwrap()).unwrap();
    assert_eq!(partial["city"], "Paris");
    assert_eq!(events[8].1["delta"]["stop_reason"], "tool_use");
    assert_eq!(events[8].1["usage"]["output_tokens"], 12);
}

#[tokio::test]
async fn anthropic_count_tokens_and_error_envelopes() {
    let app = build_router(Arc::new(MockBackend::new()));

    // Valid /v1/messages/count_tokens
    let count_req = serde_json::json!({
        "model": "claude-sonnet-4-5",
        "system": "Be helpful.",
        "tools": [{"name": "get_weather", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "Hello"}]
    });
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages/count_tokens")
                .header("content-type", "application/json")
                .body(Body::from(count_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    // MockBackend: 10 base + 7 (1 msg) + 5 (system) + 12 (tools) = 34
    assert_eq!(v["input_tokens"], 34);

    // Invalid max_tokens=0 -> Anthropic JSON error envelope
    let bad_req = serde_json::json!({
        "max_tokens": 0,
        "messages": [{"role": "user", "content": "Hi"}]
    });
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(bad_req.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["type"], "error");
    assert_eq!(v["error"]["type"], "invalid_request_error");

    // Malformed JSON -> still returns Anthropic JSON error envelope
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from("{not valid json"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["type"], "error");
    assert_eq!(v["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn shutdown_cancels_active_anthropic_streaming_and_non_streaming() {
    // 1. Streaming cancellation
    let (backend, started_rx) = HangingBackend::new();
    let backend = Arc::new(backend);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let app =
        build_router_with_shutdown(backend.clone(), shutdown_rx, RouterOptions::default()).unwrap();

    let req_json = serde_json::json!({
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Write a story"}],
        "stream": true
    });
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(req_json.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    started_rx.await.unwrap();

    let mut body = res.into_body();
    let first = tokio::time::timeout(Duration::from_secs(1), body.frame())
        .await
        .expect("timed out waiting for first Anthropic SSE frame")
        .expect("stream ended prematurely")
        .unwrap();
    let first_bytes = first.into_data().unwrap();
    assert!(std::str::from_utf8(&first_bytes)
        .unwrap()
        .contains("message_start"));

    shutdown_tx.send(true).unwrap();
    let drain = tokio::time::timeout(Duration::from_secs(1), async {
        while let Some(frame) = body.frame().await {
            let _ = frame.unwrap();
        }
    })
    .await;
    assert!(drain.is_ok(), "Anthropic SSE stream hung after shutdown");
    assert!(backend.is_receiver_closed());

    // 2. Non-streaming cancellation
    let (backend2, started_rx2) = HangingBackend::new();
    let backend2 = Arc::new(backend2);
    let (shutdown_tx2, shutdown_rx2) = watch::channel(false);
    let app2 = build_router_with_shutdown(backend2.clone(), shutdown_rx2, RouterOptions::default())
        .unwrap();

    let req_json2 = serde_json::json!({
        "max_tokens": 128,
        "messages": [{"role": "user", "content": "Hello"}],
        "stream": false
    });
    let req_task = tokio::spawn(async move {
        app2.oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(req_json2.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
    });
    started_rx2.await.unwrap();
    shutdown_tx2.send(true).unwrap();

    let res2 = tokio::time::timeout(Duration::from_secs(1), req_task)
        .await
        .expect("Anthropic non-streaming handler hung after shutdown")
        .unwrap();
    assert_eq!(res2.status(), StatusCode::SERVICE_UNAVAILABLE);
    let body2 = res2.into_body().collect().await.unwrap().to_bytes();
    let v2: serde_json::Value = serde_json::from_slice(&body2).unwrap();
    assert_eq!(v2["type"], "error");
    assert_eq!(v2["error"]["type"], "overloaded_error");
    assert!(backend2.is_receiver_closed());
}

#[test]
fn listening_log_includes_tool_name_and_version() {
    let backend = MockBackend::new();
    let addr: SocketAddr = "127.0.0.1:8080".parse().unwrap();
    let line = format_listening_log(addr, backend.model_info());
    let expected_prefix = format!(
        "[{} v{}] HTTP server listening on http://127.0.0.1:8080 ",
        env!("CARGO_PKG_NAME"),
        env!("CARGO_PKG_VERSION"),
    );
    assert!(
        line.starts_with(&expected_prefix),
        "unexpected listening log: {line}"
    );
    assert!(line.contains("model=mistralai/NemoChonk-Nano-95B-A7B-Preview"));
    assert!(line.contains("backend=metal3(Mock)"));
}

#[tokio::test]
async fn api_key_auth_protects_v1_routes_and_exempts_health_and_cors() {
    let app = build_router_with_api_key(
        Arc::new(MockBackend::new()),
        Some("sk-mist-secret".to_string()),
    );

    // /health is always accessible without an API key
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // CORS preflight OPTIONS bypasses auth
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/models")
                .header("origin", "http://localhost:3000")
                .header("access-control-request-method", "GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // Missing key on OpenAI route -> 401 OpenAI error envelope + WWW-Authenticate
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(
        res.headers()
            .get("www-authenticate")
            .and_then(|v| v.to_str().ok()),
        Some("Bearer")
    );
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["type"], "authentication_error");
    assert_eq!(v["error"]["code"], "invalid_api_key");

    // Wrong key on Anthropic route -> 401 Anthropic error envelope
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .header("x-api-key", "wrong-key")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 16
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::UNAUTHORIZED);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["type"], "error");
    assert_eq!(v["error"]["type"], "authentication_error");

    // Valid Authorization: Bearer succeeds on OpenAI routes
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .header("authorization", "Bearer sk-mist-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // Valid x-api-key succeeds on Anthropic and /v1/memory/release routes
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/memory/release")
                .header("x-api-key", "sk-mist-secret")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
}

#[tokio::test]
async fn model_get_endpoint_handles_slashes_encoding_and_404() {
    let app = build_router(Arc::new(MockBackend::new()));

    // Unencoded slash in model ID (e.g. OpenAI Python SDK / curl)
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/mistralai/NemoChonk-Nano-95B-A7B-Preview")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["id"], "mistralai/NemoChonk-Nano-95B-A7B-Preview");
    assert_eq!(v["object"], "model");
    assert_eq!(v["max_model_len"], 1_048_576);

    // Percent-encoded slash (%2F) in model ID
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/mistralai%2FNemoChonk-Nano-95B-A7B-Preview")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["id"], "mistralai/NemoChonk-Nano-95B-A7B-Preview");

    // Unknown model -> 404 model_not_found
    let res = app
        .oneshot(
            Request::builder()
                .uri("/v1/models/does-not-exist")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["code"], "model_not_found");
    assert_eq!(v["error"]["param"], "model");
}

#[tokio::test]
async fn memory_release_endpoint_invokes_backend_and_returns_freed_bytes() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(backend.clone());

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/memory/release")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(backend.release_call_count(), 1);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["freed_bytes"], 128u64 * 1024 * 1024);
}

#[tokio::test]
async fn openai_tool_choice_supports_none_required_named_and_allowed_tools() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(backend.clone());

    let two_tools = serde_json::json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object"}}}
    ]);

    // 1. tool_choice: "none" strips tools and sets ToolChoice::None
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": two_tools,
                        "tool_choice": "none"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    assert_eq!(req.sampling.tool_choice, ToolChoice::None);
    assert!(matches!(
        req.input,
        PromptInput::Chat {
            tools_json: None,
            ..
        }
    ));

    // 2. tool_choice: "required" with 2 tools keeps both and sets ToolChoice::Required
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": two_tools,
                        "tool_choice": "required"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    assert_eq!(req.sampling.tool_choice, ToolChoice::Required);

    // 3. Named tool_choice filters tools to ONLY the requested function
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": two_tools,
                        "tool_choice": {"type": "function", "function": {"name": "get_weather"}}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    assert_eq!(
        req.sampling.tool_choice,
        ToolChoice::Named("get_weather".into())
    );
    if let PromptInput::Chat {
        tools_json: Some(tj),
        ..
    } = req.input
    {
        let parsed: serde_json::Value = serde_json::from_str(&tj).unwrap();
        assert_eq!(parsed.as_array().unwrap().len(), 1);
        assert_eq!(parsed[0]["function"]["name"], "get_weather");
    } else {
        panic!("expected filtered tools_json");
    }

    // 4. allowed_tools filters subset and enforces required mode
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": two_tools,
                        "tool_choice": {
                            "type": "allowed_tools",
                            "mode": "required",
                            "tools": [{"type": "function", "function": {"name": "get_time"}}]
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    assert_eq!(
        req.sampling.tool_choice,
        ToolChoice::Named("get_time".into())
    );

    // 5. Unknown named tool or required without tools -> 400
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "tools": two_tools,
                        "tool_choice": {"type": "function", "function": {"name": "missing"}}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "tool_choice": "required"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn chat_and_completions_logprobs_and_repetition_penalties_work() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(backend.clone());

    // 1. Non-streaming Chat Completions with logprobs + penalties
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "2+2?"}],
                        "logprobs": true,
                        "top_logprobs": 2,
                        "presence_penalty": 0.4,
                        "frequency_penalty": 0.25,
                        "repetition_penalty": 1.15
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["choices"][0]["logprobs"]["content"][0]["token"], "4");
    assert_eq!(
        v["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let req = backend.take_last_req().unwrap();
    assert!(req.sampling.logprobs);
    assert_eq!(req.sampling.top_logprobs, 2);
    assert!((req.sampling.presence_penalty - 0.4).abs() < 1e-6);
    assert!((req.sampling.frequency_penalty - 0.25).abs() < 1e-6);
    assert!((req.sampling.repetition_penalty - 1.15).abs() < 1e-6);

    // 2. Streaming Chat Completions SSE carries logprobs in content chunk
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "2+2?"}],
                        "stream": true,
                        "logprobs": true,
                        "top_logprobs": 2
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let text =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let lp_chunk = text
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
        .find(|v| v["choices"][0]["logprobs"]["content"].is_array())
        .expect("SSE stream must contain a chunk with logprobs.content");
    assert_eq!(
        lp_chunk["choices"][0]["logprobs"]["content"][0]["token"],
        "4"
    );
    assert_eq!(
        lp_chunk["choices"][0]["logprobs"]["content"][0]["bytes"],
        serde_json::json!([52])
    );
    assert!(
        (lp_chunk["choices"][0]["logprobs"]["content"][0]["logprob"]
            .as_f64()
            .unwrap()
            - (-0.05))
            .abs()
            < 1e-6
    );

    // 3. Legacy /v1/completions logprobs format
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "prompt": "2+2=",
                        "logprobs": 2,
                        "repetition_penalty": 1.1
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["choices"][0]["logprobs"]["tokens"][0], "4");
    assert_eq!(v["choices"][0]["logprobs"]["text_offset"][0], 0);
    assert!(v["choices"][0]["logprobs"]["top_logprobs"][0]["4"].is_number());

    // 4. Out-of-range penalties / top_logprobs -> 400
    for bad in [
        serde_json::json!({"messages": [{"role": "user", "content": "x"}], "presence_penalty": 2.5}),
        serde_json::json!({"messages": [{"role": "user", "content": "x"}], "repetition_penalty": 0.0}),
        serde_json::json!({"messages": [{"role": "user", "content": "x"}], "logprobs": true, "top_logprobs": 25}),
        serde_json::json!({"messages": [{"role": "user", "content": "x"}], "logprobs": false, "top_logprobs": 2}),
    ] {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(bad.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            res.status(),
            StatusCode::BAD_REQUEST,
            "expected 400 for {bad}"
        );
    }
}

#[tokio::test]
async fn responses_api_non_streaming_chaining_tools_and_logprobs() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(backend.clone());

    // 1. Simple string input + instructions + reasoning + text.format + logprobs + penalties
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "input": "What is 2+2?",
                        "instructions": "Be terse.",
                        "reasoning": {"effort": "medium"},
                        "text": {"format": {"type": "json_object"}},
                        "top_logprobs": 2,
                        "presence_penalty": 0.2,
                        "repetition_penalty": 1.1,
                        "metadata": {"agent": "codex"}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let resp_id = v["id"].as_str().unwrap().to_string();
    assert!(resp_id.starts_with("resp_"));
    assert_eq!(v["object"], "response");
    assert_eq!(v["status"], "completed");
    assert_eq!(v["metadata"]["agent"], "codex");
    assert_eq!(v["output"][0]["type"], "reasoning");
    assert_eq!(v["output"][0]["summary"][0]["text"], "2+2=4");
    assert_eq!(v["output"][1]["type"], "message");
    assert_eq!(v["output"][1]["content"][0]["type"], "output_text");
    assert_eq!(v["output"][1]["content"][0]["text"], "4");
    assert_eq!(v["output"][1]["content"][0]["logprobs"][0]["token"], "4");
    assert_eq!(v["usage"]["input_tokens"], 18);
    assert_eq!(v["usage"]["output_tokens"], 5);
    assert_eq!(v["usage"]["total_tokens"], 23);

    let req = backend.take_last_req().unwrap();
    assert!(req.sampling.logprobs);
    assert_eq!(req.sampling.top_logprobs, 2);
    if let PromptInput::Chat {
        system, settings, ..
    } = req.input
    {
        assert_eq!(system.as_deref(), Some("Be terse."));
        assert_eq!(settings.reasoning_effort, ReasoningEffort::High);
        assert_eq!(
            settings.json_schema,
            Some(serde_json::json!({"type": "object"}))
        );
    } else {
        panic!("expected chat prompt input");
    }

    // 2. GET /v1/responses/{id} retrieves stored response
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/responses/{resp_id}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let fetched: serde_json::Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(fetched["id"], resp_id);

    // 3. previous_response_id chains prior turn history + store: false does not persist
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "previous_response_id": resp_id,
                        "input": "And plus 1?",
                        "store": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let v2: serde_json::Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let resp_id2 = v2["id"].as_str().unwrap().to_string();
    let req2 = backend.take_last_req().unwrap();
    if let PromptInput::Chat { messages, .. } = req2.input {
        assert_eq!(messages.len(), 3); // prior user, prior assistant, new user
    } else {
        panic!("expected chained chat messages");
    }

    // store: false response is not stored -> 404 on GET
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri(format!("/v1/responses/{resp_id2}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);

    // 4. Flattened Responses tools + tool_choice + function_call/function_call_output input items
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "input": [
                            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather in Paris?"}]},
                            {"type": "function_call", "call_id": "call_prev", "name": "get_weather", "arguments": "{\"city\":\"Lyon\"}"},
                            {"type": "function_call_output", "call_id": "call_prev", "output": "21C sunny"}
                        ],
                        "tools": [
                            {"type": "function", "name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}},
                            {"type": "function", "name": "unused_tool", "parameters": {"type": "object"}}
                        ],
                        "tool_choice": {"type": "function", "name": "get_weather"}
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let v3: serde_json::Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v3["output"][0]["type"], "reasoning");
    assert_eq!(v3["output"][1]["type"], "function_call");
    assert_eq!(v3["output"][1]["call_id"], "call_0");
    assert_eq!(v3["output"][1]["name"], "get_weather");
    assert_eq!(v3["output"][1]["arguments"], r#"{"city":"Paris"}"#);
    assert_eq!(v3["usage"]["input_tokens_details"]["cached_tokens"], 20);
}

#[tokio::test]
async fn responses_api_streaming_sse_reasoning_text_logprobs_and_tools() {
    let app = build_router(Arc::new(MockBackend::new()));

    // 1. Streaming reasoning + output_text + logprobs
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "input": "What is 2+2?",
                        "stream": true,
                        "include": ["message.output_text.logprobs"]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let text =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let events = parse_sse_events(&text);
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
            "response.output_item.done",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );
    // Sequence numbers are strictly 0..N
    for (idx, (_, payload)) in events.iter().enumerate() {
        assert_eq!(payload["sequence_number"], idx as u64);
    }
    let text_delta = &events[10].1;
    assert_eq!(text_delta["delta"], "4");
    assert_eq!(text_delta["logprobs"][0]["token"], "4");
    let completed = &events.last().unwrap().1;
    assert_eq!(completed["response"]["status"], "completed");
    assert_eq!(completed["response"]["output"].as_array().unwrap().len(), 2);

    // 2. Streaming tool call
    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "input": "Weather in Paris?",
                        "tools": [{"type": "function", "name": "get_weather", "parameters": {"type": "object"}}],
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let text =
        String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    let events = parse_sse_events(&text);
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"response.function_call_arguments.delta"));
    assert!(names.contains(&"response.function_call_arguments.done"));
    assert_eq!(names.last(), Some(&"response.completed"));
    let fc_done = events
        .iter()
        .find(|(n, _)| n == "response.function_call_arguments.done")
        .unwrap();
    assert_eq!(fc_done.1["name"], "get_weather");
    assert_eq!(fc_done.1["arguments"], r#"{"city":"Paris"}"#);
}

#[tokio::test]
async fn runtime_lora_http_lifecycle_and_multi_endpoint_routing() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(Arc::clone(&backend) as Arc<dyn InferenceBackend>);
    let base_id = backend.model_info().id.clone();

    // 1. Initially no LoRAs loaded
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/loras")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let v: serde_json::Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["data"].as_array().unwrap().len(), 0);

    // 2. Load two adapters via both vLLM `/v1/load_lora_adapter` and REST `/v1/loras`
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/load_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "lora_name": "sql",
                        "lora_path": "/tmp/sql-lora",
                        "scale": 0.8
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let v: serde_json::Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["status"], "ok");
    assert_eq!(v["lora"]["name"], "sql");

    // Duplicate load returns 409 Conflict
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/loras")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({"name": "sql", "path": "/tmp/sql-lora"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::CONFLICT);

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/loras")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({"name": "coder", "path": "/tmp/coder.gguf"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // 3. `/v1/models` lists base + both adapters; `/v1/models/{id}` resolves adapter & `<base>:<adapter>`
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let v: serde_json::Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let ids: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec![base_id.as_str(), "coder", "sql"]);

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/sql")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let v: serde_json::Value =
        serde_json::from_slice(&res.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(v["id"], "sql");
    assert_eq!(v["parent"], base_id);

    // 4. Per-request routing on `/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `/v1/completions`
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "sql",
                        "messages": [{"role": "user", "content": "SELECT 1"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    assert_eq!(req.lora.as_ref().map(|l| l.info.name.as_str()), Some("sql"));

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": format!("{base_id}:coder"),
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "fn main()"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    assert_eq!(
        req.lora.as_ref().map(|l| l.info.name.as_str()),
        Some("coder")
    );

    // Missing explicit `<base>:<missing>` returns 404
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": format!("{base_id}:does-not-exist"),
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);

    // 5. Unload via both `/v1/unload_lora_adapter` and `DELETE /v1/loras/{name}`
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/unload_lora_adapter")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({"lora_name": "sql"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/loras/coder")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // Unloading an already-unloaded adapter returns 404
    let res = app
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/loras/coder")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
}

#[test]
fn cors_config_parses_and_validates_origins() {
    assert_eq!(CorsConfig::parse_origins(&[]).unwrap(), CorsConfig::Any);
    assert_eq!(
        CorsConfig::parse_origins(&["*".into()]).unwrap(),
        CorsConfig::Any
    );
    assert_eq!(
        CorsConfig::parse_origins(&["none".into()]).unwrap(),
        CorsConfig::Disabled
    );
    assert_eq!(
        CorsConfig::parse_origins(&["OFF".into()]).unwrap(),
        CorsConfig::Disabled
    );
    assert_eq!(
        CorsConfig::parse_origins(&[
            "http://localhost:3000/".into(),
            "HTTPS://app.example.com,http://localhost:3000".into(),
            "TAURI://localhost,chrome-extension://abcdefghijklmnop,moz-extension://1234-5678,vscode-webview://panel-1".into(),
        ])
        .unwrap(),
        CorsConfig::AllowList(vec![
            "http://localhost:3000".into(),
            "https://app.example.com".into(),
            "tauri://localhost".into(),
            "chrome-extension://abcdefghijklmnop".into(),
            "moz-extension://1234-5678".into(),
            "vscode-webview://panel-1".into(),
        ])
    );

    // Invalid combinations and malformed/unsafe origins are rejected upfront.
    assert!(CorsConfig::parse_origins(&["".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["*".into(), "http://localhost:3000".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["none".into(), "http://localhost:3000".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["*".into(), "none".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["localhost:3000".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["ftp://example.com".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["file:///etc/passwd".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["javascript://alert(1)".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["https://example.com/path".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["https://example.com?q=1".into()]).is_err());
    assert!(CorsConfig::parse_origins(&["https://user@example.com".into()]).is_err());
}

#[tokio::test]
async fn cors_origin_allowlist_and_disabled_enforce_browser_policy() {
    let backend = Arc::new(MockBackend::new());

    // 1. Restricted allowlist permits configured HTTP & custom desktop webview origins, and
    // actively rejects unlisted origins with 403 Forbidden BEFORE running handlers.
    let app = build_router_with_options(
        backend.clone(),
        RouterOptions {
            api_key: Some("sk-cors-test".into()),
            cors: CorsConfig::parse_origins(&[
                "http://localhost:3000,https://chat.local,tauri://localhost".into(),
            ])
            .unwrap(),
            allowed_hosts: HostConfig::Any,
            model_aliases: Vec::new(),
        },
    )
    .unwrap();

    // Allowed preflight OPTIONS (including Anthropic/OpenAI custom headers)
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/messages")
                .header("origin", "http://localhost:3000")
                .header("access-control-request-method", "POST")
                .header(
                    "access-control-request-headers",
                    "content-type,x-api-key,anthropic-version",
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        res.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:3000")
    );
    let allow_headers = res
        .headers()
        .get("access-control-allow-headers")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    assert!(allow_headers.contains("anthropic-version"));
    assert!(allow_headers.contains("x-api-key"));

    // Allowed custom desktop webview origin (`tauri://localhost`) on GET /health
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .header("origin", "tauri://localhost")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert_eq!(
        res.headers()
            .get("access-control-allow-origin")
            .and_then(|v| v.to_str().ok()),
        Some("tauri://localhost")
    );

    // Non-browser caller without Origin header still succeeds
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // Disallowed origin gets active 403 Forbidden BEFORE side-effecting handler executes!
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/memory/release")
                .header("authorization", "Bearer sk-cors-test")
                .header("origin", "https://evil.example")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);
    assert!(res.headers().get("access-control-allow-origin").is_none());
    assert_eq!(backend.release_call_count(), 0);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["code"], "cors_origin_denied");

    // Disallowed `Origin: null` on Anthropic route returns 403 Anthropic permission_error
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("x-api-key", "sk-cors-test")
                .header("origin", "null")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["type"], "error");
    assert_eq!(v["error"]["type"], "permission_error");

    // 2. Disabled CORS rejects any request carrying an Origin header with 403, while allowing
    // non-browser requests with no Origin header.
    let disabled_app = build_router_with_options(
        backend,
        RouterOptions {
            api_key: None,
            cors: CorsConfig::Disabled,
            allowed_hosts: HostConfig::Any,
            model_aliases: Vec::new(),
        },
    )
    .unwrap();

    let res = disabled_app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    assert!(res.headers().get("access-control-allow-origin").is_none());

    let res = disabled_app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .header("origin", "http://localhost:3000")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);
    assert!(res.headers().get("access-control-allow-origin").is_none());

    let res = disabled_app
        .oneshot(
            Request::builder()
                .method("OPTIONS")
                .uri("/v1/models")
                .header("origin", "http://localhost:3000")
                .header("access-control-request-method", "GET")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);
    assert!(res.headers().get("access-control-allow-origin").is_none());
}

#[tokio::test]
async fn host_config_parses_and_enforces_dns_rebinding_protection() {
    // Default policy depends on whether bind address is loopback.
    assert_eq!(
        HostConfig::parse_hosts(&[], "127.0.0.1").unwrap(),
        HostConfig::Loopback
    );
    assert_eq!(
        HostConfig::parse_hosts(&[], "::1").unwrap(),
        HostConfig::Loopback
    );
    assert_eq!(
        HostConfig::parse_hosts(&[], "localhost").unwrap(),
        HostConfig::Loopback
    );
    assert_eq!(
        HostConfig::parse_hosts(&[], "0.0.0.0").unwrap(),
        HostConfig::Any
    );
    assert_eq!(
        HostConfig::parse_hosts(&["*".into()], "127.0.0.1").unwrap(),
        HostConfig::Any
    );
    assert_eq!(
        HostConfig::parse_hosts(
            &[
                "Mac-Studio.local".into(),
                "100.64.0.1:9000,mac-studio.local".into()
            ],
            "127.0.0.1"
        )
        .unwrap(),
        HostConfig::AllowList(vec!["mac-studio.local".into(), "100.64.0.1:9000".into(),])
    );
    assert!(HostConfig::parse_hosts(&["http://mac.local".into()], "127.0.0.1").is_err());
    assert!(HostConfig::parse_hosts(&["mac.local/path".into()], "127.0.0.1").is_err());
    assert!(HostConfig::parse_hosts(&["*".into(), "mac.local".into()], "127.0.0.1").is_err());

    // Loopback-only guard blocks DNS-rebinding Host headers with 403 before handlers run.
    let backend = Arc::new(MockBackend::new());
    let app = build_router_with_options(
        backend.clone(),
        RouterOptions {
            api_key: None,
            cors: CorsConfig::Any,
            allowed_hosts: HostConfig::Loopback,
            model_aliases: Vec::new(),
        },
    )
    .unwrap();

    for ok_host in [
        "localhost",
        "localhost:8080",
        "127.0.0.1:8080",
        "[::1]:8080",
    ] {
        let res = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .header("host", ok_host)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            res.status(),
            StatusCode::OK,
            "expected host {ok_host} allowed"
        );
    }

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/memory/release")
                .header("host", "evil-rebind.example:8080")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::FORBIDDEN);
    assert_eq!(backend.release_call_count(), 0);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["error"]["code"], "host_not_allowed");

    // Explicit allowlist permits loopback + listed hostnames and exact host:port entries.
    let app2 = build_router_with_options(
        backend,
        RouterOptions {
            api_key: None,
            cors: CorsConfig::Any,
            allowed_hosts: HostConfig::parse_hosts(
                &["mac-studio.local,100.64.0.1:9000".into()],
                "0.0.0.0",
            )
            .unwrap(),
            model_aliases: Vec::new(),
        },
    )
    .unwrap();

    for ok_host in [
        "127.0.0.1:8080",
        "mac-studio.local:8080",
        "MAC-STUDIO.LOCAL",
        "100.64.0.1:9000",
    ] {
        let res = app2
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .header("host", ok_host)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            res.status(),
            StatusCode::OK,
            "expected host {ok_host} allowed"
        );
    }

    for bad_host in ["100.64.0.1:8080", "attacker.test:8080"] {
        let res = app2
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/health")
                    .header("host", bad_host)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(
            res.status(),
            StatusCode::FORBIDDEN,
            "expected host {bad_host} blocked"
        );
    }
}

#[test]
fn model_alias_spec_parsing_and_validation() {
    let parsed = ModelAliasSpec::parse_many(&[
        "claude-sonnet-4-5,gpt-4o=base".into(),
        "openai/gpt-4o-mini=coder".into(),
    ])
    .unwrap();
    assert_eq!(parsed.len(), 3);
    assert_eq!(parsed[0].alias, "claude-sonnet-4-5");
    assert_eq!(parsed[0].target, None);
    assert_eq!(parsed[1].alias, "gpt-4o");
    assert_eq!(parsed[1].target.as_deref(), Some("base"));
    assert_eq!(parsed[2].alias, "openai/gpt-4o-mini");
    assert_eq!(parsed[2].target.as_deref(), Some("coder"));

    assert!(ModelAliasSpec::parse_many(&["".into()]).is_err());
    assert!(ModelAliasSpec::parse_many(&["=base".into()]).is_err());
    assert!(ModelAliasSpec::parse_many(&["gpt-4o=".into()]).is_err());
    assert!(ModelAliasSpec::parse_many(&["/bad-leading".into()]).is_err());
    assert!(ModelAliasSpec::parse_many(&["bad space".into()]).is_err());

    let base_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    let ok = resolve_model_aliases(
        &ModelAliasSpec::parse_many(&[
            "claude-sonnet-4-5".into(),
            "gpt-4o=NemoChonk-Nano-95B-A7B-Preview".into(),
        ])
        .unwrap(),
        base_id,
        &[],
    )
    .unwrap();
    assert_eq!(ok.get("claude-sonnet-4-5"), Some(&ModelAliasTarget::Base));
    assert_eq!(ok.get("gpt-4o"), Some(&ModelAliasTarget::Base));

    // Duplicate alias rejected
    assert!(resolve_model_aliases(
        &ModelAliasSpec::parse_many(&["gpt-4o,gpt-4o=base".into()]).unwrap(),
        base_id,
        &[],
    )
    .is_err());
    // Alias colliding with base model ID rejected
    assert!(resolve_model_aliases(
        &ModelAliasSpec::parse_many(&[base_id.into()]).unwrap(),
        base_id,
        &[],
    )
    .is_err());
    // Alias targeting unknown LoRA rejected
    assert!(resolve_model_aliases(
        &ModelAliasSpec::parse_many(&["gpt-4o=missing-lora".into()]).unwrap(),
        base_id,
        &[],
    )
    .is_err());
}

#[tokio::test]
async fn model_aliases_expose_on_models_and_route_base_and_lora_requests() {
    let backend = Arc::new(MockBackend::new());
    let base_id = backend.model_info().id.clone();
    // Preload a `coder` LoRA so we can alias to both base and LoRA.
    backend
        .load_lora(
            Some("coder".into()),
            std::path::Path::new("/tmp/coder-lora"),
            1.0,
        )
        .unwrap();

    let aliases = ModelAliasSpec::parse_many(&[
        "claude-sonnet-4-5".into(),
        "gpt-4o=base".into(),
        "openai/gpt-4o-mini".into(),
        "claude-opus-4-5=coder".into(),
    ])
    .unwrap();

    let app = build_router_with_options(
        backend.clone(),
        RouterOptions {
            api_key: None,
            cors: CorsConfig::Any,
            allowed_hosts: HostConfig::Any,
            model_aliases: aliases,
        },
    )
    .unwrap();

    // 1. GET /health exposes model_aliases map
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["model_aliases"]["claude-sonnet-4-5"], base_id);
    assert_eq!(v["model_aliases"]["gpt-4o"], base_id);
    assert_eq!(v["model_aliases"]["claude-opus-4-5"], "coder");

    // 2. GET /v1/models lists base + LoRA + all aliases
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let ids: Vec<&str> = v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert!(ids.contains(&base_id.as_str()));
    assert!(ids.contains(&"coder"));
    assert!(ids.contains(&"claude-sonnet-4-5"));
    assert!(ids.contains(&"gpt-4o"));
    assert!(ids.contains(&"openai/gpt-4o-mini"));
    assert!(ids.contains(&"claude-opus-4-5"));

    // 3. GET /v1/models/{id} resolves base aliases, slash aliases (raw & %2F), and LoRA aliases
    for (uri, want_id, want_target) in [
        (
            "/v1/models/claude-sonnet-4-5",
            "claude-sonnet-4-5",
            base_id.as_str(),
        ),
        ("/v1/models/gpt-4o", "gpt-4o", base_id.as_str()),
        (
            "/v1/models/openai/gpt-4o-mini",
            "openai/gpt-4o-mini",
            base_id.as_str(),
        ),
        (
            "/v1/models/openai%2Fgpt-4o-mini",
            "openai/gpt-4o-mini",
            base_id.as_str(),
        ),
        ("/v1/models/claude-opus-4-5", "claude-opus-4-5", "coder"),
    ] {
        let res = app
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(res.status(), StatusCode::OK, "failed GET {uri}");
        let body = res.into_body().collect().await.unwrap().to_bytes();
        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["id"], want_id);
        assert_eq!(v["object"], "model");
        assert_eq!(v["alias_for"], want_target);
    }

    // 4. POST /v1/chat/completions with base alias echoes alias and uses base model
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["model"], "gpt-4o");
    assert!(backend.take_last_req().unwrap().lora.is_none());

    // 5. POST /v1/messages with LoRA-targeted alias routes to `coder` LoRA and echoes alias
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "claude-opus-4-5",
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "write rust"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["model"], "claude-opus-4-5");
    assert_eq!(
        backend
            .take_last_req()
            .unwrap()
            .lora
            .as_ref()
            .map(|l| l.info.name.as_str()),
        Some("coder")
    );

    // 6. POST /v1/responses with LoRA-targeted alias routes to `coder` LoRA and echoes alias
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "claude-opus-4-5",
                        "input": "hello"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let body = res.into_body().collect().await.unwrap().to_bytes();
    let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(v["model"], "claude-opus-4-5");
    assert_eq!(
        backend
            .take_last_req()
            .unwrap()
            .lora
            .as_ref()
            .map(|l| l.info.name.as_str()),
        Some("coder")
    );

    // 7. Hot-loading a LoRA whose name conflicts with a configured alias returns 409 Conflict
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/loras")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "lora_name": "gpt-4o",
                        "lora_path": "/tmp/conflict-lora"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::CONFLICT);

    // 8. After unloading `coder`, LoRA-targeted alias returns 404 on GET /v1/models/{alias} & POST
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("DELETE")
                .uri("/v1/loras/coder")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/v1/models/claude-opus-4-5")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "claude-opus-4-5",
                        "messages": [{"role": "user", "content": "hi"}]
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn constrained_decoding_compiles_and_validates_across_all_endpoints() {
    let backend = Arc::new(MockBackend::new());
    let app = build_router(backend.clone());

    // 1. /v1/chat/completions valid response_format json_schema compiles constraint AND keeps
    //    json_schema in [MODEL_SETTINGS] prompt conditioning.
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "return json"}],
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "status",
                                "strict": true,
                                "schema": {
                                    "type": "object",
                                    "properties": { "ok": { "type": "boolean" } },
                                    "required": ["ok"],
                                    "additionalProperties": false
                                }
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    let constraint = req
        .sampling
        .constraint
        .as_ref()
        .expect("compiled json_schema constraint must be attached");
    assert!(constraint.has_json_schema());
    assert!(!constraint.has_tools());
    match req.input {
        PromptInput::Chat { settings, .. } => assert!(settings.json_schema.is_some()),
        _ => panic!("expected PromptInput::Chat"),
    }

    // 2. /v1/chat/completions rejects invalid JSON schema upfront with 400 Bad Request
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "bad schema"}],
                        "response_format": {
                            "type": "json_schema",
                            "json_schema": {
                                "name": "bad",
                                "schema": {
                                    "type": "object",
                                    "properties": 123
                                }
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);

    // 3. /v1/chat/completions strict tool with invalid schema returns 400; non-strict falls back
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "call tool"}],
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "broken_strict",
                                "strict": true,
                                "parameters": { "type": "object", "properties": 42 }
                            }
                        }],
                        "tool_choice": "required"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);

    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "call tool"}],
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "loose_tool",
                                "parameters": { "type": "object", "properties": 42 }
                            }
                        }],
                        "tool_choice": "required",
                        "parallel_tool_calls": false
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    let c = req.sampling.constraint.as_ref().expect("tools constraint");
    assert!(c.has_tools());
    assert!(c.tools_required());

    // 4. /v1/responses validates text.format json_schema upfront
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "input": "hello",
                        "text": {
                            "format": {
                                "type": "json_schema",
                                "schema": { "type": "object", "properties": 99 }
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);

    // 5. /v1/messages (Anthropic) compiles output_config.format and rejects invalid schemas
    let res = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "test",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": "hi"}],
                        "output_config": {
                            "format": {
                                "type": "json_schema",
                                "schema": {
                                    "type": "object",
                                    "properties": { "ok": { "type": "boolean" } },
                                    "required": ["ok"]
                                }
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);
    let req = backend.take_last_req().unwrap();
    assert!(req
        .sampling
        .constraint
        .as_ref()
        .is_some_and(|c| c.has_json_schema()));

    let res = app
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "test",
                        "max_tokens": 64,
                        "messages": [{"role": "user", "content": "hi"}],
                        "output_config": {
                            "format": {
                                "type": "json_schema",
                                "schema": { "type": "object", "properties": 7 }
                            }
                        }
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::BAD_REQUEST);
}
