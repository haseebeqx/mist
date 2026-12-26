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
    FinishReason, GenerateEvent, GenerateRequest, GenerateStartInfo, GenerateStats, ModelInfo,
    PromptInput,
};
use crate::output::{OutputDelta, ParsedToolCall};
use crate::tokenizer::ReasoningEffort;

struct MockBackend {
    info: ModelInfo,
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
        }
    }
}

impl InferenceBackend for MockBackend {
    fn model_info(&self) -> &ModelInfo {
        &self.info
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
                prefill_secs: 0.05,
                prefill_eval_secs: 0.04,
                decode_secs: 0.1,
                mtp_steps: 4,
                mtp_drafted: 6,
                mtp_accepted: 5,
                expert_hit_pct: 95.0,
                ssd_read_bytes: 0,
                state_bytes: 1024,
            }));
        } else {
            let _ = tx.send(GenerateEvent::Started(GenerateStartInfo {
                prompt_tokens: 18,
                cached_prompt_tokens: 0,
            }));
            let _ = tx.send(GenerateEvent::Delta(OutputDelta::Reasoning("2+2=4".into())));
            let _ = tx.send(GenerateEvent::Delta(OutputDelta::Content("4".into())));
            let _ = tx.send(GenerateEvent::Done(GenerateStats {
                prompt_tokens: 18,
                cached_prompt_tokens: 0,
                completion_tokens: 5,
                finish_reason: FinishReason::Stop,
                prefill_secs: 0.02,
                prefill_eval_secs: 0.02,
                decode_secs: 0.05,
                mtp_steps: 2,
                mtp_drafted: 3,
                mtp_accepted: 2,
                expert_hit_pct: 100.0,
                ssd_read_bytes: 0,
                state_bytes: 1024,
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
        prefill_secs: 1.85,
        prefill_eval_secs: 1.85,
        decode_secs: 5.73,
        mtp_steps: 60,
        mtp_drafted: 120,
        mtp_accepted: 94,
        expert_hit_pct: 96.4,
        ssd_read_bytes: 64 * 1024 * 1024,
        state_bytes: 1024,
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
        prefill_secs: 0.58,
        prefill_eval_secs: 0.05,
        decode_secs: 0.001,
        mtp_steps: 0,
        mtp_drafted: 0,
        mtp_accepted: 0,
        expert_hit_pct: 100.0,
        ssd_read_bytes: 0,
        state_bytes: 1024,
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
    let app = build_router_with_shutdown(backend.clone(), shutdown_rx);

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
    let app = build_router_with_shutdown(backend.clone(), shutdown_rx);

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
    let app = build_router_with_shutdown(backend.clone(), shutdown_rx);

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
