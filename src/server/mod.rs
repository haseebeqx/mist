//! Production OpenAI- and Anthropic-compatible HTTP server (`axum` + `tokio`) with SSE streaming,
//! multimodal vision, native tool calls & `tool_choice`, OpenAI `/v1/responses`, JSON Schema,
//! reasoning, logprobs, repetition penalties, API key authentication, memory release, token
//! counting, and automatic client-disconnect cancellation.

mod anthropic;
mod format;
mod handlers;
mod responses;
mod sse;
mod types;

#[cfg(test)]
mod tests;

use std::future::{Future, IntoFuture};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use tokio::sync::{mpsc, oneshot, watch};
use tower_http::cors::CorsLayer;

use crate::engine::{
    ConcurrencyStats, EngineHandle, GenerateEvent, GenerateRequest, MemoryReleaseResult, ModelInfo,
    PromptInput,
};
use crate::lora::{LoraInfo, ModelResolution};
use crate::memory;
use crate::state::StorageStats;

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB for base64 multimodal images
const GRACEFUL_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

/// Abstraction over the inference backend (implemented by `EngineHandle` and mockable in tests).
pub trait InferenceBackend: Send + Sync + 'static {
    fn model_info(&self) -> &ModelInfo;
    fn concurrency_stats(&self) -> ConcurrencyStats {
        ConcurrencyStats {
            active_sessions: 0,
            queued_sessions: 0,
            max_sessions: self.model_info().max_sessions,
        }
    }
    fn storage_stats(&self) -> Option<StorageStats> {
        None
    }
    fn release_memory(&self) -> Result<MemoryReleaseResult> {
        if let Some(mgr) = memory::global() {
            let before = mgr.snapshot();
            let freed_bytes = mgr.release_reclaimable_caches();
            let after = mgr.snapshot();
            Ok(MemoryReleaseResult {
                freed_bytes,
                before: Some(before),
                after: Some(after),
            })
        } else {
            Ok(MemoryReleaseResult {
                freed_bytes: 0,
                before: None,
                after: None,
            })
        }
    }
    fn generate(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>>;
    fn count_tokens(&self, input: &PromptInput) -> Result<usize>;
    fn list_loras(&self) -> Vec<LoraInfo> {
        Vec::new()
    }
    fn resolve_model(
        &self,
        _model_param: Option<&str>,
        _explicit_lora: Option<&str>,
    ) -> Result<ModelResolution> {
        Ok(ModelResolution::Base)
    }
    fn find_lora_by_model_id(&self, _requested: &str) -> Option<LoraInfo> {
        None
    }
    fn load_lora(&self, _name: Option<String>, _path: &Path, _scale: f32) -> Result<LoraInfo> {
        anyhow::bail!("runtime LoRA loading is not supported by this backend")
    }
    fn unload_lora(&self, _name: &str) -> Result<LoraInfo> {
        anyhow::bail!("runtime LoRA unloading is not supported by this backend")
    }
    fn shutdown(&self) {}
}

impl InferenceBackend for EngineHandle {
    fn model_info(&self) -> &ModelInfo {
        EngineHandle::model_info(self)
    }

    fn concurrency_stats(&self) -> ConcurrencyStats {
        EngineHandle::concurrency_stats(self)
    }

    fn storage_stats(&self) -> Option<StorageStats> {
        Some(EngineHandle::storage_stats(self))
    }

    fn release_memory(&self) -> Result<MemoryReleaseResult> {
        EngineHandle::release_memory(self)
    }

    fn generate(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>> {
        EngineHandle::generate(self, req)
    }

    fn count_tokens(&self, input: &PromptInput) -> Result<usize> {
        EngineHandle::count_tokens(self, input)
    }

    fn list_loras(&self) -> Vec<LoraInfo> {
        EngineHandle::list_loras(self)
    }

    fn resolve_model(
        &self,
        model_param: Option<&str>,
        explicit_lora: Option<&str>,
    ) -> Result<ModelResolution> {
        EngineHandle::resolve_model(self, model_param, explicit_lora)
    }

    fn find_lora_by_model_id(&self, requested: &str) -> Option<LoraInfo> {
        EngineHandle::find_lora_by_model_id(self, requested)
    }

    fn load_lora(&self, name: Option<String>, path: &Path, scale: f32) -> Result<LoraInfo> {
        EngineHandle::load_lora(self, name, path, scale)
    }

    fn unload_lora(&self, name: &str) -> Result<LoraInfo> {
        EngineHandle::unload_lora(self, name)
    }

    fn shutdown(&self) {
        EngineHandle::shutdown(self);
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            api_key: None,
        }
    }
}

#[derive(Clone)]
struct AppState {
    backend: Arc<dyn InferenceBackend>,
    shutdown: watch::Receiver<bool>,
    api_key: Option<Arc<String>>,
    response_store: Arc<Mutex<responses::ResponseStore>>,
}

pub(super) fn is_shutting_down(rx: &watch::Receiver<bool>) -> bool {
    *rx.borrow()
}

pub(super) async fn wait_for_shutdown(rx: &mut watch::Receiver<bool>) {
    if *rx.borrow() {
        return;
    }
    if rx.wait_for(|&shutting_down| shutting_down).await.is_err() && !*rx.borrow() {
        std::future::pending::<()>().await;
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn extract_provided_api_key(req: &Request) -> Option<&str> {
    if let Some(auth) = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
    {
        let trimmed = auth.trim();
        if trimmed.len() >= 7 && trimmed[..7].eq_ignore_ascii_case("bearer ") {
            let token = trimmed[7..].trim();
            if !token.is_empty() {
                return Some(token);
            }
        }
    }
    if let Some(x_key) = req.headers().get("x-api-key").and_then(|v| v.to_str().ok()) {
        let token = x_key.trim();
        if !token.is_empty() {
            return Some(token);
        }
    }
    None
}

async fn auth_middleware(State(state): State<AppState>, req: Request, next: Next) -> Response {
    let Some(ref expected) = state.api_key else {
        return next.run(req).await;
    };
    let path = req.uri().path();
    if req.method() == Method::OPTIONS || path == "/health" {
        return next.run(req).await;
    }

    let authorized = extract_provided_api_key(&req)
        .map(|provided| constant_time_eq(provided.as_bytes(), expected.as_bytes()))
        .unwrap_or(false);
    if authorized {
        return next.run(req).await;
    }

    let body = if path.starts_with("/v1/messages") {
        serde_json::json!({
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": "Invalid API key",
            }
        })
    } else {
        serde_json::json!({
            "error": {
                "message": "Invalid API key",
                "type": "authentication_error",
                "param": serde_json::Value::Null,
                "code": "invalid_api_key",
            }
        })
    };
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, "Bearer")],
        Json(body),
    )
        .into_response()
}

/// Build the Axum router with all OpenAI-compatible, Anthropic-compatible, and health endpoints.
pub fn build_router(backend: Arc<dyn InferenceBackend>) -> Router {
    build_router_with_api_key(backend, None)
}

/// Build the Axum router with optional bearer / `x-api-key` authentication on `/v1/*` routes.
pub fn build_router_with_api_key(
    backend: Arc<dyn InferenceBackend>,
    api_key: Option<String>,
) -> Router {
    let (_shutdown_tx, shutdown_rx) = watch::channel(false);
    build_router_with_shutdown(backend, shutdown_rx, api_key)
}

fn build_router_with_shutdown(
    backend: Arc<dyn InferenceBackend>,
    shutdown: watch::Receiver<bool>,
    api_key: Option<String>,
) -> Router {
    let normalized_key = api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
        .map(Arc::new);
    let state = AppState {
        backend,
        shutdown,
        api_key: normalized_key,
        response_store: Arc::new(Mutex::new(responses::ResponseStore::default())),
    };
    Router::new()
        .route("/health", get(handlers::health_handler))
        .route("/v1/models", get(handlers::models_handler))
        .route("/v1/models/{*id}", get(handlers::model_get_handler))
        .route(
            "/v1/loras",
            get(handlers::loras_list_handler).post(handlers::load_lora_handler),
        )
        .route("/v1/loras/{*name}", delete(handlers::delete_lora_handler))
        .route("/v1/load_lora_adapter", post(handlers::load_lora_handler))
        .route(
            "/v1/unload_lora_adapter",
            post(handlers::unload_lora_handler),
        )
        .route("/v1/memory/release", post(handlers::memory_release_handler))
        .route(
            "/v1/chat/completions",
            post(handlers::chat_completions_handler),
        )
        .route("/v1/completions", post(handlers::completions_handler))
        .route("/v1/responses", post(responses::responses_handler))
        .route("/v1/responses/{id}", get(responses::get_response_handler))
        .route("/v1/messages", post(anthropic::messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic::count_tokens_handler),
        )
        .layer(middleware::from_fn_with_state(
            state.clone(),
            auth_middleware,
        ))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

fn format_listening_log(addr: SocketAddr, info: &ModelInfo) -> String {
    format!(
        "[{} v{}] HTTP server listening on http://{addr} (model={}, backend={})",
        env!("CARGO_PKG_NAME"),
        env!("CARGO_PKG_VERSION"),
        info.id,
        info.backend
    )
}

/// Bind and serve the HTTP API until `SIGINT` / `SIGTERM`.
pub async fn serve(engine: EngineHandle, cfg: ServerConfig) -> Result<()> {
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
        .parse()
        .with_context(|| format!("invalid listen address '{}:{}'", cfg.host, cfg.port))?;
    let info = engine.model_info().clone();

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind HTTP server on {addr}"))?;

    eprintln!("{}", format_listening_log(addr, &info));
    if cfg
        .api_key
        .as_deref()
        .map(str::trim)
        .is_some_and(|k| !k.is_empty())
    {
        eprintln!("[mist] auth: enabled on /v1/* (Authorization: Bearer or x-api-key)");
    }
    eprintln!(
        "[mist] endpoints: GET /health, GET /v1/models, GET /v1/models/{{id}}, GET|POST /v1/loras, DELETE /v1/loras/{{name}}, POST /v1/load_lora_adapter, POST /v1/unload_lora_adapter, POST /v1/memory/release, POST /v1/chat/completions, POST /v1/completions, POST /v1/responses, GET /v1/responses/{{id}}, POST /v1/messages, POST /v1/messages/count_tokens"
    );

    let (_signal_guard, first_rx, second_rx) = install_shutdown_signals();
    let first = async move {
        let _ = first_rx.await;
    };
    let second = async move {
        if second_rx.await.is_err() {
            std::future::pending::<()>().await;
        }
    };

    serve_on_listener(
        listener,
        Arc::new(engine),
        cfg.api_key,
        first,
        second,
        GRACEFUL_SHUTDOWN_TIMEOUT,
    )
    .await
}

async fn serve_on_listener(
    listener: tokio::net::TcpListener,
    backend: Arc<dyn InferenceBackend>,
    api_key: Option<String>,
    shutdown: impl Future<Output = ()> + Send + 'static,
    force_shutdown: impl Future<Output = ()> + Send + 'static,
    grace_timeout: Duration,
) -> Result<()> {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let shutdown_tx = Arc::new(shutdown_tx);
    let app = build_router_with_shutdown(Arc::clone(&backend), shutdown_rx, api_key);
    let (triggered_tx, triggered_rx) = oneshot::channel::<()>();

    let shutdown_tx_signal = Arc::clone(&shutdown_tx);
    let backend_signal = Arc::clone(&backend);
    let graceful_signal = async move {
        shutdown.await;
        eprintln!("\n[mist] shutdown signal received, cancelling active generation...");
        let _ = shutdown_tx_signal.send(true);
        backend_signal.shutdown();
        let _ = triggered_tx.send(());
    };

    let mut server = Box::pin(
        axum::serve(listener, app)
            .with_graceful_shutdown(graceful_signal)
            .into_future(),
    );

    tokio::select! {
        res = &mut server => {
            let _ = shutdown_tx.send(true);
            backend.shutdown();
            res.context("HTTP server exited with error")?;
            eprintln!("[mist] HTTP server shut down cleanly");
            Ok(())
        }
        _ = triggered_rx => {
            tokio::select! {
                res = &mut server => {
                    res.context("HTTP server exited with error")?;
                    eprintln!("[mist] HTTP server shut down cleanly");
                    Ok(())
                }
                _ = force_shutdown => {
                    eprintln!("\n[mist] second shutdown signal received, forcing exit");
                    Ok(())
                }
                _ = tokio::time::sleep(grace_timeout) => {
                    eprintln!("[mist] graceful shutdown timed out; forcing exit");
                    Ok(())
                }
            }
        }
    }
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct ShutdownSignals {
    #[cfg(unix)]
    sigint: Option<tokio::signal::unix::Signal>,
    #[cfg(unix)]
    sigterm: Option<tokio::signal::unix::Signal>,
}

impl ShutdownSignals {
    fn new() -> Self {
        #[cfg(unix)]
        {
            let sigint =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt()).ok();
            let sigterm =
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            Self { sigint, sigterm }
        }
        #[cfg(not(unix))]
        {
            Self {}
        }
    }

    async fn recv(&mut self) {
        #[cfg(unix)]
        {
            let int_fut = async {
                match self.sigint.as_mut() {
                    Some(s) => {
                        s.recv().await;
                    }
                    None => {
                        let _ = tokio::signal::ctrl_c().await;
                    }
                }
            };
            let term_fut = async {
                match self.sigterm.as_mut() {
                    Some(s) => {
                        s.recv().await;
                    }
                    None => std::future::pending::<()>().await,
                }
            };
            tokio::select! {
                _ = int_fut => {},
                _ = term_fut => {},
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
}

fn install_shutdown_signals() -> (AbortOnDrop, oneshot::Receiver<()>, oneshot::Receiver<()>) {
    let mut signals = ShutdownSignals::new();
    let (first_tx, first_rx) = oneshot::channel();
    let (second_tx, second_rx) = oneshot::channel();
    let handle = tokio::spawn(async move {
        signals.recv().await;
        let _ = first_tx.send(());
        signals.recv().await;
        let _ = second_tx.send(());
    });
    (AbortOnDrop(handle), first_rx, second_rx)
}
