//! Production OpenAI- and Anthropic-compatible HTTP server (`axum` + `tokio`) with SSE streaming,
//! multimodal vision, native tool calls, JSON Schema, reasoning, token counting, and
//! automatic client-disconnect cancellation.

mod anthropic;
mod format;
mod handlers;
mod sse;
mod types;

#[cfg(test)]
mod tests;

use std::future::{Future, IntoFuture};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::Router;
use tokio::sync::{mpsc, oneshot, watch};
use tower_http::cors::CorsLayer;

use crate::engine::{
    ConcurrencyStats, EngineHandle, GenerateEvent, GenerateRequest, ModelInfo, PromptInput,
};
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
    fn generate(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>>;
    fn count_tokens(&self, input: &PromptInput) -> Result<usize>;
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

    fn generate(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>> {
        EngineHandle::generate(self, req)
    }

    fn count_tokens(&self, input: &PromptInput) -> Result<usize> {
        EngineHandle::count_tokens(self, input)
    }

    fn shutdown(&self) {
        EngineHandle::shutdown(self);
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
        }
    }
}

#[derive(Clone)]
pub(super) struct AppState {
    pub(super) backend: Arc<dyn InferenceBackend>,
    pub(super) shutdown: watch::Receiver<bool>,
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

/// Build the Axum router with all OpenAI-compatible, Anthropic-compatible, and health endpoints.
pub fn build_router(backend: Arc<dyn InferenceBackend>) -> Router {
    let (_shutdown_tx, shutdown_rx) = watch::channel(false);
    build_router_with_shutdown(backend, shutdown_rx)
}

fn build_router_with_shutdown(
    backend: Arc<dyn InferenceBackend>,
    shutdown: watch::Receiver<bool>,
) -> Router {
    let state = AppState { backend, shutdown };
    Router::new()
        .route("/health", get(handlers::health_handler))
        .route("/v1/models", get(handlers::models_handler))
        .route(
            "/v1/chat/completions",
            post(handlers::chat_completions_handler),
        )
        .route("/v1/completions", post(handlers::completions_handler))
        .route("/v1/messages", post(anthropic::messages_handler))
        .route(
            "/v1/messages/count_tokens",
            post(anthropic::count_tokens_handler),
        )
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
    eprintln!(
        "[mist] endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions, POST /v1/messages, POST /v1/messages/count_tokens"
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
        first,
        second,
        GRACEFUL_SHUTDOWN_TIMEOUT,
    )
    .await
}

async fn serve_on_listener(
    listener: tokio::net::TcpListener,
    backend: Arc<dyn InferenceBackend>,
    shutdown: impl Future<Output = ()> + Send + 'static,
    force_shutdown: impl Future<Output = ()> + Send + 'static,
    grace_timeout: Duration,
) -> Result<()> {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let shutdown_tx = Arc::new(shutdown_tx);
    let app = build_router_with_shutdown(Arc::clone(&backend), shutdown_rx);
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
