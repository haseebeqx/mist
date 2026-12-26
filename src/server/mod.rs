//! Production OpenAI-compatible HTTP server (`axum` + `tokio`) with SSE streaming,
//! multimodal vision (`image_url`), native tool calls, JSON Schema, reasoning, and
//! automatic client-disconnect cancellation.

mod format;
mod handlers;
mod sse;
mod types;

#[cfg(test)]
mod tests;

use std::net::SocketAddr;
use std::sync::Arc;

use anyhow::{Context, Result};
use axum::extract::DefaultBodyLimit;
use axum::routing::{get, post};
use axum::Router;
use tokio::sync::mpsc;
use tower_http::cors::CorsLayer;

use crate::engine::{EngineHandle, GenerateEvent, GenerateRequest, ModelInfo};

const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB for base64 multimodal images

/// Abstraction over the inference backend (implemented by `EngineHandle` and mockable in tests).
pub trait InferenceBackend: Send + Sync + 'static {
    fn model_info(&self) -> &ModelInfo;
    fn generate(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>>;
}

impl InferenceBackend for EngineHandle {
    fn model_info(&self) -> &ModelInfo {
        EngineHandle::model_info(self)
    }

    fn generate(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<GenerateEvent>> {
        EngineHandle::generate(self, req)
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
}

/// Build the Axum router with all OpenAI-compatible + health endpoints.
pub fn build_router(backend: Arc<dyn InferenceBackend>) -> Router {
    let state = AppState { backend };
    Router::new()
        .route("/health", get(handlers::health_handler))
        .route("/v1/models", get(handlers::models_handler))
        .route(
            "/v1/chat/completions",
            post(handlers::chat_completions_handler),
        )
        .route("/v1/completions", post(handlers::completions_handler))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .layer(CorsLayer::permissive())
        .with_state(state)
}

/// Bind and serve the HTTP API until `SIGINT` / `SIGTERM`.
pub async fn serve(engine: EngineHandle, cfg: ServerConfig) -> Result<()> {
    let addr: SocketAddr = format!("{}:{}", cfg.host, cfg.port)
        .parse()
        .with_context(|| format!("invalid listen address '{}:{}'", cfg.host, cfg.port))?;
    let info = engine.model_info().clone();
    let app = build_router(Arc::new(engine));

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .with_context(|| format!("failed to bind HTTP server on {addr}"))?;

    eprintln!(
        "[mist] HTTP server listening on http://{addr} (model={}, backend={})",
        info.id, info.backend
    );
    eprintln!(
        "[mist] endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions"
    );

    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .context("HTTP server exited with error")?;

    eprintln!("[mist] HTTP server shut down cleanly");
    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}
