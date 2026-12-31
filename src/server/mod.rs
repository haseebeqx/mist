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

use std::collections::{BTreeMap, HashSet};
use std::future::{Future, IntoFuture};
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{header, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use tokio::sync::{mpsc, oneshot, watch};
use tower_http::cors::{AllowHeaders, AllowOrigin, CorsLayer};

use crate::constrained::{validate_with_fallback_factory, CompiledConstraint, ConstrainedSpec};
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
    fn compile_constraint(&self, spec: &ConstrainedSpec) -> Result<Option<CompiledConstraint>> {
        validate_with_fallback_factory(spec)
    }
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

    fn compile_constraint(&self, spec: &ConstrainedSpec) -> Result<Option<CompiledConstraint>> {
        EngineHandle::compile_constraint(self, spec)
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

/// CORS policy for `mist serve`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum CorsConfig {
    /// Permissive CORS (`Access-Control-Allow-Origin: *`, default when `--cors-origin` is unset).
    #[default]
    Any,
    /// Disable CORS response headers completely (`--cors-origin none` / `off`).
    Disabled,
    /// Restrict cross-origin access to an explicit validated allowlist of origins.
    AllowList(Vec<String>),
}

impl CorsConfig {
    /// Parse `--cors-origin` values (supports repeated flags and comma-separated origins).
    ///
    /// Special values:
    /// - empty slice -> [`CorsConfig::Any`]
    /// - `"*"` -> [`CorsConfig::Any`]
    /// - `"none"` | `"off"` -> [`CorsConfig::Disabled`]
    /// - `http://...` / `https://...` origins -> [`CorsConfig::AllowList`]
    pub fn parse_origins(raw_values: &[String]) -> Result<Self> {
        if raw_values.is_empty() {
            return Ok(Self::Any);
        }
        let mut tokens: Vec<&str> = Vec::new();
        for raw in raw_values {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                bail!("--cors-origin value must not be empty");
            }
            for part in trimmed.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    bail!("--cors-origin contains an empty origin in '{raw}'");
                }
                tokens.push(p);
            }
        }
        if tokens.is_empty() {
            return Ok(Self::Any);
        }

        let has_wildcard = tokens.contains(&"*");
        let has_disabled = tokens
            .iter()
            .any(|&t| t.eq_ignore_ascii_case("none") || t.eq_ignore_ascii_case("off"));
        if has_wildcard && has_disabled {
            bail!("--cors-origin cannot combine '*' with 'none'/'off'");
        }
        if has_wildcard {
            if tokens.len() > 1 {
                bail!("--cors-origin cannot combine '*' with specific origins");
            }
            return Ok(Self::Any);
        }
        if has_disabled {
            if tokens.len() > 1 {
                bail!("--cors-origin cannot combine 'none'/'off' with specific origins");
            }
            return Ok(Self::Disabled);
        }

        let mut origins: Vec<String> = Vec::with_capacity(tokens.len());
        for tok in tokens {
            let normalized = normalize_cors_origin(tok)?;
            if !origins.iter().any(|existing| existing == &normalized) {
                origins.push(normalized);
            }
        }
        Ok(Self::AllowList(origins))
    }

    fn build_layer(&self) -> Result<Option<CorsLayer>> {
        match self {
            Self::Any => Ok(Some(CorsLayer::permissive())),
            Self::Disabled => Ok(None),
            Self::AllowList(origins) => {
                let header_values: Vec<HeaderValue> = origins
                    .iter()
                    .map(|o| {
                        HeaderValue::from_str(o)
                            .with_context(|| format!("invalid CORS origin header '{o}'"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Some(
                    CorsLayer::new()
                        .allow_origin(AllowOrigin::list(header_values))
                        .allow_methods([Method::GET, Method::POST, Method::DELETE, Method::OPTIONS])
                        .allow_headers(AllowHeaders::mirror_request())
                        .max_age(Duration::from_secs(600)),
                ))
            }
        }
    }
}

const ALLOWED_ORIGIN_SCHEMES: &[&str] = &[
    "http://",
    "https://",
    "tauri://",
    "app://",
    "capacitor://",
    "ionic://",
    "wails://",
    "vscode-webview://",
    "chrome-extension://",
    "moz-extension://",
    "safari-web-extension://",
    "safari-extension://",
];

fn normalize_cors_origin(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let mut matched: Option<(&'static str, &str)> = None;
    for &scheme in ALLOWED_ORIGIN_SCHEMES {
        if trimmed.len() >= scheme.len() && trimmed[..scheme.len()].eq_ignore_ascii_case(scheme) {
            matched = Some((scheme, &trimmed[scheme.len()..]));
            break;
        }
    }
    let Some((scheme, rest)) = matched else {
        bail!(
            "invalid CORS origin '{trimmed}': expected 'http(s)://<host>[:port]', desktop/extension webview scheme (e.g. 'tauri://localhost', 'chrome-extension://<id>'), '*', or 'none'"
        );
    };
    let authority = rest.strip_suffix('/').unwrap_or(rest);
    if authority.is_empty() {
        bail!("invalid CORS origin '{trimmed}': missing host");
    }
    if authority.contains('/')
        || authority.contains('?')
        || authority.contains('#')
        || authority.contains('@')
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        bail!(
            "invalid CORS origin '{trimmed}': origin must be scheme + host[:port] without path, query, credentials, or whitespace"
        );
    }
    let normalized = format!("{scheme}{authority}");
    HeaderValue::from_str(&normalized)
        .with_context(|| format!("invalid CORS origin '{trimmed}'"))?;
    Ok(normalized)
}

/// DNS-rebinding protection policy (`Host` header validation) for `mist serve`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum HostConfig {
    /// Accept any `Host` header (`--allowed-host *`, or default when bound to a non-loopback address).
    #[default]
    Any,
    /// Accept loopback hosts only (`localhost`, `127.0.0.1`, `::1`, any port) — automatic default
    /// when `mist serve` binds to a loopback address (`127.0.0.1`, `::1`, `localhost`).
    Loopback,
    /// Accept loopback hosts plus an explicit allowlist of normalized hostnames or `host:port` entries.
    AllowList(Vec<String>),
}

/// Returns `true` when `bind_host` refers to a loopback address (`localhost`, `127.0.0.0/8`, `::1`).
pub fn is_loopback_bind_host(bind_host: &str) -> bool {
    let trimmed = bind_host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']');
    if trimmed.eq_ignore_ascii_case("localhost") {
        return true;
    }
    trimmed.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

impl HostConfig {
    /// Parse `--allowed-host` values (supports repeated flags and comma-separated entries).
    /// When `raw_values` is empty, automatically defaults to [`HostConfig::Loopback`] if
    /// `bind_host` is a loopback address, or [`HostConfig::Any`] for non-loopback binds.
    pub fn parse_hosts(raw_values: &[String], bind_host: &str) -> Result<Self> {
        if raw_values.is_empty() {
            return Ok(if is_loopback_bind_host(bind_host) {
                Self::Loopback
            } else {
                Self::Any
            });
        }
        let mut tokens: Vec<&str> = Vec::new();
        for raw in raw_values {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                bail!("--allowed-host value must not be empty");
            }
            for part in trimmed.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    bail!("--allowed-host contains an empty entry in '{raw}'");
                }
                tokens.push(p);
            }
        }
        if tokens.is_empty() {
            return Ok(if is_loopback_bind_host(bind_host) {
                Self::Loopback
            } else {
                Self::Any
            });
        }
        if tokens.contains(&"*") {
            if tokens.len() > 1 {
                bail!("--allowed-host cannot combine '*' with specific hostnames");
            }
            return Ok(Self::Any);
        }

        let mut hosts = Vec::with_capacity(tokens.len());
        for tok in tokens {
            let normalized = normalize_allowed_host(tok)?;
            if !hosts.iter().any(|existing| existing == &normalized) {
                hosts.push(normalized);
            }
        }
        Ok(Self::AllowList(hosts))
    }
}

fn normalize_allowed_host(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("--allowed-host entry must not be empty");
    }
    if trimmed.contains("://")
        || trimmed.contains('/')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('@')
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        bail!(
            "invalid --allowed-host '{trimmed}': expected bare hostname or IP (optionally with :port), without scheme, path, or whitespace"
        );
    }
    let (host, port) = split_host_and_port(trimmed)
        .ok_or_else(|| anyhow::anyhow!("invalid --allowed-host '{trimmed}'"))?;
    if host.is_empty() {
        bail!("invalid --allowed-host '{trimmed}': missing host");
    }
    let host_lc = host.to_ascii_lowercase();
    match port {
        Some(p) => {
            if host_lc.contains(':') {
                Ok(format!("[{host_lc}]:{p}"))
            } else {
                Ok(format!("{host_lc}:{p}"))
            }
        }
        None => Ok(host_lc),
    }
}

/// Zero-allocation parser splitting an HTTP `Host` value (`example.com`, `example.com:8080`,
/// `[::1]`, `[::1]:8080`, `::1`) into `(unbracketed_host, optional_port)`.
fn split_host_and_port(raw: &str) -> Option<(&str, Option<u16>)> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix('[') {
        let close = rest.find(']')?;
        let host = &rest[..close];
        if host.is_empty() {
            return None;
        }
        let after = &rest[close + 1..];
        if after.is_empty() {
            return Some((host, None));
        }
        let port_str = after.strip_prefix(':')?;
        let port = port_str.parse::<u16>().ok()?;
        return Some((host, Some(port)));
    }
    match s.rfind(':') {
        Some(idx) if s[..idx].contains(':') => Some((s, None)),
        Some(idx) => {
            let host = &s[..idx];
            if host.is_empty() {
                return None;
            }
            let port = s[idx + 1..].parse::<u16>().ok()?;
            Some((host, Some(port)))
        }
        None => Some((s, None)),
    }
}

#[inline]
fn is_loopback_hostname(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1" {
        return true;
    }
    host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

enum CompiledHostPolicy {
    Any,
    Loopback,
    AllowList {
        hosts: HashSet<String>,
        host_ports: HashSet<String>,
    },
}

impl CompiledHostPolicy {
    fn from_config(cfg: &HostConfig) -> Self {
        match cfg {
            HostConfig::Any => Self::Any,
            HostConfig::Loopback => Self::Loopback,
            HostConfig::AllowList(entries) => {
                let mut hosts = HashSet::with_capacity(entries.len());
                let mut host_ports = HashSet::new();
                for entry in entries {
                    if let Some((h, Some(p))) = split_host_and_port(entry) {
                        let key = if h.contains(':') {
                            format!("[{}]:{p}", h.to_ascii_lowercase())
                        } else {
                            format!("{}:{p}", h.to_ascii_lowercase())
                        };
                        host_ports.insert(key);
                    } else if let Some((h, None)) = split_host_and_port(entry) {
                        hosts.insert(h.to_ascii_lowercase());
                    }
                }
                Self::AllowList { hosts, host_ports }
            }
        }
    }

    fn allows(&self, raw_host: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Loopback => {
                split_host_and_port(raw_host).is_some_and(|(h, _)| is_loopback_hostname(h))
            }
            Self::AllowList { hosts, host_ports } => {
                let Some((h, port)) = split_host_and_port(raw_host) else {
                    return false;
                };
                if is_loopback_hostname(h) {
                    return true;
                }
                if !hosts.is_empty() && hosts.contains(&h.to_ascii_lowercase()) {
                    return true;
                }
                if let Some(p) = port {
                    if !host_ports.is_empty() {
                        let key = if h.contains(':') {
                            format!("[{}]:{p}", h.to_ascii_lowercase())
                        } else {
                            format!("{}:{p}", h.to_ascii_lowercase())
                        };
                        if host_ports.contains(&key) {
                            return true;
                        }
                    }
                }
                false
            }
        }
    }
}

enum CompiledOriginPolicy {
    Any,
    Disabled,
    AllowList(HashSet<String>),
}

impl CompiledOriginPolicy {
    fn from_config(cfg: &CorsConfig) -> Self {
        match cfg {
            CorsConfig::Any => Self::Any,
            CorsConfig::Disabled => Self::Disabled,
            CorsConfig::AllowList(origins) => {
                Self::AllowList(origins.iter().cloned().collect::<HashSet<_>>())
            }
        }
    }

    fn allows(&self, origin: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Disabled => false,
            Self::AllowList(set) => set.contains(origin),
        }
    }
}

struct SecurityGuard {
    host_policy: CompiledHostPolicy,
    origin_policy: CompiledOriginPolicy,
}

impl SecurityGuard {
    fn is_noop(&self) -> bool {
        matches!(self.host_policy, CompiledHostPolicy::Any)
            && matches!(self.origin_policy, CompiledOriginPolicy::Any)
    }
}

fn forbidden_response(path: &str, code: &'static str, message: String) -> Response {
    let body = if path.starts_with("/v1/messages") {
        serde_json::json!({
            "type": "error",
            "error": {
                "type": "permission_error",
                "message": message,
            }
        })
    } else {
        serde_json::json!({
            "error": {
                "message": message,
                "type": "permission_error",
                "param": serde_json::Value::Null,
                "code": code,
            }
        })
    };
    (StatusCode::FORBIDDEN, Json(body)).into_response()
}

async fn security_guard_middleware(
    State(guard): State<Arc<SecurityGuard>>,
    req: Request,
    next: Next,
) -> Response {
    // 1. DNS-rebinding defense: validate `Host` header (or HTTP/2 `:authority`) when present.
    if !matches!(guard.host_policy, CompiledHostPolicy::Any) {
        let host_val = req
            .headers()
            .get(header::HOST)
            .map(|v| v.to_str().ok())
            .or_else(|| req.uri().authority().map(|a| Some(a.as_str())));
        if let Some(maybe_host) = host_val {
            match maybe_host {
                Some(host_str) if guard.host_policy.allows(host_str) => {}
                Some(host_str) => {
                    eprintln!(
                        "[mist] blocked request with disallowed Host '{host_str}' (pass --allowed-host {host_str} to allow)"
                    );
                    return forbidden_response(
                        req.uri().path(),
                        "host_not_allowed",
                        format!("Host '{host_str}' is not allowed"),
                    );
                }
                None => {
                    return forbidden_response(
                        req.uri().path(),
                        "host_not_allowed",
                        "Invalid Host header".to_string(),
                    );
                }
            }
        }
    }

    // 2. Active Origin enforcement: reject disallowed browser origins with 403 before execution.
    if !matches!(guard.origin_policy, CompiledOriginPolicy::Any) {
        if let Some(origin_hdr) = req.headers().get(header::ORIGIN) {
            match origin_hdr.to_str().map(str::trim) {
                Ok(origin) if guard.origin_policy.allows(origin) => {}
                Ok(origin) => {
                    // Stay quiet for `Origin: null` (file:// or sandboxed frames), matching splash.
                    if !origin.eq_ignore_ascii_case("null") {
                        eprintln!(
                            "[mist] blocked cross-origin request from Origin '{origin}' (pass --cors-origin {origin} to allow)"
                        );
                    }
                    return forbidden_response(
                        req.uri().path(),
                        "cors_origin_denied",
                        format!("Origin '{origin}' is not allowed"),
                    );
                }
                Err(_) => {
                    return forbidden_response(
                        req.uri().path(),
                        "cors_origin_denied",
                        "Invalid Origin header".to_string(),
                    );
                }
            }
        }
    }

    next.run(req).await
}

/// Raw CLI/env model alias specification (`ALIAS` or `ALIAS=TARGET`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelAliasSpec {
    pub alias: String,
    /// Optional target (`base`, `default`, base model ID, or loaded LoRA name).
    /// When `None`, aliases the loaded base model.
    pub target: Option<String>,
}

impl ModelAliasSpec {
    /// Parse `--model-alias` values (supports repeated flags and comma-separated `ALIAS[=TARGET]` entries).
    pub fn parse_many(raw_values: &[String]) -> Result<Vec<Self>> {
        let mut out = Vec::new();
        for raw in raw_values {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                bail!("--model-alias value must not be empty");
            }
            for item in trimmed.split(',') {
                let entry = item.trim();
                if entry.is_empty() {
                    bail!("--model-alias contains an empty entry in '{raw}'");
                }
                out.push(Self::parse_one(entry)?);
            }
        }
        Ok(out)
    }

    pub fn parse_one(raw: &str) -> Result<Self> {
        let entry = raw.trim();
        let (alias_raw, target_raw) = match entry.split_once('=') {
            Some((a, t)) => (a.trim(), Some(t.trim())),
            None => (entry, None),
        };
        if alias_raw.is_empty() {
            bail!("invalid --model-alias '{raw}': alias name must not be empty");
        }
        if alias_raw.len() > 256 {
            bail!("invalid --model-alias '{alias_raw}': alias name exceeds 256 bytes");
        }
        if alias_raw.starts_with('/') || alias_raw.ends_with('/') {
            bail!("invalid --model-alias '{alias_raw}': alias name must not start or end with '/'");
        }
        if alias_raw
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
        {
            bail!(
                "invalid --model-alias '{alias_raw}': alias name must not contain whitespace or control characters"
            );
        }
        let target = match target_raw {
            Some("") => {
                bail!("invalid --model-alias '{raw}': target after '=' must not be empty");
            }
            Some(t) => Some(t.to_string()),
            None => None,
        };
        Ok(Self {
            alias: alias_raw.to_string(),
            target,
        })
    }
}

/// Resolved target of a configured model alias.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelAliasTarget {
    /// Routes to the loaded base model.
    Base,
    /// Routes to a specific loaded LoRA adapter by name.
    Lora(String),
}

pub(super) fn resolve_model_aliases(
    specs: &[ModelAliasSpec],
    base_model_id: &str,
    loaded_loras: &[LoraInfo],
) -> Result<BTreeMap<String, ModelAliasTarget>> {
    let mut map = BTreeMap::new();
    let base_short = base_model_id
        .rsplit_once('/')
        .map(|(_, short)| short)
        .unwrap_or(base_model_id);

    for spec in specs {
        if map.contains_key(&spec.alias) {
            bail!("duplicate model alias '{}'", spec.alias);
        }
        if spec.alias == base_model_id {
            bail!(
                "model alias '{}' conflicts with the loaded base model ID",
                spec.alias
            );
        }
        if loaded_loras.iter().any(|l| l.name == spec.alias) {
            bail!(
                "model alias '{}' conflicts with loaded LoRA adapter '{}'",
                spec.alias,
                spec.alias
            );
        }

        let target = match spec.target.as_deref() {
            None => ModelAliasTarget::Base,
            Some(t)
                if t.eq_ignore_ascii_case("base")
                    || t.eq_ignore_ascii_case("default")
                    || t == base_model_id
                    || t == base_short =>
            {
                ModelAliasTarget::Base
            }
            Some(t) => {
                if loaded_loras.iter().any(|l| l.name == t) {
                    ModelAliasTarget::Lora(t.to_string())
                } else if let Some(lora_name) = t
                    .strip_prefix(base_model_id)
                    .and_then(|rest| rest.strip_prefix(':'))
                    .filter(|n| loaded_loras.iter().any(|l| l.name == *n))
                {
                    ModelAliasTarget::Lora(lora_name.to_string())
                } else {
                    bail!(
                        "model alias '{}' target '{}' does not match base model '{}' or any loaded LoRA adapter (omit '=TARGET' or use '=base' to alias the base model, or preload the LoRA with --lora)",
                        spec.alias,
                        t,
                        base_model_id
                    );
                }
            }
        };

        map.insert(spec.alias.clone(), target);
    }
    Ok(map)
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub api_key: Option<String>,
    pub cors: CorsConfig,
    pub allowed_hosts: HostConfig,
    pub model_aliases: Vec<ModelAliasSpec>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            api_key: None,
            cors: CorsConfig::Any,
            allowed_hosts: HostConfig::Loopback,
            model_aliases: Vec::new(),
        }
    }
}

/// Configuration options for [`build_router_with_options`].
#[derive(Debug, Clone, Default)]
pub struct RouterOptions {
    pub api_key: Option<String>,
    pub cors: CorsConfig,
    pub allowed_hosts: HostConfig,
    pub model_aliases: Vec<ModelAliasSpec>,
}

#[derive(Clone)]
struct AppState {
    backend: Arc<dyn InferenceBackend>,
    shutdown: watch::Receiver<bool>,
    api_key: Option<Arc<String>>,
    model_aliases: Arc<BTreeMap<String, ModelAliasTarget>>,
    response_store: Arc<Mutex<responses::ResponseStore>>,
}

impl AppState {
    /// Resolve an incoming request's `model` (and optional explicit `lora`) through configured
    /// model aliases first, then the backend's base/LoRA registry.
    pub(super) fn resolve_model_request(
        &self,
        model_param: Option<&str>,
        explicit_lora: Option<&str>,
    ) -> Result<ModelResolution> {
        if let Some(raw_lora) = explicit_lora.map(str::trim).filter(|s| !s.is_empty()) {
            return self.backend.resolve_model(model_param, Some(raw_lora));
        }
        if let Some(raw_model) = model_param.map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(target) = self.model_aliases.get(raw_model) {
                return match target {
                    ModelAliasTarget::Base => Ok(ModelResolution::Base),
                    ModelAliasTarget::Lora(lora_name) => {
                        self.backend.resolve_model(None, Some(lora_name))
                    }
                };
            }
        }
        self.backend.resolve_model(model_param, None)
    }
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
    build_router_with_options(
        backend,
        RouterOptions {
            api_key,
            cors: CorsConfig::Any,
            allowed_hosts: HostConfig::Any,
            model_aliases: Vec::new(),
        },
    )
    .expect("default CORS, host policy, and empty model aliases are always valid")
}

/// Build the Axum router with explicit API key, CORS policy, and model aliases.
pub fn build_router_with_options(
    backend: Arc<dyn InferenceBackend>,
    opts: RouterOptions,
) -> Result<Router> {
    let (_shutdown_tx, shutdown_rx) = watch::channel(false);
    build_router_with_shutdown(backend, shutdown_rx, opts)
}

fn build_router_with_shutdown(
    backend: Arc<dyn InferenceBackend>,
    shutdown: watch::Receiver<bool>,
    opts: RouterOptions,
) -> Result<Router> {
    let normalized_key = opts
        .api_key
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty())
        .map(Arc::new);
    let resolved_aliases = resolve_model_aliases(
        &opts.model_aliases,
        &backend.model_info().id,
        &backend.list_loras(),
    )?;
    let cors_layer = opts.cors.build_layer()?;
    let security_guard = Arc::new(SecurityGuard {
        host_policy: CompiledHostPolicy::from_config(&opts.allowed_hosts),
        origin_policy: CompiledOriginPolicy::from_config(&opts.cors),
    });
    let state = AppState {
        backend,
        shutdown,
        api_key: normalized_key,
        model_aliases: Arc::new(resolved_aliases),
        response_store: Arc::new(Mutex::new(responses::ResponseStore::default())),
    };
    let router = Router::new()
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
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES));

    let router = match cors_layer {
        Some(layer) => router.layer(layer),
        None => router,
    };
    let router = if security_guard.is_noop() {
        router
    } else {
        router.layer(middleware::from_fn_with_state(
            security_guard,
            security_guard_middleware,
        ))
    };
    Ok(router.with_state(state))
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
    let resolved_aliases =
        resolve_model_aliases(&cfg.model_aliases, &info.id, &engine.list_loras())?;
    let _ = cfg.cors.build_layer()?;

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
    match &cfg.cors {
        CorsConfig::Any => {}
        CorsConfig::Disabled => {
            eprintln!("[mist] cors: disabled (cross-origin requests rejected with 403)");
        }
        CorsConfig::AllowList(origins) => {
            eprintln!(
                "[mist] cors: allow-origin [{}] (unlisted origins rejected with 403)",
                origins.join(", ")
            );
        }
    }
    match &cfg.allowed_hosts {
        HostConfig::Any => {}
        HostConfig::Loopback => {
            eprintln!("[mist] hosts: loopback only (localhost, 127.0.0.1, ::1)");
        }
        HostConfig::AllowList(hosts) => {
            eprintln!("[mist] hosts: loopback + [{}]", hosts.join(", "));
        }
    }
    if !resolved_aliases.is_empty() {
        let pairs: Vec<String> = resolved_aliases
            .iter()
            .map(|(alias, target)| match target {
                ModelAliasTarget::Base => format!("{alias} -> {}", info.id),
                ModelAliasTarget::Lora(name) => format!("{alias} -> {name} (LoRA)"),
            })
            .collect();
        eprintln!("[mist] aliases: {}", pairs.join(", "));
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
        RouterOptions {
            api_key: cfg.api_key,
            cors: cfg.cors,
            allowed_hosts: cfg.allowed_hosts,
            model_aliases: cfg.model_aliases,
        },
        first,
        second,
        GRACEFUL_SHUTDOWN_TIMEOUT,
    )
    .await
}

async fn serve_on_listener(
    listener: tokio::net::TcpListener,
    backend: Arc<dyn InferenceBackend>,
    opts: RouterOptions,
    shutdown: impl Future<Output = ()> + Send + 'static,
    force_shutdown: impl Future<Output = ()> + Send + 'static,
    grace_timeout: Duration,
) -> Result<()> {
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let shutdown_tx = Arc::new(shutdown_tx);
    let app = build_router_with_shutdown(Arc::clone(&backend), shutdown_rx, opts)?;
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
