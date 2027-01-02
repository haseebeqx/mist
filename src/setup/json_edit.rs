//! JSON/JSONC parsing and non-destructive config editors for `pi`, `opencode`, `openclaw`, and
//! `claude`.

use anyhow::{bail, Context, Result};
use serde_json::{json, Map, Value};

use super::{ModelEntry, SetupOptions, DEFAULT_PLACEHOLDER_API_KEY};

/// Strip `//` line comments, `/* ... */` block comments, and trailing commas outside string
/// literals so JSONC / JSON5 config files (`opencode.json`, `openclaw.json`) parse cleanly.
pub(crate) fn strip_jsonc(input: &str) -> String {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut no_comments = Vec::with_capacity(len);
    let mut i = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    while i < len {
        let b = bytes[i];
        if in_string {
            no_comments.push(b);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            no_comments.push(b);
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                if bytes[i] == b'\n' {
                    no_comments.push(b'\n');
                }
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        no_comments.push(b);
        i += 1;
    }

    // Second pass: remove trailing commas before `}` or `]` outside strings.
    let mut out = Vec::with_capacity(no_comments.len());
    let n = no_comments.len();
    let mut j = 0usize;
    in_string = false;
    escaped = false;

    while j < n {
        let b = no_comments[j];
        if in_string {
            out.push(b);
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            j += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            out.push(b);
            j += 1;
            continue;
        }
        if b == b',' {
            let mut k = j + 1;
            while k < n && no_comments[k].is_ascii_whitespace() {
                k += 1;
            }
            if k < n && (no_comments[k] == b'}' || no_comments[k] == b']') {
                j += 1;
                continue;
            }
        }
        out.push(b);
        j += 1;
    }

    String::from_utf8_lossy(&out).into_owned()
}

/// Parse an existing JSON/JSONC file into a root JSON object, or start a fresh empty object if
/// the existing text is empty/whitespace.
pub(crate) fn parse_json_object(
    existing: Option<&str>,
    path_label: &str,
) -> Result<Map<String, Value>> {
    let Some(raw) = existing else {
        return Ok(Map::new());
    };
    let cleaned = strip_jsonc(raw);
    if cleaned.trim().is_empty() {
        return Ok(Map::new());
    }
    let val: Value = serde_json::from_str(&cleaned)
        .with_context(|| format!("failed to parse existing JSON config at {path_label}"))?;
    match val {
        Value::Object(map) => Ok(map),
        _ => bail!("existing config at {path_label} is not a JSON object"),
    }
}

/// Serialize a JSON root object with pretty formatting and a trailing newline.
pub(crate) fn format_json_object(root: &Map<String, Value>) -> Result<String> {
    let mut s = serde_json::to_string_pretty(&Value::Object(root.clone()))
        .context("failed to serialize JSON config")?;
    s.push('\n');
    Ok(s)
}

fn ensure_object_mut<'a>(
    parent: &'a mut Map<String, Value>,
    key: &str,
    path_label: &str,
) -> Result<&'a mut Map<String, Value>> {
    let entry = parent
        .entry(key.to_string())
        .or_insert_with(|| Value::Object(Map::new()));
    entry
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("expected '{key}' to be a JSON object in {path_label}"))
}

fn resolved_api_key(opts: &SetupOptions) -> String {
    opts.api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_PLACEHOLDER_API_KEY)
        .to_string()
}

/// Format an OpenCode API key value (`$ENV_VAR` -> `{env:ENV_VAR}`, literal -> literal).
fn opencode_api_key(opts: &SetupOptions) -> String {
    let key = resolved_api_key(opts);
    if let Some(var) = key.strip_prefix('$') {
        let var = var.trim_matches(|c| c == '{' || c == '}');
        if !var.is_empty() {
            return format!("{{env:{var}}}");
        }
    }
    key
}

/// Format a Claude Code auth token (pass literal string or placeholder).
fn claude_auth_token(opts: &SetupOptions) -> String {
    resolved_api_key(opts)
}

// --- Pi (`~/.pi/agent/models.json`) ---

pub(crate) fn pi_is_configured(existing: &str) -> bool {
    let Ok(root) = parse_json_object(Some(existing), "pi") else {
        return false;
    };
    root.get("providers")
        .and_then(Value::as_object)
        .is_some_and(|p| p.contains_key("mist"))
}

pub(crate) fn apply_pi(
    existing: Option<&str>,
    path_label: &str,
    opts: &SetupOptions,
    models: &[ModelEntry],
) -> Result<String> {
    let mut root = parse_json_object(existing, path_label)?;
    let providers = ensure_object_mut(&mut root, "providers", path_label)?;

    let model_objs: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "name": m.display_name,
                "reasoning": true,
                "input": ["text", "image"],
                "cost": {
                    "input": 0,
                    "output": 0,
                    "cacheRead": 0,
                    "cacheWrite": 0
                },
                "contextWindow": opts.context_window,
                "maxTokens": opts.max_tokens,
                "compat": {
                    "supportsStore": false,
                    "supportsDeveloperRole": true,
                    "supportsReasoningEffort": true,
                    "supportsUsageInStreaming": true,
                    "maxTokensField": "max_tokens"
                }
            })
        })
        .collect();

    providers.insert(
        "mist".to_string(),
        json!({
            "baseUrl": opts.openai_base_url(),
            "api": "openai-completions",
            "apiKey": resolved_api_key(opts),
            "models": model_objs
        }),
    );

    format_json_object(&root)
}

pub(crate) fn remove_pi(existing: &str, path_label: &str) -> Result<(String, bool)> {
    let mut root = parse_json_object(Some(existing), path_label)?;
    let removed = root
        .get_mut("providers")
        .and_then(Value::as_object_mut)
        .is_some_and(|p| p.remove("mist").is_some());
    Ok((format_json_object(&root)?, removed))
}

// --- OpenCode (`~/.config/opencode/opencode.json`) ---

pub(crate) fn opencode_is_configured(existing: &str) -> bool {
    let Ok(root) = parse_json_object(Some(existing), "opencode") else {
        return false;
    };
    root.get("provider")
        .and_then(Value::as_object)
        .is_some_and(|p| p.contains_key("mist"))
}

pub(crate) fn apply_opencode(
    existing: Option<&str>,
    path_label: &str,
    opts: &SetupOptions,
    models: &[ModelEntry],
) -> Result<String> {
    let mut root = parse_json_object(existing, path_label)?;
    if !root.contains_key("$schema") {
        root.insert(
            "$schema".to_string(),
            Value::String("https://opencode.ai/config.json".to_string()),
        );
    }

    let providers = ensure_object_mut(&mut root, "provider", path_label)?;

    let mut model_map = Map::new();
    for m in models {
        model_map.insert(
            m.id.clone(),
            json!({
                "name": m.display_name,
                "limit": {
                    "context": opts.context_window,
                    "output": opts.max_tokens
                }
            }),
        );
    }

    providers.insert(
        "mist".to_string(),
        json!({
            "npm": "@ai-sdk/openai-compatible",
            "name": "mist (local)",
            "options": {
                "baseURL": opts.openai_base_url(),
                "apiKey": opencode_api_key(opts)
            },
            "models": Value::Object(model_map)
        }),
    );

    if opts.set_default {
        if let Some(primary) = models.first() {
            root.insert(
                "model".to_string(),
                Value::String(format!("mist/{}", primary.id)),
            );
        }
    }

    format_json_object(&root)
}

pub(crate) fn remove_opencode(existing: &str, path_label: &str) -> Result<(String, bool)> {
    let mut root = parse_json_object(Some(existing), path_label)?;
    let mut removed = root
        .get_mut("provider")
        .and_then(Value::as_object_mut)
        .is_some_and(|p| p.remove("mist").is_some());

    if root
        .get("model")
        .and_then(Value::as_str)
        .is_some_and(|m| m.starts_with("mist/"))
    {
        root.remove("model");
        removed = true;
    }

    Ok((format_json_object(&root)?, removed))
}

// --- OpenClaw (`~/.openclaw/openclaw.json`) ---

pub(crate) fn openclaw_is_configured(existing: &str) -> bool {
    let Ok(root) = parse_json_object(Some(existing), "openclaw") else {
        return false;
    };
    root.get("models")
        .and_then(Value::as_object)
        .and_then(|m| m.get("providers"))
        .and_then(Value::as_object)
        .is_some_and(|p| p.contains_key("mist"))
}

pub(crate) fn apply_openclaw(
    existing: Option<&str>,
    path_label: &str,
    opts: &SetupOptions,
    models: &[ModelEntry],
) -> Result<String> {
    let mut root = parse_json_object(existing, path_label)?;
    let models_obj = ensure_object_mut(&mut root, "models", path_label)?;
    let providers = ensure_object_mut(models_obj, "providers", path_label)?;

    let model_objs: Vec<Value> = models
        .iter()
        .map(|m| {
            json!({
                "id": m.id,
                "name": m.display_name,
                "reasoning": true,
                "input": ["text", "image"],
                "cost": {
                    "input": 0,
                    "output": 0,
                    "cacheRead": 0,
                    "cacheWrite": 0
                },
                "contextWindow": opts.context_window,
                "maxTokens": opts.max_tokens
            })
        })
        .collect();

    providers.insert(
        "mist".to_string(),
        json!({
            "baseUrl": opts.openai_base_url(),
            "api": "openai-completions",
            "apiKey": resolved_api_key(opts),
            "models": model_objs
        }),
    );

    if opts.set_default {
        if let Some(primary) = models.first() {
            let agents = ensure_object_mut(&mut root, "agents", path_label)?;
            let defaults = ensure_object_mut(agents, "defaults", path_label)?;
            let model_cfg = ensure_object_mut(defaults, "model", path_label)?;
            model_cfg.insert(
                "primary".to_string(),
                Value::String(format!("mist/{}", primary.id)),
            );
        }
    }

    format_json_object(&root)
}

pub(crate) fn remove_openclaw(existing: &str, path_label: &str) -> Result<(String, bool)> {
    let mut root = parse_json_object(Some(existing), path_label)?;
    let mut removed = root
        .get_mut("models")
        .and_then(Value::as_object_mut)
        .and_then(|m| m.get_mut("providers"))
        .and_then(Value::as_object_mut)
        .is_some_and(|p| p.remove("mist").is_some());

    if let Some(model_cfg) = root
        .get_mut("agents")
        .and_then(Value::as_object_mut)
        .and_then(|a| a.get_mut("defaults"))
        .and_then(Value::as_object_mut)
        .and_then(|d| d.get_mut("model"))
        .and_then(Value::as_object_mut)
    {
        if model_cfg
            .get("primary")
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("mist/"))
        {
            model_cfg.remove("primary");
            removed = true;
        }
    }

    Ok((format_json_object(&root)?, removed))
}

// --- Claude Code (`~/.claude/settings.json`) ---

pub(crate) fn claude_is_configured(existing: &str) -> bool {
    let Ok(root) = parse_json_object(Some(existing), "claude") else {
        return false;
    };
    let Some(env) = root.get("env").and_then(Value::as_object) else {
        return false;
    };
    let has_local_url = env
        .get("ANTHROPIC_BASE_URL")
        .and_then(Value::as_str)
        .is_some_and(|u| u.contains("127.0.0.1") || u.contains("localhost"));
    let has_mist_marker = env
        .get("ANTHROPIC_AUTH_TOKEN")
        .and_then(Value::as_str)
        .is_some_and(|t| t == DEFAULT_PLACEHOLDER_API_KEY)
        || env
            .get("ANTHROPIC_MODEL")
            .and_then(Value::as_str)
            .is_some_and(|m| m.contains("NemoChonk"));
    has_local_url && has_mist_marker
}

pub(crate) fn apply_claude(
    existing: Option<&str>,
    path_label: &str,
    opts: &SetupOptions,
    models: &[ModelEntry],
) -> Result<String> {
    let mut root = parse_json_object(existing, path_label)?;
    let env = ensure_object_mut(&mut root, "env", path_label)?;

    env.insert(
        "ANTHROPIC_BASE_URL".to_string(),
        Value::String(opts.anthropic_base_url()),
    );
    env.insert(
        "ANTHROPIC_AUTH_TOKEN".to_string(),
        Value::String(claude_auth_token(opts)),
    );
    env.insert(
        "ANTHROPIC_API_KEY".to_string(),
        Value::String(String::new()),
    );
    if let Some(primary) = models.first() {
        env.insert(
            "ANTHROPIC_MODEL".to_string(),
            Value::String(primary.id.clone()),
        );
    }

    format_json_object(&root)
}

pub(crate) fn remove_claude(existing: &str, path_label: &str) -> Result<(String, bool)> {
    let mut root = parse_json_object(Some(existing), path_label)?;
    let mut removed = false;
    let mut env_empty = false;
    if let Some(env) = root.get_mut("env").and_then(Value::as_object_mut) {
        for key in [
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_AUTH_TOKEN",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_MODEL",
        ] {
            if env.remove(key).is_some() {
                removed = true;
            }
        }
        env_empty = env.is_empty();
    }
    if env_empty && removed {
        root.remove("env");
    }
    Ok((format_json_object(&root)?, removed))
}
