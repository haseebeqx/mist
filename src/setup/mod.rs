//! Non-destructive configuration writer for external AI coding agents and CLI tools
//! (`pi`, `vibe`, `opencode`, `codex`, `hermes`, `openclaw`, `claude`).
//!
//! Unlike launcher-style wrappers, `mist setup` **never** spawns or opens external tools; it only
//! merges or removes `mist` provider/model entries in each tool's native configuration file so
//! users can configure `mist` once and use it regularly from their preferred client.

mod json_edit;
mod toml_edit;
mod yaml_edit;

#[cfg(test)]
mod tests;

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

/// Official Mistral 5 Nano-95B Hugging Face model ID.
pub const DEFAULT_NANO_MODEL_ID: &str = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
/// Official Mistral 5 Flash-422B Hugging Face model ID.
pub const DEFAULT_FLASH_MODEL_ID: &str = "mistralai/NemoChonk-Flash-422B-A24B-Preview";
/// Default local server URL matching `mist serve`.
pub const DEFAULT_SERVER_URL: &str = "http://127.0.0.1:8080";
/// Default context window advertised to clients (1M tokens).
pub const DEFAULT_CONTEXT_WINDOW: usize = 1_048_576;
/// Default max output tokens advertised to clients.
pub const DEFAULT_MAX_TOKENS: usize = 16_384;
/// Placeholder API key used for local clients that require a non-empty key field.
pub const DEFAULT_PLACEHOLDER_API_KEY: &str = "mist";

/// Supported external tools whose configuration files `mist setup` can manage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SetupTool {
    /// Pi coding agent (`~/.pi/agent/models.json`).
    Pi,
    /// Mistral Vibe CLI (`~/.vibe/config.toml`).
    Vibe,
    /// OpenCode CLI (`~/.config/opencode/opencode.json`).
    OpenCode,
    /// OpenAI Codex CLI (`~/.codex/config.toml`).
    Codex,
    /// Nous Research Hermes Agent (`~/.hermes/config.yaml`).
    Hermes,
    /// OpenClaw gateway (`~/.openclaw/openclaw.json`).
    OpenClaw,
    /// Claude Code (`~/.claude/settings.json`).
    Claude,
}

impl SetupTool {
    /// All supported tools in display order.
    pub const ALL: &'static [SetupTool] = &[
        SetupTool::Pi,
        SetupTool::Vibe,
        SetupTool::OpenCode,
        SetupTool::Codex,
        SetupTool::Hermes,
        SetupTool::OpenClaw,
        SetupTool::Claude,
    ];

    /// Canonical CLI identifier for this tool.
    pub fn id(self) -> &'static str {
        match self {
            Self::Pi => "pi",
            Self::Vibe => "vibe",
            Self::OpenCode => "opencode",
            Self::Codex => "codex",
            Self::Hermes => "hermes",
            Self::OpenClaw => "openclaw",
            Self::Claude => "claude",
        }
    }

    /// Human-readable display name.
    pub fn display_name(self) -> &'static str {
        match self {
            Self::Pi => "Pi",
            Self::Vibe => "Mistral Vibe",
            Self::OpenCode => "OpenCode",
            Self::Codex => "Codex CLI",
            Self::Hermes => "Hermes Agent",
            Self::OpenClaw => "OpenClaw",
            Self::Claude => "Claude Code",
        }
    }

    /// Short description of the tool and protocol used.
    pub fn summary(self) -> &'static str {
        match self {
            Self::Pi => "Pi coding agent (OpenAI Chat Completions)",
            Self::Vibe => "Mistral Vibe CLI (OpenAI Chat Completions)",
            Self::OpenCode => "OpenCode terminal agent (OpenAI-compatible)",
            Self::Codex => "OpenAI Codex CLI (OpenAI Responses API)",
            Self::Hermes => "Nous Hermes Agent (OpenAI Chat Completions)",
            Self::OpenClaw => "OpenClaw assistant gateway (OpenAI Chat Completions)",
            Self::Claude => "Claude Code (Anthropic Messages API)",
        }
    }

    /// Parse a tool name (case-insensitive, accepts common aliases like `claude-code`, `mistral-vibe`, `hermes-agent`).
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pi" | "pi-coding-agent" => Ok(Self::Pi),
            "vibe" | "mistral-vibe" => Ok(Self::Vibe),
            "opencode" | "open-code" => Ok(Self::OpenCode),
            "codex" | "codex-cli" => Ok(Self::Codex),
            "hermes" | "hermes-agent" => Ok(Self::Hermes),
            "openclaw" | "open-claw" => Ok(Self::OpenClaw),
            "claude" | "claude-code" => Ok(Self::Claude),
            other => {
                let known = Self::ALL
                    .iter()
                    .map(|t| t.id())
                    .collect::<Vec<_>>()
                    .join(", ");
                bail!("unknown tool '{other}' (supported tools: {known})")
            }
        }
    }

    /// Resolve the default configuration file path for this tool, honoring each tool's standard
    /// environment variable override when set.
    pub fn default_config_path(self) -> Result<PathBuf> {
        let home = home_dir()?;
        Ok(self.resolve_config_path_with(&home, |k| std::env::var(k).ok()))
    }

    /// Testable path resolver accepting explicit home dir and env lookup closure.
    pub(crate) fn resolve_config_path_with<F>(self, home: &Path, mut env_get: F) -> PathBuf
    where
        F: FnMut(&str) -> Option<String>,
    {
        let non_empty_env = |env: &mut F, key: &str| -> Option<PathBuf> {
            env(key)
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(|s| expand_tilde(&s, home))
        };

        match self {
            Self::Pi => {
                let dir = non_empty_env(&mut env_get, "PI_CODING_AGENT_DIR")
                    .unwrap_or_else(|| home.join(".pi").join("agent"));
                dir.join("models.json")
            }
            Self::Vibe => {
                let dir =
                    non_empty_env(&mut env_get, "VIBE_HOME").unwrap_or_else(|| home.join(".vibe"));
                dir.join("config.toml")
            }
            Self::OpenCode => {
                let config_root = non_empty_env(&mut env_get, "XDG_CONFIG_HOME")
                    .unwrap_or_else(|| home.join(".config"));
                let dir = config_root.join("opencode");
                let json = dir.join("opencode.json");
                let jsonc = dir.join("opencode.jsonc");
                if !json.exists() && jsonc.exists() {
                    jsonc
                } else {
                    json
                }
            }
            Self::Codex => {
                let dir = non_empty_env(&mut env_get, "CODEX_HOME")
                    .unwrap_or_else(|| home.join(".codex"));
                dir.join("config.toml")
            }
            Self::Hermes => {
                let dir = non_empty_env(&mut env_get, "HERMES_HOME")
                    .unwrap_or_else(|| home.join(".hermes"));
                dir.join("config.yaml")
            }
            Self::OpenClaw => {
                let dir = non_empty_env(&mut env_get, "OPENCLAW_STATE_DIR")
                    .unwrap_or_else(|| home.join(".openclaw"));
                dir.join("openclaw.json")
            }
            Self::Claude => {
                let dir = non_empty_env(&mut env_get, "CLAUDE_CONFIG_DIR")
                    .unwrap_or_else(|| home.join(".claude"));
                dir.join("settings.json")
            }
        }
    }

    /// Directory whose presence indicates the tool is already installed/initialized on this machine.
    fn detection_dir(self, config_path: &Path) -> Option<PathBuf> {
        config_path.parent().map(Path::to_path_buf)
    }

    /// Return clear post-setup instructions for using `mist` with this tool (never launching it).
    pub fn usage_hint(self, opts: &SetupOptions, models: &[ModelEntry]) -> String {
        let primary = models
            .first()
            .map(|m| m.id.as_str())
            .unwrap_or(DEFAULT_NANO_MODEL_ID);
        let primary_alias = models
            .first()
            .map(|m| m.vibe_alias.as_str())
            .unwrap_or("mist-nano");
        match self {
            Self::Pi => format!(
                "Start `mist serve`, then open `pi` and run `/model` to select `mist/{primary}`."
            ),
            Self::Vibe => format!(
                "Start `mist serve`, then run `vibe` and use `/model` to select `{primary_alias}`."
            ),
            Self::OpenCode => format!(
                "Start `mist serve`, then open `opencode` and run `/models` to select `mist/{primary}`."
            ),
            Self::Codex => {
                if opts.set_default {
                    "Start `mist serve`, then run `codex` (default provider set to `mist`)."
                        .to_string()
                } else {
                    "Start `mist serve`, then run `codex --profile mist` (your default OpenAI Codex config was left untouched)."
                        .to_string()
                }
            }
            Self::Hermes => {
                if opts.set_default {
                    format!(
                        "Start `mist serve`, then run `hermes` (default provider set to `custom:mist`, model `{primary}`)."
                    )
                } else {
                    format!(
                        "Start `mist serve`, then run `hermes` (or `hermes model` to select `custom:mist` / `{primary}`; pass `--default` to set it active in `config.yaml`)."
                    )
                }
            }
            Self::OpenClaw => format!(
                "Start `mist serve`, then select `mist/{primary}` in OpenClaw."
            ),
            Self::Claude => format!(
                "Start `mist serve`, then run `claude --model {primary}`.\n\
                 Note: Claude Code uses a single `ANTHROPIC_BASE_URL` per settings file; run `mist setup claude --remove` to restore Anthropic cloud (or use `--config .claude/settings.local.json` for per-project setup)."
            ),
        }
    }
}

/// Detection / configuration status of a tool on the local machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolStatus {
    /// Config file exists and already contains a `mist` configuration.
    Configured,
    /// Config file or parent config directory exists, but `mist` is not configured yet.
    Detected,
    /// Neither config file nor tool directory was found.
    NotInstalled,
}

impl ToolStatus {
    pub fn label(self) -> &'static str {
        match self {
            Self::Configured => "configured",
            Self::Detected => "detected",
            Self::NotInstalled => "not installed",
        }
    }
}

/// Snapshot of a supported tool's resolved config path and current status.
#[derive(Debug, Clone)]
pub struct ToolStatusEntry {
    pub tool: SetupTool,
    pub config_path: PathBuf,
    pub status: ToolStatus,
}

/// Normalized model metadata written into tool configuration files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntry {
    pub id: String,
    pub display_name: String,
    pub vibe_alias: String,
}

impl ModelEntry {
    /// Resolve user-specified `--model` entries (supporting `nano` and `flash` shorthands) into
    /// normalized `ModelEntry` items. Defaults to both official Mistral 5 models when empty.
    pub fn resolve_many(raw_models: &[String]) -> Result<Vec<Self>> {
        let inputs: Vec<String> = if raw_models.is_empty() {
            vec![
                DEFAULT_NANO_MODEL_ID.to_string(),
                DEFAULT_FLASH_MODEL_ID.to_string(),
            ]
        } else {
            raw_models
                .iter()
                .flat_map(|s| s.split(','))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToString::to_string)
                .collect()
        };

        if inputs.is_empty() {
            bail!("at least one non-empty model ID is required");
        }

        let mut seen_ids = HashSet::new();
        let mut used_aliases = HashSet::new();
        let mut out = Vec::with_capacity(inputs.len());

        for raw in inputs {
            let id = match raw.to_ascii_lowercase().as_str() {
                "nano" | "nano-95b" => DEFAULT_NANO_MODEL_ID.to_string(),
                "flash" | "flash-422b" => DEFAULT_FLASH_MODEL_ID.to_string(),
                _ => raw,
            };
            if !seen_ids.insert(id.clone()) {
                continue;
            }
            let (display_name, base_alias) = match id.as_str() {
                DEFAULT_NANO_MODEL_ID => (
                    "NemoChonk Nano 95B (mist)".to_string(),
                    "mist-nano".to_string(),
                ),
                DEFAULT_FLASH_MODEL_ID => (
                    "NemoChonk Flash 422B (mist)".to_string(),
                    "mist-flash".to_string(),
                ),
                other => {
                    let short = other.rsplit('/').next().unwrap_or(other);
                    let slug = sanitize_alias_slug(short);
                    let alias = if slug.is_empty() {
                        "mist-model".to_string()
                    } else if slug.starts_with("mist-") {
                        slug
                    } else {
                        format!("mist-{slug}")
                    };
                    (format!("{short} (mist)"), alias)
                }
            };

            let mut alias = base_alias.clone();
            let mut suffix = 2usize;
            while !used_aliases.insert(alias.clone()) {
                alias = format!("{base_alias}-{suffix}");
                suffix += 1;
            }

            out.push(ModelEntry {
                id,
                display_name,
                vibe_alias: alias,
            });
        }

        Ok(out)
    }
}

fn sanitize_alias_slug(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// Configuration parameters for `mist setup <tool>`.
#[derive(Debug, Clone)]
pub struct SetupOptions {
    /// Base URL of the `mist serve` HTTP server (e.g. `http://127.0.0.1:8080`).
    pub url: String,
    /// Model IDs to configure (empty = default Nano-95B + Flash-422B).
    pub models: Vec<String>,
    /// Optional API key or `$ENV_VAR` reference.
    pub api_key: Option<String>,
    /// Context window length to advertise.
    pub context_window: usize,
    /// Max output tokens to advertise.
    pub max_tokens: usize,
    /// Optional override for the target config file path.
    pub config_path: Option<PathBuf>,
    /// Also set `mist` as the tool's default/active model where applicable.
    pub set_default: bool,
    /// Preview the resulting file contents without modifying disk.
    pub dry_run: bool,
    /// Remove `mist` entries instead of adding/updating them.
    pub remove: bool,
}

impl Default for SetupOptions {
    fn default() -> Self {
        Self {
            url: DEFAULT_SERVER_URL.to_string(),
            models: Vec::new(),
            api_key: None,
            context_window: DEFAULT_CONTEXT_WINDOW,
            max_tokens: DEFAULT_MAX_TOKENS,
            config_path: None,
            set_default: false,
            dry_run: false,
            remove: false,
        }
    }
}

impl SetupOptions {
    /// Validate options and return normalized origin URL (without trailing `/` or `/v1`).
    pub fn validate(&self) -> Result<()> {
        let trimmed = self.url.trim();
        if trimmed.is_empty() {
            bail!("--url must not be empty");
        }
        if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
            bail!("--url must start with http:// or https:// (got '{trimmed}')");
        }
        if self.context_window == 0 {
            bail!("--context-window must be greater than 0");
        }
        if self.max_tokens == 0 {
            bail!("--max-tokens must be greater than 0");
        }
        Ok(())
    }

    /// Server root URL without trailing `/` or `/v1` (used by Anthropic-API tools like Claude Code).
    pub fn anthropic_base_url(&self) -> String {
        let s = self.url.trim().trim_end_matches('/');
        s.strip_suffix("/v1")
            .unwrap_or(s)
            .trim_end_matches('/')
            .to_string()
    }

    /// OpenAI-compatible base URL guaranteed to end in `/v1`.
    pub fn openai_base_url(&self) -> String {
        format!("{}/v1", self.anthropic_base_url())
    }

    /// Returns `true` when the caller supplied a non-placeholder literal API key secret.
    fn has_literal_secret_key(&self) -> bool {
        self.api_key.as_deref().map(str::trim).is_some_and(|k| {
            !k.is_empty() && k != DEFAULT_PLACEHOLDER_API_KEY && !k.starts_with('$')
        })
    }
}

/// Result of running `apply_setup` for a tool.
#[derive(Debug, Clone)]
pub struct SetupOutcome {
    pub tool: SetupTool,
    pub config_path: PathBuf,
    pub rendered: String,
    pub models: Vec<ModelEntry>,
    pub existed_before: bool,
    pub changed: bool,
    pub removed: bool,
    pub dry_run: bool,
    pub usage_hint: String,
}

/// Inspect the current configuration status of all supported tools.
pub fn inspect_all_tools() -> Result<Vec<ToolStatusEntry>> {
    let home = home_dir()?;
    let mut entries = Vec::with_capacity(SetupTool::ALL.len());
    for &tool in SetupTool::ALL {
        let path = tool.resolve_config_path_with(&home, |k| std::env::var(k).ok());
        let status = inspect_tool_at(tool, &path);
        entries.push(ToolStatusEntry {
            tool,
            config_path: path,
            status,
        });
    }
    Ok(entries)
}

/// Inspect a single tool at an explicit config path.
pub fn inspect_tool_at(tool: SetupTool, config_path: &Path) -> ToolStatus {
    if config_path.is_file() {
        if let Ok(raw) = fs::read_to_string(config_path) {
            if is_configured_content(tool, &raw) {
                return ToolStatus::Configured;
            }
        }
        return ToolStatus::Detected;
    }
    if tool
        .detection_dir(config_path)
        .is_some_and(|dir| dir.is_dir())
    {
        ToolStatus::Detected
    } else {
        ToolStatus::NotInstalled
    }
}

fn is_configured_content(tool: SetupTool, content: &str) -> bool {
    match tool {
        SetupTool::Pi => json_edit::pi_is_configured(content),
        SetupTool::Vibe => toml_edit::vibe_is_configured(content),
        SetupTool::OpenCode => json_edit::opencode_is_configured(content),
        SetupTool::Codex => toml_edit::codex_is_configured(content),
        SetupTool::Hermes => yaml_edit::hermes_is_configured(content),
        SetupTool::OpenClaw => json_edit::openclaw_is_configured(content),
        SetupTool::Claude => json_edit::claude_is_configured(content),
    }
}

/// Apply or remove `mist` configuration for the given tool.
///
/// Never launches any external process; only reads and (unless `opts.dry_run`) atomically writes
/// the tool's configuration file.
pub fn apply_setup(tool: SetupTool, opts: &SetupOptions) -> Result<SetupOutcome> {
    if !opts.remove {
        opts.validate()?;
    }

    let config_path = match &opts.config_path {
        Some(p) => {
            if let Ok(home) = home_dir() {
                expand_tilde(&p.to_string_lossy(), &home)
            } else {
                p.clone()
            }
        }
        None => tool.default_config_path()?,
    };
    let path_label = config_path.display().to_string();

    let existing = if config_path.exists() {
        Some(
            fs::read_to_string(&config_path)
                .with_context(|| format!("failed to read existing config at {path_label}"))?,
        )
    } else {
        None
    };
    let existed_before = existing.is_some();

    if opts.remove {
        let Some(raw) = existing.as_deref() else {
            return Ok(SetupOutcome {
                tool,
                config_path,
                rendered: String::new(),
                models: Vec::new(),
                existed_before: false,
                changed: false,
                removed: false,
                dry_run: opts.dry_run,
                usage_hint: String::new(),
            });
        };

        let (rendered, removed) = match tool {
            SetupTool::Pi => json_edit::remove_pi(raw, &path_label)?,
            SetupTool::Vibe => toml_edit::remove_vibe(raw)?,
            SetupTool::OpenCode => json_edit::remove_opencode(raw, &path_label)?,
            SetupTool::Codex => toml_edit::remove_codex(raw)?,
            SetupTool::Hermes => yaml_edit::remove_hermes(raw)?,
            SetupTool::OpenClaw => json_edit::remove_openclaw(raw, &path_label)?,
            SetupTool::Claude => json_edit::remove_claude(raw, &path_label)?,
        };

        let changed = removed && rendered != raw;
        if changed && !opts.dry_run {
            atomic_write(&config_path, rendered.as_bytes(), false)?;
        }

        return Ok(SetupOutcome {
            tool,
            config_path,
            rendered,
            models: Vec::new(),
            existed_before,
            changed,
            removed,
            dry_run: opts.dry_run,
            usage_hint: String::new(),
        });
    }

    let models = ModelEntry::resolve_many(&opts.models)?;
    let rendered = match tool {
        SetupTool::Pi => json_edit::apply_pi(existing.as_deref(), &path_label, opts, &models)?,
        SetupTool::Vibe => toml_edit::apply_vibe(existing.as_deref(), opts, &models)?,
        SetupTool::OpenCode => {
            json_edit::apply_opencode(existing.as_deref(), &path_label, opts, &models)?
        }
        SetupTool::Codex => toml_edit::apply_codex(existing.as_deref(), opts, &models)?,
        SetupTool::Hermes => yaml_edit::apply_hermes(existing.as_deref(), opts, &models)?,
        SetupTool::OpenClaw => {
            json_edit::apply_openclaw(existing.as_deref(), &path_label, opts, &models)?
        }
        SetupTool::Claude => {
            json_edit::apply_claude(existing.as_deref(), &path_label, opts, &models)?
        }
    };

    let changed = existing.as_deref() != Some(rendered.as_str());
    if !opts.dry_run && (changed || !existed_before) {
        atomic_write(
            &config_path,
            rendered.as_bytes(),
            opts.has_literal_secret_key(),
        )?;
    }

    let usage_hint = tool.usage_hint(opts, &models);
    Ok(SetupOutcome {
        tool,
        config_path,
        rendered,
        models,
        existed_before,
        changed,
        removed: false,
        dry_run: opts.dry_run,
        usage_hint,
    })
}

/// Atomically write `bytes` to `target` using a sibling temporary file + rename, creating parent
/// directories if needed and preserving existing file permissions (or restricting new files to
/// `0600` when writing a secret API key).
fn atomic_write(target: &Path, bytes: &[u8], restrict_permissions: bool) -> Result<()> {
    let parent = target
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)
        .with_context(|| format!("failed to create config directory {}", parent.display()))?;

    let existing_perms = fs::metadata(target).ok().map(|m| m.permissions());
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config");
    let pid = std::process::id();
    let mut tmp_path = parent.join(format!(".{file_name}.mist-tmp.{pid}"));
    let mut attempt = 0u32;
    while tmp_path.exists() {
        attempt += 1;
        tmp_path = parent.join(format!(".{file_name}.mist-tmp.{pid}.{attempt}"));
    }

    let write_res = (|| -> Result<()> {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .with_context(|| format!("failed to create temp file {}", tmp_path.display()))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Some(perms) = existing_perms {
                let _ = f.set_permissions(perms);
            } else if restrict_permissions {
                let _ = f.set_permissions(fs::Permissions::from_mode(0o600));
            }
        }
        #[cfg(not(unix))]
        let _ = (existing_perms, restrict_permissions);

        f.write_all(bytes)
            .with_context(|| format!("failed to write temp config {}", tmp_path.display()))?;
        f.sync_all()
            .with_context(|| format!("failed to flush temp config {}", tmp_path.display()))?;
        drop(f);

        fs::rename(&tmp_path, target).with_context(|| {
            format!(
                "failed to replace config file {} from {}",
                target.display(),
                tmp_path.display()
            )
        })?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

fn home_dir() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .filter(|h| !h.is_empty())
        .map(PathBuf::from)
        .context("HOME environment variable is not set; pass --config <PATH> explicitly")
}

fn expand_tilde(raw: &str, home: &Path) -> PathBuf {
    if raw == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        return home.join(rest);
    }
    PathBuf::from(raw)
}

/// Format a path with `~/` prefix when inside `$HOME` for readable CLI output.
pub fn display_path_compact(path: &Path) -> String {
    if let Ok(home) = home_dir() {
        if let Ok(rel) = path.strip_prefix(&home) {
            return format!("~/{}", rel.display());
        }
    }
    path.display().to_string()
}
