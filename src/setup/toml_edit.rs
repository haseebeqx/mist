//! Comment-preserving TOML section parser and non-destructive editors for Mistral Vibe
//! (`~/.vibe/config.toml`) and OpenAI Codex CLI (`~/.codex/config.toml`).

use anyhow::Result;

use super::{ModelEntry, SetupOptions};

/// A parsed TOML document split into a root preamble (before the first `[...]` header) and a
/// sequence of table / array-of-table sections whose raw text is preserved verbatim.
#[derive(Debug, Clone)]
struct TomlDoc {
    preamble: Vec<String>,
    sections: Vec<TomlSection>,
}

#[derive(Debug, Clone)]
struct TomlSection {
    /// Header name without outer brackets (e.g. `"providers"`, `"model_providers.mist"`).
    header: String,
    /// `true` for `[[array_of_tables]]`, `false` for `[table]`.
    is_array: bool,
    /// Exact lines belonging to this section, starting with the header line itself.
    lines: Vec<String>,
}

/// Escape a string as a TOML basic string literal (`"..."`).
pub(crate) fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Strip an inline `# comment` from a TOML line while respecting quoted strings.
fn strip_inline_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_double {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_double = false;
            }
            continue;
        }
        if in_single {
            if b == b'\'' {
                in_single = false;
            }
            continue;
        }
        match b {
            b'"' => in_double = true,
            b'\'' => in_single = true,
            b'#' => return &line[..i],
            _ => {}
        }
    }
    line
}

/// Update triple-quoted multiline string delimiter state across a single line.
/// Returns `true` if the line started inside a multiline string.
fn advance_multiline_state(
    line: &str,
    in_triple_double: &mut bool,
    in_triple_single: &mut bool,
) -> bool {
    let started_inside = *in_triple_double || *in_triple_single;
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut in_double = false;
    let mut in_single = false;

    while i < len {
        if *in_triple_double {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if i + 2 < len && &bytes[i..i + 3] == b"\"\"\"" {
                *in_triple_double = false;
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if *in_triple_single {
            if i + 2 < len && &bytes[i..i + 3] == b"'''" {
                *in_triple_single = false;
                i += 3;
                continue;
            }
            i += 1;
            continue;
        }
        if in_double {
            if bytes[i] == b'\\' {
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                in_double = false;
            }
            i += 1;
            continue;
        }
        if in_single {
            if bytes[i] == b'\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }

        if bytes[i] == b'#' {
            break;
        }
        if i + 2 < len && &bytes[i..i + 3] == b"\"\"\"" {
            *in_triple_double = true;
            i += 3;
            continue;
        }
        if i + 2 < len && &bytes[i..i + 3] == b"'''" {
            *in_triple_single = true;
            i += 3;
            continue;
        }
        if bytes[i] == b'"' {
            in_double = true;
        } else if bytes[i] == b'\'' {
            in_single = true;
        }
        i += 1;
    }

    started_inside
}

/// Normalize a TOML dotted header name by stripping whitespace and optional quotes around keys.
fn normalize_header_name(raw: &str) -> String {
    raw.split('.')
        .map(|seg| {
            let s = seg.trim();
            if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
                || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
            {
                &s[1..s.len() - 1]
            } else {
                s
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// Parse a TOML table header line (`[foo]` or `[[foo]]`), returning `(normalized_name, is_array)`.
fn parse_header_line(line: &str) -> Option<(String, bool)> {
    let trimmed = strip_inline_comment(line).trim();
    if let Some(inner) = trimmed
        .strip_prefix("[[")
        .and_then(|s| s.strip_suffix("]]"))
    {
        let name = normalize_header_name(inner);
        if !name.is_empty() {
            return Some((name, true));
        }
    } else if let Some(inner) = trimmed.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        if !inner.starts_with('[') {
            let name = normalize_header_name(inner);
            if !name.is_empty() {
                return Some((name, false));
            }
        }
    }
    None
}

/// Parse a simple `key = "string"` or `key = 'string'` assignment inside a line.
fn parse_string_kv(line: &str) -> Option<(&str, String)> {
    let cleaned = strip_inline_comment(line).trim();
    let (k, v) = cleaned.split_once('=')?;
    let key = k.trim().trim_matches('"').trim_matches('\'');
    let val = v.trim();
    if let Some(inner) = val.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        let unescaped = inner
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
            .replace("\\n", "\n")
            .replace("\\t", "\t");
        return Some((key, unescaped));
    }
    if let Some(inner) = val.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        return Some((key, inner.to_string()));
    }
    None
}

/// Parse a TOML key name from any `key = ...` assignment line.
fn parse_kv_key(line: &str) -> Option<&str> {
    let cleaned = strip_inline_comment(line).trim();
    if cleaned.is_empty() || cleaned.starts_with('[') {
        return None;
    }
    let (k, _) = cleaned.split_once('=')?;
    let key = k.trim().trim_matches('"').trim_matches('\'');
    if key.is_empty() {
        None
    } else {
        Some(key)
    }
}

impl TomlSection {
    fn get_string(&self, target_key: &str) -> Option<String> {
        for line in self.lines.iter().skip(1) {
            if let Some((k, v)) = parse_string_kv(line) {
                if k == target_key {
                    return Some(v);
                }
            }
        }
        None
    }

    fn trim_trailing_blank_lines(&mut self) {
        while self.lines.last().is_some_and(|l| l.trim().is_empty()) {
            self.lines.pop();
        }
    }
}

impl TomlDoc {
    fn parse(raw: &str) -> Self {
        let mut preamble = Vec::new();
        let mut sections: Vec<TomlSection> = Vec::new();
        let mut in_td = false;
        let mut in_ts = false;

        for line in raw.lines() {
            let started_in_multiline = advance_multiline_state(line, &mut in_td, &mut in_ts);
            if !started_in_multiline {
                if let Some((header, is_array)) = parse_header_line(line) {
                    sections.push(TomlSection {
                        header,
                        is_array,
                        lines: vec![line.to_string()],
                    });
                    continue;
                }
            }
            if let Some(sec) = sections.last_mut() {
                sec.lines.push(line.to_string());
            } else {
                preamble.push(line.to_string());
            }
        }

        while preamble.last().is_some_and(|l| l.trim().is_empty()) {
            preamble.pop();
        }
        for sec in &mut sections {
            sec.trim_trailing_blank_lines();
        }

        Self { preamble, sections }
    }

    fn get_top_string(&self, target_key: &str) -> Option<String> {
        for line in &self.preamble {
            if let Some((k, v)) = parse_string_kv(line) {
                if k == target_key {
                    return Some(v);
                }
            }
        }
        None
    }

    fn set_top_string(&mut self, target_key: &str, value: &str) {
        let rendered = format!("{target_key} = {}", toml_quote(value));
        for line in &mut self.preamble {
            if parse_kv_key(line) == Some(target_key) {
                *line = rendered;
                return;
            }
        }
        self.preamble.push(rendered);
    }

    fn remove_top_key(&mut self, target_key: &str) -> bool {
        let before = self.preamble.len();
        self.preamble
            .retain(|l| parse_kv_key(l) != Some(target_key));
        while self.preamble.last().is_some_and(|l| l.trim().is_empty()) {
            self.preamble.pop();
        }
        self.preamble.len() < before
    }

    fn render(&self) -> String {
        let mut blocks: Vec<String> = Vec::new();
        if !self.preamble.is_empty() {
            blocks.push(self.preamble.join("\n"));
        }
        for sec in &self.sections {
            if !sec.lines.is_empty() {
                blocks.push(sec.lines.join("\n"));
            }
        }
        if blocks.is_empty() {
            String::new()
        } else {
            let mut out = blocks.join("\n\n");
            out.push('\n');
            out
        }
    }
}

/// Extract an environment variable name if `--api-key` was passed as `$VAR` or `${VAR}`.
fn extract_env_var_name(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    let rest = s.strip_prefix('$')?;
    let name = rest.trim_matches(|c| c == '{' || c == '}').trim();
    if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
        Some(name.to_string())
    } else {
        None
    }
}

// --- Mistral Vibe (`~/.vibe/config.toml`) ---

pub(crate) fn vibe_is_configured(existing: &str) -> bool {
    let doc = TomlDoc::parse(existing);
    doc.sections.iter().any(|s| {
        s.is_array && s.header == "providers" && s.get_string("name").as_deref() == Some("mist")
    })
}

pub(crate) fn apply_vibe(
    existing: Option<&str>,
    opts: &SetupOptions,
    models: &[ModelEntry],
) -> Result<String> {
    let mut doc = existing.map(TomlDoc::parse).unwrap_or(TomlDoc {
        preamble: Vec::new(),
        sections: Vec::new(),
    });

    // Remove existing mist provider & mist models so updates are clean and idempotent.
    doc.sections.retain(|s| {
        if s.is_array && s.header == "providers" && s.get_string("name").as_deref() == Some("mist")
        {
            return false;
        }
        if s.is_array && s.header == "models" && s.get_string("provider").as_deref() == Some("mist")
        {
            return false;
        }
        true
    });

    // Set `active_model` at the top if `--default` was requested or if creating a brand-new config.
    if let Some(primary) = models.first() {
        let should_set_active = opts.set_default
            || (existing.is_none() && doc.get_top_string("active_model").is_none());
        if should_set_active {
            doc.set_top_string("active_model", &primary.vibe_alias);
        }
    }

    // Build `[[providers]]` section for mist.
    let mut provider_lines = vec![
        "[[providers]]".to_string(),
        "name = \"mist\"".to_string(),
        format!("api_base = {}", toml_quote(&opts.openai_base_url())),
        "api_style = \"openai\"".to_string(),
        "backend = \"generic\"".to_string(),
    ];
    if let Some(env_var) = extract_env_var_name(opts.api_key.as_deref()) {
        provider_lines.push(format!("api_key_env_var = {}", toml_quote(&env_var)));
    } else if opts
        .api_key
        .as_deref()
        .map(str::trim)
        .is_some_and(|k| !k.is_empty())
    {
        provider_lines.push("api_key_env_var = \"MIST_API_KEY\"".to_string());
    }

    doc.sections.push(TomlSection {
        header: "providers".to_string(),
        is_array: true,
        lines: provider_lines,
    });

    // Build `[[models]]` sections for each configured model.
    for m in models {
        let model_lines = vec![
            "[[models]]".to_string(),
            format!("name = {}", toml_quote(&m.id)),
            "provider = \"mist\"".to_string(),
            format!("alias = {}", toml_quote(&m.vibe_alias)),
            format!("display_name = {}", toml_quote(&m.display_name)),
            "temperature = 0.2".to_string(),
            format!("max_context_length = {}", opts.context_window),
            format!("max_output_tokens = {}", opts.max_tokens),
            "thinking = \"low\"".to_string(),
            "thinking_levels = [\"off\", \"low\", \"high\", \"max\"]".to_string(),
            "supports_images = true".to_string(),
        ];
        doc.sections.push(TomlSection {
            header: "models".to_string(),
            is_array: true,
            lines: model_lines,
        });
    }

    Ok(doc.render())
}

pub(crate) fn remove_vibe(existing: &str) -> Result<(String, bool)> {
    let mut doc = TomlDoc::parse(existing);
    let mut removed_aliases: Vec<String> = Vec::new();
    let before = doc.sections.len();

    doc.sections.retain(|s| {
        if s.is_array && s.header == "providers" && s.get_string("name").as_deref() == Some("mist")
        {
            return false;
        }
        if s.is_array && s.header == "models" && s.get_string("provider").as_deref() == Some("mist")
        {
            if let Some(alias) = s.get_string("alias") {
                removed_aliases.push(alias);
            }
            return false;
        }
        true
    });

    let mut removed = doc.sections.len() < before;
    if let Some(active) = doc.get_top_string("active_model") {
        if (removed_aliases.iter().any(|a| a == &active) || active.starts_with("mist-"))
            && doc.remove_top_key("active_model")
        {
            removed = true;
        }
    }

    Ok((doc.render(), removed))
}

// --- OpenAI Codex CLI (`~/.codex/config.toml`) ---

pub(crate) fn codex_is_configured(existing: &str) -> bool {
    let doc = TomlDoc::parse(existing);
    doc.sections
        .iter()
        .any(|s| !s.is_array && s.header == "model_providers.mist")
}

pub(crate) fn apply_codex(
    existing: Option<&str>,
    opts: &SetupOptions,
    models: &[ModelEntry],
) -> Result<String> {
    let mut doc = existing.map(TomlDoc::parse).unwrap_or(TomlDoc {
        preamble: Vec::new(),
        sections: Vec::new(),
    });

    // Remove previous mist provider and mist profiles so updates are idempotent.
    doc.sections.retain(|s| {
        if !s.is_array && s.header == "model_providers.mist" {
            return false;
        }
        if !s.is_array
            && (s.header == "profiles.mist" || s.header.starts_with("profiles.mist-"))
            && s.get_string("model_provider").as_deref() == Some("mist")
        {
            return false;
        }
        true
    });

    if opts.set_default {
        if let Some(primary) = models.first() {
            doc.set_top_string("model_provider", "mist");
            doc.set_top_string("model", &primary.id);
        }
    }

    // Build `[model_providers.mist]` using `wire_api = "responses"`.
    let mut provider_lines = vec![
        "[model_providers.mist]".to_string(),
        "name = \"mist (local)\"".to_string(),
        format!("base_url = {}", toml_quote(&opts.openai_base_url())),
        "wire_api = \"responses\"".to_string(),
        "requires_openai_auth = false".to_string(),
    ];
    if let Some(env_var) = extract_env_var_name(opts.api_key.as_deref()) {
        provider_lines.push(format!("env_key = {}", toml_quote(&env_var)));
    } else if let Some(key) = opts
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        provider_lines.push(format!("experimental_bearer_token = {}", toml_quote(key)));
    }

    doc.sections.push(TomlSection {
        header: "model_providers.mist".to_string(),
        is_array: false,
        lines: provider_lines,
    });

    // Always provide `[profiles.mist]` pointing to the primary model so users can run
    // `codex --profile mist` without changing their default OpenAI Codex settings.
    if let Some(primary) = models.first() {
        doc.sections.push(TomlSection {
            header: "profiles.mist".to_string(),
            is_array: false,
            lines: vec![
                "[profiles.mist]".to_string(),
                "model_provider = \"mist\"".to_string(),
                format!("model = {}", toml_quote(&primary.id)),
            ],
        });
    }

    // If multiple models are configured, also add named profiles (e.g. `mist-nano`, `mist-flash`).
    if models.len() > 1 {
        for m in models {
            if m.vibe_alias == "mist" {
                continue;
            }
            let header = format!("profiles.{}", m.vibe_alias);
            doc.sections.push(TomlSection {
                header: header.clone(),
                is_array: false,
                lines: vec![
                    format!("[{header}]"),
                    "model_provider = \"mist\"".to_string(),
                    format!("model = {}", toml_quote(&m.id)),
                ],
            });
        }
    }

    Ok(doc.render())
}

pub(crate) fn remove_codex(existing: &str) -> Result<(String, bool)> {
    let mut doc = TomlDoc::parse(existing);
    let before = doc.sections.len();

    doc.sections.retain(|s| {
        if !s.is_array && s.header == "model_providers.mist" {
            return false;
        }
        if !s.is_array
            && (s.header == "profiles.mist" || s.header.starts_with("profiles.mist-"))
            && s.get_string("model_provider").as_deref() == Some("mist")
        {
            return false;
        }
        true
    });

    let mut removed = doc.sections.len() < before;
    if doc.get_top_string("model_provider").as_deref() == Some("mist") {
        if doc.remove_top_key("model_provider") {
            removed = true;
        }
        let _ = doc.remove_top_key("model");
    }

    Ok((doc.render(), removed))
}
