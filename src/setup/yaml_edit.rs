//! Comment-preserving YAML block editor for Nous Research Hermes Agent (`~/.hermes/config.yaml`).

use anyhow::Result;

use super::{ModelEntry, SetupOptions};

/// Escape a string as a YAML double-quoted scalar (`"..."`).
pub(crate) fn yaml_quote(s: &str) -> String {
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

/// Count leading ASCII spaces on a line.
fn leading_spaces(line: &str) -> usize {
    line.bytes().take_while(|&b| b == b' ').count()
}

/// Strip an inline YAML `# comment` (only `#` at start of line or preceded by whitespace outside quotes).
fn strip_yaml_comment(line: &str) -> &str {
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
            b'#' if i == 0 || bytes[i - 1].is_ascii_whitespace() => return &line[..i],
            _ => {}
        }
    }
    line
}

/// Parse a YAML mapping entry `key: value` at an exact indentation level, returning `(key, value_trimmed)`.
fn parse_mapping_line(line: &str) -> Option<(usize, String, String)> {
    let trimmed_all = strip_yaml_comment(line);
    let indent = leading_spaces(trimmed_all);
    let rest = &trimmed_all[indent..];
    if rest.is_empty() || rest.starts_with('-') {
        return None;
    }
    let (raw_key, raw_val) = rest.split_once(':')?;
    // In YAML, `:` separates key and value when followed by end-of-line or whitespace.
    if !raw_val.is_empty() && !raw_val.starts_with(|c: char| c.is_whitespace()) {
        return None;
    }
    let key = unquote_yaml_scalar(raw_key.trim());
    if key.is_empty() {
        return None;
    }
    let val = unquote_yaml_scalar(raw_val.trim());
    Some((indent, key, val))
}

fn unquote_yaml_scalar(raw: &str) -> String {
    if let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"')) {
        return inner
            .replace("\\\"", "\"")
            .replace("\\\\", "\\")
            .replace("\\n", "\n")
            .replace("\\t", "\t");
    }
    if let Some(inner) = raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) {
        return inner.replace("''", "'");
    }
    raw.to_string()
}

/// Find the `[start, end)` line range of a mapping block with `key == target_key` at `target_indent`
/// inside `lines[scope_start..scope_end]`.
fn find_block(
    lines: &[String],
    scope_start: usize,
    scope_end: usize,
    target_indent: usize,
    target_key: &str,
) -> Option<(usize, usize)> {
    let mut start = None;
    for (idx, line) in lines.iter().enumerate().take(scope_end).skip(scope_start) {
        if let Some((indent, key, _)) = parse_mapping_line(line) {
            if indent == target_indent && key == target_key {
                start = Some(idx);
                break;
            }
        }
    }
    let start = start?;

    // Advance until the next non-blank, non-comment line with indentation <= target_indent.
    let mut end = start + 1;
    while end < scope_end {
        let line = &lines[end];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            end += 1;
            continue;
        }
        if leading_spaces(line) <= target_indent {
            break;
        }
        end += 1;
    }

    // Do not absorb trailing blank lines or comments that belong to the following sibling block.
    while end > start + 1 {
        let prev = lines[end - 1].trim();
        if prev.is_empty()
            || (prev.starts_with('#') && leading_spaces(&lines[end - 1]) <= target_indent)
        {
            end -= 1;
        } else {
            break;
        }
    }

    Some((start, end))
}

/// Check whether a `providers:` block has any non-comment child entries remaining.
fn block_has_children(lines: &[String], start: usize, end: usize, parent_indent: usize) -> bool {
    for line in &lines[(start + 1)..end] {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if leading_spaces(line) > parent_indent {
            return true;
        }
    }
    false
}

/// Detect the indentation width used for children inside a parent YAML block (default 2 spaces).
fn detect_child_indent(lines: &[String], start: usize, end: usize, parent_indent: usize) -> usize {
    for line in &lines[(start + 1)..end] {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let ind = leading_spaces(line);
        if ind > parent_indent {
            return ind;
        }
    }
    parent_indent + 2
}

/// Build the indented YAML lines for the `mist:` provider block under `providers:`.
fn render_hermes_provider_block(
    indent: usize,
    opts: &SetupOptions,
    models: &[ModelEntry],
) -> Vec<String> {
    let p1 = " ".repeat(indent);
    let p2 = " ".repeat(indent + 2);
    let p3 = " ".repeat(indent + 4);
    let p4 = " ".repeat(indent + 6);

    let mut out = vec![
        format!("{p1}mist:"),
        format!("{p2}base_url: {}", yaml_quote(&opts.openai_base_url())),
        format!("{p2}transport: chat_completions"),
    ];

    if let Some(env_var) = extract_env_var_name(opts.api_key.as_deref()) {
        out.push(format!("{p2}key_env: {}", yaml_quote(&env_var)));
    } else if let Some(key) = opts
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        out.push(format!("{p2}api_key: {}", yaml_quote(key)));
    }

    out.push(format!("{p2}models:"));
    for m in models {
        out.push(format!("{p3}{}:", yaml_quote(&m.id)));
        out.push(format!("{p4}context_length: {}", opts.context_window));
    }

    out
}

/// Build the top-level `model:` YAML block pointing Hermes at `custom:mist`.
fn render_hermes_model_block(opts: &SetupOptions, primary: &ModelEntry) -> Vec<String> {
    vec![
        "model:".to_string(),
        format!("  default: {}", yaml_quote(&primary.id)),
        "  provider: \"custom:mist\"".to_string(),
        format!("  base_url: {}", yaml_quote(&opts.openai_base_url())),
        format!("  context_length: {}", opts.context_window),
    ]
}

fn trim_extra_blank_lines(lines: &mut Vec<String>) {
    while lines.first().is_some_and(|l| l.trim().is_empty()) {
        lines.remove(0);
    }
    while lines.last().is_some_and(|l| l.trim().is_empty()) {
        lines.pop();
    }
    let mut compacted = Vec::with_capacity(lines.len());
    let mut prev_blank = false;
    for line in lines.drain(..) {
        let is_blank = line.trim().is_empty();
        if is_blank && prev_blank {
            continue;
        }
        compacted.push(line);
        prev_blank = is_blank;
    }
    *lines = compacted;
}

fn render_lines(lines: &[String]) -> String {
    if lines.is_empty() {
        String::new()
    } else {
        let mut out = lines.join("\n");
        out.push('\n');
        out
    }
}

/// Returns `true` if the Hermes YAML config already contains `providers.mist` or a `model:` block
/// configured for `custom:mist`.
pub(crate) fn hermes_is_configured(existing: &str) -> bool {
    let lines: Vec<String> = existing.lines().map(ToString::to_string).collect();
    if let Some((ps, pe)) = find_block(&lines, 0, lines.len(), 0, "providers") {
        let child_indent = detect_child_indent(&lines, ps, pe, 0);
        if find_block(&lines, ps + 1, pe, child_indent, "mist").is_some() {
            return true;
        }
    }
    if let Some((ms, me)) = find_block(&lines, 0, lines.len(), 0, "model") {
        let child_indent = detect_child_indent(&lines, ms, me, 0);
        for line in &lines[(ms + 1)..me] {
            if let Some((ind, key, val)) = parse_mapping_line(line) {
                if ind == child_indent && key == "provider" && val == "custom:mist" {
                    return true;
                }
            }
        }
    }
    false
}

/// Merge or insert `providers.mist` (and `model:` when `--default` or creating a new file) into
/// `~/.hermes/config.yaml` while preserving comments and unrelated blocks verbatim.
pub(crate) fn apply_hermes(
    existing: Option<&str>,
    opts: &SetupOptions,
    models: &[ModelEntry],
) -> Result<String> {
    let mut lines: Vec<String> = existing
        .map(|s| s.lines().map(ToString::to_string).collect())
        .unwrap_or_default();

    // 1. Upsert `providers.mist`.
    if let Some((ps, pe)) = find_block(&lines, 0, lines.len(), 0, "providers") {
        // Handle inline empty map like `providers: {}` by turning header into `providers:`.
        if lines[ps].trim().ends_with("{}") {
            lines[ps] = "providers:".to_string();
        }
        let child_indent = detect_child_indent(&lines, ps, pe, 0);
        let new_mist = render_hermes_provider_block(child_indent, opts, models);
        if let Some((ms, me)) = find_block(&lines, ps + 1, pe, child_indent, "mist") {
            lines.splice(ms..me, new_mist);
        } else {
            lines.splice(pe..pe, new_mist);
        }
    } else {
        if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
            lines.push(String::new());
        }
        lines.push("providers:".to_string());
        lines.extend(render_hermes_provider_block(2, opts, models));
    }

    // 2. Set or update top-level `model:` if `--default` was requested or creating a fresh file.
    if let Some(primary) = models.first() {
        let has_model_block = find_block(&lines, 0, lines.len(), 0, "model").is_some();
        let should_set_model = opts.set_default || (existing.is_none() && !has_model_block);
        if should_set_model {
            let model_block = render_hermes_model_block(opts, primary);
            if let Some((ms, me)) = find_block(&lines, 0, lines.len(), 0, "model") {
                lines.splice(ms..me, model_block);
            } else {
                if !lines.is_empty() && !lines.last().is_some_and(|l| l.trim().is_empty()) {
                    lines.push(String::new());
                }
                lines.extend(model_block);
            }
        }
    }

    trim_extra_blank_lines(&mut lines);
    Ok(render_lines(&lines))
}

/// Remove `providers.mist` (and `model:` if it points to `custom:mist`) from `~/.hermes/config.yaml`.
pub(crate) fn remove_hermes(existing: &str) -> Result<(String, bool)> {
    let mut lines: Vec<String> = existing.lines().map(ToString::to_string).collect();
    let mut removed = false;

    if let Some((ps, pe)) = find_block(&lines, 0, lines.len(), 0, "providers") {
        let child_indent = detect_child_indent(&lines, ps, pe, 0);
        if let Some((ms, me)) = find_block(&lines, ps + 1, pe, child_indent, "mist") {
            lines.drain(ms..me);
            removed = true;
            // Re-check if `providers:` is now empty and remove the empty header too.
            if let Some((ps2, pe2)) = find_block(&lines, 0, lines.len(), 0, "providers") {
                if !block_has_children(&lines, ps2, pe2, 0) {
                    lines.drain(ps2..pe2);
                }
            }
        }
    }

    if let Some((ms, me)) = find_block(&lines, 0, lines.len(), 0, "model") {
        let child_indent = detect_child_indent(&lines, ms, me, 0);
        let points_to_mist = lines[(ms + 1)..me].iter().any(|line| {
            parse_mapping_line(line).is_some_and(|(ind, key, val)| {
                ind == child_indent && key == "provider" && val == "custom:mist"
            })
        });
        if points_to_mist {
            lines.drain(ms..me);
            removed = true;
        }
    }

    trim_extra_blank_lines(&mut lines);
    Ok((render_lines(&lines), removed))
}
