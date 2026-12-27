//! Prompt construction, OpenAI message parsing, and on-demand Pixtral vision encoding.

use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};

use crate::config::MistralParams;
use crate::tokenizer::{
    ChatMessage, ChatRole, ContentPart, FormattedPrompt, ModelSettings, TekkenTokenizer, ToolCall,
    TOK_BOS,
};
use crate::vision::{load_image_source, preprocess_image, VisionEncoder};
use crate::weights::SafetensorsStore;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone)]
pub enum RawPart {
    Text(String),
    ImageSource(String),
}

#[derive(Debug, Clone)]
pub struct RawChatMessage {
    pub role: ChatRole,
    pub parts: Vec<RawPart>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

impl RawChatMessage {
    pub fn user(parts: Vec<RawPart>) -> Self {
        Self {
            role: ChatRole::User,
            parts,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// Split a text prompt with optional `<image>` placeholders against image sources.
/// If no `<image>` markers appear, all images are prepended before the text.
pub fn split_prompt_with_images(text: &str, images: &[String]) -> Result<Vec<RawPart>> {
    if images.is_empty() {
        return Ok(vec![RawPart::Text(text.to_string())]);
    }
    let marker = "<image>";
    let n_markers = text.matches(marker).count();
    if n_markers == 0 {
        let mut parts = Vec::with_capacity(images.len() + 1);
        for src in images {
            parts.push(RawPart::ImageSource(src.clone()));
        }
        if !text.is_empty() {
            parts.push(RawPart::Text(text.to_string()));
        }
        return Ok(parts);
    }
    ensure!(
        n_markers <= images.len(),
        "prompt contains {n_markers} `<image>` placeholders but only {} image(s) were provided",
        images.len()
    );
    let mut parts = Vec::new();
    let mut img_idx = 0usize;
    let mut rem = text;
    while let Some(pos) = rem.find(marker) {
        if pos > 0 {
            parts.push(RawPart::Text(rem[..pos].to_string()));
        }
        parts.push(RawPart::ImageSource(images[img_idx].clone()));
        img_idx += 1;
        rem = &rem[pos + marker.len()..];
    }
    if !rem.is_empty() {
        parts.push(RawPart::Text(rem.to_string()));
    }
    while img_idx < images.len() {
        parts.push(RawPart::ImageSource(images[img_idx].clone()));
        img_idx += 1;
    }
    Ok(parts)
}

/// Parse an OpenAI-compatible `messages` JSON array (supporting text, `image_url`,
/// `system`/`developer`, `user`, `assistant`, `tool`, `tool_calls`, `reasoning_content`).
pub fn parse_openai_messages_value(val: &serde_json::Value) -> Result<Vec<RawChatMessage>> {
    let arr = val
        .as_array()
        .context("`messages` must be a JSON array of message objects")?;
    let mut out = Vec::with_capacity(arr.len());

    for (idx, item) in arr.iter().enumerate() {
        let obj = item
            .as_object()
            .with_context(|| format!("messages[{idx}] must be a JSON object"))?;
        let role_str = obj
            .get("role")
            .and_then(|v| v.as_str())
            .with_context(|| format!("messages[{idx}] missing string field 'role'"))?;
        let role = match role_str {
            "system" | "developer" => ChatRole::System,
            "user" => ChatRole::User,
            "assistant" => ChatRole::Assistant,
            "tool" | "tool_results" => ChatRole::Tool,
            other => bail!("messages[{idx}] has unsupported role '{other}'"),
        };

        let mut parts = Vec::new();
        if let Some(content) = obj.get("content") {
            match content {
                serde_json::Value::Null => {}
                serde_json::Value::String(s) => {
                    if !s.is_empty() {
                        parts.push(RawPart::Text(s.clone()));
                    }
                }
                serde_json::Value::Array(items) => {
                    for (pidx, p) in items.iter().enumerate() {
                        let pobj = p.as_object().with_context(|| {
                            format!("messages[{idx}].content[{pidx}] must be an object")
                        })?;
                        let ptype = pobj.get("type").and_then(|v| v.as_str()).unwrap_or("text");
                        match ptype {
                            "text" | "input_text" => {
                                let t = pobj.get("text").and_then(|v| v.as_str()).unwrap_or("");
                                if !t.is_empty() {
                                    parts.push(RawPart::Text(t.to_string()));
                                }
                            }
                            "image_url" | "input_image" => {
                                let url = pobj
                                    .get("image_url")
                                    .and_then(|v| {
                                        v.as_str().or_else(|| v.get("url").and_then(|u| u.as_str()))
                                    })
                                    .or_else(|| pobj.get("url").and_then(|v| v.as_str()))
                                    .with_context(|| {
                                        format!(
                                            "messages[{idx}].content[{pidx}] image_url missing 'url'"
                                        )
                                    })?;
                                parts.push(RawPart::ImageSource(url.to_string()));
                            }
                            "image" => {
                                let src = pobj
                                    .get("path")
                                    .or_else(|| pobj.get("image"))
                                    .or_else(|| pobj.get("url"))
                                    .and_then(|v| v.as_str())
                                    .with_context(|| {
                                        format!(
                                            "messages[{idx}].content[{pidx}] image missing 'path'/'url'"
                                        )
                                    })?;
                                parts.push(RawPart::ImageSource(src.to_string()));
                            }
                            other => bail!(
                                "messages[{idx}].content[{pidx}] has unsupported content part type '{other}'"
                            ),
                        }
                    }
                }
                other => {
                    parts.push(RawPart::Text(other.to_string()));
                }
            }
        }

        let reasoning = obj
            .get("reasoning_content")
            .or_else(|| obj.get("reasoning"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let tool_call_id = obj
            .get("tool_call_id")
            .or_else(|| obj.get("call_id"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());

        let mut tool_calls = Vec::new();
        if let Some(tcs) = obj.get("tool_calls").and_then(|v| v.as_array()) {
            for (tidx, tc) in tcs.iter().enumerate() {
                let tc_obj = tc.as_object().with_context(|| {
                    format!("messages[{idx}].tool_calls[{tidx}] must be an object")
                })?;
                let id = tc_obj
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(|s| s.to_string());
                let func = tc_obj
                    .get("function")
                    .and_then(|v| v.as_object())
                    .unwrap_or(tc_obj);
                let name = func
                    .get("name")
                    .and_then(|v| v.as_str())
                    .with_context(|| {
                        format!("messages[{idx}].tool_calls[{tidx}] missing function 'name'")
                    })?
                    .to_string();
                let arguments = match func.get("arguments") {
                    Some(serde_json::Value::String(s)) => s.clone(),
                    Some(v) => serde_json::to_string(v)?,
                    None => "{}".to_string(),
                };
                tool_calls.push(ToolCall {
                    id,
                    name,
                    arguments,
                });
            }
        }

        out.push(RawChatMessage {
            role,
            parts,
            reasoning,
            tool_calls,
            tool_call_id,
        });
    }
    Ok(out)
}

/// Encode raw messages into `ChatMessage` + flattened image embedding table.
/// Loads `VisionEncoder` on demand only when images exist and drops it immediately after encoding
/// so zero RAM is taken from the MoE expert cache during LLM decode.
pub fn encode_raw_messages(
    params: &MistralParams,
    store: &SafetensorsStore,
    raw_messages: &[RawChatMessage],
    use_metal: bool,
    log_vision: bool,
) -> Result<(Vec<ChatMessage>, Vec<f32>)> {
    let total_imgs: usize = raw_messages
        .iter()
        .flat_map(|m| m.parts.iter())
        .filter(|p| matches!(p, RawPart::ImageSource(_)))
        .count();

    let mut emb_table: Vec<f32> = Vec::new();
    let mut vision_opt = if total_imgs > 0 {
        let t_vload = Instant::now();
        let enc = VisionEncoder::load(params, store, use_metal)?;
        if log_vision {
            eprintln!(
                "[mist] loaded Pixtral vision encoder ({} layers, {:.2} GiB) in {:.2}s ({})",
                enc.cfg.num_hidden_layers,
                enc.cfg.estimate_bytes(params.dim) as f64 / GIB,
                t_vload.elapsed().as_secs_f64(),
                if use_metal {
                    if crate::metal::is_metal4() {
                        "Metal 4"
                    } else {
                        "Metal 3"
                    }
                } else {
                    "CPU AMX"
                }
            );
        }
        Some(enc)
    } else {
        None
    };

    let mut out_msgs = Vec::with_capacity(raw_messages.len());
    let mut next_emb_row = 0usize;
    let mut img_counter = 0usize;

    for rm in raw_messages {
        let mut parts = Vec::with_capacity(rm.parts.len());
        for rp in &rm.parts {
            match rp {
                RawPart::Text(s) => parts.push(ContentPart::Text(s.clone())),
                RawPart::ImageSource(src) => {
                    let enc = vision_opt.as_ref().unwrap();
                    let rgb = load_image_source(src)?;
                    let prep = preprocess_image(&rgb, &enc.cfg)?;
                    let encoded = enc.encode(&prep)?;
                    img_counter += 1;
                    if log_vision {
                        eprintln!(
                            "[mist] vision image #{img_counter}: {}x{} -> {}x{} ({} [IMG] tokens) in {:.1} ms",
                            encoded.orig_width,
                            encoded.orig_height,
                            encoded.target_width,
                            encoded.target_height,
                            encoded.n_img_tokens(),
                            encoded.encode_time.as_secs_f64() * 1000.0,
                        );
                    }
                    let start_row = next_emb_row;
                    next_emb_row += encoded.n_img_tokens();
                    emb_table.extend_from_slice(&encoded.embeddings);
                    parts.push(ContentPart::Image {
                        token_ids: encoded.token_ids,
                        emb_start_row: start_row,
                        image_token_id: enc.cfg.image_token_id,
                    });
                }
            }
        }
        out_msgs.push(ChatMessage {
            role: rm.role,
            parts,
            reasoning: rm.reasoning.clone(),
            tool_calls: rm.tool_calls.clone(),
            tool_call_id: rm.tool_call_id.clone(),
        });
    }

    drop(vision_opt.take());
    Ok((out_msgs, emb_table))
}

pub fn encode_user_parts(
    params: &MistralParams,
    store: &SafetensorsStore,
    text: &str,
    images: &[String],
    use_metal: bool,
    log_vision: bool,
) -> Result<(Vec<ContentPart>, Vec<f32>)> {
    let raw_parts = split_prompt_with_images(text, images)?;
    let msg = RawChatMessage::user(raw_parts);
    let (mut msgs, emb_table) = encode_raw_messages(params, store, &[msg], use_metal, log_vision)?;
    Ok((msgs.remove(0).parts, emb_table))
}

#[allow(clippy::too_many_arguments)]
pub fn build_chat_prompt(
    params: &MistralParams,
    store: &SafetensorsStore,
    tokenizer: &TekkenTokenizer,
    settings: &ModelSettings,
    system: Option<&str>,
    tools_json: Option<&str>,
    raw_messages: &[RawChatMessage],
    use_metal: bool,
    log_vision: bool,
) -> Result<(FormattedPrompt, Vec<f32>)> {
    let (msgs, emb_table) =
        encode_raw_messages(params, store, raw_messages, use_metal, log_vision)?;
    let formatted = tokenizer.format_chat_structured(settings, system, tools_json, &msgs);
    Ok((formatted, emb_table))
}

#[allow(clippy::too_many_arguments)]
pub fn build_completion_prompt(
    params: &MistralParams,
    store: &SafetensorsStore,
    tokenizer: &TekkenTokenizer,
    prompt: &str,
    suffix: Option<&str>,
    images: &[String],
    use_metal: bool,
    log_vision: bool,
) -> Result<(FormattedPrompt, Vec<f32>)> {
    if let Some(suf) = suffix {
        return Ok((tokenizer.format_fim(prompt, suf), Vec::new()));
    }
    if images.is_empty() {
        let mut ids = vec![TOK_BOS];
        ids.extend(tokenizer.encode_ordinary(prompt));
        return Ok((FormattedPrompt::text_only(ids), Vec::new()));
    }
    let (parts, img_table) =
        encode_user_parts(params, store, prompt, images, use_metal, log_vision)?;
    let mut ids = vec![TOK_BOS];
    let mut emb_rows = vec![None];
    for part in &parts {
        match part {
            ContentPart::Text(s) => {
                let toks = tokenizer.encode_ordinary(s);
                emb_rows.resize(emb_rows.len() + toks.len(), None);
                ids.extend_from_slice(&toks);
            }
            ContentPart::Image {
                token_ids,
                emb_start_row,
                image_token_id,
            } => {
                let mut row = *emb_start_row;
                for &tok in token_ids {
                    ids.push(tok);
                    if tok == *image_token_id {
                        emb_rows.push(Some(row));
                        row += 1;
                    } else {
                        emb_rows.push(None);
                    }
                }
            }
        }
    }
    Ok((
        FormattedPrompt {
            token_ids: ids,
            img_emb_rows: emb_rows,
        },
        img_table,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_prompt_and_parse_openai_messages() {
        let imgs = vec!["a.png".to_string(), "b.jpg".to_string()];
        let parts = split_prompt_with_images("First <image> then <image> end", &imgs).unwrap();
        assert_eq!(parts.len(), 5);
        assert!(matches!(&parts[0], RawPart::Text(s) if s == "First "));
        assert!(matches!(&parts[1], RawPart::ImageSource(s) if s == "a.png"));
        assert!(matches!(&parts[2], RawPart::Text(s) if s == " then "));
        assert!(matches!(&parts[3], RawPart::ImageSource(s) if s == "b.jpg"));
        assert!(matches!(&parts[4], RawPart::Text(s) if s == " end"));

        let json: serde_json::Value = serde_json::from_str(
            r#"[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": [
                    {"type": "text", "text": "Describe this"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
                ]},
                {"role": "assistant", "reasoning_content": "Thinking...", "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny 22C"}
            ]"#,
        )
        .unwrap();
        let parsed = parse_openai_messages_value(&json).unwrap();
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].role, ChatRole::System);
        assert_eq!(parsed[1].parts.len(), 2);
        assert_eq!(parsed[2].reasoning.as_deref(), Some("Thinking..."));
        assert_eq!(parsed[2].tool_calls.len(), 1);
        assert_eq!(parsed[2].tool_calls[0].name, "get_weather");
        assert_eq!(parsed[3].tool_call_id.as_deref(), Some("call_1"));
    }
}
