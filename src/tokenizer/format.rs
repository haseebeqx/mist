//! Chat, tool-call, reasoning and Fill-In-The-Middle prompt formatting.

use super::types::*;
use super::TekkenTokenizer;

impl TekkenTokenizer {
    fn push_tok(ids: &mut Vec<u32>, emb_rows: &mut Vec<Option<usize>>, tok: u32) {
        ids.push(tok);
        emb_rows.push(None);
    }

    fn push_text(&self, ids: &mut Vec<u32>, emb_rows: &mut Vec<Option<usize>>, text: &str) {
        let toks = self.encode_ordinary(text);
        emb_rows.resize(emb_rows.len() + toks.len(), None);
        ids.extend_from_slice(&toks);
    }

    fn push_parts(
        &self,
        ids: &mut Vec<u32>,
        emb_rows: &mut Vec<Option<usize>>,
        parts: &[ContentPart],
    ) {
        for part in parts {
            match part {
                ContentPart::Text(s) => {
                    if !s.is_empty() {
                        self.push_text(ids, emb_rows, s);
                    }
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
    }

    /// Format a single-turn or multi-turn Mistral 5 Tekken v15 chat prompt supporting
    /// text, interleaved/multi-image, system prompts, reasoning effort, JSON schema,
    /// available tools, assistant tool calls, and tool results.
    pub fn format_chat_structured(
        &self,
        settings: &ModelSettings,
        system: Option<&str>,
        tools_json: Option<&str>,
        messages: &[ChatMessage],
    ) -> FormattedPrompt {
        let mut ids = Vec::new();
        let mut emb_rows = Vec::new();
        Self::push_tok(&mut ids, &mut emb_rows, TOK_BOS);

        if let Some(settings_json) = settings.to_json_string() {
            Self::push_tok(&mut ids, &mut emb_rows, TOK_MODEL_SETTINGS);
            self.push_text(&mut ids, &mut emb_rows, &settings_json);
            Self::push_tok(&mut ids, &mut emb_rows, TOK_END_MODEL_SETTINGS);
        }

        // Collect CLI system prompt plus any leading/embedded ChatRole::System messages.
        let mut sys_chunks: Vec<String> = Vec::new();
        if let Some(sys) = system {
            if !sys.is_empty() {
                sys_chunks.push(sys.to_string());
            }
        }
        for msg in messages {
            if msg.role == ChatRole::System {
                let txt: String = msg
                    .parts
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::Text(s) => Some(s.as_str()),
                        _ => None,
                    })
                    .collect();
                if !txt.is_empty() {
                    sys_chunks.push(txt);
                }
            }
        }
        if !sys_chunks.is_empty() {
            Self::push_tok(&mut ids, &mut emb_rows, TOK_SYS);
            self.push_text(&mut ids, &mut emb_rows, &sys_chunks.join("\n\n"));
            Self::push_tok(&mut ids, &mut emb_rows, TOK_END_SYS);
        }

        if let Some(tools) = tools_json {
            let trimmed = tools.trim();
            if !trimmed.is_empty() {
                Self::push_tok(&mut ids, &mut emb_rows, TOK_AVAILABLE_TOOLS);
                self.push_text(&mut ids, &mut emb_rows, trimmed);
                Self::push_tok(&mut ids, &mut emb_rows, TOK_END_AVAILABLE_TOOLS);
            }
        }

        for msg in messages {
            match msg.role {
                ChatRole::System => {}
                ChatRole::User => {
                    Self::push_tok(&mut ids, &mut emb_rows, TOK_INST);
                    self.push_parts(&mut ids, &mut emb_rows, &msg.parts);
                    Self::push_tok(&mut ids, &mut emb_rows, TOK_END_INST);
                }
                ChatRole::Assistant => {
                    if let Some(ref think) = msg.reasoning {
                        if !think.is_empty() {
                            Self::push_tok(&mut ids, &mut emb_rows, TOK_THINK);
                            self.push_text(&mut ids, &mut emb_rows, think);
                            Self::push_tok(&mut ids, &mut emb_rows, TOK_END_THINK);
                        }
                    }
                    self.push_parts(&mut ids, &mut emb_rows, &msg.parts);
                    for tc in &msg.tool_calls {
                        // Tekken v13/v15 native tool call format: [TOOL_CALLS]name[ARGS]{...}
                        Self::push_tok(&mut ids, &mut emb_rows, TOK_TOOL_CALLS);
                        self.push_text(&mut ids, &mut emb_rows, &tc.name);
                        Self::push_tok(&mut ids, &mut emb_rows, TOK_ARGS);
                        self.push_text(&mut ids, &mut emb_rows, &tc.arguments);
                    }
                    Self::push_tok(&mut ids, &mut emb_rows, TOK_EOS);
                }
                ChatRole::Tool => {
                    // Tekken v13/v15 native tool result format: [TOOL_RESULTS]content[/TOOL_RESULTS]
                    Self::push_tok(&mut ids, &mut emb_rows, TOK_TOOL_RESULTS);
                    self.push_parts(&mut ids, &mut emb_rows, &msg.parts);
                    Self::push_tok(&mut ids, &mut emb_rows, TOK_END_TOOL_RESULTS);
                }
            }
        }

        FormattedPrompt {
            token_ids: ids,
            img_emb_rows: emb_rows,
        }
    }

    /// Format a subsequent interactive user turn (`[INST] ... [/INST]`), supporting text + images.
    pub fn format_user_turn(&self, parts: &[ContentPart]) -> FormattedPrompt {
        let mut ids = Vec::new();
        let mut emb_rows = Vec::new();
        Self::push_tok(&mut ids, &mut emb_rows, TOK_INST);
        self.push_parts(&mut ids, &mut emb_rows, parts);
        Self::push_tok(&mut ids, &mut emb_rows, TOK_END_INST);
        FormattedPrompt {
            token_ids: ids,
            img_emb_rows: emb_rows,
        }
    }

    /// Format a Mistral Fill-In-The-Middle (FIM) request: `<s>[SUFFIX]{suffix}[PREFIX]{prefix}`.
    pub fn format_fim(&self, prefix: &str, suffix: &str) -> FormattedPrompt {
        let mut ids = Vec::new();
        let mut emb_rows = Vec::new();
        Self::push_tok(&mut ids, &mut emb_rows, TOK_BOS);
        Self::push_tok(&mut ids, &mut emb_rows, TOK_SUFFIX);
        if !suffix.is_empty() {
            self.push_text(&mut ids, &mut emb_rows, suffix);
        }
        Self::push_tok(&mut ids, &mut emb_rows, TOK_PREFIX);
        if !prefix.is_empty() {
            self.push_text(&mut ids, &mut emb_rows, prefix);
        }
        FormattedPrompt {
            token_ids: ids,
            img_emb_rows: emb_rows,
        }
    }

    /// Format a simple text-only Mistral 5 Tekken v15 chat prompt.
    #[allow(dead_code)]
    pub fn format_chat(
        &self,
        system: Option<&str>,
        reasoning_effort: ReasoningEffort,
        messages: &[ChatMessage],
    ) -> Vec<u32> {
        let settings = ModelSettings {
            reasoning_effort,
            json_schema: None,
        };
        self.format_chat_structured(&settings, system, None, messages)
            .token_ids
    }
}
