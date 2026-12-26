//! Tokenizer data types, special-token IDs and chat message structures.

/// Special token IDs in Mistral Tekken v15 (`tekken.json`).
#[allow(dead_code)]
pub const TOK_UNK: u32 = 0;
pub const TOK_BOS: u32 = 1;
pub const TOK_EOS: u32 = 2;
pub const TOK_INST: u32 = 3;
pub const TOK_END_INST: u32 = 4;
pub const TOK_AVAILABLE_TOOLS: u32 = 5;
pub const TOK_END_AVAILABLE_TOOLS: u32 = 6;
pub const TOK_TOOL_RESULTS: u32 = 7;
pub const TOK_END_TOOL_RESULTS: u32 = 8;
pub const TOK_TOOL_CALLS: u32 = 9;
#[allow(dead_code)]
pub const TOK_IMG: u32 = 10;
#[allow(dead_code)]
pub const TOK_PAD: u32 = 11;
#[allow(dead_code)]
pub const TOK_IMG_BREAK: u32 = 12;
#[allow(dead_code)]
pub const TOK_IMG_END: u32 = 13;
pub const TOK_PREFIX: u32 = 14;
#[allow(dead_code)]
pub const TOK_MIDDLE: u32 = 15;
pub const TOK_SUFFIX: u32 = 16;
pub const TOK_SYS: u32 = 17;
pub const TOK_END_SYS: u32 = 18;
#[allow(dead_code)]
pub const TOK_TOOL_CONTENT: u32 = 19;
pub const TOK_ARGS: u32 = 32;
pub const TOK_CALL_ID: u32 = 33;
pub const TOK_THINK: u32 = 34;
pub const TOK_END_THINK: u32 = 35;
pub const TOK_MODEL_SETTINGS: u32 = 36;
pub const TOK_END_MODEL_SETTINGS: u32 = 37;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningEffort {
    Low,
    High,
    Max,
    None,
}

impl ReasoningEffort {
    pub fn as_str(&self) -> Option<&'static str> {
        match self {
            Self::Low => Some("low"),
            Self::High => Some("high"),
            Self::Max => Some("max"),
            Self::None => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelSettings {
    pub reasoning_effort: ReasoningEffort,
    pub json_schema: Option<serde_json::Value>,
}

impl ModelSettings {
    pub fn to_json_string(&self) -> Option<String> {
        let mut parts: Vec<String> = Vec::new();
        if let Some(ref schema) = self.json_schema {
            if let Ok(s) = serde_json::to_string(schema) {
                parts.push(format!(r#""json_schema": {s}"#));
            }
        }
        if let Some(effort) = self.reasoning_effort.as_str() {
            parts.push(format!(r#""reasoning_effort": "{effort}""#));
        }
        if parts.is_empty() {
            None
        } else {
            Some(format!("{{{}}}", parts.join(", ")))
        }
    }
}

/// One multimodal content part inside a chat or tool message.
#[derive(Debug, Clone)]
pub enum ContentPart {
    Text(String),
    /// Placeholder sequence for an encoded image (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`)
    /// plus the starting row index in the flattened image embedding table.
    Image {
        token_ids: Vec<u32>,
        emb_start_row: usize,
        image_token_id: u32,
    },
}

/// One assistant tool invocation (`[TOOL_CALLS]name[ARGS]{...}`).
#[derive(Debug, Clone)]
pub struct ToolCall {
    #[allow(dead_code)]
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: ChatRole,
    pub parts: Vec<ContentPart>,
    pub reasoning: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    #[allow(dead_code)]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    #[allow(dead_code)]
    pub fn user_text(content: impl Into<String>) -> Self {
        Self {
            role: ChatRole::User,
            parts: vec![ContentPart::Text(content.into())],
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    pub fn user_parts(parts: Vec<ContentPart>) -> Self {
        Self {
            role: ChatRole::User,
            parts,
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Tokenized prompt + optional per-position image embedding row index.
#[derive(Debug, Clone)]
pub struct FormattedPrompt {
    pub token_ids: Vec<u32>,
    /// Same length as `token_ids`. `Some(row)` at every `image_token_id` position.
    pub img_emb_rows: Vec<Option<usize>>,
}

impl FormattedPrompt {
    pub fn text_only(token_ids: Vec<u32>) -> Self {
        let len = token_ids.len();
        Self {
            token_ids,
            img_emb_rows: vec![None; len],
        }
    }

    pub fn has_images(&self) -> bool {
        self.img_emb_rows.iter().any(|r| r.is_some())
    }
}
