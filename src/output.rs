//! Structured streaming parser for Mistral 5 special tokens (`[THINK]`, `[TOOL_CALLS]`,
//! `[CALL_ID]`, `[ARGS]`) and stop sequences.

use serde::Serialize;

use crate::tokenizer::{
    TekkenTokenizer, TokenStreamDecoder, TOK_ARGS, TOK_CALL_ID, TOK_END_THINK, TOK_THINK,
    TOK_TOOL_CALLS,
};

/// One parsed assistant tool call emitted by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Incremental structured output emitted during generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OutputDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

/// Aggregated completion result for non-streaming callers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedCompletion {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

impl ParsedCompletion {
    pub fn push(&mut self, delta: OutputDelta) {
        match delta {
            OutputDelta::Reasoning(s) => self.reasoning_content.push_str(&s),
            OutputDelta::Content(s) => self.content.push_str(&s),
            OutputDelta::ToolCall(tc) => self.tool_calls.push(tc),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Content,
    Reasoning,
    ToolName,
    ToolId,
    ToolArgs,
}

/// Incremental token-to-structured-delta parser with UTF-8 buffering and stop-sequence matching.
pub struct TokenOutputParser {
    decoder: TokenStreamDecoder,
    mode: Mode,
    cur_tool_name: String,
    cur_tool_id: String,
    cur_tool_args: String,
    tool_count: usize,
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    pending_content: String,
    stop_hit: bool,
    matched_stop_sequence: Option<String>,
}

impl TokenOutputParser {
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let stop_sequences: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = stop_sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            decoder: TokenStreamDecoder::new(true),
            mode: Mode::Content,
            cur_tool_name: String::new(),
            cur_tool_id: String::new(),
            cur_tool_args: String::new(),
            tool_count: 0,
            stop_sequences,
            max_stop_len,
            pending_content: String::new(),
            stop_hit: false,
            matched_stop_sequence: None,
        }
    }

    pub fn stop_hit(&self) -> bool {
        self.stop_hit
    }

    pub fn stop_sequence(&self) -> Option<&str> {
        self.matched_stop_sequence.as_deref()
    }

    pub fn has_tool_calls(&self) -> bool {
        self.tool_count > 0 || matches!(self.mode, Mode::ToolName | Mode::ToolId | Mode::ToolArgs)
    }

    /// Feed one generated token ID and return any ready structured deltas.
    pub fn push_token(&mut self, tokenizer: &TekkenTokenizer, tok: u32) -> Vec<OutputDelta> {
        if self.stop_hit {
            return Vec::new();
        }
        let mut out = Vec::new();
        match tok {
            TOK_THINK => {
                self.flush_decoder_into(&mut out);
                self.mode = Mode::Reasoning;
            }
            TOK_END_THINK => {
                self.flush_decoder_into(&mut out);
                self.mode = Mode::Content;
            }
            TOK_TOOL_CALLS => {
                self.flush_decoder_into(&mut out);
                self.flush_pending_content_all(&mut out);
                self.finish_active_tool_call(&mut out);
                self.mode = Mode::ToolName;
            }
            TOK_CALL_ID => {
                self.flush_decoder_into(&mut out);
                if matches!(self.mode, Mode::ToolName | Mode::ToolArgs | Mode::ToolId) {
                    self.mode = Mode::ToolId;
                }
            }
            TOK_ARGS => {
                self.flush_decoder_into(&mut out);
                if matches!(self.mode, Mode::ToolName | Mode::ToolId) {
                    self.mode = Mode::ToolArgs;
                }
            }
            _ => {
                let piece = self.decoder.push(tokenizer, tok);
                if !piece.is_empty() {
                    self.push_text(&piece, &mut out);
                }
            }
        }
        out
    }

    /// Feed raw text directly (useful for testing or post-decode flushing).
    fn push_text(&mut self, piece: &str, out: &mut Vec<OutputDelta>) {
        match self.mode {
            Mode::Reasoning => {
                if !piece.is_empty() {
                    out.push(OutputDelta::Reasoning(piece.to_string()));
                }
            }
            Mode::Content => {
                self.push_content_with_stop_check(piece, out);
            }
            Mode::ToolName => self.cur_tool_name.push_str(piece),
            Mode::ToolId => self.cur_tool_id.push_str(piece),
            Mode::ToolArgs => self.cur_tool_args.push_str(piece),
        }
    }

    fn flush_decoder_into(&mut self, out: &mut Vec<OutputDelta>) {
        let tail = self.decoder.flush();
        if !tail.is_empty() {
            self.push_text(&tail, out);
        }
    }

    fn push_content_with_stop_check(&mut self, piece: &str, out: &mut Vec<OutputDelta>) {
        if self.stop_sequences.is_empty() {
            if !piece.is_empty() {
                out.push(OutputDelta::Content(piece.to_string()));
            }
            return;
        }
        self.pending_content.push_str(piece);

        // Find the earliest occurrence of any stop sequence in `pending_content`.
        let mut earliest: Option<(usize, &str)> = None;
        for stop in &self.stop_sequences {
            if let Some(pos) = self.pending_content.find(stop.as_str()) {
                let replace = match earliest {
                    Some((cur, _)) => pos < cur,
                    None => true,
                };
                if replace {
                    earliest = Some((pos, stop.as_str()));
                }
            }
        }
        if let Some((pos, matched)) = earliest {
            if pos > 0 {
                let emit = self.pending_content[..pos].to_string();
                out.push(OutputDelta::Content(emit));
            }
            self.matched_stop_sequence = Some(matched.to_string());
            self.pending_content.clear();
            self.stop_hit = true;
            return;
        }

        // Hold back at most `max_stop_len - 1` trailing bytes (on a UTF-8 char boundary) so a stop
        // sequence split across tokens is never leaked before matching.
        let keep = self.max_stop_len.saturating_sub(1);
        if self.pending_content.len() > keep {
            let mut split = self.pending_content.len() - keep;
            while split > 0 && !self.pending_content.is_char_boundary(split) {
                split -= 1;
            }
            if split > 0 {
                let emit = self.pending_content[..split].to_string();
                self.pending_content.drain(..split);
                out.push(OutputDelta::Content(emit));
            }
        }
    }

    fn flush_pending_content_all(&mut self, out: &mut Vec<OutputDelta>) {
        if !self.pending_content.is_empty() {
            let rem = std::mem::take(&mut self.pending_content);
            out.push(OutputDelta::Content(rem));
        }
    }

    fn finish_active_tool_call(&mut self, out: &mut Vec<OutputDelta>) {
        if !matches!(self.mode, Mode::ToolName | Mode::ToolId | Mode::ToolArgs) {
            return;
        }
        let name = std::mem::take(&mut self.cur_tool_name).trim().to_string();
        let raw_id = std::mem::take(&mut self.cur_tool_id).trim().to_string();
        let args = std::mem::take(&mut self.cur_tool_args).trim().to_string();
        if !name.is_empty() {
            let index = self.tool_count;
            self.tool_count += 1;
            let id = if raw_id.is_empty() {
                format!("call_{index}")
            } else {
                raw_id
            };
            let arguments = if args.is_empty() {
                "{}".to_string()
            } else {
                args
            };
            out.push(OutputDelta::ToolCall(ParsedToolCall {
                index,
                id,
                name,
                arguments,
            }));
        }
    }

    /// Flush all buffered UTF-8 bytes, trailing content, and any in-progress tool call.
    pub fn finish(&mut self) -> Vec<OutputDelta> {
        let mut out = Vec::new();
        if !self.stop_hit {
            self.flush_decoder_into(&mut out);
        }
        if !self.stop_hit {
            self.flush_pending_content_all(&mut out);
        }
        self.finish_active_tool_call(&mut out);
        self.mode = Mode::Content;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_thinking_content_and_multiple_tool_calls() {
        let mut parser = TokenOutputParser::new(vec![]);
        let mut comp = ParsedCompletion::default();

        // Simulate [THINK]step 1[/THINK]Here you go.[TOOL_CALLS]get_weather[CALL_ID]abc123[ARGS]{"city":"Paris"}[TOOL_CALLS]get_time[ARGS]{"tz":"UTC"}
        parser.mode = Mode::Reasoning;
        let mut d = Vec::new();
        parser.push_text("step 1", &mut d);
        parser.mode = Mode::Content;
        parser.push_text("Here you go.", &mut d);
        parser.mode = Mode::ToolName;
        parser.push_text("get_weather", &mut d);
        parser.mode = Mode::ToolId;
        parser.push_text("abc123", &mut d);
        parser.mode = Mode::ToolArgs;
        parser.push_text(r#"{"city":"Paris"}"#, &mut d);
        parser.finish_active_tool_call(&mut d);
        parser.mode = Mode::ToolName;
        parser.push_text("get_time", &mut d);
        parser.mode = Mode::ToolArgs;
        parser.push_text(r#"{"tz":"UTC"}"#, &mut d);
        d.extend(parser.finish());

        for delta in d {
            comp.push(delta);
        }
        assert_eq!(comp.reasoning_content, "step 1");
        assert_eq!(comp.content, "Here you go.");
        assert_eq!(comp.tool_calls.len(), 2);
        assert_eq!(comp.tool_calls[0].id, "abc123");
        assert_eq!(comp.tool_calls[0].name, "get_weather");
        assert_eq!(comp.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
        assert_eq!(comp.tool_calls[1].id, "call_1");
        assert_eq!(comp.tool_calls[1].name, "get_time");
        assert_eq!(comp.tool_calls[1].arguments, r#"{"tz":"UTC"}"#);
    }

    #[test]
    fn stop_sequence_triggers_across_token_boundaries_without_leaking() {
        let mut parser = TokenOutputParser::new(vec!["END!".to_string()]);
        let mut emitted = String::new();
        let pieces = ["Hello ", "wor", "ld EN", "D! trailing"];
        for p in pieces {
            if parser.stop_hit() {
                break;
            }
            let mut d = Vec::new();
            parser.push_text(p, &mut d);
            for delta in d {
                if let OutputDelta::Content(s) = delta {
                    emitted.push_str(&s);
                }
            }
        }
        assert!(parser.stop_hit());
        assert_eq!(parser.stop_sequence(), Some("END!"));
        for delta in parser.finish() {
            if let OutputDelta::Content(s) = delta {
                emitted.push_str(&s);
            }
        }
        assert_eq!(emitted, "Hello world ");
    }
}
