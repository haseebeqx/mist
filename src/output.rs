//! Structured streaming parser for Mistral 5 special tokens (`[THINK]`, `[TOOL_CALLS]`,
//! `[CALL_ID]`, `[ARGS]`) and stop sequences.

use serde::Serialize;

use crate::sampler::RawTokenLogprob;
use crate::tokenizer::{
    TekkenTokenizer, TokenStreamDecoder, TOK_ARGS, TOK_CALL_ID, TOK_END_THINK, TOK_THINK,
    TOK_TOOL_CALLS,
};

/// One candidate token and its log probability.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TopLogprobItem {
    pub token: String,
    pub logprob: f64,
    pub bytes: Option<Vec<u8>>,
}

/// Resolved logprob entry for one emitted token (OpenAI Chat / Responses / Completions).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TokenLogprob {
    pub token: String,
    pub logprob: f64,
    pub bytes: Option<Vec<u8>>,
    pub top_logprobs: Vec<TopLogprobItem>,
}

/// Resolve a `RawTokenLogprob` into UTF-8 token strings and raw byte arrays.
pub fn resolve_token_logprob(tokenizer: &TekkenTokenizer, raw: &RawTokenLogprob) -> TokenLogprob {
    let (token, bytes) = token_str_and_bytes(tokenizer, raw.token_id);
    let top_logprobs = raw
        .top_logprobs
        .iter()
        .map(|&(tid, lp)| {
            let (t, b) = token_str_and_bytes(tokenizer, tid);
            TopLogprobItem {
                token: t,
                logprob: lp as f64,
                bytes: b,
            }
        })
        .collect();
    TokenLogprob {
        token,
        logprob: raw.logprob as f64,
        bytes,
        top_logprobs,
    }
}

fn token_str_and_bytes(tokenizer: &TekkenTokenizer, id: u32) -> (String, Option<Vec<u8>>) {
    if let Some(b) = tokenizer.token_bytes(id) {
        (String::from_utf8_lossy(b).into_owned(), Some(b.to_vec()))
    } else if let Some((s, _is_control)) = tokenizer.special_token_str(id) {
        (s.to_string(), Some(s.as_bytes().to_vec()))
    } else {
        (String::new(), None)
    }
}

/// One parsed assistant tool call emitted by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Incremental structured output emitted during generation.
#[derive(Debug, Clone, PartialEq)]
pub enum OutputDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
    /// Content text paired with its resolved token logprob(s) (emitted only when `logprobs` is requested).
    ContentLogprobs {
        text: String,
        logprobs: Vec<TokenLogprob>,
    },
}

/// Aggregated completion result for non-streaming callers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParsedCompletion {
    pub content: String,
    pub reasoning_content: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub logprobs: Vec<TokenLogprob>,
}

impl ParsedCompletion {
    pub fn push(&mut self, delta: OutputDelta) {
        match delta {
            OutputDelta::Reasoning(s) => self.reasoning_content.push_str(&s),
            OutputDelta::Content(s) => self.content.push_str(&s),
            OutputDelta::ToolCall(tc) => self.tool_calls.push(tc),
            OutputDelta::ContentLogprobs { text, logprobs } => {
                self.content.push_str(&text);
                self.logprobs.extend(logprobs);
            }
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

/// Incremental token-to-structured-delta parser with UTF-8 buffering, logprobs alignment,
/// and stop-sequence matching.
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
    pending_logprobs: Vec<(usize, TokenLogprob)>,
    utf8_buffered_logprobs: Vec<TokenLogprob>,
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
            pending_logprobs: Vec::new(),
            utf8_buffered_logprobs: Vec::new(),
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
        self.push_token_with_logprob(tokenizer, tok, None)
    }

    /// Feed one generated token ID with its optional raw logprob and return any ready deltas.
    pub fn push_token_with_logprob(
        &mut self,
        tokenizer: &TekkenTokenizer,
        tok: u32,
        raw_logprob: Option<&RawTokenLogprob>,
    ) -> Vec<OutputDelta> {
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
                let resolved_lp = if self.mode == Mode::Content {
                    raw_logprob.map(|r| resolve_token_logprob(tokenizer, r))
                } else {
                    None
                };
                if let Some(lp) = resolved_lp {
                    self.utf8_buffered_logprobs.push(lp);
                }
                let piece = self.decoder.push(tokenizer, tok);
                if !piece.is_empty() {
                    let lps = if self.mode == Mode::Content {
                        std::mem::take(&mut self.utf8_buffered_logprobs)
                    } else {
                        Vec::new()
                    };
                    self.push_text_with_logprobs(&piece, lps, &mut out);
                }
            }
        }
        out
    }

    /// Feed raw text directly (useful for testing or post-decode flushing).
    #[cfg(test)]
    fn push_text(&mut self, piece: &str, out: &mut Vec<OutputDelta>) {
        self.push_text_with_logprobs(piece, Vec::new(), out);
    }

    fn push_text_with_logprobs(
        &mut self,
        piece: &str,
        logprobs: Vec<TokenLogprob>,
        out: &mut Vec<OutputDelta>,
    ) {
        match self.mode {
            Mode::Reasoning => {
                if !piece.is_empty() {
                    out.push(OutputDelta::Reasoning(piece.to_string()));
                }
            }
            Mode::Content => {
                self.push_content_with_stop_check(piece, logprobs, out);
            }
            Mode::ToolName => self.cur_tool_name.push_str(piece),
            Mode::ToolId => self.cur_tool_id.push_str(piece),
            Mode::ToolArgs => self.cur_tool_args.push_str(piece),
        }
    }

    fn flush_decoder_into(&mut self, out: &mut Vec<OutputDelta>) {
        let tail = self.decoder.flush();
        let lps = if self.mode == Mode::Content {
            std::mem::take(&mut self.utf8_buffered_logprobs)
        } else {
            self.utf8_buffered_logprobs.clear();
            Vec::new()
        };
        if !tail.is_empty() || !lps.is_empty() {
            self.push_text_with_logprobs(&tail, lps, out);
        }
    }

    fn emit_content_delta(text: String, logprobs: Vec<TokenLogprob>, out: &mut Vec<OutputDelta>) {
        if !logprobs.is_empty() {
            out.push(OutputDelta::ContentLogprobs { text, logprobs });
        } else if !text.is_empty() {
            out.push(OutputDelta::Content(text));
        }
    }

    fn push_content_with_stop_check(
        &mut self,
        piece: &str,
        logprobs: Vec<TokenLogprob>,
        out: &mut Vec<OutputDelta>,
    ) {
        if self.stop_sequences.is_empty() {
            Self::emit_content_delta(piece.to_string(), logprobs, out);
            return;
        }
        self.pending_content.push_str(piece);
        let new_end = self.pending_content.len();
        for lp in logprobs {
            self.pending_logprobs.push((new_end, lp));
        }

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
            let emitted_lps: Vec<TokenLogprob> = self
                .pending_logprobs
                .drain(..)
                .filter(|(end_b, _)| *end_b <= pos)
                .map(|(_, lp)| lp)
                .collect();
            if pos > 0 || !emitted_lps.is_empty() {
                let emit = self.pending_content[..pos].to_string();
                Self::emit_content_delta(emit, emitted_lps, out);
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
                let mut emitted_lps = Vec::new();
                let mut kept_lps = Vec::new();
                for (end_b, lp) in self.pending_logprobs.drain(..) {
                    if end_b <= split {
                        emitted_lps.push(lp);
                    } else {
                        kept_lps.push((end_b - split, lp));
                    }
                }
                self.pending_logprobs = kept_lps;
                Self::emit_content_delta(emit, emitted_lps, out);
            }
        }
    }

    fn flush_pending_content_all(&mut self, out: &mut Vec<OutputDelta>) {
        if !self.pending_content.is_empty() || !self.pending_logprobs.is_empty() {
            let rem = std::mem::take(&mut self.pending_content);
            let lps: Vec<TokenLogprob> =
                self.pending_logprobs.drain(..).map(|(_, lp)| lp).collect();
            Self::emit_content_delta(rem, lps, out);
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

    #[test]
    fn logprobs_pair_with_content_and_trim_on_stop_sequence() {
        let mut parser = TokenOutputParser::new(vec!["STOP".to_string()]);
        let mut comp = ParsedCompletion::default();
        let make_lp = |t: &str, lp: f64| TokenLogprob {
            token: t.to_string(),
            logprob: lp,
            bytes: Some(t.as_bytes().to_vec()),
            top_logprobs: vec![TopLogprobItem {
                token: t.to_string(),
                logprob: lp,
                bytes: Some(t.as_bytes().to_vec()),
            }],
        };

        for (piece, lp) in [("hi ", -0.1), ("there ", -0.2), ("ST", -0.3), ("OP!", -0.4)] {
            if parser.stop_hit() {
                break;
            }
            let mut d = Vec::new();
            parser.push_text_with_logprobs(piece, vec![make_lp(piece, lp)], &mut d);
            for delta in d {
                comp.push(delta);
            }
        }
        assert!(parser.stop_hit());
        assert_eq!(parser.stop_sequence(), Some("STOP"));
        for delta in parser.finish() {
            comp.push(delta);
        }
        assert_eq!(comp.content, "hi there ");
        assert_eq!(comp.logprobs.len(), 2);
        assert_eq!(comp.logprobs[0].token, "hi ");
        assert_eq!(comp.logprobs[1].token, "there ");
    }
}
