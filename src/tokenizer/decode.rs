//! Incremental UTF-8-safe streaming detokenizer.

use super::TekkenTokenizer;

pub struct TokenStreamDecoder {
    pub(super) buf: Vec<u8>,
    skip_control: bool,
}

impl TokenStreamDecoder {
    pub fn new(skip_control: bool) -> Self {
        Self {
            buf: Vec::new(),
            skip_control,
        }
    }

    pub fn push(&mut self, tok: &TekkenTokenizer, id: u32) -> String {
        if let Some(bytes) = tok.token_bytes(id) {
            self.buf.extend_from_slice(bytes);
            self.drain_valid_utf8()
        } else if let Some((s, is_control)) = tok.special_token_str(id) {
            let mut out = self.flush();
            if !self.skip_control || !is_control {
                out.push_str(s);
            }
            out
        } else {
            String::new()
        }
    }

    pub fn flush(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }

    pub(super) fn drain_valid_utf8(&mut self) -> String {
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.buf.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.buf[..valid_up_to]).unwrap();
                        out.push_str(valid);
                        self.buf.drain(..valid_up_to);
                        continue;
                    }
                    if let Some(invalid_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.buf.drain(..invalid_len);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }
}
