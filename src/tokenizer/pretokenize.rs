//! Tekken v15 byte-level pre-tokenizer (Exp 29: parallel segmented mixed-UTF8 + ASCII fast path).

use rayon::prelude::*;

#[inline]
fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}

#[inline]
fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// Zero-alloc byte-level ASCII fast-path Tekken v15 pre-tokenizer with Exp 29 parallel segmented
/// mixed-UTF8 support (`>= 64 KiB` split at provably exact `\n` + ASCII-alnum boundaries).
pub fn pretokenize_tekken_v15(text: &str) -> Vec<&str> {
    const SEG_TARGET: usize = 64 * 1024;
    if text.len() >= SEG_TARGET {
        let b = text.as_bytes();
        let n = b.len();
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n / SEG_TARGET + 2);
        let mut seg_start = 0usize;
        while seg_start + SEG_TARGET < n {
            let mut split = None;
            let search_end = (seg_start + SEG_TARGET * 2).min(n.saturating_sub(1));
            for i in (seg_start + SEG_TARGET)..search_end {
                if b[i] == b'\n' && b[i + 1].is_ascii_alphanumeric() {
                    split = Some(i + 1);
                    break;
                }
            }
            match split {
                Some(cut) => {
                    ranges.push((seg_start, cut));
                    seg_start = cut;
                }
                None => break,
            }
        }
        if !ranges.is_empty() {
            ranges.push((seg_start, n));
            let seg_chunks: Vec<Vec<&str>> = ranges
                .par_iter()
                .map(|&(s, e)| {
                    let sub = &text[s..e];
                    if sub.is_ascii() {
                        pretokenize_ascii(sub)
                    } else {
                        pretokenize_unicode(sub)
                    }
                })
                .collect();
            let total: usize = seg_chunks.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total);
            for v in seg_chunks {
                out.extend(v);
            }
            return out;
        }
    }
    if text.is_ascii() {
        return pretokenize_ascii(text);
    }
    pretokenize_unicode(text)
}

pub(super) fn pretokenize_ascii(text: &str) -> Vec<&str> {
    let b = text.as_bytes();
    let n = b.len();
    let mut chunks = Vec::with_capacity(n / 4 + 8);
    let mut i = 0usize;

    #[inline]
    fn is_ws(c: u8) -> bool {
        matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
    }

    while i < n {
        let start = i;
        let c0 = b[i];
        let has_opt_prefix =
            c0 != b'\r' && c0 != b'\n' && !c0.is_ascii_alphabetic() && !c0.is_ascii_digit();
        let letter_start = if has_opt_prefix && i + 1 < n && b[i + 1].is_ascii_alphabetic() {
            i + 1
        } else if c0.is_ascii_alphabetic() {
            i
        } else {
            usize::MAX
        };
        if letter_start != usize::MAX {
            let mut k = letter_start;
            while k < n && b[k].is_ascii_uppercase() {
                k += 1;
            }
            let after_upper = k;
            while k < n && b[k].is_ascii_lowercase() {
                k += 1;
            }
            if k > after_upper || after_upper > letter_start {
                i = k;
                chunks.push(&text[start..i]);
                continue;
            }
        }
        if c0.is_ascii_digit() {
            let mut end_num = i + 1;
            while end_num < n && b[end_num].is_ascii_digit() {
                end_num += 1;
            }
            let total = end_num - i;
            let take = match total % 3 {
                0 => 3,
                r => r,
            };
            i += take;
            chunks.push(&text[start..i]);
            continue;
        }
        let punct_start = if c0 == b' '
            && i + 1 < n
            && !is_ws(b[i + 1])
            && !b[i + 1].is_ascii_alphabetic()
            && !b[i + 1].is_ascii_digit()
        {
            Some(i + 1)
        } else if !is_ws(c0) && !c0.is_ascii_alphabetic() && !c0.is_ascii_digit() {
            Some(i)
        } else {
            None
        };
        if let Some(ps) = punct_start {
            let mut j = ps + 1;
            while j < n && !is_ws(b[j]) && !b[j].is_ascii_alphabetic() && !b[j].is_ascii_digit() {
                j += 1;
            }
            while j < n && matches!(b[j], b'\r' | b'\n' | b'/') {
                j += 1;
            }
            i = j;
            chunks.push(&text[start..i]);
            continue;
        }
        if is_ws(c0) {
            let mut ws_end = i;
            let mut last_nl = None;
            while ws_end < n && is_ws(b[ws_end]) {
                if matches!(b[ws_end], b'\r' | b'\n') {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            if let Some(nl_idx) = last_nl {
                i = nl_idx + 1;
            } else if ws_end < n && ws_end - i > 1 {
                i = ws_end - 1;
            } else {
                i = ws_end;
            }
            chunks.push(&text[start..i]);
            continue;
        }
        i += 1;
        chunks.push(&text[start..i]);
    }
    chunks
}

pub(super) fn pretokenize_unicode(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;

    let byte_at = |idx: usize| -> usize {
        if idx < n {
            chars[idx].0
        } else {
            text.len()
        }
    };

    while i < n {
        let start = i;
        let c0 = chars[i].1;
        let has_opt_prefix = c0 != '\r' && c0 != '\n' && !is_letter(c0) && !is_number(c0);
        let letter_start = if has_opt_prefix && i + 1 < n && is_letter(chars[i + 1].1) {
            i + 1
        } else if is_letter(c0) {
            i
        } else {
            usize::MAX
        };

        if letter_start != usize::MAX {
            let mut j = letter_start;
            let mut k = j;
            while k < n && is_letter(chars[k].1) && !chars[k].1.is_lowercase() {
                k += 1;
            }
            let after_upper = k;
            while k < n && is_letter(chars[k].1) && !chars[k].1.is_uppercase() {
                k += 1;
            }
            if k > after_upper {
                i = k;
                chunks.push(&text[byte_at(start)..byte_at(i)]);
                continue;
            }
            if after_upper > j && !chars[after_upper - 1].1.is_uppercase() {
                i = after_upper;
                chunks.push(&text[byte_at(start)..byte_at(i)]);
                continue;
            }
            if after_upper > j {
                j = after_upper;
                while j < n && is_letter(chars[j].1) && !chars[j].1.is_uppercase() {
                    j += 1;
                }
                i = j;
                chunks.push(&text[byte_at(start)..byte_at(i)]);
                continue;
            }
        }

        if is_number(c0) {
            let mut end_num = i;
            while end_num < n && is_number(chars[end_num].1) {
                end_num += 1;
            }
            let total = end_num - i;
            let take = match total % 3 {
                0 => 3,
                r => r,
            };
            i += take;
            chunks.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        let punct_start = if c0 == ' '
            && i + 1 < n
            && !chars[i + 1].1.is_whitespace()
            && !is_letter(chars[i + 1].1)
            && !is_number(chars[i + 1].1)
        {
            Some(i + 1)
        } else if !c0.is_whitespace() && !is_letter(c0) && !is_number(c0) {
            Some(i)
        } else {
            None
        };
        if let Some(ps) = punct_start {
            let mut j = ps;
            while j < n
                && !chars[j].1.is_whitespace()
                && !is_letter(chars[j].1)
                && !is_number(chars[j].1)
            {
                j += 1;
            }
            while j < n && matches!(chars[j].1, '\r' | '\n' | '/') {
                j += 1;
            }
            i = j;
            chunks.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        if c0.is_whitespace() {
            let mut ws_end = i;
            let mut last_nl = None;
            while ws_end < n && chars[ws_end].1.is_whitespace() {
                if matches!(chars[ws_end].1, '\r' | '\n') {
                    last_nl = Some(ws_end);
                }
                ws_end += 1;
            }
            if let Some(nl_idx) = last_nl {
                i = nl_idx + 1;
            } else if ws_end < n && ws_end - i > 1 {
                i = ws_end - 1;
            } else {
                i = ws_end;
            }
            chunks.push(&text[byte_at(start)..byte_at(i)]);
            continue;
        }

        i += 1;
        chunks.push(&text[byte_at(start)..byte_at(i)]);
    }

    chunks
}
