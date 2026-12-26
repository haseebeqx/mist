//! Tokenizer unit tests.

use super::pretokenize::{pretokenize_ascii, pretokenize_unicode};
use super::*;

#[test]
fn pretokenize_numbers_right_aligned() {
    assert_eq!(pretokenize_tekken_v15("1234567"), vec!["1", "234", "567"]);
    assert_eq!(pretokenize_tekken_v15("12345"), vec!["12", "345"]);
    assert_eq!(pretokenize_tekken_v15("123"), vec!["123"]);
    assert_eq!(pretokenize_tekken_v15("42"), vec!["42"]);
}

#[test]
fn pretokenize_words_and_whitespace() {
    assert_eq!(
        pretokenize_tekken_v15("Hello, world!  \n  fooBar 2026"),
        vec!["Hello", ",", " world", "!", "  \n", " ", " foo", "Bar", " ", "2", "026"]
    );
}

#[test]
fn pretokenize_ascii_matches_unicode() {
    let s = "Hello, world!  \n  fooBar 2026 1234567 a   b {\"k\": [1, 2, 3]}";
    assert_eq!(pretokenize_ascii(s), pretokenize_unicode(s));
}

#[test]
fn pretokenize_parallel_segmented_matches_unicode_exactly() {
    let mut big = String::with_capacity(280_000);
    for i in 0..4000 {
        if i % 97 == 0 {
            big.push_str("Café résumé 東京 🚀 1234567\nalphaBeta line ");
        } else {
            big.push_str("Hello, world!  fooBar 2026 987654 {\"k\": [1, 2, 3]}\nitem");
        }
        big.push_str(&i.to_string());
        big.push('\n');
    }
    assert!(big.len() > 192 * 1024);
    assert_eq!(pretokenize_tekken_v15(&big), pretokenize_unicode(&big));
}

#[test]
fn utf8_stream_decoder_handles_split_multibyte() {
    let mut dec = TokenStreamDecoder::new(true);
    dec.buf.extend_from_slice(&[0xF0, 0x9F]);
    assert_eq!(dec.drain_valid_utf8(), "");
    dec.buf.extend_from_slice(&[0x98, 0x80]);
    assert_eq!(dec.drain_valid_utf8(), "😀");
}

fn minimal_test_tokenizer() -> TekkenTokenizer {
    let mut encoder: FxMap<Vec<u8>, u32> = HashMap::default();
    let mut decoder = Vec::with_capacity(256);
    for b in 0u8..=255 {
        encoder.insert(vec![b], b as u32);
        decoder.push(vec![b]);
    }
    let special_by_id = vec![(String::new(), true); 1000];
    TekkenTokenizer {
        num_special_tokens: 1000,
        vocab_size: 1256,
        encoder,
        decoder,
        special_by_id,
        special_by_str: HashMap::default(),
        chunk_memo: RwLock::new(HashMap::default()),
    }
}

#[test]
fn model_settings_json_formatting() {
    let s1 = ModelSettings {
        reasoning_effort: ReasoningEffort::Low,
        json_schema: None,
    };
    assert_eq!(
        s1.to_json_string().as_deref(),
        Some(r#"{"reasoning_effort": "low"}"#)
    );

    let s2 = ModelSettings {
        reasoning_effort: ReasoningEffort::High,
        json_schema: Some(serde_json::json!({"type": "object"})),
    };
    assert_eq!(
        s2.to_json_string().as_deref(),
        Some(r#"{"json_schema": {"type":"object"}, "reasoning_effort": "high"}"#)
    );

    let s3 = ModelSettings {
        reasoning_effort: ReasoningEffort::None,
        json_schema: None,
    };
    assert_eq!(s3.to_json_string(), None);
}

#[test]
fn structured_multimodal_tool_and_fim_formatting() {
    let tok = minimal_test_tokenizer();
    let settings = ModelSettings {
        reasoning_effort: ReasoningEffort::Low,
        json_schema: Some(serde_json::json!({"type":"object"})),
    };
    let msgs = vec![
        ChatMessage::user_parts(vec![
            ContentPart::Text("A".into()),
            ContentPart::Image {
                token_ids: vec![
                    TOK_IMG,
                    TOK_IMG,
                    TOK_IMG_BREAK,
                    TOK_IMG,
                    TOK_IMG,
                    TOK_IMG_END,
                ],
                emb_start_row: 0,
                image_token_id: TOK_IMG,
            },
            ContentPart::Text("B".into()),
        ]),
        ChatMessage {
            role: ChatRole::Assistant,
            parts: vec![],
            reasoning: Some("ok".into()),
            tool_calls: vec![ToolCall {
                id: Some("c1".into()),
                name: "fn".into(),
                arguments: "{}".into(),
            }],
            tool_call_id: None,
        },
        ChatMessage {
            role: ChatRole::Tool,
            parts: vec![ContentPart::Text("42".into())],
            reasoning: None,
            tool_calls: vec![],
            tool_call_id: Some("c1".into()),
        },
    ];

    let fp = tok.format_chat_structured(&settings, Some("sys"), Some("[]"), &msgs);
    assert_eq!(fp.token_ids.len(), fp.img_emb_rows.len());
    assert_eq!(fp.token_ids[0], TOK_BOS);
    assert!(fp.token_ids.contains(&TOK_MODEL_SETTINGS));
    assert!(fp.token_ids.contains(&TOK_SYS));
    assert!(fp.token_ids.contains(&TOK_AVAILABLE_TOOLS));
    assert!(fp.token_ids.contains(&TOK_INST));
    assert!(fp.token_ids.contains(&TOK_THINK));
    assert!(fp.token_ids.contains(&TOK_TOOL_CALLS));
    assert!(fp.token_ids.contains(&TOK_ARGS));
    assert!(fp.token_ids.contains(&TOK_TOOL_RESULTS));
    assert!(fp.token_ids.contains(&TOK_END_TOOL_RESULTS));

    // Verify exact 1-to-1 embedding row mapping for the 4 [IMG] tokens (and None for IMG_BREAK / IMG_END)
    let img_rows: Vec<usize> = fp.img_emb_rows.iter().filter_map(|&r| r).collect();
    assert_eq!(img_rows, vec![0, 1, 2, 3]);
    for (&id, &row) in fp.token_ids.iter().zip(fp.img_emb_rows.iter()) {
        assert_eq!(id == TOK_IMG, row.is_some());
    }

    // FIM format: <s>[SUFFIX]{suffix}[PREFIX]{prefix}
    let fim = tok.format_fim("pre", "suf");
    assert_eq!(fim.token_ids[0], TOK_BOS);
    assert_eq!(fim.token_ids[1], TOK_SUFFIX);
    assert!(fim.token_ids.contains(&TOK_PREFIX));
    assert!(!fim.has_images());
}
