//! SFT JSONL dataset loader, Tekken v15 chat/completion/text tokenization,
//! assistant-only loss masking, and `doc_id`-aware greedy first-fit sequence packing.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use rand::seq::SliceRandom;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::tokenizer::{
    TekkenTokenizer, TOK_ARGS, TOK_BOS, TOK_END_INST, TOK_END_SYS, TOK_END_THINK,
    TOK_END_TOOL_RESULTS, TOK_EOS, TOK_INST, TOK_SYS, TOK_THINK, TOK_TOOL_CALLS, TOK_TOOL_RESULTS,
};

/// Sentinel target ID excluded from cross-entropy loss.
pub const IGNORE_INDEX: i32 = -100;

/// One tokenized training example before packing.
#[derive(Debug, Clone)]
pub struct TokenizedExample {
    /// Input token IDs `[0..len]`.
    pub input_ids: Vec<u32>,
    /// Next-token prediction targets `[0..len]` (`IGNORE_INDEX` for masked prompt tokens & end-of-doc).
    pub targets: Vec<i32>,
}

/// One packed (or single-example) microbatch ready for `forward_train` / `backward_train`.
#[derive(Debug, Clone)]
pub struct PackedBatch {
    pub input_ids: Vec<u32>,
    pub targets: Vec<i32>,
    pub doc_ids: Vec<u32>,
    pub num_docs: usize,
    pub valid_tokens: usize,
}

/// Summary statistics from loading a JSONL dataset.
#[derive(Debug, Clone, Default)]
pub struct DatasetStats {
    pub num_examples: usize,
    pub num_truncated: usize,
    pub num_dropped_truncated: usize,
    pub num_skipped_empty: usize,
    pub total_tokens: usize,
    pub trainable_tokens: usize,
}

fn push_span(ids: &mut Vec<u32>, loss_mask: &mut Vec<bool>, toks: &[u32], trainable: bool) {
    ids.extend_from_slice(toks);
    loss_mask.resize(loss_mask.len() + toks.len(), trainable);
}

fn finalize_example(
    mut ids: Vec<u32>,
    mut loss_mask: Vec<bool>,
    max_seq_len: usize,
    was_truncated: &mut bool,
) -> Option<TokenizedExample> {
    if ids.len() < 2 {
        return None;
    }
    if ids.len() > max_seq_len {
        ids.truncate(max_seq_len);
        loss_mask.truncate(max_seq_len);
        *was_truncated = true;
    }
    let n = ids.len();
    // Standard causal next-token shift: position `i` predicts `ids[i + 1]` if `loss_mask[i + 1]`.
    let mut targets = vec![IGNORE_INDEX; n];
    let mut any_valid = false;
    for i in 0..n - 1 {
        if loss_mask[i + 1] {
            targets[i] = ids[i + 1] as i32;
            any_valid = true;
        }
    }
    if !any_valid {
        return None;
    }
    Some(TokenizedExample {
        input_ids: ids,
        targets,
    })
}

fn extract_content_text(val: Option<&serde_json::Value>) -> String {
    let Some(v) = val else {
        return String::new();
    };
    match v {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Array(arr) => {
            let mut out = String::new();
            for item in arr {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

/// Tokenize a single JSONL object into `(input_ids, targets)` supporting:
/// - `{"messages": [...]}` (OpenAI / Mistral chat format, assistant-only loss by default)
/// - `{"prompt": "...", "completion": "..."}` or `{"instruction": "...", "input": "...", "output": "..."}`
/// - `{"text": "..."}` (raw causal LM)
pub fn tokenize_jsonl_record(
    tok: &TekkenTokenizer,
    obj: &serde_json::Map<String, serde_json::Value>,
    max_seq_len: usize,
    train_on_inputs: bool,
    was_truncated: &mut bool,
) -> Result<Option<TokenizedExample>> {
    let mut ids = Vec::new();
    let mut loss_mask = Vec::new();

    if let Some(messages_val) = obj.get("messages") {
        let arr = messages_val
            .as_array()
            .context("`messages` field must be a JSON array")?;
        push_span(&mut ids, &mut loss_mask, &[TOK_BOS], false);

        // Collect leading/embedded system prompts just like `TekkenTokenizer::format_chat_structured`.
        let mut sys_chunks = Vec::new();
        for item in arr {
            let role = item.get("role").and_then(|v| v.as_str()).unwrap_or("");
            if role == "system" || role == "developer" {
                let txt = extract_content_text(item.get("content"));
                if !txt.is_empty() {
                    sys_chunks.push(txt);
                }
            }
        }
        if !sys_chunks.is_empty() {
            let sys_text = sys_chunks.join("\n\n");
            push_span(&mut ids, &mut loss_mask, &[TOK_SYS], train_on_inputs);
            push_span(
                &mut ids,
                &mut loss_mask,
                &tok.encode_ordinary(&sys_text),
                train_on_inputs,
            );
            push_span(&mut ids, &mut loss_mask, &[TOK_END_SYS], train_on_inputs);
        }

        for item in arr {
            let role = item
                .get("role")
                .and_then(|v| v.as_str())
                .context("chat message missing string 'role'")?;
            let content = extract_content_text(item.get("content"));
            match role {
                "system" | "developer" => {}
                "user" => {
                    push_span(&mut ids, &mut loss_mask, &[TOK_INST], train_on_inputs);
                    if !content.is_empty() {
                        push_span(
                            &mut ids,
                            &mut loss_mask,
                            &tok.encode_ordinary(&content),
                            train_on_inputs,
                        );
                    }
                    push_span(&mut ids, &mut loss_mask, &[TOK_END_INST], train_on_inputs);
                }
                "assistant" => {
                    if let Some(think) = item
                        .get("reasoning_content")
                        .or_else(|| item.get("reasoning"))
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                    {
                        push_span(&mut ids, &mut loss_mask, &[TOK_THINK], true);
                        push_span(&mut ids, &mut loss_mask, &tok.encode_ordinary(think), true);
                        push_span(&mut ids, &mut loss_mask, &[TOK_END_THINK], true);
                    }
                    if !content.is_empty() {
                        push_span(
                            &mut ids,
                            &mut loss_mask,
                            &tok.encode_ordinary(&content),
                            true,
                        );
                    }
                    if let Some(tcs) = item.get("tool_calls").and_then(|v| v.as_array()) {
                        for tc in tcs {
                            let fname = tc
                                .get("function")
                                .and_then(|f| f.get("name"))
                                .and_then(|s| s.as_str())
                                .or_else(|| tc.get("name").and_then(|s| s.as_str()))
                                .unwrap_or("");
                            let fargs = tc
                                .get("function")
                                .and_then(|f| f.get("arguments"))
                                .or_else(|| tc.get("arguments"));
                            let args_str = match fargs {
                                Some(serde_json::Value::String(s)) => s.clone(),
                                Some(v) => v.to_string(),
                                None => "{}".to_string(),
                            };
                            push_span(&mut ids, &mut loss_mask, &[TOK_TOOL_CALLS], true);
                            push_span(&mut ids, &mut loss_mask, &tok.encode_ordinary(fname), true);
                            push_span(&mut ids, &mut loss_mask, &[TOK_ARGS], true);
                            push_span(
                                &mut ids,
                                &mut loss_mask,
                                &tok.encode_ordinary(&args_str),
                                true,
                            );
                        }
                    }
                    push_span(&mut ids, &mut loss_mask, &[TOK_EOS], true);
                }
                "tool" | "tool_results" => {
                    push_span(
                        &mut ids,
                        &mut loss_mask,
                        &[TOK_TOOL_RESULTS],
                        train_on_inputs,
                    );
                    if !content.is_empty() {
                        push_span(
                            &mut ids,
                            &mut loss_mask,
                            &tok.encode_ordinary(&content),
                            train_on_inputs,
                        );
                    }
                    push_span(
                        &mut ids,
                        &mut loss_mask,
                        &[TOK_END_TOOL_RESULTS],
                        train_on_inputs,
                    );
                }
                other => bail!("unsupported message role '{other}' in dataset"),
            }
        }
        return Ok(finalize_example(ids, loss_mask, max_seq_len, was_truncated));
    }

    if let (Some(prompt), Some(completion)) = (
        obj.get("prompt").and_then(|v| v.as_str()),
        obj.get("completion").and_then(|v| v.as_str()),
    ) {
        push_span(&mut ids, &mut loss_mask, &[TOK_BOS], false);
        push_span(&mut ids, &mut loss_mask, &[TOK_INST], train_on_inputs);
        push_span(
            &mut ids,
            &mut loss_mask,
            &tok.encode_ordinary(prompt),
            train_on_inputs,
        );
        push_span(&mut ids, &mut loss_mask, &[TOK_END_INST], train_on_inputs);
        push_span(
            &mut ids,
            &mut loss_mask,
            &tok.encode_ordinary(completion),
            true,
        );
        push_span(&mut ids, &mut loss_mask, &[TOK_EOS], true);
        return Ok(finalize_example(ids, loss_mask, max_seq_len, was_truncated));
    }

    if let (Some(instr), Some(output)) = (
        obj.get("instruction").and_then(|v| v.as_str()),
        obj.get("output").and_then(|v| v.as_str()),
    ) {
        let input = obj.get("input").and_then(|v| v.as_str()).unwrap_or("");
        let full_prompt = if input.trim().is_empty() {
            instr.to_string()
        } else {
            format!("{instr}\n\n{input}")
        };
        push_span(&mut ids, &mut loss_mask, &[TOK_BOS], false);
        push_span(&mut ids, &mut loss_mask, &[TOK_INST], train_on_inputs);
        push_span(
            &mut ids,
            &mut loss_mask,
            &tok.encode_ordinary(&full_prompt),
            train_on_inputs,
        );
        push_span(&mut ids, &mut loss_mask, &[TOK_END_INST], train_on_inputs);
        push_span(&mut ids, &mut loss_mask, &tok.encode_ordinary(output), true);
        push_span(&mut ids, &mut loss_mask, &[TOK_EOS], true);
        return Ok(finalize_example(ids, loss_mask, max_seq_len, was_truncated));
    }

    if let Some(text) = obj.get("text").and_then(|v| v.as_str()) {
        push_span(&mut ids, &mut loss_mask, &[TOK_BOS], false);
        push_span(&mut ids, &mut loss_mask, &tok.encode_ordinary(text), true);
        push_span(&mut ids, &mut loss_mask, &[TOK_EOS], true);
        return Ok(finalize_example(ids, loss_mask, max_seq_len, was_truncated));
    }

    bail!("JSONL record must contain 'messages', 'prompt'+'completion', 'instruction'+'output', or 'text'")
}

/// Load and tokenize an entire JSONL file.
pub fn load_jsonl_dataset(
    path: &Path,
    tok: &TekkenTokenizer,
    max_seq_len: usize,
    train_on_inputs: bool,
) -> Result<(Vec<TokenizedExample>, DatasetStats)> {
    ensure!(max_seq_len >= 2, "seq_len must be >= 2");
    let file =
        File::open(path).with_context(|| format!("failed to open dataset {}", path.display()))?;
    let reader = BufReader::new(file);
    let mut examples = Vec::new();
    let mut stats = DatasetStats::default();

    for (line_idx, line_res) in reader.lines().enumerate() {
        let line = line_res
            .with_context(|| format!("failed reading {}:{}", path.display(), line_idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSON at {}:{}", path.display(), line_idx + 1))?;
        let obj = val.as_object().with_context(|| {
            format!(
                "expected JSON object at {}:{}",
                path.display(),
                line_idx + 1
            )
        })?;
        let mut trunc = false;
        match tokenize_jsonl_record(tok, obj, max_seq_len, train_on_inputs, &mut trunc)
            .with_context(|| format!("error parsing {}:{}", path.display(), line_idx + 1))?
        {
            Some(ex) => {
                if trunc {
                    stats.num_truncated += 1;
                }
                stats.num_examples += 1;
                stats.total_tokens += ex.input_ids.len();
                stats.trainable_tokens += ex.targets.iter().filter(|&&y| y >= 0).count();
                examples.push(ex);
            }
            None => {
                if trunc {
                    stats.num_truncated += 1;
                    stats.num_dropped_truncated += 1;
                    if stats.num_dropped_truncated <= 5 {
                        eprintln!(
                            "[mist-train] warning: {}:{} dropped because --seq-len {} truncated all trainable target tokens",
                            path.display(),
                            line_idx + 1,
                            max_seq_len
                        );
                    }
                } else {
                    stats.num_skipped_empty += 1;
                }
            }
        }
    }

    ensure!(
        !examples.is_empty(),
        if stats.num_dropped_truncated > 0 {
            format!(
                "dataset {} produced 0 trainable examples ({} dropped because --seq-len {} truncated all assistant/target tokens; increase --seq-len or pass --train-on-inputs)",
                path.display(),
                stats.num_dropped_truncated,
                max_seq_len
            )
        } else {
            format!("dataset {} produced 0 trainable examples", path.display())
        }
    );
    Ok((examples, stats))
}

/// Count how many `PackedBatch`es `build_epoch_batches` will produce for an epoch
/// without cloning token vectors.
pub fn count_epoch_batches(
    examples: &[TokenizedExample],
    max_seq_len: usize,
    pack: bool,
    shuffle_seed: Option<u64>,
) -> usize {
    if !pack {
        return examples.len();
    }
    let mut order: Vec<usize> = (0..examples.len()).collect();
    if let Some(seed) = shuffle_seed {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        order.shuffle(&mut rng);
    }
    let mut bin_lens: Vec<usize> = Vec::new();
    for idx in order {
        let ex_len = examples[idx].input_ids.len();
        if let Some(len) = bin_lens
            .iter_mut()
            .find(|&&mut l| l + ex_len <= max_seq_len)
        {
            *len += ex_len;
        } else {
            bin_lens.push(ex_len);
        }
    }
    bin_lens.len()
}

/// Pack tokenized examples into `PackedBatch`es with exact `doc_id` boundaries (no cross-doc leakage).
///
/// When `pack = true`, uses greedy first-fit packing up to `max_seq_len`.
/// When `pack = false`, emits one `PackedBatch` per example.
pub fn build_epoch_batches(
    examples: &[TokenizedExample],
    max_seq_len: usize,
    pack: bool,
    shuffle_seed: Option<u64>,
) -> Vec<PackedBatch> {
    let mut order: Vec<usize> = (0..examples.len()).collect();
    if let Some(seed) = shuffle_seed {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        order.shuffle(&mut rng);
    }

    if !pack {
        return order
            .into_iter()
            .map(|idx| {
                let ex = &examples[idx];
                let valid = ex.targets.iter().filter(|&&y| y >= 0).count();
                PackedBatch {
                    input_ids: ex.input_ids.clone(),
                    targets: ex.targets.clone(),
                    doc_ids: vec![0u32; ex.input_ids.len()],
                    num_docs: 1,
                    valid_tokens: valid,
                }
            })
            .collect();
    }

    // Greedy first-fit packing preserving doc_id boundaries and IGNORE_INDEX at every doc end!
    let mut bins: Vec<PackedBatch> = Vec::new();
    for idx in order {
        let ex = &examples[idx];
        let ex_len = ex.input_ids.len();
        let ex_valid = ex.targets.iter().filter(|&&y| y >= 0).count();

        if let Some(bin) = bins
            .iter_mut()
            .find(|b| b.input_ids.len() + ex_len <= max_seq_len)
        {
            let doc_id = bin.num_docs as u32;
            bin.input_ids.extend_from_slice(&ex.input_ids);
            bin.targets.extend_from_slice(&ex.targets);
            bin.doc_ids.resize(bin.doc_ids.len() + ex_len, doc_id);
            bin.num_docs += 1;
            bin.valid_tokens += ex_valid;
        } else {
            bins.push(PackedBatch {
                input_ids: ex.input_ids.clone(),
                targets: ex.targets.clone(),
                doc_ids: vec![0u32; ex_len],
                num_docs: 1,
                valid_tokens: ex_valid,
            });
        }
    }
    bins
}
