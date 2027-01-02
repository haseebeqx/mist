//! Native Unsloth-style Direct Metal 3/4 LoRA training engine (`mist train`).
//!
//! Trains standard PEFT `safetensors` LoRA adapters directly on official unmodified MXFP4
//! Mistral 5 (`NemoChonk-Nano-95B` and `NemoChonk-Flash-422B`) checkpoints with:
//! - Hand-derived strict IEEE-754 F32 manual backward passes (zero global atomics)
//! - On-the-fly transposed grouped MXFP4 expert backward (zero BF16 weight copies)
//! - Block-level activation checkpointing + `lat_acc` shortcut caching (1× MXFP4 read in bwd)
//! - Chunked Cut Cross-Entropy (`< 64 MiB` peak logit buffer for 262,144 vocab)
//! - `doc_id`-isolated sequence packing across both GDP recurrence and DSA MQA attention

pub mod backward;
pub mod dataset;
pub mod export;
pub mod forward;
pub mod lora_state;
pub mod optim;
#[cfg(test)]
mod tests;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};

use crate::config::{FfnKind, MistralParams};
use crate::engine::infer_model_id;
use crate::memory::{self, MemoryManager};
use crate::metal;
use crate::model::{ModelLoadOptions, NemoChonkModel};
use crate::pool;
use crate::tokenizer::TekkenTokenizer;
use crate::weights::{
    detect_auto_headroom_bytes, detect_total_ram_bytes, resolve_model_dir, AnyExpertStore,
    ExpertBlobFile, ExpertStore, LoadMode, LruExpertStore, MemoryPlan, ScaleCompressionMode,
    WeightSource,
};

pub use backward::{backward_train, LossResult};
pub use dataset::{
    build_epoch_batches, load_jsonl_dataset, DatasetStats, PackedBatch, TokenizedExample,
    IGNORE_INDEX,
};
pub use export::{
    load_resume_checkpoint, save_peft_adapter, save_trainer_state, TrainerResumeMeta,
};
pub use forward::{forward_train, ActivationDtype, ForwardCheckpoint};
pub use lora_state::{TargetModules, TrainableLora};
pub use optim::{adamw_step, AdamWConfig, LrSchedule};

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: f64 = 1024.0 * 1024.0;

/// Full configuration for a `mist train` LoRA fine-tuning run.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub model_dir: Option<PathBuf>,
    pub headroom_bytes: Option<u64>,
    pub dataset_path: PathBuf,
    pub eval_dataset_path: Option<PathBuf>,
    pub output_dir: PathBuf,
    pub resume_from: Option<PathBuf>,

    pub rank: usize,
    pub alpha: f32,
    pub use_rslora: bool,
    pub target_modules: TargetModules,

    pub seq_len: usize,
    pub pack: bool,
    pub train_on_inputs: bool,
    pub act_dtype: ActivationDtype,

    pub epochs: usize,
    pub max_steps: Option<usize>,
    pub grad_accum_steps: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_ratio: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub save_steps: usize,
    pub eval_steps: usize,
    pub log_steps: usize,
    pub seed: u64,
}

/// Summary report returned after `run_lora_training` completes.
#[derive(Debug, Clone)]
pub struct TrainReport {
    pub steps_completed: usize,
    pub total_tokens_seen: u64,
    pub final_train_loss: Option<f64>,
    pub best_eval_loss: Option<f64>,
    pub output_dir: PathBuf,
    pub elapsed_secs: f64,
}

/// Run an end-to-end native Metal 3/4 LoRA training job on an official MXFP4 Mistral 5 model.
pub fn run_lora_training(cfg: TrainConfig, cancel: Arc<AtomicBool>) -> Result<TrainReport> {
    ensure!(cfg.rank > 0, "--rank must be >= 1");
    ensure!(cfg.seq_len >= 2, "--seq-len must be >= 2");
    ensure!(cfg.grad_accum_steps >= 1, "--grad-accum must be >= 1");
    ensure!(cfg.epochs >= 1, "--epochs must be >= 1");
    ensure!(
        cfg.lr.is_finite() && cfg.lr > 0.0,
        "--lr must be positive and finite"
    );

    let model_dir = resolve_model_dir(cfg.model_dir.as_deref())?;
    let n_threads = pool::default_perf_threads();
    pool::set_high_qos();
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(n_threads)
        .start_handler(|_| pool::set_high_qos())
        .build_global();

    if !metal::init_metal() {
        bail!("Metal 3/4 GPU initialization failed; mist train requires Apple Silicon with Metal");
    }
    if !metal::init_train_kernels() {
        bail!("failed to compile native Metal LoRA training shaders");
    }

    let t_start = Instant::now();
    let store = WeightSource::open(&model_dir, LoadMode::RamFNoCache)?;
    let params = MistralParams::from_source(&store, &model_dir)?;
    ensure!(
        cfg.seq_len <= params.dsa.topk,
        "--seq-len {} exceeds DSA topk ({}); v1 native LoRA training supports --seq-len <= {}",
        cfg.seq_len,
        params.dsa.topk,
        params.dsa.topk
    );
    if !metal::configure_model_shapes(
        params.gdp.n_qk_heads as u32,
        params.n_heads as u32,
        params.dsa.n_heads as u32,
    ) {
        bail!("failed to configure Metal kernels for model shapes");
    }
    let blocks_spec = params.parse_blocks()?;
    let tokenizer = TekkenTokenizer::from_source(&store, &model_dir)?;
    let base_model_id = infer_model_id(&model_dir);

    eprintln!(
        "[mist-train] loading dataset {} (seq_len={}, pack={}, assistant_only={})...",
        cfg.dataset_path.display(),
        cfg.seq_len,
        cfg.pack,
        !cfg.train_on_inputs
    );
    let (train_examples, train_stats) = load_jsonl_dataset(
        &cfg.dataset_path,
        &tokenizer,
        cfg.seq_len,
        cfg.train_on_inputs,
    )?;
    eprintln!(
        "[mist-train] train dataset: {} examples ({} truncated, {} skipped), {} tokens ({} trainable, {:.1}%)",
        train_stats.num_examples,
        train_stats.num_truncated,
        train_stats.num_skipped_empty,
        train_stats.total_tokens,
        train_stats.trainable_tokens,
        100.0 * train_stats.trainable_tokens as f64 / train_stats.total_tokens.max(1) as f64
    );

    let eval_batches = if let Some(ref eval_path) = cfg.eval_dataset_path {
        let (eval_ex, eval_st) =
            load_jsonl_dataset(eval_path, &tokenizer, cfg.seq_len, cfg.train_on_inputs)?;
        let batches = build_epoch_batches(&eval_ex, cfg.seq_len, cfg.pack, None);
        eprintln!(
            "[mist-train] eval dataset: {} examples -> {} batches ({} trainable tokens)",
            eval_st.num_examples,
            batches.len(),
            eval_st.trainable_tokens
        );
        Some(batches)
    } else {
        None
    };

    // Calibrate memory budget: reserve base trunk + training overhead (LoRA + AdamW + checkpoints + scratch)
    // and give ALL remaining unified memory to MXFP4 experts (MTP & prefix cache disabled in train mode!).
    let total_ram =
        detect_total_ram_bytes().context("could not detect total physical RAM on this OS")?;
    let headroom = cfg
        .headroom_bytes
        .unwrap_or_else(|| detect_auto_headroom_bytes(total_ram));
    let trunk_est =
        NemoChonkModel::<AnyExpertStore<'_>>::estimate_trunk_bytes(&params, &blocks_spec);
    let ckpt_elem = match cfg.act_dtype {
        ActivationDtype::F32 => 4u64,
        ActivationDtype::Bf16 => 2u64,
    };
    let train_overhead_est = (blocks_spec.len() as u64
        * cfg.seq_len as u64
        * params.num_streams() as u64
        * params.dim as u64
        * ckpt_elem)
        + 1800 * 1024 * 1024; // LoRA + AdamW + lat_acc + active-block scratch
    let moe_layer_indices: Vec<usize> = blocks_spec
        .iter()
        .filter(|b| b.ffn == FfnKind::Moe)
        .map(|b| b.ffn_layer_idx.unwrap())
        .collect();
    let total_experts = moe_layer_indices.len() * params.moe.num_experts;
    let expert_size_bytes = crate::weights::routed_expert_byte_size(
        params.moe.expert_latent_dim,
        params.moe.expert_hidden_dim,
    );

    // Force `ScaleCompressionMode::Raw` in training so transposed grouped MXFP4 backward uses
    // raw inline E8M0 scales with zero decomp overhead.
    let mem_plan = MemoryPlan::compute(
        total_ram,
        headroom,
        trunk_est,
        train_overhead_est,
        params.moe.expert_latent_dim,
        params.moe.expert_hidden_dim,
        total_experts,
        ScaleCompressionMode::Raw,
    );
    let mm = MemoryManager::new(
        mem_plan.total_ram_bytes,
        mem_plan.headroom_bytes,
        mem_plan.trunk_bytes,
        mem_plan.expert_ram_budget_bytes,
        0,
        0,
        0,
    );
    mm.enable_host_checks();
    memory::install_global(Arc::clone(&mm));
    struct MemoryGlobalGuard;
    impl Drop for MemoryGlobalGuard {
        fn drop(&mut self) {
            memory::clear_global();
        }
    }
    let _mem_global_guard = MemoryGlobalGuard;
    let _mem_watchdog = mm.spawn_pressure_watchdog();
    metal::register_scratch_cache_reclaimer(&mm);

    let force_blob = std::env::var("MIST_FORCE_BLOB").as_deref() == Ok("1");
    let blob_path = if expert_size_bytes >= 8 * 1024 * 1024 && !force_blob {
        None
    } else {
        ExpertBlobFile::default_path(&store)
    };
    let blob_file = if let Some(ref p) = blob_path {
        Some(ExpertBlobFile::open_or_build(
            p,
            &store,
            &moe_layer_indices,
            params.moe.num_experts,
            params.moe.expert_latent_dim,
            params.moe.expert_hidden_dim,
            true,
        )?)
    } else {
        None
    };

    let lru_store = LruExpertStore::new(
        &store,
        &moe_layer_indices,
        params.moe.num_experts,
        params.moe.expert_latent_dim,
        params.moe.expert_hidden_dim,
        mem_plan.expert_ram_budget_bytes,
        ScaleCompressionMode::Raw,
        blob_file.clone(),
    )?;
    let expert_store = AnyExpertStore::Lru(lru_store);

    let load_opts = ModelLoadOptions {
        compress_embeddings: false,
        load_mtp: false,
        fr_spec_vocab: 0,
        blob_file,
    };
    let model = NemoChonkModel::load(params.clone(), &store, expert_store, load_opts)?;
    MemoryManager::release_free_pages();

    let mut lora = TrainableLora::new(
        &params,
        &blocks_spec,
        &cfg.target_modules,
        cfg.rank,
        cfg.alpha,
        cfg.use_rslora,
        cfg.seed,
    )?;

    let mut resume_meta = if let Some(ref ckpt_dir) = cfg.resume_from {
        let meta = load_resume_checkpoint(ckpt_dir, &mut lora)?;
        eprintln!(
            "[mist-train] resumed from {} (step={}, epoch={}, tokens_seen={})",
            ckpt_dir.display(),
            meta.step,
            meta.epoch,
            meta.total_tokens_seen
        );
        meta
    } else {
        TrainerResumeMeta {
            step: 0,
            epoch: 0,
            sample_cursor: 0,
            total_tokens_seen: 0,
            best_eval_loss: None,
        }
    };

    // Compute total optimizer steps for LR schedule.
    let first_epoch_batches =
        build_epoch_batches(&train_examples, cfg.seq_len, cfg.pack, Some(cfg.seed));
    let steps_per_epoch = first_epoch_batches.len().div_ceil(cfg.grad_accum_steps);
    let planned_steps = cfg
        .max_steps
        .unwrap_or_else(|| (steps_per_epoch * cfg.epochs).max(1));
    let warmup_steps = ((planned_steps as f32) * cfg.warmup_ratio.clamp(0.0, 0.5)).round() as usize;
    let schedule = LrSchedule {
        peak_lr: cfg.lr,
        min_lr: cfg.min_lr,
        warmup_steps,
        total_steps: planned_steps,
    };
    let adamw_cfg = AdamWConfig {
        weight_decay: cfg.weight_decay,
        max_grad_norm: cfg.max_grad_norm,
        ..AdamWConfig::default()
    };

    eprintln!(
        "[mist-train] model={} | device={} | trunk={:.2} GiB | expert_budget={:.2} GiB ({}/{} exp)",
        base_model_id,
        metal::device_name(),
        model.trunk_memory_bytes() as f64 / GIB,
        mem_plan.expert_ram_budget_bytes as f64 / GIB,
        (mem_plan.expert_ram_budget_bytes / expert_size_bytes.max(1)).min(total_experts as u64),
        total_experts
    );
    eprintln!(
        "[mist-train] LoRA: rank={} alpha={} rslora={} modules={} params={:.2}M ({:.1} MiB weights+grads+AdamW) | act_dtype={:?}",
        lora.rank,
        lora.alpha,
        lora.use_rslora,
        lora.num_modules(),
        lora.total_params() as f64 / 1e6,
        lora.total_bytes() as f64 / MIB,
        cfg.act_dtype
    );
    eprintln!(
        "[mist-train] schedule: steps={} (warmup={}, grad_accum={}, lr={:.2e} -> {:.2e}, wd={:.3}, clip={:.2})",
        planned_steps,
        warmup_steps,
        cfg.grad_accum_steps,
        cfg.lr,
        cfg.min_lr,
        cfg.weight_decay,
        cfg.max_grad_norm
    );

    let mut global_step = resume_meta.step;
    let mut total_tokens_seen = resume_meta.total_tokens_seen;
    let mut best_eval_loss = resume_meta.best_eval_loss;
    let mut final_train_loss: Option<f64> = None;

    let mut accum_count = 0usize;
    let mut accum_loss_sum = 0.0f64;
    let mut accum_tokens = 0usize;
    let mut step_t0 = Instant::now();

    'outer: for epoch in resume_meta.epoch..cfg.epochs {
        let batches = if epoch == 0 {
            first_epoch_batches.clone()
        } else {
            build_epoch_batches(
                &train_examples,
                cfg.seq_len,
                cfg.pack,
                Some(cfg.seed.wrapping_add(epoch as u64)),
            )
        };
        let start_batch = if epoch == resume_meta.epoch {
            resume_meta.sample_cursor.min(batches.len())
        } else {
            0
        };

        for (bi, batch) in batches.iter().enumerate().skip(start_batch) {
            if cancel.load(Ordering::Relaxed) {
                eprintln!("[mist-train] interrupt received; saving checkpoint before exit...");
                break 'outer;
            }
            if global_step >= planned_steps {
                break 'outer;
            }

            let ckpt = forward_train(
                &model,
                &lora,
                &batch.input_ids,
                &batch.doc_ids,
                cfg.act_dtype,
            )
            .with_context(|| format!("forward failed at step {global_step} batch {bi}"))?;

            let loss_res = backward_train(&model, &lora, &ckpt, &batch.targets)
                .with_context(|| format!("backward failed at step {global_step} batch {bi}"))?;
            drop(ckpt);

            accum_count += 1;
            accum_loss_sum += loss_res.mean_loss;
            accum_tokens += batch.input_ids.len();
            total_tokens_seen += batch.input_ids.len() as u64;

            let is_last_batch_of_epoch = bi + 1 == batches.len();
            if accum_count >= cfg.grad_accum_steps || is_last_batch_of_epoch {
                let lr = schedule.lr_at(global_step);
                let grad_norm = adamw_step(&mut lora, &adamw_cfg, lr, global_step, accum_count);
                let step_loss = accum_loss_sum / (accum_count as f64);
                let step_secs = step_t0.elapsed().as_secs_f64().max(1e-6);
                let tok_s = accum_tokens as f64 / step_secs;

                global_step += 1;
                final_train_loss = Some(step_loss);
                resume_meta = TrainerResumeMeta {
                    step: global_step,
                    epoch,
                    sample_cursor: bi + 1,
                    total_tokens_seen,
                    best_eval_loss,
                };

                if cfg.log_steps > 0
                    && (global_step == 1
                        || global_step.is_multiple_of(cfg.log_steps)
                        || global_step == planned_steps)
                {
                    eprintln!(
                        "[mist-train] step {global_step}/{planned_steps} (ep {}/{}) | loss={step_loss:.4} | grad_norm={grad_norm:.3} | lr={lr:.2e} | {tok_s:.1} tok/s | seen={total_tokens_seen}",
                        epoch + 1,
                        cfg.epochs
                    );
                }

                if let Some(ref eval_b) = eval_batches {
                    if cfg.eval_steps > 0
                        && (global_step.is_multiple_of(cfg.eval_steps)
                            || global_step == planned_steps)
                    {
                        let eval_loss = evaluate_loss(&model, &lora, eval_b, cfg.act_dtype)?;
                        let improved = best_eval_loss.is_none_or(|b| eval_loss < b);
                        if improved {
                            best_eval_loss = Some(eval_loss);
                            resume_meta.best_eval_loss = best_eval_loss;
                        }
                        eprintln!(
                            "[mist-train] eval @ step {global_step}: val_loss={eval_loss:.4}{}",
                            if improved { " (new best!)" } else { "" }
                        );
                    }
                }

                if cfg.save_steps > 0 && global_step.is_multiple_of(cfg.save_steps) {
                    let ckpt_dir = cfg.output_dir.join(format!("checkpoint-{global_step}"));
                    save_peft_adapter(&ckpt_dir, &base_model_id, &lora)?;
                    save_trainer_state(&ckpt_dir, &lora, &resume_meta)?;
                    eprintln!("[mist-train] saved checkpoint -> {}", ckpt_dir.display());
                }

                accum_count = 0;
                accum_loss_sum = 0.0;
                accum_tokens = 0;
                step_t0 = Instant::now();
            }
        }
    }

    // Save final PEFT adapter + resume state at `cfg.output_dir`.
    save_peft_adapter(&cfg.output_dir, &base_model_id, &lora)?;
    save_trainer_state(&cfg.output_dir, &lora, &resume_meta)?;
    let elapsed_secs = t_start.elapsed().as_secs_f64();
    eprintln!(
        "[mist-train] done in {:.1}s ({global_step} steps, {total_tokens_seen} tokens) -> PEFT adapter saved to {}",
        elapsed_secs,
        cfg.output_dir.display()
    );
    eprintln!(
        "[mist-train] serve immediately with: mist serve --lora {}",
        cfg.output_dir.display()
    );

    Ok(TrainReport {
        steps_completed: global_step,
        total_tokens_seen,
        final_train_loss,
        best_eval_loss,
        output_dir: cfg.output_dir,
        elapsed_secs,
    })
}

fn evaluate_loss<E: ExpertStore>(
    model: &NemoChonkModel<'_, E>,
    lora: &TrainableLora,
    batches: &[PackedBatch],
    act_dtype: ActivationDtype,
) -> Result<f64> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (model, lora, batches, act_dtype);
        bail!("evaluation requires macOS Metal");
    }
    #[cfg(target_os = "macos")]
    {
        let mut weighted_loss = 0.0f64;
        let mut total_valid = 0usize;
        for batch in batches {
            let ckpt = forward_train(model, lora, &batch.input_ids, &batch.doc_ids, act_dtype)?;
            let (res, _) =
                backward::compute_cut_cross_entropy(model, lora, &ckpt, &batch.targets, false)?;
            weighted_loss += res.mean_loss * (res.valid_tokens as f64);
            total_valid += res.valid_tokens;
        }
        Ok(if total_valid > 0 {
            weighted_loss / (total_valid as f64)
        } else {
            0.0
        })
    }
}
