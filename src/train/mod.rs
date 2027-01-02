//! Native Unsloth-style Direct Metal 3/4 LoRA training engine (`mist train`).
//!
//! Trains standard PEFT `safetensors` LoRA adapters directly on official unmodified MXFP4
//! Mistral 5 (`NemoChonk-Nano-95B` and `NemoChonk-Flash-422B`) checkpoints with:
//! - Hand-derived strict IEEE-754 F32 manual backward passes (zero global atomics)
//! - On-the-fly transposed grouped MXFP4 expert backward (zero BF16 weight copies)
//! - Block-level activation checkpointing + `lat_acc` shortcut caching (1× MXFP4 read in bwd)
//! - Chunked Cut Cross-Entropy (`64 MiB` peak logit tile for 262,144 vocab)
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
    detect_auto_headroom_details, detect_total_ram_bytes, resolve_model_dir, AnyExpertStore,
    ExpertBlobFile, ExpertStore, LoadMode, LruExpertStore, MemoryPlan, ScaleCompressionMode,
    WeightSource,
};

pub use backward::{backward_train, backward_train_with_scale, LossResult};
pub use dataset::{
    build_epoch_batches, count_epoch_batches, load_jsonl_dataset, DatasetStats, PackedBatch,
    TokenizedExample, IGNORE_INDEX,
};
pub use export::{
    dataset_file_fingerprint, load_init_adapter_weights, load_resume_checkpoint, save_peft_adapter,
    save_trainer_state, validate_init_adapter_dir, validate_resume_checkpoint_dir,
    TrainerResumeMeta,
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
    pub init_from: Option<PathBuf>,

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
    pub save_best: bool,
    pub eval_steps: usize,
    pub log_steps: usize,
    pub profile: bool,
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

/// Validate all `TrainConfig` hyperparameters and upfront paths before loading model weights.
pub fn validate_train_config(cfg: &TrainConfig) -> Result<()> {
    ensure!(cfg.rank > 0, "--rank must be >= 1");
    ensure!(
        cfg.alpha.is_finite() && cfg.alpha > 0.0,
        "--alpha must be positive and finite"
    );
    ensure!(cfg.seq_len >= 2, "--seq-len must be >= 2");
    ensure!(cfg.grad_accum_steps >= 1, "--grad-accum must be >= 1");
    ensure!(cfg.epochs >= 1, "--epochs must be >= 1");
    ensure!(
        cfg.max_steps.is_none_or(|s| s >= 1),
        "--max-steps must be >= 1"
    );
    ensure!(
        cfg.lr.is_finite() && cfg.lr > 0.0,
        "--lr must be positive and finite"
    );
    ensure!(
        cfg.min_lr.is_finite() && cfg.min_lr >= 0.0,
        "--min-lr must be >= 0 and finite"
    );
    ensure!(
        cfg.min_lr <= cfg.lr,
        "--min-lr ({:.3e}) must be <= --lr ({:.3e})",
        cfg.min_lr,
        cfg.lr
    );
    ensure!(
        cfg.warmup_ratio.is_finite() && (0.0..=0.5).contains(&cfg.warmup_ratio),
        "--warmup-ratio must be in 0.0..=0.5 (got {})",
        cfg.warmup_ratio
    );
    ensure!(
        cfg.weight_decay.is_finite() && cfg.weight_decay >= 0.0,
        "--weight-decay must be >= 0 and finite"
    );
    ensure!(
        cfg.max_grad_norm.is_finite() && cfg.max_grad_norm >= 0.0,
        "--max-grad-norm must be >= 0 and finite (0 disables clipping)"
    );
    ensure!(
        cfg.dataset_path.is_file(),
        "--dataset '{}' does not exist or is not a file",
        cfg.dataset_path.display()
    );
    if let Some(ref eval_path) = cfg.eval_dataset_path {
        ensure!(
            eval_path.is_file(),
            "--eval-dataset '{}' does not exist or is not a file",
            eval_path.display()
        );
    }
    ensure!(
        !cfg.save_best || cfg.eval_dataset_path.is_some(),
        "--save-best requires --eval-dataset"
    );
    ensure!(
        !(cfg.resume_from.is_some() && cfg.init_from.is_some()),
        "--resume-from and --init-from are mutually exclusive"
    );
    if let Some(ref ckpt_dir) = cfg.resume_from {
        let _ = validate_resume_checkpoint_dir(ckpt_dir, cfg)?;
    }
    if let Some(ref init_dir) = cfg.init_from {
        validate_init_adapter_dir(init_dir, cfg)?;
    }
    Ok(())
}

/// Compute exact total executable optimizer steps across `epochs` and clamp optional `max_steps`.
pub fn compute_planned_steps(
    examples: &[TokenizedExample],
    seq_len: usize,
    pack: bool,
    seed: u64,
    epochs: usize,
    grad_accum_steps: usize,
    max_steps: Option<usize>,
) -> (usize, usize) {
    let mut total_epoch_steps = 0usize;
    for epoch in 0..epochs {
        let n_batches = count_epoch_batches(
            examples,
            seq_len,
            pack,
            Some(seed.wrapping_add(epoch as u64)),
        );
        total_epoch_steps += n_batches.div_ceil(grad_accum_steps);
    }
    total_epoch_steps = total_epoch_steps.max(1);
    let planned_steps = max_steps.map_or(total_epoch_steps, |ms| ms.min(total_epoch_steps));
    (planned_steps, total_epoch_steps)
}

/// Run an end-to-end native Metal 3/4 LoRA training job on an official MXFP4 Mistral 5 model.
pub fn run_lora_training(cfg: TrainConfig, cancel: Arc<AtomicBool>) -> Result<TrainReport> {
    validate_train_config(&cfg)?;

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
    let dataset_hash = dataset_file_fingerprint(&cfg.dataset_path)?;
    let (train_examples, train_stats) = load_jsonl_dataset(
        &cfg.dataset_path,
        &tokenizer,
        cfg.seq_len,
        cfg.train_on_inputs,
    )?;
    eprintln!(
        "[mist-train] train dataset: {} examples ({} truncated, {} dropped by truncation, {} skipped empty), {} tokens ({} trainable, {:.1}%)",
        train_stats.num_examples,
        train_stats.num_truncated,
        train_stats.num_dropped_truncated,
        train_stats.num_skipped_empty,
        train_stats.total_tokens,
        train_stats.trainable_tokens,
        100.0 * train_stats.trainable_tokens as f64 / train_stats.total_tokens.max(1) as f64
    );

    // Compute exact total optimizer steps before loading the 60-240 GiB weights so resume
    // schedule mismatches fail fast without waiting for model load.
    let first_epoch_batches =
        build_epoch_batches(&train_examples, cfg.seq_len, cfg.pack, Some(cfg.seed));
    let (planned_steps, total_epoch_steps) = compute_planned_steps(
        &train_examples,
        cfg.seq_len,
        cfg.pack,
        cfg.seed,
        cfg.epochs,
        cfg.grad_accum_steps,
        cfg.max_steps,
    );
    if let Some(ms) = cfg.max_steps {
        if ms > total_epoch_steps {
            eprintln!(
                "[mist-train] note: --max-steps {ms} exceeds total available steps across {} epoch(s) ({total_epoch_steps}); clamping schedule to {total_epoch_steps} steps",
                cfg.epochs
            );
        }
    }
    if let Some(ref ckpt_dir) = cfg.resume_from {
        let preview_meta = validate_resume_checkpoint_dir(ckpt_dir, &cfg)?;
        if let Some(saved_planned) = preview_meta.planned_steps {
            ensure!(
                saved_planned == planned_steps,
                "resume schedule mismatch: checkpoint was trained for planned_steps={saved_planned}, current config gives planned_steps={planned_steps} (keep --epochs, --max-steps, and dataset consistent with the checkpoint)"
            );
        }
        ensure!(
            preview_meta.step < planned_steps && preview_meta.epoch < cfg.epochs,
            "resume checkpoint is already complete (step {}/{}, epoch {}/{}); nothing left to train",
            preview_meta.step,
            planned_steps,
            preview_meta.epoch,
            cfg.epochs
        );
    }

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
    let auto_hr_details = cfg
        .headroom_bytes
        .is_none()
        .then(|| detect_auto_headroom_details(total_ram));
    let headroom = cfg
        .headroom_bytes
        .unwrap_or_else(|| auto_hr_details.unwrap().headroom_bytes);
    if let Some(det) = auto_hr_details {
        let four_gib = 4u64 * 1024 * 1024 * 1024;
        if det.available_bytes > 0 && det.os_cap_bytes.saturating_add(four_gib) < det.gpu_cap_bytes
        {
            let lost_gib = (det.gpu_cap_bytes - det.os_cap_bytes) as f64 / GIB;
            eprintln!(
                "[mist-train] warning: transient host memory reduced auto expert budget by {lost_gib:.2} GiB (avail={:.2} GiB vs rec_ws={:.2} GiB); pass --headroom <SIZE> (e.g. --headroom 16G) for reproducible expert residency",
                det.available_bytes as f64 / GIB,
                det.recommended_working_set_bytes as f64 / GIB
            );
        }
    }
    let trunk_est =
        NemoChonkModel::<AnyExpertStore<'_>>::estimate_trunk_bytes(&params, &blocks_spec);
    let ckpt_elem = match cfg.act_dtype {
        ActivationDtype::F32 => 4u64,
        ActivationDtype::Bf16 => 2u64,
    };
    let moe_layer_indices: Vec<usize> = blocks_spec
        .iter()
        .filter(|b| b.ffn == FfnKind::Moe)
        .map(|b| b.ffn_layer_idx.unwrap())
        .collect();
    let lora_est_bytes =
        TrainableLora::estimate_bytes(&params, &blocks_spec, &cfg.target_modules, cfg.rank);
    let block_ckpt_bytes = blocks_spec.len() as u64
        * cfg.seq_len as u64
        * params.num_streams() as u64
        * params.dim as u64
        * ckpt_elem;
    let lat_acc_bytes = moe_layer_indices.len() as u64
        * cfg.seq_len as u64
        * params.moe.expert_latent_dim as u64
        * 4;
    // Active forward/backward scratch scales with seq_len (hid_pack + x_pack/d_out/d_x + GDP/DSA + CCE).
    let active_scratch_bytes = 512u64 * 1024 * 1024
        + (cfg.seq_len as u64
            * params.moe.num_experts_per_tok as u64
            * params.moe.expert_hidden_dim as u64
            * 4)
        + (cfg.seq_len as u64 * params.dim as u64 * 96);
    let train_overhead_est =
        block_ckpt_bytes + lora_est_bytes + lat_acc_bytes + active_scratch_bytes;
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

    let canonical_targets = cfg.target_modules.canonical_slot_names();
    let make_resume_meta = |step: usize,
                            epoch: usize,
                            sample_cursor: usize,
                            total_tokens_seen: u64,
                            best_eval_loss: Option<f64>| {
        TrainerResumeMeta {
            step,
            epoch,
            sample_cursor,
            total_tokens_seen,
            best_eval_loss,
            rank: Some(cfg.rank),
            alpha: Some(cfg.alpha),
            use_rslora: Some(cfg.use_rslora),
            train_lm_head: Some(cfg.target_modules.includes_lm_head()),
            target_modules: Some(canonical_targets.clone()),
            seq_len: Some(cfg.seq_len),
            pack: Some(cfg.pack),
            train_on_inputs: Some(cfg.train_on_inputs),
            seed: Some(cfg.seed),
            grad_accum_steps: Some(cfg.grad_accum_steps),
            lr: Some(cfg.lr),
            min_lr: Some(cfg.min_lr),
            warmup_ratio: Some(cfg.warmup_ratio),
            planned_steps: Some(planned_steps),
            dataset_blake3: Some(dataset_hash.clone()),
        }
    };

    let mut resume_meta = if let Some(ref ckpt_dir) = cfg.resume_from {
        let meta = load_resume_checkpoint(ckpt_dir, &mut lora)?;
        eprintln!(
            "[mist-train] resumed from {} (step={}, epoch={}, tokens_seen={})",
            ckpt_dir.display(),
            meta.step,
            meta.epoch,
            meta.total_tokens_seen
        );
        make_resume_meta(
            meta.step,
            meta.epoch,
            meta.sample_cursor,
            meta.total_tokens_seen,
            meta.best_eval_loss,
        )
    } else {
        if let Some(ref init_dir) = cfg.init_from {
            load_init_adapter_weights(init_dir, &mut lora)?;
            eprintln!(
                "[mist-train] initialized LoRA weights from {} (fresh AdamW moments & schedule)",
                init_dir.display()
            );
        }
        make_resume_meta(0, 0, 0, 0, None)
    };

    let warmup_steps = LrSchedule::warmup_steps_for(planned_steps, cfg.warmup_ratio);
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

    let hr_desc = match auto_hr_details {
        Some(det) => format!(
            "{:.2} GiB (auto; avail={:.2} GiB, rec_ws={:.2} GiB)",
            headroom as f64 / GIB,
            det.available_bytes as f64 / GIB,
            det.recommended_working_set_bytes as f64 / GIB
        ),
        None => format!("{:.2} GiB (explicit)", headroom as f64 / GIB),
    };
    eprintln!(
        "[mist-train] model={} | device={} | trunk={:.2} GiB | headroom={} | expert_budget={:.2} GiB ({}/{} exp)",
        base_model_id,
        metal::device_name(),
        model.trunk_memory_bytes() as f64 / GIB,
        hr_desc,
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

    let start_global_step = resume_meta.step;
    let mut global_step = resume_meta.step;
    let mut total_tokens_seen = resume_meta.total_tokens_seen;
    let mut best_eval_loss = resume_meta.best_eval_loss;
    let mut final_train_loss: Option<f64> = None;

    let mut accum_count = 0usize;
    let mut accum_loss_weighted_sum = 0.0f64;
    let mut accum_tokens = 0usize;
    let mut accum_valid_tokens = 0usize;
    let mut accum_fwd_secs = 0.0f64;
    let mut accum_bwd_secs = 0.0f64;
    let mut accum_cce_secs = 0.0f64;
    let mut step_valid_tokens = 1usize;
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

            // Compute exact valid-token denominator across the entire accumulation window so
            // microbatches with different assistant-token counts are weighted strictly by token.
            if accum_count == 0 {
                let win_end = (bi + cfg.grad_accum_steps).min(batches.len());
                step_valid_tokens = batches[bi..win_end]
                    .iter()
                    .map(|b| b.valid_tokens)
                    .sum::<usize>()
                    .max(1);
            }
            let grad_scale = 1.0f32 / (step_valid_tokens as f32);

            let fwd_t0 = Instant::now();
            let ckpt = forward_train(
                &model,
                &lora,
                &batch.input_ids,
                &batch.doc_ids,
                cfg.act_dtype,
            )
            .with_context(|| format!("forward failed at step {global_step} batch {bi}"))?;
            accum_fwd_secs += fwd_t0.elapsed().as_secs_f64();

            let bwd_t0 = Instant::now();
            let loss_res =
                backward_train_with_scale(&model, &lora, &ckpt, &batch.targets, Some(grad_scale))
                    .with_context(|| format!("backward failed at step {global_step} batch {bi}"))?;
            accum_bwd_secs += bwd_t0.elapsed().as_secs_f64();
            accum_cce_secs += loss_res.cce_secs;
            drop(ckpt);

            ensure!(
                loss_res.mean_loss.is_finite(),
                "non-finite training loss ({}) at step {} batch {}; aborted before optimizer update",
                loss_res.mean_loss,
                global_step + 1,
                bi
            );

            accum_count += 1;
            accum_loss_weighted_sum += loss_res.mean_loss * (loss_res.valid_tokens as f64);
            accum_tokens += batch.input_ids.len();
            accum_valid_tokens += loss_res.valid_tokens;

            let is_last_batch_of_epoch = bi + 1 == batches.len();
            if accum_count >= cfg.grad_accum_steps || is_last_batch_of_epoch {
                let lr = schedule.lr_at(global_step);
                let opt_t0 = Instant::now();
                let grad_norm = adamw_step(&mut lora, &adamw_cfg, lr, global_step, 1)?;
                let opt_secs = opt_t0.elapsed().as_secs_f64();
                let step_loss = accum_loss_weighted_sum / (accum_valid_tokens.max(1) as f64);
                let step_secs = step_t0.elapsed().as_secs_f64().max(1e-6);
                let tok_s = accum_tokens as f64 / step_secs;
                let valid_tok_s = accum_valid_tokens as f64 / step_secs;

                global_step += 1;
                total_tokens_seen += accum_tokens as u64;
                final_train_loss = Some(step_loss);
                let (next_epoch, next_cursor) = if is_last_batch_of_epoch {
                    (epoch + 1, 0)
                } else {
                    (epoch, bi + 1)
                };
                resume_meta = make_resume_meta(
                    global_step,
                    next_epoch,
                    next_cursor,
                    total_tokens_seen,
                    best_eval_loss,
                );

                if cfg.log_steps > 0
                    && (global_step == 1
                        || global_step.is_multiple_of(cfg.log_steps)
                        || global_step == planned_steps)
                {
                    if cfg.profile {
                        eprintln!(
                            "[mist-train] step {global_step}/{planned_steps} (ep {}/{}) | loss={step_loss:.4} | grad_norm={grad_norm:.3} | lr={lr:.2e} | {tok_s:.1} tok/s ({valid_tok_s:.1} train tok/s) | seen={total_tokens_seen} | fwd={:.0}ms bwd={:.0}ms (cce={:.0}ms) opt={:.0}ms",
                            epoch + 1,
                            cfg.epochs,
                            accum_fwd_secs * 1e3,
                            accum_bwd_secs * 1e3,
                            accum_cce_secs * 1e3,
                            opt_secs * 1e3
                        );
                    } else {
                        eprintln!(
                            "[mist-train] step {global_step}/{planned_steps} (ep {}/{}) | loss={step_loss:.4} | grad_norm={grad_norm:.3} | lr={lr:.2e} | {tok_s:.1} tok/s ({valid_tok_s:.1} train tok/s) | seen={total_tokens_seen}",
                            epoch + 1,
                            cfg.epochs
                        );
                    }
                }

                if let Some(ref eval_b) = eval_batches {
                    if (cfg.eval_steps > 0 && global_step.is_multiple_of(cfg.eval_steps))
                        || global_step == planned_steps
                    {
                        let eval_t0 = Instant::now();
                        let eval_loss = evaluate_loss(&model, &lora, eval_b, cfg.act_dtype)?;
                        let eval_secs = eval_t0.elapsed().as_secs_f64();
                        ensure!(
                            eval_loss.is_finite(),
                            "non-finite eval loss ({eval_loss}) at step {global_step}"
                        );
                        let improved = best_eval_loss.is_none_or(|b| eval_loss < b);
                        if improved {
                            best_eval_loss = Some(eval_loss);
                            resume_meta.best_eval_loss = best_eval_loss;
                        }
                        if cfg.profile {
                            eprintln!(
                                "[mist-train] eval @ step {global_step}: val_loss={eval_loss:.4}{} ({:.0}ms)",
                                if improved { " (new best!)" } else { "" },
                                eval_secs * 1e3
                            );
                        } else {
                            eprintln!(
                                "[mist-train] eval @ step {global_step}: val_loss={eval_loss:.4}{}",
                                if improved { " (new best!)" } else { "" }
                            );
                        }
                        if improved && cfg.save_best {
                            let best_dir = cfg.output_dir.join("best");
                            save_peft_adapter(&best_dir, &base_model_id, &lora)?;
                            save_trainer_state(&best_dir, &lora, &resume_meta)?;
                            eprintln!(
                                "[mist-train] saved new best adapter -> {}",
                                best_dir.display()
                            );
                        }
                    }
                }

                // Avoid duplicating the final checkpoint write: `cfg.output_dir` is saved
                // unconditionally right after the loop completes.
                if cfg.save_steps > 0
                    && global_step < planned_steps
                    && global_step.is_multiple_of(cfg.save_steps)
                {
                    let save_t0 = Instant::now();
                    let ckpt_dir = cfg.output_dir.join(format!("checkpoint-{global_step}"));
                    save_peft_adapter(&ckpt_dir, &base_model_id, &lora)?;
                    save_trainer_state(&ckpt_dir, &lora, &resume_meta)?;
                    if cfg.profile {
                        eprintln!(
                            "[mist-train] saved checkpoint -> {} ({:.0}ms)",
                            ckpt_dir.display(),
                            save_t0.elapsed().as_secs_f64() * 1e3
                        );
                    } else {
                        eprintln!("[mist-train] saved checkpoint -> {}", ckpt_dir.display());
                    }
                }

                accum_count = 0;
                accum_loss_weighted_sum = 0.0;
                accum_tokens = 0;
                accum_valid_tokens = 0;
                accum_fwd_secs = 0.0;
                accum_bwd_secs = 0.0;
                accum_cce_secs = 0.0;
                step_t0 = Instant::now();
            }
        }
    }

    // Save final PEFT adapter + resume state at `cfg.output_dir` (skip if interrupted before step 1).
    let elapsed_secs = t_start.elapsed().as_secs_f64();
    if global_step == 0 && start_global_step == 0 {
        eprintln!(
            "[mist-train] interrupted before completing step 1 ({elapsed_secs:.1}s); skipped writing untrained adapter to {}",
            cfg.output_dir.display()
        );
    } else {
        let save_t0 = Instant::now();
        save_peft_adapter(&cfg.output_dir, &base_model_id, &lora)?;
        save_trainer_state(&cfg.output_dir, &lora, &resume_meta)?;
        if cfg.profile {
            eprintln!(
                "[mist-train] final save -> {} ({:.0}ms)",
                cfg.output_dir.display(),
                save_t0.elapsed().as_secs_f64() * 1e3
            );
        }
        eprintln!(
            "[mist-train] done in {:.1}s ({global_step} steps, {total_tokens_seen} tokens) -> PEFT adapter saved to {}",
            elapsed_secs,
            cfg.output_dir.display()
        );
        eprintln!(
            "[mist-train] serve immediately with: mist serve --lora {}",
            cfg.output_dir.display()
        );
    }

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
