//! Atomic PEFT `adapter_model.safetensors` + `adapter_config.json` exporter and trainer resume I/O.
//!
//! Exports standard Hugging Face PEFT safetensors directly loadable by `mist serve --lora`
//! (verified via round-trip tests against `crate::lora::LoraAdapter::load`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

#[cfg(not(target_os = "macos"))]
use anyhow::bail;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use crate::lora::LoraBlockSlot;

use super::lora_state::TrainableLora;

/// Canonical PEFT `FusedBlock` module suffix for each trainable `LoraBlockSlot`
/// (matched 1-for-1 by `crate::lora::load::BlockLookup::map_peft_module`).
pub fn peft_slot_name(slot: LoraBlockSlot) -> Option<(&'static str, &'static str)> {
    match slot {
        LoraBlockSlot::GdpWq => Some(("linear_attn.q_proj", "q_proj")),
        LoraBlockSlot::GdpWk => Some(("linear_attn.k_proj", "k_proj")),
        LoraBlockSlot::GdpWv => Some(("linear_attn.v_proj", "v_proj")),
        LoraBlockSlot::GdpWBeta => Some(("linear_attn.b_proj", "b_proj")),
        LoraBlockSlot::GdpWDecay => Some(("linear_attn.a_proj", "a_proj")),
        LoraBlockSlot::GdpWoGate => Some(("linear_attn.g_proj", "g_proj")),
        LoraBlockSlot::GdpWo => Some(("linear_attn.o_proj", "o_proj")),
        LoraBlockSlot::DsaWq => Some(("self_attn.q_proj", "q_proj")),
        LoraBlockSlot::DsaWk => Some(("self_attn.k_proj", "k_proj")),
        LoraBlockSlot::DsaWv => Some(("self_attn.v_proj", "v_proj")),
        LoraBlockSlot::DsaWo => Some(("self_attn.o_proj", "o_proj")),
        LoraBlockSlot::DenseW1 => Some(("mlp.up_proj", "up_proj")),
        LoraBlockSlot::DenseW2 => Some(("mlp.down_proj", "down_proj")),
        LoraBlockSlot::MoeDownProj => {
            Some(("mlp.routed_expert_down_proj", "routed_expert_down_proj"))
        }
        LoraBlockSlot::MoeUpProj => Some(("mlp.routed_expert_up_proj", "routed_expert_up_proj")),
        LoraBlockSlot::MoeSharedW1 => Some(("mlp.shared_experts.w1", "shared_experts.w1")),
        LoraBlockSlot::MoeSharedW2 => Some(("mlp.shared_experts.w2", "shared_experts.w2")),
        _ => None,
    }
}

#[derive(Serialize)]
struct SafetensorEntry<'a> {
    dtype: &'a str,
    shape: [usize; 2],
    data_offsets: [u64; 2],
}

/// Write a collection of F32 2D tensors to a safetensors file atomically (`.tmp` + rename).
pub fn write_f32_safetensors(
    path: &Path,
    tensors: &[(String, [usize; 2], Vec<f32>)],
) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create directory {}", parent.display()))?;
    }
    let mut header_map = BTreeMap::new();
    let mut cursor = 0u64;
    for (name, shape, data) in tensors {
        ensure!(
            data.len() == shape[0] * shape[1],
            "safetensors write shape mismatch for '{name}': {} != {:?}",
            data.len(),
            shape
        );
        let byte_len = (data.len() as u64) * 4;
        header_map.insert(
            name.as_str(),
            SafetensorEntry {
                dtype: "F32",
                shape: *shape,
                data_offsets: [cursor, cursor + byte_len],
            },
        );
        cursor += byte_len;
    }
    let header_json = serde_json::to_vec(&header_map)?;
    // Pad header with spaces to 8-byte alignment per safetensors convention.
    let pad = (8 - (header_json.len() % 8)) % 8;
    let header_len = (header_json.len() + pad) as u64;

    let tmp_path = path.with_extension("safetensors.tmp");
    {
        let mut f = File::create(&tmp_path)
            .with_context(|| format!("failed to create {}", tmp_path.display()))?;
        f.write_all(&header_len.to_le_bytes())?;
        f.write_all(&header_json)?;
        if pad > 0 {
            f.write_all(&vec![b' '; pad])?;
        }
        for (_, _, data) in tensors {
            let bytes =
                unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
            f.write_all(bytes)?;
        }
        f.sync_all()?;
    }
    fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to move {} -> {}",
            tmp_path.display(),
            path.display()
        )
    })?;
    Ok(())
}

/// Transpose `[rows, cols]` -> `[cols, rows]` in F32.
fn transpose_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let srow = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = srow[c];
        }
    }
    dst
}

#[derive(Serialize)]
struct PeftAdapterConfig {
    peft_type: &'static str,
    task_type: &'static str,
    base_model_name_or_path: String,
    r: usize,
    lora_alpha: f32,
    lora_dropout: f32,
    use_rslora: bool,
    fan_in_fan_out: bool,
    bias: &'static str,
    target_modules: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct ReadPeftAdapterConfig {
    r: usize,
    lora_alpha: f32,
    #[serde(default)]
    use_rslora: bool,
    #[serde(default)]
    target_modules: Vec<String>,
}

fn read_peft_adapter_config(ckpt_dir: &Path) -> Result<ReadPeftAdapterConfig> {
    let cfg_path = ckpt_dir.join("adapter_config.json");
    let text = fs::read_to_string(&cfg_path).with_context(|| {
        format!(
            "resume checkpoint missing or unreadable {}",
            cfg_path.display()
        )
    })?;
    serde_json::from_str(&text).with_context(|| format!("failed to parse {}", cfg_path.display()))
}

/// Save a `TrainableLora` as a standard PEFT checkpoint (`adapter_config.json` + `adapter_model.safetensors`).
pub fn save_peft_adapter(out_dir: &Path, base_model_id: &str, lora: &TrainableLora) -> Result<()> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("failed to create adapter dir {}", out_dir.display()))?;

    let mut tensors: Vec<(String, [usize; 2], Vec<f32>)> = Vec::new();
    let mut target_names = BTreeSet::new();

    #[cfg(target_os = "macos")]
    {
        for (bi, blk) in lora.blocks.iter().enumerate() {
            for (slot, lin) in blk.iter_slots() {
                let Some((suffix, short_name)) = peft_slot_name(slot) else {
                    continue;
                };
                target_names.insert(short_name.to_string());
                let prefix = format!("base_model.model.model.layers.{bi}.{suffix}");
                // PEFT convention: lora_A is [rank, in_features], lora_B is [out_features, rank].
                tensors.push((
                    format!("{prefix}.lora_A.weight"),
                    [lin.rank, lin.in_features],
                    lin.a.as_f32().to_vec(),
                ));
                tensors.push((
                    format!("{prefix}.lora_B.weight"),
                    [lin.out_features, lin.rank],
                    transpose_f32(lin.bt.as_f32(), lin.rank, lin.out_features),
                ));
            }
        }
        if let Some(ref o) = lora.output {
            target_names.insert("lm_head".to_string());
            tensors.push((
                "base_model.model.lm_head.lora_A.weight".to_string(),
                [o.rank, o.in_features],
                o.a.as_f32().to_vec(),
            ));
            tensors.push((
                "base_model.model.lm_head.lora_B.weight".to_string(),
                [o.out_features, o.rank],
                transpose_f32(o.bt.as_f32(), o.rank, o.out_features),
            ));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (lora, &mut tensors, &mut target_names);
        bail!("PEFT export requires macOS Metal buffers");
    }

    let cfg = PeftAdapterConfig {
        peft_type: "LORA",
        task_type: "CAUSAL_LM",
        base_model_name_or_path: base_model_id.to_string(),
        r: lora.rank,
        lora_alpha: lora.alpha,
        lora_dropout: 0.0,
        use_rslora: lora.use_rslora,
        fan_in_fan_out: false,
        bias: "none",
        target_modules: target_names.into_iter().collect(),
    };

    let cfg_path = out_dir.join("adapter_config.json");
    let cfg_tmp = out_dir.join("adapter_config.json.tmp");
    fs::write(&cfg_tmp, serde_json::to_vec_pretty(&cfg)?)
        .with_context(|| format!("failed to write {}", cfg_tmp.display()))?;
    fs::rename(&cfg_tmp, &cfg_path)?;

    write_f32_safetensors(&out_dir.join("adapter_model.safetensors"), &tensors)?;
    Ok(())
}

/// Compute a fast hex BLAKE3 fingerprint of a dataset file for resume verification.
pub fn dataset_file_fingerprint(path: &Path) -> Result<String> {
    let bytes =
        fs::read(path).with_context(|| format!("failed to read dataset {}", path.display()))?;
    let digest = crate::state::blake3_hash(&bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Persisted trainer progress & configuration metadata for resuming interrupted runs.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainerResumeMeta {
    pub step: usize,
    pub epoch: usize,
    pub sample_cursor: usize,
    pub total_tokens_seen: u64,
    pub best_eval_loss: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rank: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alpha: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_rslora: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_lm_head: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_modules: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq_len: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pack: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_on_inputs: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grad_accum_steps: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lr: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_lr: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warmup_ratio: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_steps: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_blake3: Option<String>,
}

fn validate_peft_config_against_train_cfg(
    dir: &Path,
    flag: &str,
    cfg: &super::TrainConfig,
) -> Result<ReadPeftAdapterConfig> {
    let ac = read_peft_adapter_config(dir)?;
    ensure!(
        ac.r == cfg.rank,
        "{flag} checkpoint rank mismatch: checkpoint has r={}, requested --rank {}",
        ac.r,
        cfg.rank
    );
    ensure!(
        (ac.lora_alpha - cfg.alpha).abs() <= 1e-5,
        "{flag} checkpoint alpha mismatch: checkpoint has lora_alpha={}, requested --alpha {}",
        ac.lora_alpha,
        cfg.alpha
    );
    ensure!(
        ac.use_rslora == cfg.use_rslora,
        "{flag} checkpoint rslora mismatch: checkpoint has use_rslora={}, requested --rslora={}",
        ac.use_rslora,
        cfg.use_rslora
    );
    let ckpt_has_lm_head = ac.target_modules.iter().any(|m| m == "lm_head");
    ensure!(
        ckpt_has_lm_head == cfg.target_modules.includes_lm_head(),
        "{flag} checkpoint lm_head mismatch: checkpoint has lm_head={ckpt_has_lm_head}, requested train_lm_head={}",
        cfg.target_modules.includes_lm_head()
    );
    let allowed = cfg.target_modules.allowed_peft_short_names();
    let unexpected: Vec<&str> = ac
        .target_modules
        .iter()
        .map(String::as_str)
        .filter(|m| !allowed.contains(*m))
        .collect();
    ensure!(
        unexpected.is_empty(),
        "{flag} checkpoint target_modules mismatch: checkpoint contains {:?} which is not selected by current --target-modules",
        unexpected
    );
    Ok(ac)
}

/// Fast upfront validation of an `--init-from` weights-only PEFT directory before loading base weights.
pub fn validate_init_adapter_dir(init_dir: &Path, cfg: &super::TrainConfig) -> Result<()> {
    ensure!(
        init_dir.is_dir(),
        "--init-from '{}' does not exist or is not a directory",
        init_dir.display()
    );
    for required in ["adapter_config.json", "adapter_model.safetensors"] {
        let p = init_dir.join(required);
        ensure!(
            p.is_file(),
            "--init-from '{}' is missing required PEFT file '{}'",
            init_dir.display(),
            required
        );
    }
    let _ = validate_peft_config_against_train_cfg(init_dir, "init-from", cfg)?;
    Ok(())
}

/// Fast upfront validation of a `--resume-from` checkpoint directory before loading base weights.
pub fn validate_resume_checkpoint_dir(
    ckpt_dir: &Path,
    cfg: &super::TrainConfig,
) -> Result<TrainerResumeMeta> {
    ensure!(
        ckpt_dir.is_dir(),
        "--resume-from '{}' does not exist or is not a directory",
        ckpt_dir.display()
    );
    for required in [
        "adapter_config.json",
        "adapter_model.safetensors",
        "trainer_optim.safetensors",
        "trainer_state.json",
    ] {
        let p = ckpt_dir.join(required);
        ensure!(
            p.is_file(),
            "--resume-from '{}' is missing required checkpoint file '{}' (full mist train checkpoints contain adapter_config.json, adapter_model.safetensors, trainer_optim.safetensors, and trainer_state.json; use --init-from to start from weights-only PEFT adapters)",
            ckpt_dir.display(),
            required
        );
    }

    let _ = validate_peft_config_against_train_cfg(ckpt_dir, "resume", cfg)?;

    let meta_path = ckpt_dir.join("trainer_state.json");
    let meta_text = fs::read_to_string(&meta_path)
        .with_context(|| format!("failed to read {}", meta_path.display()))?;
    let meta: TrainerResumeMeta = serde_json::from_str(&meta_text)
        .with_context(|| format!("failed to parse {}", meta_path.display()))?;

    if let Some(saved_rank) = meta.rank {
        ensure!(
            saved_rank == cfg.rank,
            "resume trainer_state.json rank mismatch: saved {saved_rank}, requested {}",
            cfg.rank
        );
    }
    if let Some(saved_alpha) = meta.alpha {
        ensure!(
            (saved_alpha - cfg.alpha).abs() <= 1e-5,
            "resume trainer_state.json alpha mismatch: saved {saved_alpha}, requested {}",
            cfg.alpha
        );
    }
    if let Some(saved_rslora) = meta.use_rslora {
        ensure!(
            saved_rslora == cfg.use_rslora,
            "resume trainer_state.json use_rslora mismatch: saved {saved_rslora}, requested {}",
            cfg.use_rslora
        );
    }
    if let Some(saved_lm_head) = meta.train_lm_head {
        ensure!(
            saved_lm_head == cfg.target_modules.includes_lm_head(),
            "resume trainer_state.json train_lm_head mismatch: saved {saved_lm_head}, requested {}",
            cfg.target_modules.includes_lm_head()
        );
    }
    if let Some(ref saved_targets) = meta.target_modules {
        let cur_targets = cfg.target_modules.canonical_slot_names();
        ensure!(
            saved_targets == &cur_targets,
            "resume trainer_state.json target_modules mismatch: saved {:?}, requested {:?}",
            saved_targets,
            cur_targets
        );
    }
    if let Some(saved_seq_len) = meta.seq_len {
        ensure!(
            saved_seq_len == cfg.seq_len,
            "resume trainer_state.json seq_len mismatch: saved {saved_seq_len}, requested --seq-len {}",
            cfg.seq_len
        );
    }
    if let Some(saved_pack) = meta.pack {
        ensure!(
            saved_pack == cfg.pack,
            "resume trainer_state.json pack mismatch: saved {saved_pack}, requested --pack {}",
            cfg.pack
        );
    }
    if let Some(saved_toi) = meta.train_on_inputs {
        ensure!(
            saved_toi == cfg.train_on_inputs,
            "resume trainer_state.json train_on_inputs mismatch: saved {saved_toi}, requested --train-on-inputs={}",
            cfg.train_on_inputs
        );
    }
    if let Some(saved_seed) = meta.seed {
        ensure!(
            saved_seed == cfg.seed,
            "resume trainer_state.json seed mismatch: saved {saved_seed}, requested --seed {}",
            cfg.seed
        );
    }
    if let Some(saved_ga) = meta.grad_accum_steps {
        ensure!(
            saved_ga == cfg.grad_accum_steps,
            "resume trainer_state.json grad_accum mismatch: saved {saved_ga}, requested --grad-accum {}",
            cfg.grad_accum_steps
        );
    }
    if let Some(saved_lr) = meta.lr {
        ensure!(
            (saved_lr - cfg.lr).abs() <= 1e-9,
            "resume trainer_state.json lr mismatch: saved {saved_lr:.3e}, requested --lr {:.3e}",
            cfg.lr
        );
    }
    if let Some(saved_min_lr) = meta.min_lr {
        ensure!(
            (saved_min_lr - cfg.min_lr).abs() <= 1e-9,
            "resume trainer_state.json min_lr mismatch: saved {saved_min_lr:.3e}, requested --min-lr {:.3e}",
            cfg.min_lr
        );
    }
    if let Some(saved_wr) = meta.warmup_ratio {
        ensure!(
            (saved_wr - cfg.warmup_ratio).abs() <= 1e-6,
            "resume trainer_state.json warmup_ratio mismatch: saved {saved_wr}, requested --warmup-ratio {}",
            cfg.warmup_ratio
        );
    }
    if let Some(ref saved_hash) = meta.dataset_blake3 {
        let cur_hash = dataset_file_fingerprint(&cfg.dataset_path)?;
        ensure!(
            saved_hash == &cur_hash,
            "resume dataset content mismatch: checkpoint was trained on dataset blake3={}..., current --dataset has blake3={}... (use --init-from to continue on a different dataset)",
            &saved_hash[..saved_hash.len().min(16)],
            &cur_hash[..cur_hash.len().min(16)]
        );
    }

    Ok(meta)
}

#[derive(Deserialize)]
struct ReadStEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

type ReadSafetensorsMap = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

fn read_f32_safetensors(path: &Path) -> Result<ReadSafetensorsMap> {
    let mut f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    let mut header_bytes = vec![0u8; header_len];
    f.read_exact(&mut header_bytes)?;
    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)?;
    let mut body = Vec::new();
    f.read_to_end(&mut body)?;

    let mut out = BTreeMap::new();
    for (k, v) in raw_map {
        if k == "__metadata__" {
            continue;
        }
        let entry: ReadStEntry = serde_json::from_value(v)?;
        ensure!(
            entry.dtype == "F32",
            "expected F32 in trainer state tensor '{k}', got '{}'",
            entry.dtype
        );
        let s = entry.data_offsets[0] as usize;
        let e = entry.data_offsets[1] as usize;
        ensure!(
            e <= body.len() && (e - s).is_multiple_of(4),
            "invalid byte range [{s}..{e}] for '{k}'"
        );
        let slice = &body[s..e];
        let mut vals = Vec::with_capacity((e - s) / 4);
        let (chunks, _) = slice.as_chunks::<4>();
        for &chunk in chunks {
            vals.push(f32::from_le_bytes(chunk));
        }
        out.insert(k, (entry.shape, vals));
    }
    Ok(out)
}

/// Save AdamW moments (`m`, `v`) + step metadata alongside a PEFT checkpoint for exact resume.
pub fn save_trainer_state(
    out_dir: &Path,
    lora: &TrainableLora,
    meta: &TrainerResumeMeta,
) -> Result<()> {
    let mut tensors: Vec<(String, [usize; 2], Vec<f32>)> = Vec::new();
    #[cfg(target_os = "macos")]
    {
        for (bi, blk) in lora.blocks.iter().enumerate() {
            for (slot, lin) in blk.iter_slots() {
                let Some((suffix, _)) = peft_slot_name(slot) else {
                    continue;
                };
                let p = format!("layers.{bi}.{suffix}");
                tensors.push((
                    format!("{p}.ma"),
                    [lin.rank, lin.in_features],
                    lin.ma.as_f32().to_vec(),
                ));
                tensors.push((
                    format!("{p}.va"),
                    [lin.rank, lin.in_features],
                    lin.va.as_f32().to_vec(),
                ));
                tensors.push((
                    format!("{p}.mbt"),
                    [lin.rank, lin.out_features],
                    lin.mbt.as_f32().to_vec(),
                ));
                tensors.push((
                    format!("{p}.vbt"),
                    [lin.rank, lin.out_features],
                    lin.vbt.as_f32().to_vec(),
                ));
            }
        }
        if let Some(ref o) = lora.output {
            tensors.push((
                "lm_head.ma".into(),
                [o.rank, o.in_features],
                o.ma.as_f32().to_vec(),
            ));
            tensors.push((
                "lm_head.va".into(),
                [o.rank, o.in_features],
                o.va.as_f32().to_vec(),
            ));
            tensors.push((
                "lm_head.mbt".into(),
                [o.rank, o.out_features],
                o.mbt.as_f32().to_vec(),
            ));
            tensors.push((
                "lm_head.vbt".into(),
                [o.rank, o.out_features],
                o.vbt.as_f32().to_vec(),
            ));
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (lora, &mut tensors);
        bail!("trainer state save requires macOS");
    }

    write_f32_safetensors(&out_dir.join("trainer_optim.safetensors"), &tensors)?;
    let meta_path = out_dir.join("trainer_state.json");
    let meta_tmp = out_dir.join("trainer_state.json.tmp");
    fs::write(&meta_tmp, serde_json::to_vec_pretty(meta)?)?;
    fs::rename(&meta_tmp, &meta_path)?;
    Ok(())
}

/// Load weights-only PEFT adapter (`adapter_config.json` + `adapter_model.safetensors`) into
/// `lora` (leaving AdamW moments freshly zeroed for a new schedule / continued training run).
pub fn load_init_adapter_weights(init_dir: &Path, lora: &mut TrainableLora) -> Result<()> {
    load_peft_weights_and_optional_optim(init_dir, lora, None, "init-from")
}

/// Restore LoRA weights (from `adapter_model.safetensors`), AdamW moments
/// (from `trainer_optim.safetensors`), and metadata (`trainer_state.json`), failing loudly
/// on any config mismatch, missing tensor, extra unexpected module, or shape mismatch.
pub fn load_resume_checkpoint(
    ckpt_dir: &Path,
    lora: &mut TrainableLora,
) -> Result<TrainerResumeMeta> {
    let optim_path = ckpt_dir.join("trainer_optim.safetensors");
    ensure!(
        optim_path.is_file(),
        "resume checkpoint missing optimizer state '{}' (cannot resume AdamW moments cleanly; use --init-from for weights-only PEFT adapters)",
        optim_path.display()
    );
    let optim_map = read_f32_safetensors(&optim_path)?;

    let meta_path = ckpt_dir.join("trainer_state.json");
    ensure!(
        meta_path.is_file(),
        "resume checkpoint missing trainer metadata '{}'",
        meta_path.display()
    );
    let meta_text = fs::read_to_string(&meta_path)
        .with_context(|| format!("failed to read {}", meta_path.display()))?;
    let meta: TrainerResumeMeta = serde_json::from_str(&meta_text)
        .with_context(|| format!("failed to parse {}", meta_path.display()))?;

    load_peft_weights_and_optional_optim(ckpt_dir, lora, Some(&optim_map), "resume")?;
    Ok(meta)
}

fn load_peft_weights_and_optional_optim(
    ckpt_dir: &Path,
    lora: &mut TrainableLora,
    optim_map: Option<&ReadSafetensorsMap>,
    label: &str,
) -> Result<()> {
    let ac = read_peft_adapter_config(ckpt_dir)?;
    ensure!(
        ac.r == lora.rank,
        "{label} checkpoint rank mismatch: checkpoint has r={}, LoRA has rank={}",
        ac.r,
        lora.rank
    );
    ensure!(
        (ac.lora_alpha - lora.alpha).abs() <= 1e-5,
        "{label} checkpoint alpha mismatch: checkpoint has lora_alpha={}, LoRA has alpha={}",
        ac.lora_alpha,
        lora.alpha
    );
    ensure!(
        ac.use_rslora == lora.use_rslora,
        "{label} checkpoint rslora mismatch: checkpoint has use_rslora={}, LoRA has use_rslora={}",
        ac.use_rslora,
        lora.use_rslora
    );

    let weights_map = read_f32_safetensors(&ckpt_dir.join("adapter_model.safetensors"))?;

    #[cfg(target_os = "macos")]
    {
        let mut expected_weight_tensors = 0usize;
        let mut expected_optim_tensors = 0usize;

        let load_optim_tensor =
            |om: &ReadSafetensorsMap, key: &str, dst: &mut [f32]| -> Result<()> {
                let (_, vals) = om
                    .get(key)
                    .with_context(|| format!("{label} optimizer state missing tensor '{key}'"))?;
                ensure!(
                    vals.len() == dst.len(),
                    "{label} optimizer shape mismatch for '{key}': got {} elems, expected {}",
                    vals.len(),
                    dst.len()
                );
                dst.copy_from_slice(vals);
                Ok(())
            };

        for (bi, blk) in lora.blocks.iter_mut().enumerate() {
            for slot in super::lora_state::TargetModules::all_trunk_slots() {
                let Some(lin) = blk.get_mut(slot) else {
                    continue;
                };
                let Some((suffix, _)) = peft_slot_name(slot) else {
                    continue;
                };
                let ka = format!("base_model.model.model.layers.{bi}.{suffix}.lora_A.weight");
                let kb = format!("base_model.model.model.layers.{bi}.{suffix}.lora_B.weight");
                let (_, va) = weights_map
                    .get(&ka)
                    .with_context(|| format!("{label} checkpoint missing tensor '{ka}'"))?;
                let (_, vb) = weights_map
                    .get(&kb)
                    .with_context(|| format!("{label} checkpoint missing tensor '{kb}'"))?;
                ensure!(
                    va.len() == lin.rank * lin.in_features,
                    "shape mismatch for '{ka}': got {} elems, expected {}",
                    va.len(),
                    lin.rank * lin.in_features
                );
                ensure!(
                    vb.len() == lin.out_features * lin.rank,
                    "shape mismatch for '{kb}': got {} elems, expected {}",
                    vb.len(),
                    lin.out_features * lin.rank
                );
                lin.a.as_f32_mut().copy_from_slice(va);
                let bt = transpose_f32(vb, lin.out_features, lin.rank);
                lin.bt.as_f32_mut().copy_from_slice(&bt);
                expected_weight_tensors += 2;

                if let Some(om) = optim_map {
                    let p = format!("layers.{bi}.{suffix}");
                    load_optim_tensor(om, &format!("{p}.ma"), lin.ma.as_f32_mut())?;
                    load_optim_tensor(om, &format!("{p}.va"), lin.va.as_f32_mut())?;
                    load_optim_tensor(om, &format!("{p}.mbt"), lin.mbt.as_f32_mut())?;
                    load_optim_tensor(om, &format!("{p}.vbt"), lin.vbt.as_f32_mut())?;
                    expected_optim_tensors += 4;
                }
            }
        }
        if let Some(ref mut o) = lora.output {
            let ka = "base_model.model.lm_head.lora_A.weight";
            let kb = "base_model.model.lm_head.lora_B.weight";
            let (_, va) = weights_map
                .get(ka)
                .with_context(|| format!("{label} checkpoint missing tensor '{ka}' (checkpoint was not trained with --train-lm-head)"))?;
            let (_, vb) = weights_map
                .get(kb)
                .with_context(|| format!("{label} checkpoint missing tensor '{kb}' (checkpoint was not trained with --train-lm-head)"))?;
            ensure!(
                va.len() == o.rank * o.in_features,
                "shape mismatch for '{ka}': got {} elems, expected {}",
                va.len(),
                o.rank * o.in_features
            );
            ensure!(
                vb.len() == o.out_features * o.rank,
                "shape mismatch for '{kb}': got {} elems, expected {}",
                vb.len(),
                o.out_features * o.rank
            );
            o.a.as_f32_mut().copy_from_slice(va);
            let bt = transpose_f32(vb, o.out_features, o.rank);
            o.bt.as_f32_mut().copy_from_slice(&bt);
            expected_weight_tensors += 2;

            if let Some(om) = optim_map {
                load_optim_tensor(om, "lm_head.ma", o.ma.as_f32_mut())?;
                load_optim_tensor(om, "lm_head.va", o.va.as_f32_mut())?;
                load_optim_tensor(om, "lm_head.mbt", o.mbt.as_f32_mut())?;
                load_optim_tensor(om, "lm_head.vbt", o.vbt.as_f32_mut())?;
                expected_optim_tensors += 4;
            }
        }

        ensure!(
            weights_map.len() == expected_weight_tensors,
            "{label} checkpoint target-modules mismatch: checkpoint contains {} weight tensors, but current --target-modules expects {} (ensure --target-modules and --train-lm-head match the checkpoint)",
            weights_map.len(),
            expected_weight_tensors
        );
        if let Some(om) = optim_map {
            ensure!(
                om.len() == expected_optim_tensors,
                "{label} optimizer state tensor-count mismatch: checkpoint contains {} optimizer tensors, expected {}",
                om.len(),
                expected_optim_tensors
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (weights_map, optim_map, lora, label);
        bail!("checkpoint loading requires macOS");
    }

    Ok(())
}
