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

/// Persisted trainer progress metadata for resuming interrupted runs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainerResumeMeta {
    pub step: usize,
    pub epoch: usize,
    pub sample_cursor: usize,
    pub total_tokens_seen: u64,
    pub best_eval_loss: Option<f64>,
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

/// Restore LoRA weights (from `adapter_model.safetensors`) and optional AdamW moments + metadata.
pub fn load_resume_checkpoint(
    ckpt_dir: &Path,
    lora: &mut TrainableLora,
) -> Result<TrainerResumeMeta> {
    let weights_map = read_f32_safetensors(&ckpt_dir.join("adapter_model.safetensors"))?;
    let optim_path = ckpt_dir.join("trainer_optim.safetensors");
    let optim_map = if optim_path.is_file() {
        Some(read_f32_safetensors(&optim_path)?)
    } else {
        None
    };

    #[cfg(target_os = "macos")]
    {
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
                    .with_context(|| format!("resume checkpoint missing tensor '{ka}'"))?;
                let (_, vb) = weights_map
                    .get(&kb)
                    .with_context(|| format!("resume checkpoint missing tensor '{kb}'"))?;
                ensure!(
                    va.len() == lin.rank * lin.in_features,
                    "shape mismatch for '{ka}'"
                );
                ensure!(
                    vb.len() == lin.out_features * lin.rank,
                    "shape mismatch for '{kb}'"
                );
                lin.a.as_f32_mut().copy_from_slice(va);
                let bt = transpose_f32(vb, lin.out_features, lin.rank);
                lin.bt.as_f32_mut().copy_from_slice(&bt);

                if let Some(ref om) = optim_map {
                    let p = format!("layers.{bi}.{suffix}");
                    if let Some((_, v)) = om.get(&format!("{p}.ma")) {
                        lin.ma.as_f32_mut().copy_from_slice(v);
                    }
                    if let Some((_, v)) = om.get(&format!("{p}.va")) {
                        lin.va.as_f32_mut().copy_from_slice(v);
                    }
                    if let Some((_, v)) = om.get(&format!("{p}.mbt")) {
                        lin.mbt.as_f32_mut().copy_from_slice(v);
                    }
                    if let Some((_, v)) = om.get(&format!("{p}.vbt")) {
                        lin.vbt.as_f32_mut().copy_from_slice(v);
                    }
                }
            }
        }
        if let Some(ref mut o) = lora.output {
            let ka = "base_model.model.lm_head.lora_A.weight";
            let kb = "base_model.model.lm_head.lora_B.weight";
            if let (Some((_, va)), Some((_, vb))) = (weights_map.get(ka), weights_map.get(kb)) {
                o.a.as_f32_mut().copy_from_slice(va);
                let bt = transpose_f32(vb, o.out_features, o.rank);
                o.bt.as_f32_mut().copy_from_slice(&bt);
            }
            if let Some(ref om) = optim_map {
                if let Some((_, v)) = om.get("lm_head.ma") {
                    o.ma.as_f32_mut().copy_from_slice(v);
                }
                if let Some((_, v)) = om.get("lm_head.va") {
                    o.va.as_f32_mut().copy_from_slice(v);
                }
                if let Some((_, v)) = om.get("lm_head.mbt") {
                    o.mbt.as_f32_mut().copy_from_slice(v);
                }
                if let Some((_, v)) = om.get("lm_head.vbt") {
                    o.vbt.as_f32_mut().copy_from_slice(v);
                }
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (weights_map, optim_map, lora);
        bail!("resume checkpoint loading requires macOS");
    }

    let meta_path = ckpt_dir.join("trainer_state.json");
    if meta_path.is_file() {
        let text = fs::read_to_string(&meta_path)?;
        Ok(serde_json::from_str(&text)?)
    } else {
        Ok(TrainerResumeMeta {
            step: 0,
            epoch: 0,
            sample_cursor: 0,
            total_tokens_seen: 0,
            best_eval_loss: None,
        })
    }
}
