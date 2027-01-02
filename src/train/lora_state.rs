//! Trainable F32 LoRA adapter state with zero-copy UMA Metal buffers and `MemoryManager` accounting.

use anyhow::{bail, ensure, Result};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::config::{BlockSpec, FfnKind, MistralParams, MixerKind};
use crate::lora::LoraBlockSlot;
use crate::memory::{self, MemoryAccount};
use crate::metal::MtlBuf;

/// High-level target module preset for LoRA training.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetModules {
    /// All differentiable BF16 trunk projections (GDP, DSA Q/K/V/O, Dense FFN, MoE down/up/shared).
    /// Excludes non-differentiable DSA Lightning Indexer and freezes MoE router `gate` for stability.
    AllTrunk,
    /// Mixer projections only (GDP + DSA Q/K/V/O).
    AttnOnly,
    /// FFN & MoE latent/shared projections only (Dense W1/W2 + MoE down/up/shared).
    MoeTrunk,
    /// Explicit set of block slots plus optional LM head.
    Custom {
        slots: Vec<LoraBlockSlot>,
        train_lm_head: bool,
    },
}

impl TargetModules {
    /// Parse a CLI `--target-modules` spec (`all-trunk`, `attn-only`, `moe-trunk`, or comma-separated names).
    pub fn parse(raw: &str, train_lm_head_flag: bool) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("all-trunk") || trimmed.eq_ignore_ascii_case("all") {
            return Ok(if train_lm_head_flag {
                Self::Custom {
                    slots: Self::all_trunk_slots(),
                    train_lm_head: true,
                }
            } else {
                Self::AllTrunk
            });
        }
        if trimmed.eq_ignore_ascii_case("attn-only") || trimmed.eq_ignore_ascii_case("attn") {
            return Ok(if train_lm_head_flag {
                Self::Custom {
                    slots: Self::attn_only_slots(),
                    train_lm_head: true,
                }
            } else {
                Self::AttnOnly
            });
        }
        if trimmed.eq_ignore_ascii_case("moe-trunk") || trimmed.eq_ignore_ascii_case("ffn") {
            return Ok(if train_lm_head_flag {
                Self::Custom {
                    slots: Self::moe_trunk_slots(),
                    train_lm_head: true,
                }
            } else {
                Self::MoeTrunk
            });
        }

        let mut slots = Vec::new();
        let mut lm_head = train_lm_head_flag;
        for part in trimmed.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            match part.to_ascii_lowercase().as_str() {
                "q_proj" | "wq" => {
                    slots.push(LoraBlockSlot::GdpWq);
                    slots.push(LoraBlockSlot::DsaWq);
                }
                "k_proj" | "wk" => {
                    slots.push(LoraBlockSlot::GdpWk);
                    slots.push(LoraBlockSlot::DsaWk);
                }
                "v_proj" | "wv" => {
                    slots.push(LoraBlockSlot::GdpWv);
                    slots.push(LoraBlockSlot::DsaWv);
                }
                "o_proj" | "wo" => {
                    slots.push(LoraBlockSlot::GdpWo);
                    slots.push(LoraBlockSlot::DsaWo);
                }
                "b_proj" | "w_beta" => slots.push(LoraBlockSlot::GdpWBeta),
                "a_proj" | "w_decay" => slots.push(LoraBlockSlot::GdpWDecay),
                "g_proj" | "wo_gate" => slots.push(LoraBlockSlot::GdpWoGate),
                "dense_w1" | "w1" => slots.push(LoraBlockSlot::DenseW1),
                "dense_w2" | "w2" => slots.push(LoraBlockSlot::DenseW2),
                "down_proj" | "routed_expert_down_proj" => slots.push(LoraBlockSlot::MoeDownProj),
                "up_proj" | "routed_expert_up_proj" => slots.push(LoraBlockSlot::MoeUpProj),
                "shared_w1" | "shared_up_proj" => slots.push(LoraBlockSlot::MoeSharedW1),
                "shared_w2" | "shared_down_proj" => slots.push(LoraBlockSlot::MoeSharedW2),
                "lm_head" | "output" => lm_head = true,
                "gate" | "moe_gate" => {
                    bail!("MoE router 'gate' is frozen in v1 for routing stability and single-pass MXFP4 backward")
                }
                other => {
                    bail!(
                        "unrecognized target module '{other}' (supported presets: all-trunk, attn-only, moe-trunk; or CSV of q_proj,k_proj,v_proj,o_proj,b_proj,a_proj,g_proj,dense_w1,dense_w2,down_proj,up_proj,shared_w1,shared_w2,lm_head)"
                    )
                }
            }
        }
        ensure!(
            !slots.is_empty() || lm_head,
            "target-modules must select at least one trainable projection"
        );
        Ok(Self::Custom {
            slots,
            train_lm_head: lm_head,
        })
    }

    pub fn all_trunk_slots() -> Vec<LoraBlockSlot> {
        vec![
            LoraBlockSlot::GdpWq,
            LoraBlockSlot::GdpWk,
            LoraBlockSlot::GdpWv,
            LoraBlockSlot::GdpWBeta,
            LoraBlockSlot::GdpWDecay,
            LoraBlockSlot::GdpWoGate,
            LoraBlockSlot::GdpWo,
            LoraBlockSlot::DsaWq,
            LoraBlockSlot::DsaWk,
            LoraBlockSlot::DsaWv,
            LoraBlockSlot::DsaWo,
            LoraBlockSlot::DenseW1,
            LoraBlockSlot::DenseW2,
            LoraBlockSlot::MoeDownProj,
            LoraBlockSlot::MoeUpProj,
            LoraBlockSlot::MoeSharedW1,
            LoraBlockSlot::MoeSharedW2,
        ]
    }

    pub fn attn_only_slots() -> Vec<LoraBlockSlot> {
        vec![
            LoraBlockSlot::GdpWq,
            LoraBlockSlot::GdpWk,
            LoraBlockSlot::GdpWv,
            LoraBlockSlot::GdpWBeta,
            LoraBlockSlot::GdpWDecay,
            LoraBlockSlot::GdpWoGate,
            LoraBlockSlot::GdpWo,
            LoraBlockSlot::DsaWq,
            LoraBlockSlot::DsaWk,
            LoraBlockSlot::DsaWv,
            LoraBlockSlot::DsaWo,
        ]
    }

    pub fn moe_trunk_slots() -> Vec<LoraBlockSlot> {
        vec![
            LoraBlockSlot::DenseW1,
            LoraBlockSlot::DenseW2,
            LoraBlockSlot::MoeDownProj,
            LoraBlockSlot::MoeUpProj,
            LoraBlockSlot::MoeSharedW1,
            LoraBlockSlot::MoeSharedW2,
        ]
    }

    pub fn includes_slot(&self, slot: LoraBlockSlot) -> bool {
        match self {
            Self::AllTrunk => Self::all_trunk_slots().contains(&slot),
            Self::AttnOnly => Self::attn_only_slots().contains(&slot),
            Self::MoeTrunk => Self::moe_trunk_slots().contains(&slot),
            Self::Custom { slots, .. } => slots.contains(&slot),
        }
    }

    pub fn includes_lm_head(&self) -> bool {
        match self {
            Self::Custom { train_lm_head, .. } => *train_lm_head,
            _ => false,
        }
    }

    /// Canonical sorted slot identifiers persisted in `trainer_state.json` for upfront resume validation.
    pub fn canonical_slot_names(&self) -> Vec<String> {
        let mut names = std::collections::BTreeSet::new();
        for slot in Self::all_trunk_slots() {
            if self.includes_slot(slot) {
                if let Some((suffix, _)) = super::export::peft_slot_name(slot) {
                    names.insert(suffix.to_string());
                }
            }
        }
        if self.includes_lm_head() {
            names.insert("lm_head".to_string());
        }
        names.into_iter().collect()
    }

    /// Set of PEFT short `target_modules` names (matching `adapter_config.json`) allowed by this selection.
    pub fn allowed_peft_short_names(&self) -> std::collections::BTreeSet<String> {
        let mut names = std::collections::BTreeSet::new();
        for slot in Self::all_trunk_slots() {
            if self.includes_slot(slot) {
                if let Some((_, short)) = super::export::peft_slot_name(slot) {
                    names.insert(short.to_string());
                }
            }
        }
        if self.includes_lm_head() {
            names.insert("lm_head".to_string());
        }
        names
    }
}

/// One trainable low-rank linear adapter `y += scale * (x @ A^T) @ B^T` with its gradients & AdamW moments.
pub struct TrainableLoraLinear {
    pub a: MtlBuf,   // [rank, in_features]
    pub bt: MtlBuf,  // [rank, out_features]
    pub da: MtlBuf,  // [rank, in_features]
    pub dbt: MtlBuf, // [rank, out_features]
    pub ma: MtlBuf,  // [rank, in_features]
    pub va: MtlBuf,  // [rank, in_features]
    pub mbt: MtlBuf, // [rank, out_features]
    pub vbt: MtlBuf, // [rank, out_features]
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scale: f32,
}

impl TrainableLoraLinear {
    pub fn new(
        rank: usize,
        in_features: usize,
        out_features: usize,
        alpha: f32,
        use_rslora: bool,
        rng: &mut ChaCha8Rng,
    ) -> Result<Self> {
        ensure!(rank > 0, "LoRA rank must be >= 1");
        let scale = if use_rslora {
            alpha / (rank as f32).sqrt()
        } else {
            alpha / (rank as f32)
        };
        let n_a = rank * in_features;
        let n_b = rank * out_features;

        // PEFT / PyTorch kaiming_uniform_(a = sqrt(5)) -> bound = 1 / sqrt(in_features)
        let bound = 1.0f32 / (in_features as f32).sqrt();
        let mut a_host = vec![0.0f32; n_a];
        for v in &mut a_host {
            *v = rng.gen_range(-bound..bound);
        }
        let zeros_a = vec![0.0f32; n_a];
        let zeros_b = vec![0.0f32; n_b];

        let alloc_err = |what: &str| anyhow::anyhow!("failed to allocate Metal buffer for {what}");
        Ok(Self {
            a: MtlBuf::from_f32(&a_host).ok_or_else(|| alloc_err("LoRA A"))?,
            bt: MtlBuf::from_f32(&zeros_b).ok_or_else(|| alloc_err("LoRA B^T"))?,
            da: MtlBuf::from_f32(&zeros_a).ok_or_else(|| alloc_err("LoRA dA"))?,
            dbt: MtlBuf::from_f32(&zeros_b).ok_or_else(|| alloc_err("LoRA dB^T"))?,
            ma: MtlBuf::from_f32(&zeros_a).ok_or_else(|| alloc_err("LoRA m_A"))?,
            va: MtlBuf::from_f32(&zeros_a).ok_or_else(|| alloc_err("LoRA v_A"))?,
            mbt: MtlBuf::from_f32(&zeros_b).ok_or_else(|| alloc_err("LoRA m_B^T"))?,
            vbt: MtlBuf::from_f32(&zeros_b).ok_or_else(|| alloc_err("LoRA v_B^T"))?,
            rank,
            in_features,
            out_features,
            scale,
        })
    }

    #[inline]
    pub fn param_count(&self) -> usize {
        self.rank * (self.in_features + self.out_features)
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        // 4 F32 buffers per factor (param, grad, m, v)
        (self.param_count() as u64) * 4 * 4
    }

    pub fn zero_grad(&mut self) {
        #[cfg(target_os = "macos")]
        {
            self.da.as_f32_mut().fill(0.0);
            self.dbt.as_f32_mut().fill(0.0);
        }
    }
}

/// Per-block collection of optional trainable LoRA linear projections.
#[derive(Default)]
pub struct TrainableBlockLora {
    pub gdp_wq: Option<TrainableLoraLinear>,
    pub gdp_wk: Option<TrainableLoraLinear>,
    pub gdp_wv: Option<TrainableLoraLinear>,
    pub gdp_w_beta: Option<TrainableLoraLinear>,
    pub gdp_w_decay: Option<TrainableLoraLinear>,
    pub gdp_wo_gate: Option<TrainableLoraLinear>,
    pub gdp_wo: Option<TrainableLoraLinear>,

    pub dsa_wq: Option<TrainableLoraLinear>,
    pub dsa_wk: Option<TrainableLoraLinear>,
    pub dsa_wv: Option<TrainableLoraLinear>,
    pub dsa_wo: Option<TrainableLoraLinear>,

    pub dense_w1: Option<TrainableLoraLinear>,
    pub dense_w2: Option<TrainableLoraLinear>,

    pub moe_down_proj: Option<TrainableLoraLinear>,
    pub moe_up_proj: Option<TrainableLoraLinear>,
    pub moe_shared_w1: Option<TrainableLoraLinear>,
    pub moe_shared_w2: Option<TrainableLoraLinear>,
}

impl TrainableBlockLora {
    pub fn get(&self, slot: LoraBlockSlot) -> Option<&TrainableLoraLinear> {
        match slot {
            LoraBlockSlot::GdpWq => self.gdp_wq.as_ref(),
            LoraBlockSlot::GdpWk => self.gdp_wk.as_ref(),
            LoraBlockSlot::GdpWv => self.gdp_wv.as_ref(),
            LoraBlockSlot::GdpWBeta => self.gdp_w_beta.as_ref(),
            LoraBlockSlot::GdpWDecay => self.gdp_w_decay.as_ref(),
            LoraBlockSlot::GdpWoGate => self.gdp_wo_gate.as_ref(),
            LoraBlockSlot::GdpWo => self.gdp_wo.as_ref(),
            LoraBlockSlot::DsaWq => self.dsa_wq.as_ref(),
            LoraBlockSlot::DsaWk => self.dsa_wk.as_ref(),
            LoraBlockSlot::DsaWv => self.dsa_wv.as_ref(),
            LoraBlockSlot::DsaWo => self.dsa_wo.as_ref(),
            LoraBlockSlot::DenseW1 => self.dense_w1.as_ref(),
            LoraBlockSlot::DenseW2 => self.dense_w2.as_ref(),
            LoraBlockSlot::MoeDownProj => self.moe_down_proj.as_ref(),
            LoraBlockSlot::MoeUpProj => self.moe_up_proj.as_ref(),
            LoraBlockSlot::MoeSharedW1 => self.moe_shared_w1.as_ref(),
            LoraBlockSlot::MoeSharedW2 => self.moe_shared_w2.as_ref(),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, slot: LoraBlockSlot) -> Option<&mut TrainableLoraLinear> {
        match slot {
            LoraBlockSlot::GdpWq => self.gdp_wq.as_mut(),
            LoraBlockSlot::GdpWk => self.gdp_wk.as_mut(),
            LoraBlockSlot::GdpWv => self.gdp_wv.as_mut(),
            LoraBlockSlot::GdpWBeta => self.gdp_w_beta.as_mut(),
            LoraBlockSlot::GdpWDecay => self.gdp_w_decay.as_mut(),
            LoraBlockSlot::GdpWoGate => self.gdp_wo_gate.as_mut(),
            LoraBlockSlot::GdpWo => self.gdp_wo.as_mut(),
            LoraBlockSlot::DsaWq => self.dsa_wq.as_mut(),
            LoraBlockSlot::DsaWk => self.dsa_wk.as_mut(),
            LoraBlockSlot::DsaWv => self.dsa_wv.as_mut(),
            LoraBlockSlot::DsaWo => self.dsa_wo.as_mut(),
            LoraBlockSlot::DenseW1 => self.dense_w1.as_mut(),
            LoraBlockSlot::DenseW2 => self.dense_w2.as_mut(),
            LoraBlockSlot::MoeDownProj => self.moe_down_proj.as_mut(),
            LoraBlockSlot::MoeUpProj => self.moe_up_proj.as_mut(),
            LoraBlockSlot::MoeSharedW1 => self.moe_shared_w1.as_mut(),
            LoraBlockSlot::MoeSharedW2 => self.moe_shared_w2.as_mut(),
            _ => None,
        }
    }

    fn set_slot(&mut self, slot: LoraBlockSlot, val: TrainableLoraLinear) {
        match slot {
            LoraBlockSlot::GdpWq => self.gdp_wq = Some(val),
            LoraBlockSlot::GdpWk => self.gdp_wk = Some(val),
            LoraBlockSlot::GdpWv => self.gdp_wv = Some(val),
            LoraBlockSlot::GdpWBeta => self.gdp_w_beta = Some(val),
            LoraBlockSlot::GdpWDecay => self.gdp_w_decay = Some(val),
            LoraBlockSlot::GdpWoGate => self.gdp_wo_gate = Some(val),
            LoraBlockSlot::GdpWo => self.gdp_wo = Some(val),
            LoraBlockSlot::DsaWq => self.dsa_wq = Some(val),
            LoraBlockSlot::DsaWk => self.dsa_wk = Some(val),
            LoraBlockSlot::DsaWv => self.dsa_wv = Some(val),
            LoraBlockSlot::DsaWo => self.dsa_wo = Some(val),
            LoraBlockSlot::DenseW1 => self.dense_w1 = Some(val),
            LoraBlockSlot::DenseW2 => self.dense_w2 = Some(val),
            LoraBlockSlot::MoeDownProj => self.moe_down_proj = Some(val),
            LoraBlockSlot::MoeUpProj => self.moe_up_proj = Some(val),
            LoraBlockSlot::MoeSharedW1 => self.moe_shared_w1 = Some(val),
            LoraBlockSlot::MoeSharedW2 => self.moe_shared_w2 = Some(val),
            _ => {}
        }
    }

    pub fn iter_slots(&self) -> impl Iterator<Item = (LoraBlockSlot, &TrainableLoraLinear)> {
        TargetModules::all_trunk_slots()
            .into_iter()
            .filter_map(|s| self.get(s).map(|l| (s, l)))
    }

    pub fn iter_mut(&mut self) -> Vec<&mut TrainableLoraLinear> {
        let mut out = Vec::new();
        for opt in [
            &mut self.gdp_wq,
            &mut self.gdp_wk,
            &mut self.gdp_wv,
            &mut self.gdp_w_beta,
            &mut self.gdp_w_decay,
            &mut self.gdp_wo_gate,
            &mut self.gdp_wo,
            &mut self.dsa_wq,
            &mut self.dsa_wk,
            &mut self.dsa_wv,
            &mut self.dsa_wo,
            &mut self.dense_w1,
            &mut self.dense_w2,
            &mut self.moe_down_proj,
            &mut self.moe_up_proj,
            &mut self.moe_shared_w1,
            &mut self.moe_shared_w2,
        ] {
            if let Some(l) = opt.as_mut() {
                out.push(l);
            }
        }
        out
    }
}

/// Complete trainable LoRA adapter set attached to a `NemoChonkModel`.
pub struct TrainableLora {
    pub rank: usize,
    pub alpha: f32,
    pub use_rslora: bool,
    pub blocks: Vec<TrainableBlockLora>,
    pub output: Option<TrainableLoraLinear>,
    charged_bytes: u64,
}

impl TrainableLora {
    /// Estimate total unified memory bytes (weights + grads + F32 AdamW `m`/`v`) without allocating GPU buffers.
    pub fn estimate_bytes(
        params: &MistralParams,
        blocks_spec: &[BlockSpec],
        targets: &TargetModules,
        rank: usize,
    ) -> u64 {
        let dim = params.dim;
        let h = params.gdp.n_qk_heads;
        let d = params.gdp.qk_head_dim;
        let v = params.gdp.v_head_dim;
        let r = params.gdp.num_householder;
        let nh = params.n_heads;
        let hd = params.head_dim;
        let lat = params.moe.expert_latent_dim;
        let eh = params.moe.expert_hidden_dim;

        let mut total_params = 0u64;
        for spec in blocks_spec {
            let mut add = |slot: LoraBlockSlot, in_f: usize, out_f: usize| {
                if targets.includes_slot(slot) {
                    total_params =
                        total_params.saturating_add((rank as u64) * ((in_f + out_f) as u64));
                }
            };
            match spec.mixer {
                MixerKind::Gdp => {
                    add(LoraBlockSlot::GdpWq, dim, h * d);
                    add(LoraBlockSlot::GdpWk, dim, h * r * d);
                    add(LoraBlockSlot::GdpWv, dim, h * r * v);
                    add(LoraBlockSlot::GdpWBeta, dim, h * r);
                    add(LoraBlockSlot::GdpWDecay, dim, h);
                    add(LoraBlockSlot::GdpWoGate, dim, h * v);
                    add(LoraBlockSlot::GdpWo, h * v, dim);
                }
                MixerKind::Dsa => {
                    add(LoraBlockSlot::DsaWq, dim, nh * hd);
                    add(LoraBlockSlot::DsaWk, dim, hd);
                    add(LoraBlockSlot::DsaWv, dim, hd);
                    add(LoraBlockSlot::DsaWo, nh * hd, dim);
                }
            }
            match spec.ffn {
                FfnKind::None => {}
                FfnKind::Dense => {
                    add(LoraBlockSlot::DenseW1, dim, params.hidden_dim);
                    add(LoraBlockSlot::DenseW2, params.hidden_dim, dim);
                }
                FfnKind::Moe => {
                    add(LoraBlockSlot::MoeDownProj, dim, lat);
                    add(LoraBlockSlot::MoeUpProj, lat, dim);
                    add(LoraBlockSlot::MoeSharedW1, dim, eh);
                    add(LoraBlockSlot::MoeSharedW2, eh, dim);
                }
            }
        }
        if targets.includes_lm_head() {
            total_params =
                total_params.saturating_add((rank as u64) * ((dim + params.vocab_size) as u64));
        }
        // 4 F32 buffers per factor (param, grad, m, v) = 16 bytes/param
        total_params.saturating_mul(16)
    }

    pub fn new(
        params: &MistralParams,
        blocks_spec: &[BlockSpec],
        targets: &TargetModules,
        rank: usize,
        alpha: f32,
        use_rslora: bool,
        seed: u64,
    ) -> Result<Self> {
        ensure!(rank > 0, "LoRA rank must be >= 1");
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let dim = params.dim;
        let h = params.gdp.n_qk_heads;
        let d = params.gdp.qk_head_dim;
        let v = params.gdp.v_head_dim;
        let r = params.gdp.num_householder;
        let nh = params.n_heads;
        let hd = params.head_dim;
        let lat = params.moe.expert_latent_dim;
        let eh = params.moe.expert_hidden_dim;

        let mut blocks = Vec::with_capacity(blocks_spec.len());
        let mut total_bytes = 0u64;

        for spec in blocks_spec {
            let mut blk = TrainableBlockLora::default();
            let candidates: Vec<(LoraBlockSlot, usize, usize)> = {
                let mut v_slots = Vec::new();
                match spec.mixer {
                    MixerKind::Gdp => {
                        v_slots.push((LoraBlockSlot::GdpWq, dim, h * d));
                        v_slots.push((LoraBlockSlot::GdpWk, dim, h * r * d));
                        v_slots.push((LoraBlockSlot::GdpWv, dim, h * r * v));
                        v_slots.push((LoraBlockSlot::GdpWBeta, dim, h * r));
                        v_slots.push((LoraBlockSlot::GdpWDecay, dim, h));
                        v_slots.push((LoraBlockSlot::GdpWoGate, dim, h * v));
                        v_slots.push((LoraBlockSlot::GdpWo, h * v, dim));
                    }
                    MixerKind::Dsa => {
                        v_slots.push((LoraBlockSlot::DsaWq, dim, nh * hd));
                        v_slots.push((LoraBlockSlot::DsaWk, dim, hd));
                        v_slots.push((LoraBlockSlot::DsaWv, dim, hd));
                        v_slots.push((LoraBlockSlot::DsaWo, nh * hd, dim));
                    }
                }
                match spec.ffn {
                    FfnKind::None => {}
                    FfnKind::Dense => {
                        v_slots.push((LoraBlockSlot::DenseW1, dim, params.hidden_dim));
                        v_slots.push((LoraBlockSlot::DenseW2, params.hidden_dim, dim));
                    }
                    FfnKind::Moe => {
                        v_slots.push((LoraBlockSlot::MoeDownProj, dim, lat));
                        v_slots.push((LoraBlockSlot::MoeUpProj, lat, dim));
                        v_slots.push((LoraBlockSlot::MoeSharedW1, dim, eh));
                        v_slots.push((LoraBlockSlot::MoeSharedW2, eh, dim));
                    }
                }
                v_slots
            };

            for (slot, in_f, out_f) in candidates {
                if targets.includes_slot(slot) {
                    let lin =
                        TrainableLoraLinear::new(rank, in_f, out_f, alpha, use_rslora, &mut rng)?;
                    total_bytes = total_bytes.saturating_add(lin.total_bytes());
                    blk.set_slot(slot, lin);
                }
            }
            blocks.push(blk);
        }

        let output = if targets.includes_lm_head() {
            let lin = TrainableLoraLinear::new(
                rank,
                dim,
                params.vocab_size,
                alpha,
                use_rslora,
                &mut rng,
            )?;
            total_bytes = total_bytes.saturating_add(lin.total_bytes());
            Some(lin)
        } else {
            None
        };

        memory::adopt_global(MemoryAccount::Backend, total_bytes, "TrainableLora")?;

        Ok(Self {
            rank,
            alpha,
            use_rslora,
            blocks,
            output,
            charged_bytes: total_bytes,
        })
    }

    #[inline]
    pub fn block_slot(
        &self,
        block_idx: usize,
        slot: LoraBlockSlot,
    ) -> Option<&TrainableLoraLinear> {
        self.blocks.get(block_idx).and_then(|b| b.get(slot))
    }

    pub fn total_params(&self) -> usize {
        let mut n = self.output.as_ref().map_or(0, |o| o.param_count());
        for b in &self.blocks {
            for (_, l) in b.iter_slots() {
                n += l.param_count();
            }
        }
        n
    }

    pub fn num_modules(&self) -> usize {
        let mut n = usize::from(self.output.is_some());
        for b in &self.blocks {
            n += b.iter_slots().count();
        }
        n
    }

    pub fn total_bytes(&self) -> u64 {
        self.charged_bytes
    }

    pub fn zero_grad(&mut self) {
        for b in &mut self.blocks {
            for l in b.iter_mut() {
                l.zero_grad();
            }
        }
        if let Some(ref mut o) = self.output {
            o.zero_grad();
        }
    }

    pub fn all_linears_mut(&mut self) -> Vec<&mut TrainableLoraLinear> {
        let mut out = Vec::new();
        for b in &mut self.blocks {
            out.extend(b.iter_mut());
        }
        if let Some(ref mut o) = self.output {
            out.push(o);
        }
        out
    }

    pub fn all_linears(&self) -> Vec<&TrainableLoraLinear> {
        let mut out = Vec::new();
        for b in &self.blocks {
            for (_, l) in b.iter_slots() {
                out.push(l);
            }
        }
        if let Some(ref o) = self.output {
            out.push(o);
        }
        out
    }
}

impl Drop for TrainableLora {
    fn drop(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::Backend, self.charged_bytes);
            self.charged_bytes = 0;
        }
    }
}
