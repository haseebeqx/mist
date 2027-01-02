//! Strict IEEE-754 F32 AdamW optimizer, cosine LR schedule, and global L2 gradient clipping.

use std::f64::consts::PI;

use super::lora_state::TrainableLora;

/// Learning rate schedule configuration.
#[derive(Debug, Clone, Copy)]
pub struct LrSchedule {
    pub peak_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl LrSchedule {
    pub fn lr_at(&self, step: usize) -> f32 {
        let step1 = step + 1;
        if self.warmup_steps > 0 && step1 <= self.warmup_steps {
            return self.peak_lr * (step1 as f32 / self.warmup_steps as f32);
        }
        if self.total_steps <= self.warmup_steps {
            return self.peak_lr;
        }
        let progress = ((step1 - self.warmup_steps) as f64
            / (self.total_steps - self.warmup_steps).max(1) as f64)
            .clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (PI * progress).cos());
        (self.min_lr as f64 + (self.peak_lr as f64 - self.min_lr as f64) * cosine) as f32
    }
}

/// Decoupled F32 AdamW optimizer matching Unsloth's MoE stability recommendation
/// (full-precision F32 moments instead of 8-bit states).
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
        }
    }
}

/// Compute global L2 norm across all accumulated LoRA gradients (in strict F64).
pub fn compute_grad_norm(lora: &TrainableLora, grad_div: f32) -> f64 {
    #[cfg(target_os = "macos")]
    {
        let mut sq = 0.0f64;
        let inv = 1.0f64 / grad_div.max(1.0) as f64;
        for l in lora.all_linears() {
            for &g in l.da.as_f32() {
                let v = (g as f64) * inv;
                sq += v * v;
            }
            for &g in l.dbt.as_f32() {
                let v = (g as f64) * inv;
                sq += v * v;
            }
        }
        sq.sqrt()
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (lora, grad_div);
        0.0
    }
}

/// Execute one fused GPU AdamW step on all trainable LoRA factors, clearing gradients to zero.
/// Returns the pre-clipping global gradient L2 norm.
pub fn adamw_step(
    lora: &mut TrainableLora,
    cfg: &AdamWConfig,
    lr: f32,
    step_num: usize,
    grad_accum_steps: usize,
) -> f64 {
    let grad_div = grad_accum_steps.max(1) as f32;
    let grad_norm = compute_grad_norm(lora, grad_div);
    let clip_coeff = if cfg.max_grad_norm > 0.0 && grad_norm > cfg.max_grad_norm as f64 {
        (cfg.max_grad_norm as f64 / (grad_norm + 1e-12)) as f32
    } else {
        1.0f32
    };
    let grad_scale = clip_coeff / grad_div;

    let t = (step_num + 1) as i32;
    let bc1_inv = (1.0f64 / (1.0 - (cfg.beta1 as f64).powi(t))) as f32;
    let bc2_inv = (1.0f64 / (1.0 - (cfg.beta2 as f64).powi(t))) as f32;

    #[cfg(target_os = "macos")]
    {
        use crate::metal::*;
        unsafe {
            mist_mtl_begin_batch();
            for l in lora.all_linears_mut() {
                let n_a = (l.rank * l.in_features) as u32;
                let n_b = (l.rank * l.out_features) as u32;
                mist_mtl_enc_train_adamw_step(
                    l.a.raw(),
                    l.da.raw(),
                    l.ma.raw(),
                    l.va.raw(),
                    n_a,
                    lr,
                    cfg.beta1,
                    cfg.beta2,
                    cfg.eps,
                    cfg.weight_decay,
                    bc1_inv,
                    bc2_inv,
                    grad_scale,
                );
                mist_mtl_enc_train_adamw_step(
                    l.bt.raw(),
                    l.dbt.raw(),
                    l.mbt.raw(),
                    l.vbt.raw(),
                    n_b,
                    lr,
                    cfg.beta1,
                    cfg.beta2,
                    cfg.eps,
                    cfg.weight_decay,
                    bc1_inv,
                    bc2_inv,
                    grad_scale,
                );
            }
            mist_mtl_commit_and_wait();
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (lr, bc1_inv, bc2_inv, grad_scale);
    }

    grad_norm
}
