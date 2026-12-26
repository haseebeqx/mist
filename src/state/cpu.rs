//! CPU-side recurrent (GDP) and attention (DSA) state plus activation scratch buffers.

use anyhow::{bail, Result};
use half::bf16;

use crate::config::MistralParams;
use crate::memory::{self, MemoryAccount};

/// Recurrent state for one Gated DeltaProduct (`M`) layer (Stage 4: zero-shift ring buffer!).
pub struct GdpLayerState {
    pub conv_len: usize, // conv_kernel_size - 1 = 3
    /// Ring-buffer oldest-slot index (`0..3`) — zero array shifting on every token!
    pub q_head: usize,
    pub k_head: usize,
    pub v_head: usize,
    pub q_conv: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    /// `[n_heads][v_head_dim][qk_head_dim]`
    pub ssm: Vec<f32>,
    /// Bytes charged to the central `State` account for this layer's CPU GDP buffers.
    pub(super) charged_bytes: usize,
}

impl Clone for GdpLayerState {
    fn clone(&self) -> Self {
        Self {
            conv_len: self.conv_len,
            q_head: self.q_head,
            k_head: self.k_head,
            v_head: self.v_head,
            q_conv: self.q_conv.clone(),
            k_conv: self.k_conv.clone(),
            v_conv: self.v_conv.clone(),
            ssm: self.ssm.clone(),
            charged_bytes: 0,
        }
    }
}

impl Drop for GdpLayerState {
    fn drop(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::State, self.charged_bytes as u64);
            self.charged_bytes = 0;
        }
    }
}

impl GdpLayerState {
    pub fn new(p: &MistralParams) -> Result<Self> {
        let conv_len = p.gdp.conv_kernel_size - 1;
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let q_len = conv_len * h * d;
        let k_len = conv_len * h * r * d;
        let v_len = conv_len * h * r * v;
        let ssm_len = h * v * d;
        let planned = (q_len + k_len + v_len + ssm_len) as u64 * 4;
        memory::charge_global(MemoryAccount::State, planned, "CPU GDP state")?;
        let built: Result<Self> = (|| {
            let q_conv = memory::try_vec(q_len, 0.0f32, "CPU GDP q_conv")?;
            let k_conv = memory::try_vec(k_len, 0.0f32, "CPU GDP k_conv")?;
            let v_conv = memory::try_vec(v_len, 0.0f32, "CPU GDP v_conv")?;
            let ssm = memory::try_vec(ssm_len, 0.0f32, "CPU GDP ssm")?;
            let mut st = Self {
                conv_len,
                q_head: 0,
                k_head: 0,
                v_head: 0,
                q_conv,
                k_conv,
                v_conv,
                ssm,
                charged_bytes: 0,
            };
            let actual = st.memory_bytes();
            if actual > planned as usize {
                let extra = (actual - planned as usize) as u64;
                memory::charge_global(MemoryAccount::State, extra, "CPU GDP state")?;
            } else if actual < planned as usize {
                memory::release_global(MemoryAccount::State, (planned as usize - actual) as u64);
            }
            st.charged_bytes = actual;
            Ok(st)
        })();
        if built.is_err() {
            memory::release_global(MemoryAccount::State, planned);
        }
        built
    }

    pub fn new_empty(p: &MistralParams) -> Self {
        Self {
            conv_len: p.gdp.conv_kernel_size - 1,
            q_head: 0,
            k_head: 0,
            v_head: 0,
            q_conv: Vec::new(),
            k_conv: Vec::new(),
            v_conv: Vec::new(),
            ssm: Vec::new(),
            charged_bytes: 0,
        }
    }

    /// Charge already-allocated buffers (e.g. after cloning a snapshot into live CPU state).
    pub fn charge_existing_buffers(&mut self, label: &str) -> Result<()> {
        let bytes = self.memory_bytes();
        if bytes > self.charged_bytes {
            let delta = (bytes - self.charged_bytes) as u64;
            memory::charge_global(MemoryAccount::State, delta, label)?;
            self.charged_bytes = bytes;
        } else if bytes < self.charged_bytes {
            memory::release_global(MemoryAccount::State, (self.charged_bytes - bytes) as u64);
            self.charged_bytes = bytes;
        }
        Ok(())
    }

    pub fn release_buffers(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::State, self.charged_bytes as u64);
            self.charged_bytes = 0;
        }
        self.q_conv.clear();
        self.q_conv.shrink_to_fit();
        self.k_conv.clear();
        self.k_conv.shrink_to_fit();
        self.v_conv.clear();
        self.v_conv.shrink_to_fit();
        self.ssm.clear();
        self.ssm.shrink_to_fit();
    }

    pub fn reset(&mut self) {
        self.q_head = 0;
        self.k_head = 0;
        self.v_head = 0;
        self.q_conv.fill(0.0);
        self.k_conv.fill(0.0);
        self.v_conv.fill(0.0);
        self.ssm.fill(0.0);
    }

    pub fn memory_bytes(&self) -> usize {
        (self.q_conv.capacity()
            + self.k_conv.capacity()
            + self.v_conv.capacity()
            + self.ssm.capacity())
            * 4
    }
}

/// KV + Lightning-Indexer key cache for one DeepSeek Sparse Attention (`*`) MQA layer.
/// Supports both F32 (bit-exact default) and BF16 KV storage (`--kv-bf16`, halves KV RAM!).
/// VAMP-friendly: starts with small initial reserve and grows dynamically on demand.
pub struct DsaLayerState {
    pub len: usize,
    pub head_dim: usize,
    pub idx_head_dim: usize,
    pub kv_bf16: bool,
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub k_cache_bf16: Vec<u16>,
    pub v_cache_bf16: Vec<u16>,
    pub idx_k_cache: Vec<f32>,
    /// Bytes charged to the central `State` account for this layer's CPU KV capacities.
    pub(super) charged_bytes: usize,
}

impl Clone for DsaLayerState {
    fn clone(&self) -> Self {
        Self {
            len: self.len,
            head_dim: self.head_dim,
            idx_head_dim: self.idx_head_dim,
            kv_bf16: self.kv_bf16,
            k_cache: self.k_cache.clone(),
            v_cache: self.v_cache.clone(),
            k_cache_bf16: self.k_cache_bf16.clone(),
            v_cache_bf16: self.v_cache_bf16.clone(),
            idx_k_cache: self.idx_k_cache.clone(),
            // Clones (snapshots/copies) are unaccounted until explicitly charged or reserved.
            charged_bytes: 0,
        }
    }
}

impl Drop for DsaLayerState {
    fn drop(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::State, self.charged_bytes as u64);
            self.charged_bytes = 0;
        }
    }
}

fn grow_cpu_vec_charged<T>(vec: &mut Vec<T>, target_cap: usize, label: &str) -> Result<usize> {
    let old_cap = vec.capacity();
    if old_cap >= target_cap {
        return Ok(0);
    }
    let elem = std::mem::size_of::<T>();
    let delta_bytes = (target_cap - old_cap)
        .checked_mul(elem)
        .ok_or_else(|| anyhow::anyhow!("CPU KV cache size overflow while growing {label}"))?;
    memory::charge_global(MemoryAccount::State, delta_bytes as u64, label)?;
    if vec.try_reserve_exact(target_cap - vec.len()).is_err() {
        memory::release_global(MemoryAccount::State, delta_bytes as u64);
        bail!("failed to allocate {delta_bytes} bytes for {label}");
    }
    let actual_delta = vec.capacity().saturating_sub(old_cap).saturating_mul(elem);
    if actual_delta > delta_bytes {
        let extra = actual_delta - delta_bytes;
        if let Err(e) = memory::charge_global(MemoryAccount::State, extra as u64, label) {
            memory::release_global(MemoryAccount::State, delta_bytes as u64);
            return Err(e);
        }
    } else if actual_delta < delta_bytes {
        memory::release_global(MemoryAccount::State, (delta_bytes - actual_delta) as u64);
    }
    Ok(actual_delta)
}

impl DsaLayerState {
    pub fn new(p: &MistralParams, reserve_tokens: usize, kv_bf16: bool) -> Result<Self> {
        let head_dim = p.head_dim;
        let idx_head_dim = p.dsa.head_dim;
        // VAMP dynamic reserve: cap initial allocation at 512 tokens so short sessions never waste RAM!
        let init_cap = reserve_tokens.min(512);
        let kv_elems = init_cap
            .checked_mul(head_dim)
            .ok_or_else(|| anyhow::anyhow!("CPU DSA KV capacity overflow"))?;
        let idx_elems = init_cap
            .checked_mul(idx_head_dim)
            .ok_or_else(|| anyhow::anyhow!("CPU DSA index capacity overflow"))?;
        let bytes = if kv_bf16 {
            (kv_elems * 2 * 2 + idx_elems * 4) as u64
        } else {
            (kv_elems * 2 * 4 + idx_elems * 4) as u64
        };
        memory::charge_global(MemoryAccount::State, bytes, "CPU DSA cache init")?;
        let mut st = Self {
            len: 0,
            head_dim,
            idx_head_dim,
            kv_bf16,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_cache_bf16: Vec::new(),
            v_cache_bf16: Vec::new(),
            idx_k_cache: Vec::new(),
            charged_bytes: 0,
        };
        let init_res: Result<()> = (|| {
            if kv_bf16 {
                st.k_cache_bf16 = memory::try_vec_with_capacity(kv_elems, "CPU DSA bf16 K cache")?;
                st.v_cache_bf16 = memory::try_vec_with_capacity(kv_elems, "CPU DSA bf16 V cache")?;
            } else {
                st.k_cache = memory::try_vec_with_capacity(kv_elems, "CPU DSA K cache")?;
                st.v_cache = memory::try_vec_with_capacity(kv_elems, "CPU DSA V cache")?;
            }
            st.idx_k_cache = memory::try_vec_with_capacity(idx_elems, "CPU DSA idx K cache")?;
            Ok(())
        })();
        if let Err(e) = init_res {
            memory::release_global(MemoryAccount::State, bytes);
            return Err(e);
        }
        let actual = st.memory_bytes();
        if actual > bytes as usize {
            let extra = (actual - bytes as usize) as u64;
            if let Err(e) = memory::charge_global(MemoryAccount::State, extra, "CPU DSA cache init")
            {
                memory::release_global(MemoryAccount::State, bytes);
                return Err(e);
            }
        } else if actual < bytes as usize {
            memory::release_global(MemoryAccount::State, (bytes as usize - actual) as u64);
        }
        st.charged_bytes = actual;
        Ok(st)
    }

    /// Ensure CPU KV capacity for at least `needed_tokens`, charging growth to `State` with
    /// reclaim-aware budget checks and fallible allocation.
    pub fn ensure_for_tokens(&mut self, needed_tokens: usize, label: &str) -> Result<()> {
        if needed_tokens == 0 {
            return Ok(());
        }
        let target_tokens = needed_tokens
            .checked_next_power_of_two()
            .unwrap_or(needed_tokens)
            .max(64);
        let kv_cap = target_tokens
            .checked_mul(self.head_dim)
            .ok_or_else(|| anyhow::anyhow!("CPU KV cache capacity overflow"))?;
        let idx_cap = target_tokens
            .checked_mul(self.idx_head_dim)
            .ok_or_else(|| anyhow::anyhow!("CPU index KV capacity overflow"))?;
        if self.kv_bf16 {
            let d = grow_cpu_vec_charged(&mut self.k_cache_bf16, kv_cap, label)?;
            self.charged_bytes = self.charged_bytes.saturating_add(d);
            let d = grow_cpu_vec_charged(&mut self.v_cache_bf16, kv_cap, label)?;
            self.charged_bytes = self.charged_bytes.saturating_add(d);
        } else {
            let d = grow_cpu_vec_charged(&mut self.k_cache, kv_cap, label)?;
            self.charged_bytes = self.charged_bytes.saturating_add(d);
            let d = grow_cpu_vec_charged(&mut self.v_cache, kv_cap, label)?;
            self.charged_bytes = self.charged_bytes.saturating_add(d);
        }
        let d = grow_cpu_vec_charged(&mut self.idx_k_cache, idx_cap, label)?;
        self.charged_bytes = self.charged_bytes.saturating_add(d);
        Ok(())
    }

    /// Charge already-allocated buffers (e.g. after cloning a snapshot into live CPU state).
    pub fn charge_existing_buffers(&mut self, label: &str) -> Result<()> {
        let bytes = self.memory_bytes();
        if bytes == self.charged_bytes {
            return Ok(());
        }
        if bytes > self.charged_bytes {
            let delta = (bytes - self.charged_bytes) as u64;
            memory::charge_global(MemoryAccount::State, delta, label)?;
            self.charged_bytes = bytes;
        } else {
            let delta = (self.charged_bytes - bytes) as u64;
            memory::release_global(MemoryAccount::State, delta);
            self.charged_bytes = bytes;
        }
        Ok(())
    }

    #[inline]
    pub fn push(&mut self, k: &[f32], v: &[f32], idx_k: &[f32]) -> Result<()> {
        self.ensure_for_tokens(self.len + 1, "CPU KV cache growth")?;
        if self.kv_bf16 {
            self.k_cache_bf16
                .extend(k.iter().map(|&x| bf16::from_f32(x).to_bits()));
            self.v_cache_bf16
                .extend(v.iter().map(|&x| bf16::from_f32(x).to_bits()));
        } else {
            self.k_cache.extend_from_slice(k);
            self.v_cache.extend_from_slice(v);
        }
        self.idx_k_cache.extend_from_slice(idx_k);
        self.len += 1;
        Ok(())
    }

    /// Truncate KV cache back to `new_len` (used by Stage 6 speculative rollback!).
    pub fn truncate(&mut self, new_len: usize) {
        if new_len < self.len {
            self.len = new_len;
            if self.kv_bf16 {
                self.k_cache_bf16.truncate(new_len * self.head_dim);
                self.v_cache_bf16.truncate(new_len * self.head_dim);
            } else {
                self.k_cache.truncate(new_len * self.head_dim);
                self.v_cache.truncate(new_len * self.head_dim);
            }
            self.idx_k_cache.truncate(new_len * self.idx_head_dim);
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.k_cache.clear();
        self.v_cache.clear();
        self.k_cache_bf16.clear();
        self.v_cache_bf16.clear();
        self.idx_k_cache.clear();
    }

    /// Release duplicate CPU KV vectors (used on Metal so only ONE single F32 copy lives in UMA!).
    pub fn release_buffers(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::State, self.charged_bytes as u64);
            self.charged_bytes = 0;
        }
        self.k_cache.clear();
        self.k_cache.shrink_to_fit();
        self.v_cache.clear();
        self.v_cache.shrink_to_fit();
        self.k_cache_bf16.clear();
        self.k_cache_bf16.shrink_to_fit();
        self.v_cache_bf16.clear();
        self.v_cache_bf16.shrink_to_fit();
        self.idx_k_cache.clear();
        self.idx_k_cache.shrink_to_fit();
    }

    pub fn clone_fallible_uncharged(&self) -> Result<Self> {
        let mut k_cache = memory::try_vec(self.k_cache.len(), 0.0f32, "snapshot DSA K")?;
        k_cache.copy_from_slice(&self.k_cache);
        let mut v_cache = memory::try_vec(self.v_cache.len(), 0.0f32, "snapshot DSA V")?;
        v_cache.copy_from_slice(&self.v_cache);
        let mut k_cache_bf16 =
            memory::try_vec(self.k_cache_bf16.len(), 0u16, "snapshot DSA bf16 K")?;
        k_cache_bf16.copy_from_slice(&self.k_cache_bf16);
        let mut v_cache_bf16 =
            memory::try_vec(self.v_cache_bf16.len(), 0u16, "snapshot DSA bf16 V")?;
        v_cache_bf16.copy_from_slice(&self.v_cache_bf16);
        let mut idx_k_cache =
            memory::try_vec(self.idx_k_cache.len(), 0.0f32, "snapshot DSA idx K")?;
        idx_k_cache.copy_from_slice(&self.idx_k_cache);
        Ok(Self {
            len: self.len,
            head_dim: self.head_dim,
            idx_head_dim: self.idx_head_dim,
            kv_bf16: self.kv_bf16,
            k_cache,
            v_cache,
            k_cache_bf16,
            v_cache_bf16,
            idx_k_cache,
            charged_bytes: 0,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        (self.k_cache.capacity() + self.v_cache.capacity() + self.idx_k_cache.capacity()) * 4
            + (self.k_cache_bf16.capacity() + self.v_cache_bf16.capacity()) * 2
    }

    /// Estimate additional CPU KV bytes needed to reach `target_tokens` capacity.
    pub fn estimate_growth_bytes(&self, target_tokens: usize) -> u64 {
        let target_tokens = target_tokens.max(1);
        let per_token = if self.kv_bf16 {
            (2usize.saturating_mul(self.head_dim).saturating_mul(2))
                .saturating_add(self.idx_head_dim.saturating_mul(4))
        } else {
            (2usize.saturating_mul(self.head_dim).saturating_mul(4))
                .saturating_add(self.idx_head_dim.saturating_mul(4))
        };
        let target = target_tokens.saturating_mul(per_token);
        target.saturating_sub(self.memory_bytes()) as u64
    }
}

pub(super) fn clone_gdp_fallible(g: &GdpLayerState) -> Result<GdpLayerState> {
    let mut q_conv = memory::try_vec(g.q_conv.len(), 0.0f32, "snapshot GDP q_conv")?;
    q_conv.copy_from_slice(&g.q_conv);
    let mut k_conv = memory::try_vec(g.k_conv.len(), 0.0f32, "snapshot GDP k_conv")?;
    k_conv.copy_from_slice(&g.k_conv);
    let mut v_conv = memory::try_vec(g.v_conv.len(), 0.0f32, "snapshot GDP v_conv")?;
    v_conv.copy_from_slice(&g.v_conv);
    let mut ssm = memory::try_vec(g.ssm.len(), 0.0f32, "snapshot GDP ssm")?;
    ssm.copy_from_slice(&g.ssm);
    Ok(GdpLayerState {
        conv_len: g.conv_len,
        q_head: g.q_head,
        k_head: g.k_head,
        v_head: g.v_head,
        q_conv,
        k_conv,
        v_conv,
        ssm,
        charged_bytes: 0,
    })
}

pub(super) fn resize_f32_from_slice(dst: &mut Vec<f32>, src: &[f32], label: &str) -> Result<()> {
    if dst.capacity() < src.len() {
        let additional = src.len() - dst.len();
        dst.try_reserve_exact(additional).map_err(|e| {
            anyhow::anyhow!(
                "failed to allocate {} bytes for {label}: {e}",
                src.len() * 4
            )
        })?;
    }
    dst.resize(src.len(), 0.0);
    dst.copy_from_slice(src);
    Ok(())
}

/// Pre-allocated activation scratch buffers (128B cache-line-friendly per-expert slots).
pub struct ScratchBuffers {
    pub streams: Vec<f32>,
    pub tmp_dim: Vec<f32>,
    pub cur: Vec<f32>,
    pub shortcut: Vec<f32>,
    pub update: Vec<f32>,
    pub dense_hidden: Vec<f32>,

    // GDP scratch (contiguous fused output buffer for 6-way projection!)
    pub gdp_fused_out: Vec<f32>,
    pub gdp_q_conv: Vec<f32>,
    pub gdp_k_conv: Vec<f32>,
    pub gdp_v_conv: Vec<f32>,
    pub gdp_beta: Vec<f32>,
    pub gdp_decay: Vec<f32>,
    pub gdp_out: Vec<f32>,

    // DSA scratch
    pub dsa_q: Vec<f32>,
    pub dsa_k: Vec<f32>,
    pub dsa_v: Vec<f32>,
    pub dsa_attn_out: Vec<f32>,
    pub dsa_idx_k_raw: Vec<f32>,
    pub dsa_idx_k: Vec<f32>,
    pub dsa_idx_q_in: Vec<f32>,
    pub dsa_idx_q: Vec<f32>,
    pub dsa_idx_w: Vec<f32>,
    pub dsa_scores: Vec<f32>,
    pub dsa_topk_buf: Vec<(usize, f32)>,

    // MoE scratch
    pub router_logits: Vec<f32>,
    pub latent_in: Vec<f32>,
    pub latent_even: Vec<f32>,
    pub latent_odd: Vec<f32>,
    pub latent_acc: Vec<f32>,
    pub latent_norm: Vec<f32>,
    pub routed_out: Vec<f32>,
    pub shared_hidden: Vec<f32>,
    pub shared_out: Vec<f32>,
    pub exp_hidden: Vec<Vec<f32>>,
    pub exp_out: Vec<Vec<f32>>,
    pub exp_scale: Vec<Vec<u8>>,

    // Final readout pre-norm hidden state (for Stage 6 MTP-3!) & logits
    pub last_hidden_pre_norm: Vec<f32>,
    pub logits: Vec<f32>,
    pub(super) charged_bytes: usize,
}

impl ScratchBuffers {
    pub fn new(p: &MistralParams) -> Result<Self> {
        let dim = p.dim;
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let topk_exp = p.moe.num_experts_per_tok;
        let gdp_fused_rows = h * d + h * r * d + h * r * v + h * r + h + h * v;
        let exp_scale_cap = {
            let s1 = p.moe.expert_hidden_dim * (p.moe.expert_latent_dim / 32);
            let s2 = p.moe.expert_latent_dim * (p.moe.expert_hidden_dim / 32);
            s1.max(s2)
        };
        // Fixed per-sequence scratch (including vocab logits + MoE expert buffers).
        let f32_elems: u64 = [
            p.num_streams().saturating_mul(dim),
            dim,
            dim,
            dim,
            dim,
            p.hidden_dim,
            gdp_fused_rows,
            h * d,
            h * r * d,
            h * r * v,
            h * r,
            h,
            h * v,
            p.n_heads * p.head_dim,
            p.head_dim,
            p.head_dim,
            p.n_heads * p.head_dim,
            p.dsa.head_dim,
            p.dsa.head_dim,
            dim,
            p.dsa.n_heads * p.dsa.head_dim,
            p.dsa.n_heads,
            2048, // dsa_scores
            p.moe.num_experts,
            p.moe.expert_latent_dim,
            p.moe.expert_latent_dim / 2,
            p.moe.expert_latent_dim / 2,
            p.moe.expert_latent_dim,
            p.moe.expert_latent_dim,
            dim,
            p.moe.expert_hidden_dim,
            dim,
            topk_exp.saturating_mul(p.moe.expert_hidden_dim),
            topk_exp.saturating_mul(p.moe.expert_latent_dim),
            dim,
            p.vocab_size,
        ]
        .into_iter()
        .fold(0u64, |acc, elems| acc.saturating_add(elems as u64));
        let planned_bytes = f32_elems
            .saturating_mul(4)
            .saturating_add(2048u64.saturating_mul(std::mem::size_of::<(usize, f32)>() as u64))
            .saturating_add(topk_exp.saturating_mul(exp_scale_cap) as u64);
        memory::charge_global(MemoryAccount::State, planned_bytes, "CPU scratch buffers")?;
        let built: Result<Self> = (|| {
            let dsa_topk_buf = memory::try_vec_with_capacity(2048, "CPU scratch dsa_topk_buf")?;
            let mut exp_hidden = memory::try_vec_with_capacity(topk_exp, "CPU scratch exp_hidden")?;
            let mut exp_out = memory::try_vec_with_capacity(topk_exp, "CPU scratch exp_out")?;
            let mut exp_scale = memory::try_vec_with_capacity(topk_exp, "CPU scratch exp_scale")?;
            for _ in 0..topk_exp {
                exp_hidden.push(memory::try_vec(
                    p.moe.expert_hidden_dim,
                    0.0f32,
                    "CPU scratch exp hidden row",
                )?);
                exp_out.push(memory::try_vec(
                    p.moe.expert_latent_dim,
                    0.0f32,
                    "CPU scratch exp out row",
                )?);
                exp_scale.push(memory::try_vec(
                    exp_scale_cap,
                    0u8,
                    "CPU scratch exp scale",
                )?);
            }
            let st = Self {
                streams: memory::try_vec(p.num_streams() * dim, 0.0f32, "CPU scratch streams")?,
                tmp_dim: memory::try_vec(dim, 0.0f32, "CPU scratch tmp_dim")?,
                cur: memory::try_vec(dim, 0.0f32, "CPU scratch cur")?,
                shortcut: memory::try_vec(dim, 0.0f32, "CPU scratch shortcut")?,
                update: memory::try_vec(dim, 0.0f32, "CPU scratch update")?,
                dense_hidden: memory::try_vec(p.hidden_dim, 0.0f32, "CPU scratch dense_hidden")?,

                gdp_fused_out: memory::try_vec(
                    gdp_fused_rows,
                    0.0f32,
                    "CPU scratch gdp_fused_out",
                )?,
                gdp_q_conv: memory::try_vec(h * d, 0.0f32, "CPU scratch gdp_q_conv")?,
                gdp_k_conv: memory::try_vec(h * r * d, 0.0f32, "CPU scratch gdp_k_conv")?,
                gdp_v_conv: memory::try_vec(h * r * v, 0.0f32, "CPU scratch gdp_v_conv")?,
                gdp_beta: memory::try_vec(h * r, 0.0f32, "CPU scratch gdp_beta")?,
                gdp_decay: memory::try_vec(h, 0.0f32, "CPU scratch gdp_decay")?,
                gdp_out: memory::try_vec(h * v, 0.0f32, "CPU scratch gdp_out")?,

                dsa_q: memory::try_vec(p.n_heads * p.head_dim, 0.0f32, "CPU scratch dsa_q")?,
                dsa_k: memory::try_vec(p.head_dim, 0.0f32, "CPU scratch dsa_k")?,
                dsa_v: memory::try_vec(p.head_dim, 0.0f32, "CPU scratch dsa_v")?,
                dsa_attn_out: memory::try_vec(
                    p.n_heads * p.head_dim,
                    0.0f32,
                    "CPU scratch dsa_attn_out",
                )?,
                dsa_idx_k_raw: memory::try_vec(
                    p.dsa.head_dim,
                    0.0f32,
                    "CPU scratch dsa_idx_k_raw",
                )?,
                dsa_idx_k: memory::try_vec(p.dsa.head_dim, 0.0f32, "CPU scratch dsa_idx_k")?,
                dsa_idx_q_in: memory::try_vec(dim, 0.0f32, "CPU scratch dsa_idx_q_in")?,
                dsa_idx_q: memory::try_vec(
                    p.dsa.n_heads * p.dsa.head_dim,
                    0.0f32,
                    "CPU scratch dsa_idx_q",
                )?,
                dsa_idx_w: memory::try_vec(p.dsa.n_heads, 0.0f32, "CPU scratch dsa_idx_w")?,
                dsa_scores: memory::try_vec_with_capacity(2048, "CPU scratch dsa_scores")?,
                dsa_topk_buf,
                router_logits: memory::try_vec(
                    p.moe.num_experts,
                    0.0f32,
                    "CPU scratch router_logits",
                )?,
                latent_in: memory::try_vec(
                    p.moe.expert_latent_dim,
                    0.0f32,
                    "CPU scratch latent_in",
                )?,
                latent_even: memory::try_vec_with_capacity(
                    p.moe.expert_latent_dim / 2,
                    "CPU scratch latent_even",
                )?,
                latent_odd: memory::try_vec_with_capacity(
                    p.moe.expert_latent_dim / 2,
                    "CPU scratch latent_odd",
                )?,
                latent_acc: memory::try_vec(
                    p.moe.expert_latent_dim,
                    0.0f32,
                    "CPU scratch latent_acc",
                )?,
                latent_norm: memory::try_vec(
                    p.moe.expert_latent_dim,
                    0.0f32,
                    "CPU scratch latent_norm",
                )?,
                routed_out: memory::try_vec(dim, 0.0f32, "CPU scratch routed_out")?,
                shared_hidden: memory::try_vec(
                    p.moe.expert_hidden_dim,
                    0.0f32,
                    "CPU scratch shared_hidden",
                )?,
                shared_out: memory::try_vec(dim, 0.0f32, "CPU scratch shared_out")?,
                exp_hidden,
                exp_out,
                exp_scale,
                last_hidden_pre_norm: memory::try_vec(
                    dim,
                    0.0f32,
                    "CPU scratch last_hidden_pre_norm",
                )?,
                logits: memory::try_vec(p.vocab_size, 0.0f32, "CPU scratch logits")?,
                charged_bytes: 0,
            };
            let actual = st.memory_bytes();
            if actual > planned_bytes as usize {
                memory::charge_global(
                    MemoryAccount::State,
                    (actual - planned_bytes as usize) as u64,
                    "CPU scratch buffers",
                )?;
            } else if actual < planned_bytes as usize {
                memory::release_global(
                    MemoryAccount::State,
                    (planned_bytes as usize - actual) as u64,
                );
            }
            let mut st = st;
            st.charged_bytes = actual;
            Ok(st)
        })();
        if built.is_err() {
            memory::release_global(MemoryAccount::State, planned_bytes);
        }
        built
    }

    /// Sync the central `State` charge after scratch vectors grow (e.g. DSA score buffers).
    pub fn charge_existing_buffers(&mut self, label: &str) -> Result<()> {
        let bytes = self.memory_bytes();
        if bytes > self.charged_bytes {
            memory::charge_global(
                MemoryAccount::State,
                (bytes - self.charged_bytes) as u64,
                label,
            )?;
            self.charged_bytes = bytes;
        } else if bytes < self.charged_bytes {
            memory::release_global(MemoryAccount::State, (self.charged_bytes - bytes) as u64);
            self.charged_bytes = bytes;
        }
        Ok(())
    }

    pub fn memory_bytes(&self) -> usize {
        let vec_bytes = |v: &Vec<f32>| v.capacity().saturating_mul(4);
        let mut total = vec_bytes(&self.streams)
            + vec_bytes(&self.tmp_dim)
            + vec_bytes(&self.cur)
            + vec_bytes(&self.shortcut)
            + vec_bytes(&self.update)
            + vec_bytes(&self.dense_hidden)
            + vec_bytes(&self.gdp_fused_out)
            + vec_bytes(&self.gdp_q_conv)
            + vec_bytes(&self.gdp_k_conv)
            + vec_bytes(&self.gdp_v_conv)
            + vec_bytes(&self.gdp_beta)
            + vec_bytes(&self.gdp_decay)
            + vec_bytes(&self.gdp_out)
            + vec_bytes(&self.dsa_q)
            + vec_bytes(&self.dsa_k)
            + vec_bytes(&self.dsa_v)
            + vec_bytes(&self.dsa_attn_out)
            + vec_bytes(&self.dsa_idx_k_raw)
            + vec_bytes(&self.dsa_idx_k)
            + vec_bytes(&self.dsa_idx_q_in)
            + vec_bytes(&self.dsa_idx_q)
            + vec_bytes(&self.dsa_idx_w)
            + vec_bytes(&self.dsa_scores)
            + self.dsa_topk_buf.capacity() * std::mem::size_of::<(usize, f32)>()
            + vec_bytes(&self.router_logits)
            + vec_bytes(&self.latent_in)
            + vec_bytes(&self.latent_even)
            + vec_bytes(&self.latent_odd)
            + vec_bytes(&self.latent_acc)
            + vec_bytes(&self.latent_norm)
            + vec_bytes(&self.routed_out)
            + vec_bytes(&self.shared_hidden)
            + vec_bytes(&self.shared_out)
            + vec_bytes(&self.last_hidden_pre_norm)
            + vec_bytes(&self.logits);
        for row in &self.exp_hidden {
            total += vec_bytes(row);
        }
        for row in &self.exp_out {
            total += vec_bytes(row);
        }
        for row in &self.exp_scale {
            total += row.capacity();
        }
        total
    }
}

impl Drop for ScratchBuffers {
    fn drop(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::State, self.charged_bytes as u64);
            self.charged_bytes = 0;
        }
    }
}
