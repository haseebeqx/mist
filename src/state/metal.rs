//! Zero-copy UMA Metal state, paged KV caches, scratch buffers and CPU/GPU sync helpers.

use anyhow::{bail, Context, Result};
use half::bf16;

use crate::config::MistralParams;
use crate::memory::{self, MemoryAccount};
use crate::metal::MtlBuf;

use super::cpu::DsaLayerState;

/// Zero-copy UMA Metal GPU state buffers for one sequence (allocated only when `--metal` is active).
pub struct MetalGdpState {
    pub q_head: u32,
    pub k_head: u32,
    pub v_head: u32,
    pub q_conv: MtlBuf,
    pub k_conv: MtlBuf,
    pub v_conv: MtlBuf,
    pub ssm: MtlBuf,
}

/// Experiment 9: PagedAttention Metal KV Cache (`PAGE_TOKENS = 256` tokens/page).
/// Each page is ONE 640 KiB (`40 x 16 KiB` Apple Silicon pages) `MtlBuf`:
///   `[K: 256*256 f32 (off 0) | V: 256*256 f32 (off 65536) | idx_k: 256*128 f32 (off 131072)]`
/// `page_table` holds `u64` GPU addresses of all pages -> ZERO reallocation copies & ZERO 2x RAM
/// spikes from 1 token all the way to 1,048,576 tokens!
pub struct MetalDsaState {
    pub len: usize,
    pub cap: usize,
    init_pages: usize,
    pub head_dim: usize,
    pub idx_dim: usize,
    pub pages: Vec<MtlBuf>,
    pub page_table: MtlBuf,
    page_table_cap: usize,
}

impl MetalDsaState {
    pub const PAGE_TOKENS: usize = 256;
    pub const PAGE_SHIFT: usize = 8;
    pub const PAGE_MASK: usize = Self::PAGE_TOKENS - 1;
    pub const K_FLOATS_PER_PAGE: usize = Self::PAGE_TOKENS * 256;
    pub const V_FLOATS_PER_PAGE: usize = Self::PAGE_TOKENS * 256;
    pub const IK_FLOATS_PER_PAGE: usize = Self::PAGE_TOKENS * 128;
    pub const V_FLOAT_OFF: usize = Self::K_FLOATS_PER_PAGE;
    pub const IK_FLOAT_OFF: usize = Self::K_FLOATS_PER_PAGE + Self::V_FLOATS_PER_PAGE;
    pub const PAGE_BYTES: usize =
        (Self::K_FLOATS_PER_PAGE + Self::V_FLOATS_PER_PAGE + Self::IK_FLOATS_PER_PAGE) * 4;

    pub fn new(p: &MistralParams, init_cap: usize) -> Result<Self> {
        debug_assert_eq!(p.head_dim, 256);
        debug_assert_eq!(p.dsa.head_dim, 128);
        let init_pages = init_cap
            .max(Self::PAGE_TOKENS)
            .div_ceil(Self::PAGE_TOKENS)
            .max(1);
        let page_table_cap = 4096usize.max(init_pages); // 32 KiB covers 1,048,576 tokens!
        let pt_bytes = page_table_cap * 8;
        // Charge the page-table before allocating so a full system fails cleanly instead of panicking.
        memory::charge_global(MemoryAccount::State, pt_bytes as u64, "Metal KV page_table")?;
        let Some(page_table) = MtlBuf::alloc(pt_bytes) else {
            memory::release_global(MemoryAccount::State, pt_bytes as u64);
            bail!("MTL KV page_table alloc failed ({pt_bytes} bytes)");
        };
        let mut st = Self {
            len: 0,
            cap: 0,
            init_pages,
            head_dim: p.head_dim,
            idx_dim: p.dsa.head_dim,
            pages: memory::try_vec_with_capacity(init_pages, "Metal KV pages")?,
            page_table,
            page_table_cap,
        };
        // Allocates (and charges) the initial pages. On error `st` drops and releases everything
        // charged so far via `Drop`.
        st.ensure_cap(init_pages * Self::PAGE_TOKENS)?;
        Ok(st)
    }

    /// Append only newly needed 256-token pages (ZERO copying of existing KV!).
    pub fn ensure_cap(&mut self, need: usize) -> Result<()> {
        if need <= self.cap {
            return Ok(());
        }
        let need_pages = need.div_ceil(Self::PAGE_TOKENS);
        if need_pages > self.page_table_cap {
            let new_pt_cap = need_pages.next_power_of_two().max(4096);
            let new_pt_bytes = new_pt_cap * 8;
            let old_pt_bytes = self.page_table.byte_len();
            let delta = new_pt_bytes.saturating_sub(old_pt_bytes);
            memory::charge_global(
                MemoryAccount::State,
                delta as u64,
                "Metal KV page_table growth",
            )?;
            let Some(mut new_pt) = MtlBuf::alloc(new_pt_bytes) else {
                memory::release_global(MemoryAccount::State, delta as u64);
                bail!("MTL KV page_table alloc failed ({new_pt_bytes} bytes)");
            };
            {
                let dst = new_pt.as_u64_mut();
                for (i, pb) in self.pages.iter().enumerate() {
                    dst[i] = pb.gpu_addr();
                }
            }
            self.page_table = new_pt;
            self.page_table_cap = new_pt_cap;
            memory::release_global(MemoryAccount::State, old_pt_bytes as u64);
        }
        let pt = self.page_table.as_u64_mut();
        while self.pages.len() < need_pages {
            memory::charge_global(
                MemoryAccount::State,
                Self::PAGE_BYTES as u64,
                "Metal KV page",
            )?;
            let Some(pb) = MtlBuf::alloc(Self::PAGE_BYTES) else {
                memory::release_global(MemoryAccount::State, Self::PAGE_BYTES as u64);
                bail!(
                    "MTL KV page alloc failed ({} bytes at page {})",
                    Self::PAGE_BYTES,
                    self.pages.len()
                );
            };
            let idx = self.pages.len();
            pt[idx] = pb.gpu_addr();
            self.pages.push(pb);
        }
        self.cap = self.pages.len() * Self::PAGE_TOKENS;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[inline]
    pub fn page_table_raw(&self) -> *mut std::ffi::c_void {
        self.page_table.raw()
    }

    /// Return `(page_mtl_raw, k_byte_off, v_byte_off, idx_k_byte_off)` for token `pos`.
    #[cfg(target_os = "macos")]
    #[inline]
    pub fn page_write_target(&self, pos: usize) -> (*mut std::ffi::c_void, usize, usize, usize) {
        let pg = pos >> Self::PAGE_SHIFT;
        let off = pos & Self::PAGE_MASK;
        (
            self.pages[pg].raw(),
            off * self.head_dim * 4,
            (Self::V_FLOAT_OFF + off * self.head_dim) * 4,
            (Self::IK_FLOAT_OFF + off * self.idx_dim) * 4,
        )
    }

    /// Copy `[start .. start + count)` tokens of K, V, idx_k out of paged UMA memory into contiguous slices.
    pub fn copy_range_to_cpu(
        &self,
        start: usize,
        count: usize,
        k_out: &mut [f32],
        v_out: &mut [f32],
        ik_out: &mut [f32],
    ) {
        let mut done = 0usize;
        while done < count {
            let pos = start + done;
            let pg = pos >> Self::PAGE_SHIFT;
            let off = pos & Self::PAGE_MASK;
            let take = (count - done).min(Self::PAGE_TOKENS - off);
            let pdata = self.pages[pg].as_f32();
            k_out[done * self.head_dim..(done + take) * self.head_dim]
                .copy_from_slice(&pdata[off * self.head_dim..(off + take) * self.head_dim]);
            v_out[done * self.head_dim..(done + take) * self.head_dim].copy_from_slice(
                &pdata[Self::V_FLOAT_OFF + off * self.head_dim
                    ..Self::V_FLOAT_OFF + (off + take) * self.head_dim],
            );
            ik_out[done * self.idx_dim..(done + take) * self.idx_dim].copy_from_slice(
                &pdata[Self::IK_FLOAT_OFF + off * self.idx_dim
                    ..Self::IK_FLOAT_OFF + (off + take) * self.idx_dim],
            );
            done += take;
        }
    }

    /// Copy `[start .. start + count)` tokens of K, V, idx_k directly into paged UMA memory.
    pub fn copy_range_from_cpu(
        &mut self,
        start: usize,
        count: usize,
        k_in: &[f32],
        v_in: &[f32],
        ik_in: &[f32],
    ) -> Result<()> {
        self.ensure_cap(start + count)?;
        let mut done = 0usize;
        while done < count {
            let pos = start + done;
            let pg = pos >> Self::PAGE_SHIFT;
            let off = pos & Self::PAGE_MASK;
            let take = (count - done).min(Self::PAGE_TOKENS - off);
            let pdata = self.pages[pg].as_f32_mut();
            pdata[off * self.head_dim..(off + take) * self.head_dim]
                .copy_from_slice(&k_in[done * self.head_dim..(done + take) * self.head_dim]);
            pdata[Self::V_FLOAT_OFF + off * self.head_dim
                ..Self::V_FLOAT_OFF + (off + take) * self.head_dim]
                .copy_from_slice(&v_in[done * self.head_dim..(done + take) * self.head_dim]);
            pdata[Self::IK_FLOAT_OFF + off * self.idx_dim
                ..Self::IK_FLOAT_OFF + (off + take) * self.idx_dim]
                .copy_from_slice(&ik_in[done * self.idx_dim..(done + take) * self.idx_dim]);
            done += take;
        }
        Ok(())
    }

    pub fn memory_bytes(&self) -> usize {
        self.pages.len() * Self::PAGE_BYTES + self.page_table.byte_len()
    }

    /// Estimate additional Metal KV/page-table bytes needed to hold `final_tokens` tokens.
    pub fn estimate_growth_bytes(&self, final_tokens: usize) -> u64 {
        let need_pages = final_tokens.max(1).div_ceil(Self::PAGE_TOKENS);
        let extra_pages = need_pages.saturating_sub(self.pages.len());
        let mut extra = extra_pages.saturating_mul(Self::PAGE_BYTES) as u64;
        if need_pages > self.page_table_cap {
            let new_pt_cap = need_pages.next_power_of_two().max(4096);
            let new_pt_bytes = new_pt_cap.saturating_mul(8);
            let old_pt_bytes = self.page_table.byte_len();
            extra = extra.saturating_add(new_pt_bytes.saturating_sub(old_pt_bytes) as u64);
        }
        extra
    }

    pub fn reset(&mut self) {
        let before = self.memory_bytes();
        self.len = 0;
        // Experiment 14: Release grown KV pages beyond baseline so long-context requests
        // never permanently pin gigabytes of MTLResidencySet memory in `mist serve`!
        if self.pages.len() > self.init_pages {
            self.pages.truncate(self.init_pages);
            self.pages.shrink_to_fit();
            self.cap = self.pages.len() * Self::PAGE_TOKENS;
        }
        let after = self.memory_bytes();
        if before > after {
            memory::release_global(MemoryAccount::State, (before - after) as u64);
        }
    }
}

impl Drop for MetalDsaState {
    fn drop(&mut self) {
        memory::release_global(MemoryAccount::State, self.memory_bytes() as u64);
    }
}

pub struct MetalScratch {
    pub streams: MtlBuf,
    pub cur: MtlBuf,
    pub shortcut: MtlBuf,
    pub update: MtlBuf,
    pub dense_hidden: MtlBuf,
    pub gdp_fused_out: MtlBuf,
    pub gdp_q_conv: MtlBuf,
    pub gdp_k_conv: MtlBuf,
    pub gdp_v_conv: MtlBuf,
    pub gdp_out: MtlBuf,
    pub dsa_q: MtlBuf,
    #[allow(dead_code)]
    pub dsa_k: MtlBuf,
    #[allow(dead_code)]
    pub dsa_v: MtlBuf,
    pub dsa_attn_out: MtlBuf,
    pub dsa_idx_k_raw: MtlBuf,
    #[allow(dead_code)]
    pub dsa_idx_k: MtlBuf,
    pub dsa_idx_q_in: MtlBuf,
    pub dsa_idx_q: MtlBuf,
    pub dsa_idx_w: MtlBuf,
    pub dsa_scores: MtlBuf,
    pub dsa_topk_scratch: MtlBuf,
    pub dsa_sel_idx: MtlBuf,
    pub dsa_part_o: MtlBuf,
    pub dsa_part_m: MtlBuf,
    pub dsa_part_l: MtlBuf,
    pub router_logits: MtlBuf,
    pub latent_in: MtlBuf,
    pub latent_acc: MtlBuf,
    pub latent_norm: MtlBuf,
    pub routed_out: MtlBuf,
    pub shared_hidden: MtlBuf,
    pub shared_out: MtlBuf,
    pub exp_hidden: MtlBuf,      // [topk, expert_hidden_dim]
    pub exp_out: MtlBuf,         // [topk, expert_latent_dim]
    pub exp_weights: MtlBuf,     // [topk]
    pub exp_top_ids: MtlBuf,     // [topk] (GPU-side router Top-K output!)
    pub layer_exp_table: MtlBuf, // [512, 4] u64 GPU addresses for zero-sync indexed gather
    pub flash_blk_max: MtlBuf,
    pub flash_blk_idx: MtlBuf,
    pub logits: MtlBuf,
}

impl MetalScratch {
    pub fn memory_bytes(&self) -> usize {
        self.streams.byte_len()
            + self.cur.byte_len()
            + self.shortcut.byte_len()
            + self.update.byte_len()
            + self.dense_hidden.byte_len()
            + self.gdp_fused_out.byte_len()
            + self.gdp_q_conv.byte_len()
            + self.gdp_k_conv.byte_len()
            + self.gdp_v_conv.byte_len()
            + self.gdp_out.byte_len()
            + self.dsa_q.byte_len()
            + self.dsa_k.byte_len()
            + self.dsa_v.byte_len()
            + self.dsa_attn_out.byte_len()
            + self.dsa_idx_k_raw.byte_len()
            + self.dsa_idx_k.byte_len()
            + self.dsa_idx_q_in.byte_len()
            + self.dsa_idx_q.byte_len()
            + self.dsa_idx_w.byte_len()
            + self.dsa_scores.byte_len()
            + self.dsa_topk_scratch.byte_len()
            + self.dsa_sel_idx.byte_len()
            + self.dsa_part_o.byte_len()
            + self.dsa_part_m.byte_len()
            + self.dsa_part_l.byte_len()
            + self.router_logits.byte_len()
            + self.latent_in.byte_len()
            + self.latent_acc.byte_len()
            + self.latent_norm.byte_len()
            + self.routed_out.byte_len()
            + self.shared_hidden.byte_len()
            + self.shared_out.byte_len()
            + self.exp_hidden.byte_len()
            + self.exp_out.byte_len()
            + self.exp_weights.byte_len()
            + self.exp_top_ids.byte_len()
            + self.layer_exp_table.byte_len()
            + self.flash_blk_max.byte_len()
            + self.flash_blk_idx.byte_len()
            + self.logits.byte_len()
    }
}

/// Pre-allocated zero-copy UMA GPU scratch for native MTP-3 drafting (allocated lazily once!).
pub struct MetalMtpScratch {
    pub emb: MtlBuf,
    pub h_prev: MtlBuf,
    pub cat: MtlBuf,
    pub x: MtlBuf,
    pub shortcut: MtlBuf,
    pub attn_in: MtlBuf,
    pub dsa_out: MtlBuf,
    pub ffn_in: MtlBuf,
    pub h_normed: MtlBuf,
}

impl MetalMtpScratch {
    pub fn new(p: &MistralParams) -> Result<Self> {
        let dim = p.dim;
        Ok(Self {
            emb: MtlBuf::alloc(dim * 4).context("MTL MTP scratch emb")?,
            h_prev: MtlBuf::alloc(dim * 4).context("MTL MTP scratch h_prev")?,
            cat: MtlBuf::alloc(2 * dim * 4).context("MTL MTP scratch cat")?,
            x: MtlBuf::alloc(dim * 4).context("MTL MTP scratch x")?,
            shortcut: MtlBuf::alloc(dim * 4).context("MTL MTP scratch shortcut")?,
            attn_in: MtlBuf::alloc(dim * 4).context("MTL MTP scratch attn_in")?,
            dsa_out: MtlBuf::alloc(dim * 4).context("MTL MTP scratch dsa_out")?,
            ffn_in: MtlBuf::alloc(dim * 4).context("MTL MTP scratch ffn_in")?,
            h_normed: MtlBuf::alloc(dim * 4).context("MTL MTP scratch h_normed")?,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.emb.byte_len()
            + self.h_prev.byte_len()
            + self.cat.byte_len()
            + self.x.byte_len()
            + self.shortcut.byte_len()
            + self.attn_in.byte_len()
            + self.dsa_out.byte_len()
            + self.ffn_in.byte_len()
            + self.h_normed.byte_len()
    }
}

/// Pre-allocated GPU GDP snapshots (`max_snaps = 3`) for <0.15ms zero-alloc speculative rollback!
pub struct MetalGdpSnap {
    pub q_conv_len: usize,
    pub k_conv_len: usize,
    pub v_conv_len: usize,
    pub ssm_len: usize,
    pub q_conv: MtlBuf, // [3, 3 * h * d]
    pub k_conv: MtlBuf, // [3, 3 * h * r * d]
    pub v_conv: MtlBuf, // [3, 3 * h * r * v]
    pub ssm: MtlBuf,    // [3, h * v * d]
}

impl MetalGdpSnap {
    pub const MAX_SNAPS: usize = 3;

    pub fn new(p: &MistralParams) -> Result<Self> {
        let conv_len = p.gdp.conv_kernel_size - 1;
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let q_conv_len = conv_len * h * d;
        let k_conv_len = conv_len * h * r * d;
        let v_conv_len = conv_len * h * r * v;
        let ssm_len = h * v * d;
        Ok(Self {
            q_conv_len,
            k_conv_len,
            v_conv_len,
            ssm_len,
            q_conv: MtlBuf::alloc(Self::MAX_SNAPS * q_conv_len * 4)
                .context("MTL GDP snap q_conv")?,
            k_conv: MtlBuf::alloc(Self::MAX_SNAPS * k_conv_len * 4)
                .context("MTL GDP snap k_conv")?,
            v_conv: MtlBuf::alloc(Self::MAX_SNAPS * v_conv_len * 4)
                .context("MTL GDP snap v_conv")?,
            ssm: MtlBuf::alloc(Self::MAX_SNAPS * ssm_len * 4).context("MTL GDP snap ssm")?,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.q_conv.byte_len()
            + self.k_conv.byte_len()
            + self.v_conv.byte_len()
            + self.ssm.byte_len()
    }
}

/// Pre-allocated zero-copy UMA GPU scratch for `T <= 4` speculative verification (allocated once!).
pub struct MetalVerifyScratch {
    pub streams: MtlBuf,
    pub cur: MtlBuf,
    pub shortcut: MtlBuf,
    pub update: MtlBuf,
    pub pre_hidden: MtlBuf,
    pub dense_h: MtlBuf,
    pub gdp_fused: MtlBuf,
    pub gdp_q_conv: MtlBuf,
    pub gdp_k_conv: MtlBuf,
    pub gdp_v_conv: MtlBuf,
    pub gdp_out: MtlBuf,
    pub dsa_q: MtlBuf,
    pub dsa_ik_raw: MtlBuf,
    pub dsa_attn: MtlBuf,
    pub dsa_iq_in: MtlBuf,
    pub dsa_iq: MtlBuf,
    pub dsa_iw: MtlBuf,
    pub dsa_scores_b: MtlBuf,
    pub dsa_sel: MtlBuf,
    pub rlogits: MtlBuf,
    pub lat_in: MtlBuf,
    pub lat_acc: MtlBuf,
    pub lat_norm: MtlBuf,
    pub routed_out: MtlBuf,
    pub sh_h: MtlBuf,
    pub sh_out: MtlBuf,
    pub x_pack: MtlBuf,
    pub hid_pack: MtlBuf,
    pub out_pack: MtlBuf,
    pub slot_tok: MtlBuf,
    pub slot_wt: MtlBuf,
    pub flash_blk_max: MtlBuf,
    pub flash_blk_idx: MtlBuf,
    pub logits_b: Option<MtlBuf>,
}

impl MetalVerifyScratch {
    pub const MAX_T: usize = 4;

    pub fn new(p: &MistralParams) -> Result<Self> {
        let t = Self::MAX_T;
        let dim = p.dim;
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let gdp_fused_rows = h * d + h * r * d + h * r * v + h * r + h + h * v;
        let topk_moe = p.moe.num_experts_per_tok;
        let total_routed = t * topk_moe;
        let n_flash_tg = p.vocab_size.div_ceil(32);
        Ok(Self {
            streams: MtlBuf::alloc(t * p.num_streams() * dim * 4).context("MTL verify streams")?,
            cur: MtlBuf::alloc(t * dim * 4).context("MTL verify cur")?,
            shortcut: MtlBuf::alloc(t * dim * 4).context("MTL verify shortcut")?,
            update: MtlBuf::alloc(t * dim * 4).context("MTL verify update")?,
            pre_hidden: MtlBuf::alloc(t * dim * 4).context("MTL verify pre_hidden")?,
            dense_h: MtlBuf::alloc(t * p.hidden_dim * 4).context("MTL verify dense_h")?,
            gdp_fused: MtlBuf::alloc(t * gdp_fused_rows * 4).context("MTL verify gdp_fused")?,
            gdp_q_conv: MtlBuf::alloc(t * h * d * 4).context("MTL verify gdp_q_conv")?,
            gdp_k_conv: MtlBuf::alloc(t * h * r * d * 4).context("MTL verify gdp_k_conv")?,
            gdp_v_conv: MtlBuf::alloc(t * h * r * v * 4).context("MTL verify gdp_v_conv")?,
            gdp_out: MtlBuf::alloc(t * h * v * 4).context("MTL verify gdp_out")?,
            dsa_q: MtlBuf::alloc(t * p.n_heads * p.head_dim * 4).context("MTL verify dsa_q")?,
            dsa_ik_raw: MtlBuf::alloc(t * p.dsa.head_dim * 4).context("MTL verify dsa_ik_raw")?,
            dsa_attn: MtlBuf::alloc(t * p.n_heads * p.head_dim * 4)
                .context("MTL verify dsa_attn")?,
            dsa_iq_in: MtlBuf::alloc(t * dim * 4).context("MTL verify dsa_iq_in")?,
            dsa_iq: MtlBuf::alloc(t * p.dsa.n_heads * p.dsa.head_dim * 4)
                .context("MTL verify dsa_iq")?,
            dsa_iw: MtlBuf::alloc(t * p.dsa.n_heads * 4).context("MTL verify dsa_iw")?,
            dsa_scores_b: MtlBuf::alloc(t * 4096 * 4).context("MTL verify dsa_scores_b")?,
            dsa_sel: MtlBuf::alloc(t * p.dsa.topk * 4).context("MTL verify dsa_sel")?,
            rlogits: MtlBuf::alloc(t * p.moe.num_experts * 4).context("MTL verify rlogits")?,
            lat_in: MtlBuf::alloc(t * p.moe.expert_latent_dim * 4).context("MTL verify lat_in")?,
            lat_acc: MtlBuf::alloc(t * p.moe.expert_latent_dim * 4)
                .context("MTL verify lat_acc")?,
            lat_norm: MtlBuf::alloc(t * p.moe.expert_latent_dim * 4)
                .context("MTL verify lat_norm")?,
            routed_out: MtlBuf::alloc(t * dim * 4).context("MTL verify routed_out")?,
            sh_h: MtlBuf::alloc(t * p.moe.expert_hidden_dim * 4).context("MTL verify sh_h")?,
            sh_out: MtlBuf::alloc(t * dim * 4).context("MTL verify sh_out")?,
            x_pack: MtlBuf::alloc(total_routed * p.moe.expert_latent_dim * 4)
                .context("MTL verify x_pack")?,
            hid_pack: MtlBuf::alloc(total_routed * p.moe.expert_hidden_dim * 4)
                .context("MTL verify hid_pack")?,
            out_pack: MtlBuf::alloc(total_routed * p.moe.expert_latent_dim * 4)
                .context("MTL verify out_pack")?,
            slot_tok: MtlBuf::alloc(total_routed * 4).context("MTL verify slot_tok")?,
            slot_wt: MtlBuf::alloc(total_routed * 4).context("MTL verify slot_wt")?,
            flash_blk_max: MtlBuf::alloc(t * n_flash_tg * 4).context("MTL verify flash_blk_max")?,
            flash_blk_idx: MtlBuf::alloc(t * n_flash_tg * 4).context("MTL verify flash_blk_idx")?,
            logits_b: None,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        self.streams.byte_len()
            + self.cur.byte_len()
            + self.shortcut.byte_len()
            + self.update.byte_len()
            + self.pre_hidden.byte_len()
            + self.dense_h.byte_len()
            + self.gdp_fused.byte_len()
            + self.gdp_q_conv.byte_len()
            + self.gdp_k_conv.byte_len()
            + self.gdp_v_conv.byte_len()
            + self.gdp_out.byte_len()
            + self.dsa_q.byte_len()
            + self.dsa_ik_raw.byte_len()
            + self.dsa_attn.byte_len()
            + self.dsa_iq_in.byte_len()
            + self.dsa_iq.byte_len()
            + self.dsa_iw.byte_len()
            + self.dsa_scores_b.byte_len()
            + self.dsa_sel.byte_len()
            + self.rlogits.byte_len()
            + self.lat_in.byte_len()
            + self.lat_acc.byte_len()
            + self.lat_norm.byte_len()
            + self.routed_out.byte_len()
            + self.sh_h.byte_len()
            + self.sh_out.byte_len()
            + self.x_pack.byte_len()
            + self.hid_pack.byte_len()
            + self.out_pack.byte_len()
            + self.slot_tok.byte_len()
            + self.slot_wt.byte_len()
            + self.flash_blk_max.byte_len()
            + self.flash_blk_idx.byte_len()
            + self.logits_b.as_ref().map_or(0, MtlBuf::byte_len)
    }
}

pub struct MetalModelState {
    pub gdp: Vec<MetalGdpState>,
    pub dsa: Vec<MetalDsaState>,
    pub mtp_dsa: MetalDsaState,
    pub sc: MetalScratch,
    pub mtp: Option<MetalMtpScratch>,
    pub verify: Option<MetalVerifyScratch>,
    pub gdp_snaps: Option<Vec<MetalGdpSnap>>,
    backend_charged: u64,
    gdp_state_charged: u64,
}

impl MetalModelState {
    pub fn new(
        p: &MistralParams,
        n_gdp: usize,
        n_dsa: usize,
        reserve_tokens: usize,
    ) -> Result<Self> {
        let dim = p.dim;
        let h = p.gdp.n_qk_heads;
        let d = p.gdp.qk_head_dim;
        let v = p.gdp.v_head_dim;
        let r = p.gdp.num_householder;
        let conv_len = p.gdp.conv_kernel_size - 1;
        let topk = p.moe.num_experts_per_tok;
        let gdp_fused_rows = h * d + h * r * d + h * r * v + h * r + h + h * v;

        let mut gdp = memory::try_vec_with_capacity(n_gdp, "Metal GDP layers")?;
        for _ in 0..n_gdp {
            let mut q_conv = MtlBuf::alloc(conv_len * h * d * 4).context("MTL GDP q_conv alloc")?;
            let mut k_conv =
                MtlBuf::alloc(conv_len * h * r * d * 4).context("MTL GDP k_conv alloc")?;
            let mut v_conv =
                MtlBuf::alloc(conv_len * h * r * v * 4).context("MTL GDP v_conv alloc")?;
            let mut ssm = MtlBuf::alloc(h * v * d * 4).context("MTL GDP ssm alloc")?;
            q_conv.as_bytes_mut().fill(0);
            k_conv.as_bytes_mut().fill(0);
            v_conv.as_bytes_mut().fill(0);
            ssm.as_bytes_mut().fill(0);
            gdp.push(MetalGdpState {
                q_head: 0,
                k_head: 0,
                v_head: 0,
                q_conv,
                k_conv,
                v_conv,
                ssm,
            });
        }
        let mut dsa = memory::try_vec_with_capacity(n_dsa, "Metal DSA layers")?;
        for _ in 0..n_dsa {
            dsa.push(MetalDsaState::new(p, reserve_tokens.min(2048))?);
        }
        let n_flash_tg = p.vocab_size.div_ceil(32);
        let sc = MetalScratch {
            streams: MtlBuf::alloc(p.num_streams() * dim * 4).context("MTL scratch streams")?,
            cur: MtlBuf::alloc(dim * 4).context("MTL scratch cur")?,
            shortcut: MtlBuf::alloc(dim * 4).context("MTL scratch shortcut")?,
            update: MtlBuf::alloc(dim * 4).context("MTL scratch update")?,
            dense_hidden: MtlBuf::alloc(p.hidden_dim * 4).context("MTL scratch dense_hidden")?,
            gdp_fused_out: MtlBuf::alloc(gdp_fused_rows * 4)
                .context("MTL scratch gdp_fused_out")?,
            gdp_q_conv: MtlBuf::alloc(h * d * 4).context("MTL scratch gdp_q_conv")?,
            gdp_k_conv: MtlBuf::alloc(h * r * d * 4).context("MTL scratch gdp_k_conv")?,
            gdp_v_conv: MtlBuf::alloc(h * r * v * 4).context("MTL scratch gdp_v_conv")?,
            gdp_out: MtlBuf::alloc(h * v * 4).context("MTL scratch gdp_out")?,
            dsa_q: MtlBuf::alloc(p.n_heads * p.head_dim * 4).context("MTL scratch dsa_q")?,
            dsa_k: MtlBuf::alloc(p.head_dim * 4).context("MTL scratch dsa_k")?,
            dsa_v: MtlBuf::alloc(p.head_dim * 4).context("MTL scratch dsa_v")?,
            dsa_attn_out: MtlBuf::alloc(p.n_heads * p.head_dim * 4)
                .context("MTL scratch dsa_attn_out")?,
            dsa_idx_k_raw: MtlBuf::alloc(p.dsa.head_dim * 4)
                .context("MTL scratch dsa_idx_k_raw")?,
            dsa_idx_k: MtlBuf::alloc(p.dsa.head_dim * 4).context("MTL scratch dsa_idx_k")?,
            dsa_idx_q_in: MtlBuf::alloc(dim * 4).context("MTL scratch dsa_idx_q_in")?,
            dsa_idx_q: MtlBuf::alloc(p.dsa.n_heads * p.dsa.head_dim * 4)
                .context("MTL scratch dsa_idx_q")?,
            dsa_idx_w: MtlBuf::alloc(p.dsa.n_heads * 4).context("MTL scratch dsa_idx_w")?,
            dsa_scores: MtlBuf::alloc(4096 * 4).context("MTL scratch dsa_scores")?,
            dsa_topk_scratch: MtlBuf::alloc(12800 * 4).context("MTL scratch dsa_topk_scratch")?,
            dsa_sel_idx: MtlBuf::alloc(p.dsa.topk * 4).context("MTL scratch dsa_sel_idx")?,
            dsa_part_o: MtlBuf::alloc(8 * p.n_heads * p.head_dim * 4)
                .context("MTL scratch dsa_part_o")?,
            dsa_part_m: MtlBuf::alloc(8 * p.n_heads * 4).context("MTL scratch dsa_part_m")?,
            dsa_part_l: MtlBuf::alloc(8 * p.n_heads * 4).context("MTL scratch dsa_part_l")?,
            router_logits: MtlBuf::alloc(p.moe.num_experts * 4)
                .context("MTL scratch router_logits")?,
            latent_in: MtlBuf::alloc(p.moe.expert_latent_dim * 4)
                .context("MTL scratch latent_in")?,
            latent_acc: MtlBuf::alloc(p.moe.expert_latent_dim * 4)
                .context("MTL scratch latent_acc")?,
            latent_norm: MtlBuf::alloc(p.moe.expert_latent_dim * 4)
                .context("MTL scratch latent_norm")?,
            routed_out: MtlBuf::alloc(dim * 4).context("MTL scratch routed_out")?,
            shared_hidden: MtlBuf::alloc(p.moe.expert_hidden_dim * 4)
                .context("MTL scratch shared_hidden")?,
            shared_out: MtlBuf::alloc(dim * 4).context("MTL scratch shared_out")?,
            exp_hidden: MtlBuf::alloc(topk * p.moe.expert_hidden_dim * 4)
                .context("MTL scratch exp_hidden")?,
            exp_out: MtlBuf::alloc(topk * p.moe.expert_latent_dim * 4)
                .context("MTL scratch exp_out")?,
            exp_weights: MtlBuf::alloc(topk * 4).context("MTL scratch exp_weights")?,
            exp_top_ids: MtlBuf::alloc(topk.max(32) * 4).context("MTL scratch exp_top_ids")?,
            layer_exp_table: MtlBuf::alloc(p.moe.num_experts * 4 * 8)
                .context("MTL scratch layer_exp_table")?,
            flash_blk_max: MtlBuf::alloc(n_flash_tg * 4).context("MTL scratch flash_blk_max")?,
            flash_blk_idx: MtlBuf::alloc(n_flash_tg * 4).context("MTL scratch flash_blk_idx")?,
            logits: MtlBuf::alloc(p.vocab_size * 4).context("MTL scratch logits")?,
        };
        let mtp_dsa = MetalDsaState::new(p, reserve_tokens.min(512))?;
        let mut metal = Self {
            gdp,
            dsa,
            mtp_dsa,
            sc,
            mtp: None,
            verify: None,
            gdp_snaps: None,
            backend_charged: 0,
            gdp_state_charged: 0,
        };
        let gdp_bytes: u64 = metal
            .gdp
            .iter()
            .map(|g| {
                (g.q_conv.byte_len() + g.k_conv.byte_len() + g.v_conv.byte_len() + g.ssm.byte_len())
                    as u64
            })
            .sum();
        memory::charge_global(MemoryAccount::State, gdp_bytes, "Metal GDP state")?;
        metal.gdp_state_charged = gdp_bytes;
        let sc_bytes = metal.sc.memory_bytes() as u64;
        if let Err(e) = memory::charge_global(MemoryAccount::Backend, sc_bytes, "Metal scratch") {
            memory::release_global(MemoryAccount::State, gdp_bytes);
            metal.gdp_state_charged = 0;
            return Err(e);
        }
        metal.backend_charged = sc_bytes;
        Ok(metal)
    }

    fn add_backend_charge(&mut self, bytes: u64, label: &str) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        memory::charge_global(MemoryAccount::Backend, bytes, label)?;
        self.backend_charged = self.backend_charged.saturating_add(bytes);
        Ok(())
    }

    fn release_backend_charge(&mut self, bytes: u64) {
        let b = bytes.min(self.backend_charged);
        if b > 0 {
            memory::release_global(MemoryAccount::Backend, b);
            self.backend_charged -= b;
        }
    }

    /// Grow the single-token DSA score buffer fallibly (evicts/reclaims before failing).
    pub fn ensure_dsa_scores(&mut self, alloc_bytes: usize) -> Result<()> {
        if self.sc.dsa_scores.byte_len() >= alloc_bytes {
            return Ok(());
        }
        memory::charge_global(
            MemoryAccount::Backend,
            alloc_bytes as u64,
            "Metal dsa_scores growth",
        )?;
        let Some(buf) = MtlBuf::alloc(alloc_bytes) else {
            memory::release_global(MemoryAccount::Backend, alloc_bytes as u64);
            bail!("Metal dsa_scores alloc failed ({alloc_bytes} bytes)");
        };
        let old = self.sc.dsa_scores.byte_len();
        self.sc.dsa_scores = buf;
        memory::release_global(MemoryAccount::Backend, old as u64);
        self.backend_charged = self
            .backend_charged
            .saturating_add(alloc_bytes as u64)
            .saturating_sub(old as u64);
        Ok(())
    }

    /// Grow the batched-verify DSA score buffer fallibly.
    pub fn ensure_verify_dsa_scores(&mut self, alloc_bytes: usize) -> Result<()> {
        let Some(vsc) = self.verify.as_mut() else {
            bail!("verify scratch buffers are not initialized");
        };
        if vsc.dsa_scores_b.byte_len() >= alloc_bytes {
            return Ok(());
        }
        memory::charge_global(
            MemoryAccount::Backend,
            alloc_bytes as u64,
            "Metal verify dsa_scores growth",
        )?;
        let Some(buf) = MtlBuf::alloc(alloc_bytes) else {
            memory::release_global(MemoryAccount::Backend, alloc_bytes as u64);
            bail!("Metal verify dsa_scores_b alloc failed ({alloc_bytes} bytes)");
        };
        let old = vsc.dsa_scores_b.byte_len();
        vsc.dsa_scores_b = buf;
        memory::release_global(MemoryAccount::Backend, old as u64);
        self.backend_charged = self
            .backend_charged
            .saturating_add(alloc_bytes as u64)
            .saturating_sub(old as u64);
        Ok(())
    }

    pub fn ensure_logits_buf(&mut self, vocab_size: usize) -> Result<&MtlBuf> {
        let needs = self.verify.as_ref().is_none_or(|v| v.logits_b.is_none());
        if needs {
            let bytes = MetalVerifyScratch::MAX_T * vocab_size * 4;
            self.add_backend_charge(bytes as u64, "Metal verify logits_b")?;
            let Some(buf) = MtlBuf::alloc(bytes) else {
                self.release_backend_charge(bytes as u64);
                bail!("Metal verify logits_b alloc failed ({bytes} bytes)");
            };
            if let Some(vsc) = self.verify.as_mut() {
                vsc.logits_b = Some(buf);
            } else {
                self.release_backend_charge(bytes as u64);
                bail!("verify scratch buffers are not initialized");
            }
        }
        Ok(self
            .verify
            .as_ref()
            .and_then(|v| v.logits_b.as_ref())
            .expect("debug: logits_b initialized above"))
    }

    pub fn ensure_mtp_buffers(&mut self, p: &MistralParams) -> Result<()> {
        if self.mtp.is_none() {
            let mtp = MetalMtpScratch::new(p)?;
            let bytes = mtp.memory_bytes() as u64;
            self.add_backend_charge(bytes, "Metal MTP scratch")?;
            self.mtp = Some(mtp);
        }
        Ok(())
    }

    pub fn ensure_verify_buffers(&mut self, p: &MistralParams) -> Result<()> {
        if self.verify.is_none() {
            let verify = MetalVerifyScratch::new(p)?;
            let bytes = verify.memory_bytes() as u64;
            self.add_backend_charge(bytes, "Metal verify scratch")?;
            self.verify = Some(verify);
        }
        if self.gdp_snaps.is_none() {
            let n_gdp = self.gdp.len();
            let mut snaps = memory::try_vec_with_capacity(n_gdp, "Metal GDP snapshots")?;
            for _ in 0..n_gdp {
                snaps.push(MetalGdpSnap::new(p)?);
            }
            let bytes: u64 = snaps.iter().map(|s| s.memory_bytes() as u64).sum();
            self.add_backend_charge(bytes, "Metal GDP snapshots")?;
            self.gdp_snaps = Some(snaps);
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        for g in &mut self.gdp {
            g.q_head = 0;
            g.k_head = 0;
            g.v_head = 0;
            g.q_conv.as_bytes_mut().fill(0);
            g.k_conv.as_bytes_mut().fill(0);
            g.v_conv.as_bytes_mut().fill(0);
            g.ssm.as_bytes_mut().fill(0);
        }
        for d in &mut self.dsa {
            d.reset();
        }
        self.mtp_dsa.reset();
        // Experiment 14: Trim grown DSA score buffers back to default 4K baseline on reset.
        let mut trim_backend = 0u64;
        if self.sc.dsa_scores.byte_len() > 4096 * 4 {
            let base = 4096 * 4;
            if let Some(b) = MtlBuf::alloc(base) {
                let old = self.sc.dsa_scores.byte_len();
                self.sc.dsa_scores = b;
                trim_backend = trim_backend.saturating_add((old - base) as u64);
            }
        }
        if let Some(ref mut vsc) = self.verify {
            let base_bytes = MetalVerifyScratch::MAX_T * 4096 * 4;
            if vsc.dsa_scores_b.byte_len() > base_bytes {
                if let Some(b) = MtlBuf::alloc(base_bytes) {
                    let old = vsc.dsa_scores_b.byte_len();
                    vsc.dsa_scores_b = b;
                    trim_backend = trim_backend.saturating_add((old - base_bytes) as u64);
                }
            }
        }
        if trim_backend > 0 {
            self.release_backend_charge(trim_backend);
        }
    }
}

impl Drop for MetalModelState {
    fn drop(&mut self) {
        memory::release_global(MemoryAccount::Backend, self.backend_charged);
        memory::release_global(MemoryAccount::State, self.gdp_state_charged);
    }
}

pub(super) fn fill_cpu_dsa_from_metal(cd: &mut DsaLayerState, md: &MetalDsaState) -> Result<()> {
    cd.len = md.len;
    if md.len == 0 {
        cd.k_cache.clear();
        cd.v_cache.clear();
        cd.k_cache_bf16.clear();
        cd.v_cache_bf16.clear();
        cd.idx_k_cache.clear();
        return Ok(());
    }
    cd.ensure_for_tokens(md.len, "CPU DSA cache sync")?;
    let kv_elems = md.len * cd.head_dim;
    let idx_elems = md.len * cd.idx_head_dim;
    if cd.kv_bf16 {
        let _temp = memory::reserve_transient((kv_elems * 8) as u64, "CPU DSA bf16 sync")?;
        let mut kf = memory::try_vec(kv_elems, 0.0f32, "CPU DSA bf16 K temp")?;
        let mut vf = memory::try_vec(kv_elems, 0.0f32, "CPU DSA bf16 V temp")?;
        cd.idx_k_cache.resize(idx_elems, 0.0);
        md.copy_range_to_cpu(0, md.len, &mut kf, &mut vf, &mut cd.idx_k_cache);
        cd.k_cache_bf16.clear();
        cd.k_cache_bf16
            .extend(kf.iter().map(|&x| bf16::from_f32(x).to_bits()));
        cd.v_cache_bf16.clear();
        cd.v_cache_bf16
            .extend(vf.iter().map(|&x| bf16::from_f32(x).to_bits()));
    } else {
        cd.k_cache.resize(kv_elems, 0.0);
        cd.v_cache.resize(kv_elems, 0.0);
        cd.idx_k_cache.resize(idx_elems, 0.0);
        md.copy_range_to_cpu(
            0,
            md.len,
            &mut cd.k_cache,
            &mut cd.v_cache,
            &mut cd.idx_k_cache,
        );
    }
    Ok(())
}

pub(super) fn snapshot_dsa_from_metal(md: &MetalDsaState, kv_bf16: bool) -> Result<DsaLayerState> {
    let len = md.len;
    let kv_elems = len * md.head_dim;
    let idx_elems = len * md.idx_dim;
    if kv_bf16 {
        let mut kf = memory::try_vec(kv_elems, 0.0f32, "snapshot DSA K temp")?;
        let mut vf = memory::try_vec(kv_elems, 0.0f32, "snapshot DSA V temp")?;
        let mut idx = memory::try_vec(idx_elems, 0.0f32, "snapshot DSA idx K")?;
        if len > 0 {
            md.copy_range_to_cpu(0, len, &mut kf, &mut vf, &mut idx);
        }
        let mut k_bf16 = memory::try_vec_with_capacity(kv_elems, "snapshot DSA bf16 K")?;
        k_bf16.extend(kf.iter().map(|&x| bf16::from_f32(x).to_bits()));
        let mut v_bf16 = memory::try_vec_with_capacity(kv_elems, "snapshot DSA bf16 V")?;
        v_bf16.extend(vf.iter().map(|&x| bf16::from_f32(x).to_bits()));
        Ok(DsaLayerState {
            len,
            head_dim: md.head_dim,
            idx_head_dim: md.idx_dim,
            kv_bf16,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_cache_bf16: k_bf16,
            v_cache_bf16: v_bf16,
            idx_k_cache: idx,
            charged_bytes: 0,
        })
    } else {
        let mut k = memory::try_vec(kv_elems, 0.0f32, "snapshot DSA K")?;
        let mut v = memory::try_vec(kv_elems, 0.0f32, "snapshot DSA V")?;
        let mut idx = memory::try_vec(idx_elems, 0.0f32, "snapshot DSA idx K")?;
        if len > 0 {
            md.copy_range_to_cpu(0, len, &mut k, &mut v, &mut idx);
        }
        Ok(DsaLayerState {
            len,
            head_dim: md.head_dim,
            idx_head_dim: md.idx_dim,
            kv_bf16,
            k_cache: k,
            v_cache: v,
            k_cache_bf16: Vec::new(),
            v_cache_bf16: Vec::new(),
            idx_k_cache: idx,
            charged_bytes: 0,
        })
    }
}

pub(super) fn copy_snapshot_dsa_to_metal(md: &mut MetalDsaState, sd: &DsaLayerState) -> Result<()> {
    md.ensure_cap(sd.len.max(1))?;
    md.len = sd.len;
    if sd.len == 0 {
        return Ok(());
    }
    let kv_elems = sd.len * sd.head_dim;
    let idx_elems = sd.len * sd.idx_head_dim;
    if sd.kv_bf16 && !sd.k_cache_bf16.is_empty() {
        anyhow::ensure!(
            sd.k_cache_bf16.len() >= kv_elems
                && sd.v_cache_bf16.len() >= kv_elems
                && sd.idx_k_cache.len() >= idx_elems,
            "bf16 DSA snapshot shape mismatch"
        );
        let _temp = memory::reserve_transient((kv_elems * 8) as u64, "DSA bf16 restore temp")?;
        let mut kf = memory::try_vec(kv_elems, 0.0f32, "DSA bf16 restore K temp")?;
        let mut vf = memory::try_vec(kv_elems, 0.0f32, "DSA bf16 restore V temp")?;
        for i in 0..kv_elems {
            kf[i] = f32::from_bits((sd.k_cache_bf16[i] as u32) << 16);
            vf[i] = f32::from_bits((sd.v_cache_bf16[i] as u32) << 16);
        }
        md.copy_range_from_cpu(0, sd.len, &kf, &vf, &sd.idx_k_cache[..idx_elems])?;
    } else {
        anyhow::ensure!(
            sd.k_cache.len() >= kv_elems
                && sd.v_cache.len() >= kv_elems
                && sd.idx_k_cache.len() >= idx_elems,
            "f32 DSA snapshot shape mismatch"
        );
        md.copy_range_from_cpu(
            0,
            sd.len,
            &sd.k_cache[..kv_elems],
            &sd.v_cache[..kv_elems],
            &sd.idx_k_cache[..idx_elems],
        )?;
    }
    Ok(())
}
