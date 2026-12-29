//! On-demand Pixtral ViT encoder on Direct Metal 3/4 GPU.

use std::time::Instant;

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::config::{MistralParams, VisionEncoderConfig};
use crate::kernels::gemm_bf16_amx;
use crate::memory::{self, MemoryAccount};
use crate::metal::MtlBuf;
use crate::weights::{Bf16Matrix, WeightSource};

use super::preprocess::{patch_merge_permute, precompute_rope_2d, EncodedImage, PreprocessedImage};

struct VisionLayerWeights<'a> {
    m_attn_norm: Option<MtlBuf>,
    wq: Bf16Matrix<'a>,
    wk: Bf16Matrix<'a>,
    wv: Bf16Matrix<'a>,
    wo: Bf16Matrix<'a>,
    m_ffn_norm: Option<MtlBuf>,
    w1: Bf16Matrix<'a>,
    w2: Bf16Matrix<'a>,
    w3: Bf16Matrix<'a>,
}

/// On-demand Pixtral / Mistral 5 Vision Tower + PatchMerger + Vision-Language Adapter.
pub struct VisionEncoder<'a> {
    pub cfg: VisionEncoderConfig,
    pub text_dim: usize,
    pub norm_eps: f32,

    patch_conv: Bf16Matrix<'a>,
    m_ln_pre: Option<MtlBuf>,
    layers: Vec<VisionLayerWeights<'a>>,
    m_pre_mm_norm: Option<MtlBuf>,
    patch_merger: Bf16Matrix<'a>,
    adapter_w_in: Bf16Matrix<'a>,
    adapter_w_out: Bf16Matrix<'a>,
    charged_bytes: u64,
}

impl<'a> VisionEncoder<'a> {
    /// Load all vision weights directly from official Mistral safetensors shards.
    pub fn load(params: &MistralParams, store: &'a WeightSource) -> Result<Self> {
        let cfg = params
            .vision_encoder
            .clone()
            .context("checkpoint params.json does not contain a vision_encoder configuration")?;
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let ps = cfg.patch_size;
        let ch = cfg.num_channels;
        let s = cfg.spatial_merge_size;
        let td = params.dim;

        let charged = cfg.estimate_bytes(td);
        memory::charge_global(
            MemoryAccount::Vision,
            charged,
            "Pixtral vision encoder load",
        )?;
        let build: Result<Self> = (|| {
            // `patch_conv.weight` is `[d, 3, 14, 14]` -> `[d, 588]`, kept on CPU for AMX GEMM
            // (K=588 is not a multiple of 8; CPU AMX finishes in ~1 ms with zero alignment issues).
            let patch_conv = store.bf16_matrix_shaped(
                "vision_encoder.patch_conv.weight",
                &[d, ch, ps, ps],
                d,
                ch * ps * ps,
                false,
            )?;
            let ln_pre = store.load_f32_vec("vision_encoder.ln_pre.weight", &[d])?;
            let m_ln_pre = Some(MtlBuf::from_f32(&ln_pre).context("alloc vision ln_pre")?);

            // Load all transformer layers in parallel across P-cores.
            let layers_res: Result<Vec<VisionLayerWeights<'a>>> = (0..cfg.num_hidden_layers)
                .into_par_iter()
                .map(|i| {
                    let pfx = format!("vision_encoder.transformer.layers.{i}");
                    let attn_norm =
                        store.load_f32_vec(&format!("{pfx}.attention_norm.weight"), &[d])?;
                    let m_attn_norm =
                        Some(MtlBuf::from_f32(&attn_norm).context("alloc vision attn_norm")?);
                    let wq =
                        store.bf16_matrix(&format!("{pfx}.attention.wq.weight"), d, d, true)?;
                    let wk =
                        store.bf16_matrix(&format!("{pfx}.attention.wk.weight"), d, d, true)?;
                    let wv =
                        store.bf16_matrix(&format!("{pfx}.attention.wv.weight"), d, d, true)?;
                    let wo =
                        store.bf16_matrix(&format!("{pfx}.attention.wo.weight"), d, d, true)?;

                    let ffn_norm = store.load_f32_vec(&format!("{pfx}.ffn_norm.weight"), &[d])?;
                    let m_ffn_norm =
                        Some(MtlBuf::from_f32(&ffn_norm).context("alloc vision ffn_norm")?);
                    let w1 = store.bf16_matrix(
                        &format!("{pfx}.feed_forward.w1.weight"),
                        inter,
                        d,
                        true,
                    )?;
                    let w2 = store.bf16_matrix(
                        &format!("{pfx}.feed_forward.w2.weight"),
                        d,
                        inter,
                        true,
                    )?;
                    let w3 = store.bf16_matrix(
                        &format!("{pfx}.feed_forward.w3.weight"),
                        inter,
                        d,
                        true,
                    )?;

                    Ok(VisionLayerWeights {
                        m_attn_norm,
                        wq,
                        wk,
                        wv,
                        wo,
                        m_ffn_norm,
                        w1,
                        w2,
                        w3,
                    })
                })
                .collect();
            let layers = layers_res?;

            let pre_mm_norm = if cfg.add_pre_mm_projector_layer_norm {
                Some(store.load_f32_vec("pre_mm_projector_norm.weight", &[d])?)
            } else {
                None
            };
            let m_pre_mm_norm = match pre_mm_norm.as_deref() {
                Some(v) => Some(MtlBuf::from_f32(v).context("alloc vision pre_mm_norm")?),
                None => None,
            };

            let patch_merger =
                store.bf16_matrix("patch_merger.merging_layer.weight", d, d * s * s, true)?;
            let adapter_w_in =
                store.bf16_matrix("vision_language_adapter.w_in.weight", td, d, true)?;
            let adapter_w_out =
                store.bf16_matrix("vision_language_adapter.w_out.weight", td, td, true)?;

            Ok(Self {
                cfg,
                text_dim: td,
                norm_eps: params.norm_eps,
                patch_conv,
                m_ln_pre,
                layers,
                m_pre_mm_norm,
                patch_merger,
                adapter_w_in,
                adapter_w_out,
                charged_bytes: charged,
            })
        })();
        if build.is_err() {
            memory::release_global(MemoryAccount::Vision, charged);
        }
        build
    }

    /// Encode a preprocessed image into `[token_h * token_w, text_dim]` embeddings.
    pub fn encode(&self, prep: &PreprocessedImage) -> Result<EncodedImage> {
        let t0 = Instant::now();
        let d = self.cfg.hidden_size;
        let ps = self.cfg.patch_size;
        let ch = self.cfg.num_channels;
        let patch_k = ch * ps * ps;
        let n_patches = prep.patch_h * prep.patch_w;
        let n_merged = prep.token_h * prep.token_w;
        let plane = prep.target_width * prep.target_height;
        let inter = self.cfg.intermediate_size;
        let s = self.cfg.spatial_merge_size;
        let hd = self.cfg.head_dim();
        let td = self.text_dim;
        let patches_bytes = n_patches.saturating_mul(patch_k).saturating_mul(4);
        let x_bytes = n_patches.saturating_mul(d).saturating_mul(4);
        let rope_bytes = n_patches.saturating_mul(hd).saturating_mul(4);
        let max_w_elems = (d * d)
            .max(inter * d)
            .max(d * (d * s * s))
            .max(td * d)
            .max(td * td)
            .max(d * patch_k);
        let w_scratch_bytes = max_w_elems.saturating_mul(4);
        let tail_bytes = n_patches
            .saturating_mul(d)
            .saturating_add(n_merged.saturating_mul(d))
            .saturating_add(n_merged.saturating_mul(td).saturating_mul(2))
            .saturating_mul(4);
        let metal_main = n_patches
            .saturating_mul(d)
            .saturating_mul(8)
            .saturating_add(n_patches.saturating_mul(inter).saturating_mul(2))
            .saturating_mul(4);
        let encode_bytes = patches_bytes
            .saturating_add(x_bytes)
            .saturating_add(metal_main)
            .saturating_add(rope_bytes)
            .saturating_add(tail_bytes)
            .saturating_add(w_scratch_bytes)
            .saturating_add(16 * 1024 * 1024);
        let _transient = memory::reserve_transient(encode_bytes as u64, "vision encode")?;

        // 1. Extract non-overlapping [ch, ps, ps] patches into `[n_patches, patch_k]`
        let mut patches = memory::try_vec(n_patches * patch_k, 0.0f32, "vision patches")?;
        patches
            .par_chunks_mut(patch_k)
            .enumerate()
            .for_each(|(pidx, dst)| {
                let py = pidx / prep.patch_w;
                let px = pidx % prep.patch_w;
                let y0 = py * ps;
                let x0 = px * ps;
                for c in 0..ch {
                    let c_base = c * plane;
                    let dst_c = c * ps * ps;
                    for dy in 0..ps {
                        let row_off = c_base + (y0 + dy) * prep.target_width + x0;
                        let dst_r = dst_c + dy * ps;
                        dst[dst_r..dst_r + ps].copy_from_slice(&prep.chw[row_off..row_off + ps]);
                    }
                }
            });

        // 2. Patch embedding projection (`patch_conv`: `[n_patches, 588] @ [2048, 588]^T`)
        let mut x = memory::try_vec(n_patches * d, 0.0f32, "vision x")?;
        let mut w_scratch = Vec::new();
        gemm_bf16_amx(
            self.patch_conv.as_view(),
            &patches,
            n_patches,
            &mut x,
            &mut w_scratch,
        )?;

        // 3. Precompute 2D RoPE cos/sin tables for `(patch_h, patch_w)`
        let (cos_tab, sin_tab) = precompute_rope_2d(
            prep.patch_h,
            prep.patch_w,
            self.cfg.head_dim(),
            self.cfg.rope_theta,
        )?;

        // 4. Run 30-layer ViT + pre_mm_projector_norm + patch_merger + vision_language_adapter
        let embeddings = self.forward_metal(&x, &cos_tab, &sin_tab, prep)?;
        let mut token_ids = memory::try_vec(prep.token_ids.len(), 0u32, "vision token ids")?;
        token_ids.copy_from_slice(&prep.token_ids);

        Ok(EncodedImage {
            orig_width: prep.orig_width,
            orig_height: prep.orig_height,
            target_width: prep.target_width,
            target_height: prep.target_height,
            token_h: prep.token_h,
            token_w: prep.token_w,
            token_ids,
            embeddings,
            text_dim: self.text_dim,
            content_hash: prep.content_hash,
            encode_time: t0.elapsed(),
        })
    }

    #[cfg(target_os = "macos")]
    fn forward_metal(
        &self,
        x_in: &[f32],
        cos_tab: &[f32],
        sin_tab: &[f32],
        prep: &PreprocessedImage,
    ) -> Result<Vec<f32>> {
        use crate::metal::*;
        let n = prep.patch_h * prep.patch_w;
        let d = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.head_dim();
        let eps = self.norm_eps;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let td = self.text_dim;
        let s = self.cfg.spatial_merge_size;
        let n_merged = prep.token_h * prep.token_w;

        let m_x_raw = MtlBuf::from_f32(x_in).context("alloc vision x_raw")?;
        let m_x = MtlBuf::alloc(n * d * 4).context("alloc vision x")?;
        let m_x_norm = MtlBuf::alloc(n * d * 4).context("alloc vision x_norm")?;
        let m_q = MtlBuf::alloc(n * d * 4).context("alloc vision q")?;
        let m_k = MtlBuf::alloc(n * d * 4).context("alloc vision k")?;
        let m_v = MtlBuf::alloc(n * d * 4).context("alloc vision v")?;
        let m_attn_out = MtlBuf::alloc(n * d * 4).context("alloc vision attn_out")?;
        let m_proj_out = MtlBuf::alloc(n * d * 4).context("alloc vision proj_out")?;
        let m_ffn_g = MtlBuf::alloc(n * inter * 4).context("alloc vision ffn_g")?;
        let m_ffn_u = MtlBuf::alloc(n * inter * 4).context("alloc vision ffn_u")?;
        let m_cos = MtlBuf::from_f32(cos_tab).context("alloc vision cos")?;
        let m_sin = MtlBuf::from_f32(sin_tab).context("alloc vision sin")?;

        let ln_pre = self.m_ln_pre.as_ref().context("missing Metal ln_pre")?;

        unsafe {
            mist_mtl_begin_batch();
            // ln_pre RMSNorm: m_x_raw -> m_x
            mist_mtl_enc_rms_norm_batch(
                m_x_raw.raw(),
                ln_pre.raw(),
                m_x.raw(),
                eps,
                d as u32,
                n as u32,
            );

            for layer in &self.layers {
                let an = layer.m_attn_norm.as_ref().unwrap().raw();
                let fn_ = layer.m_ffn_norm.as_ref().unwrap().raw();

                // Attention block
                mist_mtl_enc_rms_norm_batch(m_x.raw(), an, m_x_norm.raw(), eps, d as u32, n as u32);
                mist_mtl_enc_bf16_gemm(
                    layer.wq.mtl().unwrap().raw(),
                    m_x_norm.raw(),
                    m_q.raw(),
                    d as u32,
                    d as u32,
                    n as u32,
                );
                mist_mtl_enc_bf16_gemm(
                    layer.wk.mtl().unwrap().raw(),
                    m_x_norm.raw(),
                    m_k.raw(),
                    d as u32,
                    d as u32,
                    n as u32,
                );
                mist_mtl_enc_bf16_gemm(
                    layer.wv.mtl().unwrap().raw(),
                    m_x_norm.raw(),
                    m_v.raw(),
                    d as u32,
                    d as u32,
                    n as u32,
                );
                mist_mtl_enc_vision_rope2d(
                    m_q.raw(),
                    m_k.raw(),
                    m_cos.raw(),
                    m_sin.raw(),
                    n as u32,
                    n_heads as u32,
                    head_dim as u32,
                );
                mist_mtl_enc_vision_attn(
                    m_q.raw(),
                    m_k.raw(),
                    m_v.raw(),
                    m_attn_out.raw(),
                    n as u32,
                    n_heads as u32,
                    head_dim as u32,
                    scale,
                );
                mist_mtl_enc_bf16_gemm(
                    layer.wo.mtl().unwrap().raw(),
                    m_attn_out.raw(),
                    m_proj_out.raw(),
                    d as u32,
                    d as u32,
                    n as u32,
                );
                mist_mtl_enc_vec_add(m_x.raw(), m_proj_out.raw(), m_x.raw(), (n * d) as u32);

                // FFN block (SwiGLU)
                mist_mtl_enc_rms_norm_batch(
                    m_x.raw(),
                    fn_,
                    m_x_norm.raw(),
                    eps,
                    d as u32,
                    n as u32,
                );
                mist_mtl_enc_bf16_gemm(
                    layer.w1.mtl().unwrap().raw(),
                    m_x_norm.raw(),
                    m_ffn_g.raw(),
                    inter as u32,
                    d as u32,
                    n as u32,
                );
                mist_mtl_enc_bf16_gemm(
                    layer.w3.mtl().unwrap().raw(),
                    m_x_norm.raw(),
                    m_ffn_u.raw(),
                    inter as u32,
                    d as u32,
                    n as u32,
                );
                mist_mtl_enc_vision_swiglu(
                    m_ffn_g.raw(),
                    m_ffn_u.raw(),
                    m_ffn_g.raw(),
                    (n * inter) as u32,
                );
                mist_mtl_enc_bf16_gemm(
                    layer.w2.mtl().unwrap().raw(),
                    m_ffn_g.raw(),
                    m_proj_out.raw(),
                    d as u32,
                    inter as u32,
                    n as u32,
                );
                mist_mtl_enc_vec_add(m_x.raw(), m_proj_out.raw(), m_x.raw(), (n * d) as u32);
            }

            // pre_mm_projector_norm
            if let Some(ref pre_mm) = self.m_pre_mm_norm {
                mist_mtl_enc_rms_norm_batch(
                    m_x.raw(),
                    pre_mm.raw(),
                    m_x_norm.raw(),
                    eps,
                    d as u32,
                    n as u32,
                );
            } else {
                mist_mtl_enc_copy_f32(m_x.raw(), 0, m_x_norm.raw(), 0, (n * d) as u32);
            }
            mist_mtl_commit_and_wait();
        }

        // PatchMerger spatial unfold `(c, kh, kw)` on UMA shared buffer -> GPU GEMM + Adapter
        let permuted = patch_merge_permute(m_x_norm.as_f32(), prep.patch_h, prep.patch_w, d, s)?;
        let m_perm = MtlBuf::from_f32(&permuted).context("alloc vision permuted")?;
        let m_merged = MtlBuf::alloc(n_merged * d * 4).context("alloc vision merged")?;
        let m_h_ad = MtlBuf::alloc(n_merged * td * 4).context("alloc vision h_ad")?;
        let m_out = MtlBuf::alloc(n_merged * td * 4).context("alloc vision out")?;

        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_bf16_gemm(
                self.patch_merger.mtl().unwrap().raw(),
                m_perm.raw(),
                m_merged.raw(),
                d as u32,
                (d * s * s) as u32,
                n_merged as u32,
            );
            mist_mtl_enc_bf16_gemm(
                self.adapter_w_in.mtl().unwrap().raw(),
                m_merged.raw(),
                m_h_ad.raw(),
                td as u32,
                d as u32,
                n_merged as u32,
            );
            if self.cfg.projector_gelu_tanh_approximate {
                mist_mtl_enc_vision_gelu_tanh(m_h_ad.raw(), (n_merged * td) as u32);
            } else {
                mist_mtl_enc_vision_gelu_exact(m_h_ad.raw(), (n_merged * td) as u32);
            }
            mist_mtl_enc_bf16_gemm(
                self.adapter_w_out.mtl().unwrap().raw(),
                m_h_ad.raw(),
                m_out.raw(),
                td as u32,
                td as u32,
                n_merged as u32,
            );
            mist_mtl_commit_and_wait();
        }

        let mut out = memory::try_vec(m_out.as_f32().len(), 0.0f32, "vision metal out")?;
        out.copy_from_slice(m_out.as_f32());
        Ok(out)
    }

    #[cfg(not(target_os = "macos"))]
    fn forward_metal(
        &self,
        _x_in: &[f32],
        _cos_tab: &[f32],
        _sin_tab: &[f32],
        _prep: &PreprocessedImage,
    ) -> Result<Vec<f32>> {
        anyhow::bail!("Direct Metal 3/4 inference requires macOS on Apple Silicon")
    }
}

impl Drop for VisionEncoder<'_> {
    fn drop(&mut self) {
        if self.charged_bytes > 0 {
            memory::release_global(MemoryAccount::Vision, self.charged_bytes);
        }
    }
}
