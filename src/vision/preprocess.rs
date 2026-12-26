//! Image decoding, Pillow-exact Bicubic resizing, CLIP normalization and token-grid layout.

use std::fs;
use std::path::Path;
use std::time::Duration;

use anyhow::{bail, ensure, Context, Result};
use base64::Engine;
use rayon::prelude::*;

use crate::config::VisionEncoderConfig;
use crate::memory;

pub const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
pub const CLIP_STD: [f32; 3] = [0.26862954, 0.261_302_6, 0.275_777_1];

/// Decoded raw 8-bit RGB image (`rgb.len() == width * height * 3`).
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// Preprocessed image ready for the Pixtral ViT encoder.
#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub orig_width: usize,
    pub orig_height: usize,
    pub target_width: usize,
    pub target_height: usize,
    /// Number of raw ViT patches vertically (`target_height / patch_size`).
    pub patch_h: usize,
    /// Number of raw ViT patches horizontally (`target_width / patch_size`).
    pub patch_w: usize,
    /// Number of merged visual tokens vertically (`patch_h / spatial_merge_size`).
    pub token_h: usize,
    /// Number of merged visual tokens horizontally (`patch_w / spatial_merge_size`).
    pub token_w: usize,
    /// Normalized CHW float32 tensor `[3, target_height, target_width]`.
    pub chw: Vec<f32>,
    /// Exact Tekken v15 placeholder token sequence (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`).
    pub token_ids: Vec<u32>,
    /// Stable 64-bit content hash for prefix-cache disambiguation.
    pub content_hash: u64,
}

/// Output of running `VisionEncoder::encode` on a preprocessed image.
#[derive(Debug, Clone)]
pub struct EncodedImage {
    pub orig_width: usize,
    pub orig_height: usize,
    pub target_width: usize,
    pub target_height: usize,
    pub token_h: usize,
    pub token_w: usize,
    /// Placeholder sequence containing `token_h * token_w` copies of `image_token_id`,
    /// `token_h - 1` copies of `image_break_token_id`, and 1 trailing `image_end_token_id`.
    pub token_ids: Vec<u32>,
    /// Projected embeddings `[token_h * token_w, text_dim]` aligned 1-to-1 with `image_token_id`.
    pub embeddings: Vec<f32>,
    #[allow(dead_code)]
    pub text_dim: usize,
    #[allow(dead_code)]
    pub content_hash: u64,
    pub encode_time: Duration,
}

impl EncodedImage {
    pub fn n_img_tokens(&self) -> usize {
        self.token_h * self.token_w
    }
}

/// Decode an image from a local file path OR a `data:image/...;base64,...` data URI.
pub fn load_image_source(source: &str) -> Result<RgbImage> {
    if let Some(rest) = source.strip_prefix("data:") {
        let comma = rest
            .find(',')
            .context("invalid data URI: missing ',' separator")?;
        let header = &rest[..comma];
        ensure!(
            header.ends_with(";base64"),
            "unsupported data URI encoding '{header}': expected ';base64'"
        );
        let b64_clean: String = rest[comma + 1..]
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(&b64_clean)
            .context("failed to decode base64 image data URI")?;
        return decode_image_bytes(&bytes)
            .context("failed to decode image bytes from base64 data URI");
    }

    let path = Path::new(source);
    let bytes = fs::read(path)
        .with_context(|| format!("failed to read image file '{}'", path.display()))?;
    decode_image_bytes(&bytes)
        .with_context(|| format!("failed to decode image file '{}'", path.display()))
}

/// Decode encoded image bytes (PNG, JPEG, WebP, HEIC, GIF, BMP, TIFF, ICO via macOS ImageIO,
/// plus pure-Rust binary PPM `P6` fallback).
pub fn decode_image_bytes(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.starts_with(b"P6") {
        if let Ok(img) = decode_ppm_p6(bytes) {
            return Ok(img);
        }
    }

    #[cfg(target_os = "macos")]
    {
        let mut w: u32 = 0;
        let mut h: u32 = 0;
        let mut ptr: *mut u8 = std::ptr::null_mut();
        let rc = unsafe {
            crate::metal::mist_decode_image_rgb(
                bytes.as_ptr(),
                bytes.len(),
                &mut w,
                &mut h,
                &mut ptr,
            )
        };
        if rc == 0 && !ptr.is_null() && w > 0 && h > 0 {
            let len = (w as usize) * (h as usize) * 3;
            let mut rgb = match memory::try_vec(len, 0u8, "image decode RGB") {
                Ok(v) => v,
                Err(e) => {
                    unsafe { crate::metal::mist_free_bytes(ptr) };
                    return Err(e);
                }
            };
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, rgb.as_mut_ptr(), len);
                crate::metal::mist_free_bytes(ptr);
            }
            return Ok(RgbImage {
                width: w as usize,
                height: h as usize,
                rgb,
            });
        }
        bail!("macOS ImageIO failed to decode image (rc={rc})");
    }

    #[cfg(not(target_os = "macos"))]
    {
        bail!("image decoding requires macOS ImageIO or PPM P6 format");
    }
}

/// Pure-Rust binary PPM (`P6`) decoder (useful for portable unit tests and raw pipelines).
fn decode_ppm_p6(bytes: &[u8]) -> Result<RgbImage> {
    let mut i = 0usize;
    let next_tok = |pos: &mut usize| -> Result<String> {
        while *pos < bytes.len() {
            let b = bytes[*pos];
            if b.is_ascii_whitespace() {
                *pos += 1;
            } else if b == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            } else {
                break;
            }
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        ensure!(*pos > start, "unexpected EOF in PPM header");
        Ok(std::str::from_utf8(&bytes[start..*pos])?.to_string())
    };
    let magic = next_tok(&mut i)?;
    ensure!(magic == "P6", "expected PPM P6");
    let width: usize = next_tok(&mut i)?.parse()?;
    let height: usize = next_tok(&mut i)?.parse()?;
    let maxval: usize = next_tok(&mut i)?.parse()?;
    ensure!(maxval == 255, "expected PPM maxval 255, got {maxval}");
    ensure!(i < bytes.len() && bytes[i].is_ascii_whitespace());
    i += 1;
    let expected = width * height * 3;
    ensure!(bytes.len() >= i + expected, "truncated PPM pixel payload");
    let mut rgb = memory::try_vec(expected, 0u8, "PPM RGB")?;
    rgb.copy_from_slice(&bytes[i..i + expected]);
    Ok(RgbImage { width, height, rgb })
}

/// Official `mistral_common` `_image_to_num_tokens` sizing rule:
/// clamps longest side to `max_image_size` preserving aspect ratio, then rounds up
/// to whole multiples of `patch_size * spatial_merge_size`.
pub fn compute_image_token_grid(
    orig_w: usize,
    orig_h: usize,
    cfg: &VisionEncoderConfig,
) -> (usize, usize) {
    let mut w = orig_w.max(1) as f64;
    let mut h = orig_h.max(1) as f64;
    let max_sz = cfg.max_image_size as f64;
    let ratio = (h / max_sz).max(w / max_sz);
    let (w_int, h_int) = if ratio > 1.0 {
        (
            (w / ratio).round().max(1.0) as usize,
            (h / ratio).round().max(1.0) as usize,
        )
    } else {
        w = w.max(1.0);
        h = h.max(1.0);
        (w as usize, h as usize)
    };
    let eff = cfg.effective_patch_size();
    let w_tokens = (w_int - 1) / eff + 1;
    let h_tokens = (h_int - 1) / eff + 1;
    (w_tokens, h_tokens)
}

/// Build the exact Tekken v15 placeholder token sequence for a `(token_w, token_h)` image grid:
/// each row has `token_w` copies of `[IMG]`, separated by `[IMG_BREAK]`, and the final row
/// ends with `[IMG_END]`.
pub fn build_image_token_grid(
    token_w: usize,
    token_h: usize,
    cfg: &VisionEncoderConfig,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(token_h * (token_w + 1));
    for r in 0..token_h {
        for _ in 0..token_w {
            ids.push(cfg.image_token_id);
        }
        if r + 1 < token_h {
            ids.push(cfg.image_break_token_id);
        } else {
            ids.push(cfg.image_end_token_id);
        }
    }
    ids
}

/// Keys' cubic interpolation kernel (`a = -0.5`, exact match to `PIL.Image.Resampling.BICUBIC`).
#[inline]
fn cubic_kernel(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((1.5 * x - 2.5) * x) * x + 1.0
    } else if x < 2.0 {
        ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    } else {
        0.0
    }
}

/// Separable anti-aliased Keys Bicubic resize matching Pillow's `Image.resize(..., BICUBIC)`.
/// Operates in floating-point RGB [0..255] and clamps to [0, 255] rounded to `u8`.
pub fn resize_rgb_bicubic(img: &RgbImage, dst_w: usize, dst_h: usize) -> Result<RgbImage> {
    if img.width == dst_w && img.height == dst_h {
        let mut rgb = memory::try_vec(img.rgb.len(), 0u8, "vision bicubic clone")?;
        rgb.copy_from_slice(&img.rgb);
        return Ok(RgbImage {
            width: img.width,
            height: img.height,
            rgb,
        });
    }
    let src_w = img.width;
    let src_h = img.height;

    // Precompute 1D filter taps along an axis (Pillow exact center-aligned coordinates).
    let build_taps = |src_len: usize, dst_len: usize| -> Result<Vec<(usize, Vec<f64>)>> {
        let scale = (src_len as f64) / (dst_len as f64);
        let filter_scale = scale.max(1.0);
        let support = 2.0 * filter_scale;
        let inv_scale = 1.0 / filter_scale;

        let mut taps = memory::try_vec_with_capacity(dst_len, "vision bicubic taps")?;
        for d in 0..dst_len {
            let center = (d as f64 + 0.5) * scale;
            let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
            let xmax = ((center + support + 0.5).floor() as isize).min(src_len as isize) as usize;
            let count = xmax.saturating_sub(xmin).max(1);
            let mut weights = memory::try_vec(count, 0.0f64, "vision bicubic weights")?;
            let mut sum = 0.0f64;
            for (k, x) in (xmin..xmin + count).enumerate() {
                let xx = (x as f64 + 0.5 - center) * inv_scale;
                let w = cubic_kernel(xx);
                weights[k] = w;
                sum += w;
            }
            if sum.abs() > 1e-12 {
                for w in &mut weights {
                    *w /= sum;
                }
            } else {
                weights[0] = 1.0;
            }
            taps.push((xmin, weights));
        }
        Ok(taps)
    };

    let x_taps = build_taps(src_w, dst_w)?;
    let y_taps = build_taps(src_h, dst_h)?;

    // Pass 1: horizontal resample -> `[src_h, dst_w, 3]` f32
    let mut tmp = memory::try_vec(src_h * dst_w * 3, 0.0f32, "vision bicubic tmp")?;
    tmp.par_chunks_mut(dst_w * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &img.rgb[y * src_w * 3..(y + 1) * src_w * 3];
            for (x, (xmin, wts)) in x_taps.iter().enumerate() {
                let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                for (k, &w) in wts.iter().enumerate() {
                    let base = (*xmin + k) * 3;
                    r += src_row[base] as f64 * w;
                    g += src_row[base + 1] as f64 * w;
                    b += src_row[base + 2] as f64 * w;
                }
                let out = x * 3;
                dst_row[out] = r as f32;
                dst_row[out + 1] = g as f32;
                dst_row[out + 2] = b as f32;
            }
        });

    // Pass 2: vertical resample -> `[dst_h, dst_w, 3]` u8
    let mut rgb = memory::try_vec(dst_h * dst_w * 3, 0u8, "vision bicubic rgb")?;
    rgb.par_chunks_mut(dst_w * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let (ymin, ref wts) = y_taps[y];
            for x in 0..dst_w {
                let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
                let col_off = x * 3;
                for (k, &w) in wts.iter().enumerate() {
                    let base = (ymin + k) * dst_w * 3 + col_off;
                    r += tmp[base] as f64 * w;
                    g += tmp[base + 1] as f64 * w;
                    b += tmp[base + 2] as f64 * w;
                }
                dst_row[col_off] = r.round().clamp(0.0, 255.0) as u8;
                dst_row[col_off + 1] = g.round().clamp(0.0, 255.0) as u8;
                dst_row[col_off + 2] = b.round().clamp(0.0, 255.0) as u8;
            }
        });

    Ok(RgbImage {
        width: dst_w,
        height: dst_h,
        rgb,
    })
}

/// Preprocess a raw RGB image into CLIP-normalized CHW tensor + exact Tekken v15 placeholder tokens.
pub fn preprocess_image(img: &RgbImage, cfg: &VisionEncoderConfig) -> Result<PreprocessedImage> {
    let (token_w, token_h) = compute_image_token_grid(img.width, img.height, cfg);
    let eff = cfg.effective_patch_size();
    let target_w = token_w * eff;
    let target_h = token_h * eff;
    let patch_w = target_w / cfg.patch_size;
    let patch_h = target_h / cfg.patch_size;

    let resample_bytes = img
        .rgb
        .len()
        .saturating_add(
            img.height
                .max(target_h)
                .saturating_mul(target_w)
                .saturating_mul(3)
                .saturating_mul(4),
        )
        .saturating_add(target_w.saturating_mul(target_h).saturating_mul(3));
    let chw_bytes = target_w
        .saturating_mul(target_h)
        .saturating_mul(12)
        .saturating_add(64 * 1024);
    let _transient = memory::reserve_transient(
        resample_bytes.saturating_add(chw_bytes) as u64,
        "vision preprocess",
    )?;

    let resized = resize_rgb_bicubic(img, target_w, target_h)?;

    let plane = target_w * target_h;
    let mut chw = memory::try_vec(3 * plane, 0.0f32, "vision CHW")?;
    let inv255 = 1.0f32 / 255.0f32;
    let inv_std = [1.0 / CLIP_STD[0], 1.0 / CLIP_STD[1], 1.0 / CLIP_STD[2]];
    for i in 0..plane {
        let p = i * 3;
        chw[i] = (resized.rgb[p] as f32 * inv255 - CLIP_MEAN[0]) * inv_std[0];
        chw[plane + i] = (resized.rgb[p + 1] as f32 * inv255 - CLIP_MEAN[1]) * inv_std[1];
        chw[2 * plane + i] = (resized.rgb[p + 2] as f32 * inv255 - CLIP_MEAN[2]) * inv_std[2];
    }

    // Content hash over resized dimensions + RGB bytes (FNV-1a 64-bit) for prefix-cache safety.
    let mut h = 0xcbf29ce484222325u64;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&(target_w as u64).to_le_bytes());
    mix(&(target_h as u64).to_le_bytes());
    mix(&resized.rgb);

    let token_ids = build_image_token_grid(token_w, token_h, cfg);
    Ok(PreprocessedImage {
        orig_width: img.width,
        orig_height: img.height,
        target_width: target_w,
        target_height: target_h,
        patch_h,
        patch_w,
        token_h,
        token_w,
        chw,
        token_ids,
        content_hash: h,
    })
}

/// Precompute Pixtral 2D RoPE `(cos, sin)` tables of shape `[patch_h * patch_w, head_dim / 2]`.
/// Matches `mistral_inference.rope.precompute_freqs_cis_2d`:
/// - First `head_dim / 4` complex pairs use height coordinate `py` with even frequencies `freqs[::2]`
/// - Last `head_dim / 4` complex pairs use width coordinate `px` with odd frequencies `freqs[1::2]`
pub fn precompute_rope_2d(
    patch_h: usize,
    patch_w: usize,
    head_dim: usize,
    theta: f32,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let half_d = head_dim / 2;
    let quarter_d = head_dim / 4;
    let mut freqs = memory::try_vec_with_capacity(half_d, "vision rope freqs")?;
    for i in 0..half_d {
        let exp = (2 * i) as f64 / (head_dim as f64);
        freqs.push((1.0 / (theta as f64).powf(exp)) as f32);
    }

    let n = patch_h * patch_w;
    let mut cos_tab = memory::try_vec(n * half_d, 0.0f32, "vision rope cos")?;
    let mut sin_tab = memory::try_vec(n * half_d, 0.0f32, "vision rope sin")?;

    for py in 0..patch_h {
        let py_f = py as f32;
        for px in 0..patch_w {
            let px_f = px as f32;
            let row = (py * patch_w + px) * half_d;
            for i in 0..quarter_d {
                let ah = py_f * freqs[2 * i];
                cos_tab[row + i] = ah.cos();
                sin_tab[row + i] = ah.sin();

                let aw = px_f * freqs[2 * i + 1];
                cos_tab[row + quarter_d + i] = aw.cos();
                sin_tab[row + quarter_d + i] = aw.sin();
            }
        }
    }
    Ok((cos_tab, sin_tab))
}

/// Apply Pixtral 2D complex-pair RoPE in-place on `x` (`[n_tok, n_heads * head_dim]`).
pub fn apply_rope_2d_cpu(
    x: &mut [f32],
    cos_tab: &[f32],
    sin_tab: &[f32],
    n_tok: usize,
    n_heads: usize,
    head_dim: usize,
) {
    let half_d = head_dim / 2;
    let stride = n_heads * head_dim;
    x.par_chunks_mut(stride).enumerate().for_each(|(tok, row)| {
        let c_row = &cos_tab[tok * half_d..(tok + 1) * half_d];
        let s_row = &sin_tab[tok * half_d..(tok + 1) * half_d];
        for h in 0..n_heads {
            let h_off = h * head_dim;
            for p in 0..half_d {
                let c = c_row[p];
                let s = s_row[p];
                let x0 = row[h_off + 2 * p];
                let x1 = row[h_off + 2 * p + 1];
                row[h_off + 2 * p] = x0 * c - x1 * s;
                row[h_off + 2 * p + 1] = x0 * s + x1 * c;
            }
        }
    });
    debug_assert_eq!(x.len(), n_tok * stride);
}

/// GELU with tanh approximation (`projector_gelu_tanh_approximate = true`).
#[inline]
pub fn gelu_tanh(v: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6; // sqrt(2 / pi)
    let inner = SQRT_2_OVER_PI * (v + 0.044715 * v * v * v);
    0.5 * v * (1.0 + inner.tanh())
}

/// Exact `PatchMerger.permute` matching vLLM / HF Transformers (`F.unfold` on `(1, D, H, W)`):
/// Reorders `[patch_h * patch_w, dim]` -> `[token_h * token_w, dim * s * s]` with inner
/// axis order `(c, kh, kw)`.
pub fn patch_merge_permute(
    x: &[f32],
    patch_h: usize,
    patch_w: usize,
    dim: usize,
    s: usize,
) -> Result<Vec<f32>> {
    let tok_h = patch_h / s;
    let tok_w = patch_w / s;
    let s2 = s * s;
    let merged_dim = dim * s2;
    let mut out = memory::try_vec(tok_h * tok_w * merged_dim, 0.0f32, "vision patch merge")?;

    out.par_chunks_mut(merged_dim)
        .enumerate()
        .for_each(|(idx, dst)| {
            let oh = idx / tok_w;
            let ow = idx % tok_w;
            for c in 0..dim {
                let dst_c = c * s2;
                for kh in 0..s {
                    let py = oh * s + kh;
                    for kw in 0..s {
                        let px = ow * s + kw;
                        dst[dst_c + kh * s + kw] = x[(py * patch_w + px) * dim + c];
                    }
                }
            }
        });
    Ok(out)
}
