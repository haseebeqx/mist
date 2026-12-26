//! Pixtral / Mistral 5 Vision Encoder & Image Preprocessing (Strictly Lossless IEEE-754 F32).
//!
//! Matches `mistral-common` (`ImageEncoder`, CLIP RGB normalization, Pillow-exact Keys Bicubic
//! anti-aliased resize, `[IMG]`/`[IMG_BREAK]`/`[IMG_END]` token grid) and native Mistral
//! `vision_encoder` + `pre_mm_projector_norm` + `patch_merger` + `vision_language_adapter`.
//!
//! Supports both Direct Metal 3 GPU (reusing Steel 64x64 BF16 GEMM + dedicated 2D RoPE /
//! FlashAttention / SwiGLU / GELU-tanh kernels) and Apple AMX CPU fallback (`--cpu`).

mod encoder;
mod preprocess;
#[cfg(test)]
mod tests;

pub use encoder::VisionEncoder;
pub use preprocess::{
    apply_rope_2d_cpu, build_image_token_grid, compute_image_token_grid, decode_image_bytes,
    gelu_tanh, load_image_source, patch_merge_permute, precompute_rope_2d, preprocess_image,
    resize_rgb_bicubic, EncodedImage, PreprocessedImage, RgbImage, CLIP_MEAN, CLIP_STD,
};
