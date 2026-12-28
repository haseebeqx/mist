//! Vision preprocessing and Metal kernel parity tests.

use super::*;
use crate::config::VisionEncoderConfig;
use crate::kernels::silu;

fn nano_vision_cfg() -> VisionEncoderConfig {
    VisionEncoderConfig {
        image_token_id: 10,
        image_break_token_id: 12,
        image_end_token_id: 13,
        intermediate_size: 6144,
        num_hidden_layers: 30,
        num_attention_heads: 16,
        mm_projector_id: "patch_merge".to_string(),
        spatial_merge_size: 2,
        hidden_size: 2048,
        num_channels: 3,
        image_size: 1540,
        max_image_size: 1540,
        patch_size: 14,
        rope_theta: 10000.0,
        add_pre_mm_projector_layer_norm: true,
        adapter_bias: false,
        projector_gelu_tanh_approximate: true,
    }
}

#[test]
fn image_token_grid_matches_mistral_common() {
    let cfg = nano_vision_cfg();
    // Exact multiples of 28
    assert_eq!(compute_image_token_grid(28, 28, &cfg), (1, 1));
    assert_eq!(compute_image_token_grid(224, 224, &cfg), (8, 8));
    assert_eq!(compute_image_token_grid(1540, 1540, &cfg), (55, 55));
    // Non-multiples round UP to next multiple of 28
    assert_eq!(compute_image_token_grid(29, 28, &cfg), (2, 1));
    assert_eq!(compute_image_token_grid(100, 50, &cfg), (4, 2));
    // Oversized landscape clamps max side to 1540 preserving aspect ratio
    // 3080x1540 -> ratio=2.0 -> 1540x770 -> 770/28 = 27.5 -> ceil = 28 tokens high
    assert_eq!(compute_image_token_grid(3080, 1540, &cfg), (55, 28));
    // Tiny 1x1 image -> 1x1 token
    assert_eq!(compute_image_token_grid(1, 1, &cfg), (1, 1));

    // Token layout: 2 rows of 3 [IMG] -> [10,10,10,12, 10,10,10,13]
    assert_eq!(
        build_image_token_grid(3, 2, &cfg),
        vec![10, 10, 10, 12, 10, 10, 10, 13]
    );
    // 1x1 image -> [10, 13] (no IMG_BREAK)
    assert_eq!(build_image_token_grid(1, 1, &cfg), vec![10, 13]);
}

#[test]
fn patch_merge_permute_matches_unfold_c_kh_kw() {
    // 2x2 grid of patches (patch_h=2, patch_w=2), dim=3, s=2 -> 1 merged token of len 12
    // Patch (0,0)=[1,2,3], (0,1)=[4,5,6], (1,0)=[7,8,9], (1,1)=[10,11,12]
    let x = vec![
        1.0, 2.0, 3.0, 4.0, 5.0, 6.0, // row 0
        7.0, 8.0, 9.0, 10.0, 11.0, 12.0, // row 1
    ];
    let out = patch_merge_permute(&x, 2, 2, 3, 2).unwrap();
    // Expected (c, kh, kw):
    // c=0: [1, 4, 7, 10], c=1: [2, 5, 8, 11], c=2: [3, 6, 9, 12]
    assert_eq!(
        out,
        vec![1.0, 4.0, 7.0, 10.0, 2.0, 5.0, 8.0, 11.0, 3.0, 6.0, 9.0, 12.0]
    );
}

#[test]
fn ppm_decode_and_preprocess_constant_color() {
    let cfg = nano_vision_cfg();
    let mut ppm = b"P6\n4 4\n255\n".to_vec();
    for _ in 0..16 {
        ppm.extend_from_slice(&[255, 0, 128]);
    }
    let img = decode_image_bytes(&ppm).unwrap();
    assert_eq!((img.width, img.height), (4, 4));
    let prep = preprocess_image(&img, &cfg).unwrap();
    assert_eq!((prep.target_width, prep.target_height), (28, 28));
    assert_eq!((prep.token_w, prep.token_h), (1, 1));
    assert_eq!(prep.token_ids, vec![10, 13]);
    // Constant color remains constant after bicubic resize
    let exp_r = (1.0 - CLIP_MEAN[0]) / CLIP_STD[0];
    let exp_g = (0.0 - CLIP_MEAN[1]) / CLIP_STD[1];
    let exp_b = (128.0 / 255.0 - CLIP_MEAN[2]) / CLIP_STD[2];
    let plane = 28 * 28;
    assert!((prep.chw[0] - exp_r).abs() < 1e-4);
    assert!((prep.chw[plane] - exp_g).abs() < 1e-4);
    assert!((prep.chw[2 * plane] - exp_b).abs() < 1e-4);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_vision_kernels_match_cpu() {
    use crate::metal::*;
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }
    let patch_h = 4usize;
    let patch_w = 4usize;
    let n = patch_h * patch_w; // 16 tokens
    let n_heads = 16usize;
    let head_dim = 128usize;
    let dim = n_heads * head_dim; // 2048
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let (cos_tab, sin_tab) = precompute_rope_2d(patch_h, patch_w, head_dim, 10000.0).unwrap();
    let q_init: Vec<f32> = (0..n * dim)
        .map(|i| ((i as f32) * 0.013).sin() * 0.5)
        .collect();
    let k_init: Vec<f32> = (0..n * dim)
        .map(|i| ((i as f32) * 0.017).cos() * 0.5)
        .collect();
    let v_init: Vec<f32> = (0..n * dim)
        .map(|i| ((i as f32) * 0.023).sin() * 0.5)
        .collect();

    // CPU reference: 2D RoPE + Bidirectional Attention
    let mut q_cpu = q_init.clone();
    let mut k_cpu = k_init.clone();
    apply_rope_2d_cpu(&mut q_cpu, &cos_tab, &sin_tab, n, n_heads, head_dim);
    apply_rope_2d_cpu(&mut k_cpu, &cos_tab, &sin_tab, n, n_heads, head_dim);

    let mut attn_cpu = vec![0.0f32; n * dim];
    for qi in 0..n {
        for h in 0..n_heads {
            let h_off = h * head_dim;
            let mut scores = vec![0.0f32; n];
            let mut mx = f32::NEG_INFINITY;
            for ki in 0..n {
                let mut s = 0.0f32;
                for j in 0..head_dim {
                    s += q_cpu[qi * dim + h_off + j] * k_cpu[ki * dim + h_off + j];
                }
                scores[ki] = s * scale;
                mx = mx.max(scores[ki]);
            }
            let mut l = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - mx).exp();
                l += *score;
            }
            for j in 0..head_dim {
                let mut acc = 0.0f32;
                for ki in 0..n {
                    acc += scores[ki] * v_init[ki * dim + h_off + j];
                }
                attn_cpu[qi * dim + h_off + j] = acc / l;
            }
        }
    }

    // Metal GPU
    let m_q = MtlBuf::from_f32(&q_init).unwrap();
    let m_k = MtlBuf::from_f32(&k_init).unwrap();
    let m_v = MtlBuf::from_f32(&v_init).unwrap();
    let m_cos = MtlBuf::from_f32(&cos_tab).unwrap();
    let m_sin = MtlBuf::from_f32(&sin_tab).unwrap();
    let m_out = MtlBuf::alloc(n * dim * 4).unwrap();
    unsafe {
        mist_mtl_begin_batch();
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
            m_out.raw(),
            n as u32,
            n_heads as u32,
            head_dim as u32,
            scale,
        );
        mist_mtl_commit_and_wait();
    }
    let q_gpu = m_q.as_f32();
    let out_gpu = m_out.as_f32();
    let max_rope_diff = q_cpu
        .iter()
        .zip(q_gpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_attn_diff = attn_cpu
        .iter()
        .zip(out_gpu.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_rope_diff < 1e-5,
        "vision_rope2d max diff = {max_rope_diff}"
    );
    assert!(
        max_attn_diff < 1e-5,
        "vision_attn max diff = {max_attn_diff}"
    );

    // SwiGLU & GELU-tanh parity
    let g_vec: Vec<f32> = (0..1024).map(|i| (i as f32 - 512.0) * 0.01).collect();
    let u_vec: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.05).cos()).collect();
    let m_g = MtlBuf::from_f32(&g_vec).unwrap();
    let m_u = MtlBuf::from_f32(&u_vec).unwrap();
    let m_sw = MtlBuf::alloc(1024 * 4).unwrap();
    let m_ge = MtlBuf::from_f32(&g_vec).unwrap();
    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_vision_swiglu(m_g.raw(), m_u.raw(), m_sw.raw(), 1024);
        mist_mtl_enc_vision_gelu_tanh(m_ge.raw(), 1024);
        mist_mtl_commit_and_wait();
    }
    for i in 0..1024 {
        let sw_ref = silu(g_vec[i]) * u_vec[i];
        assert!((m_sw.as_f32()[i] - sw_ref).abs() < 1e-5);
        let ge_ref = gelu_tanh(g_vec[i]);
        assert!((m_ge.as_f32()[i] - ge_ref).abs() < 1e-5);
    }
}
