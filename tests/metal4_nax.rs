//! Integration test for Apple10 / Metal 4 `mpp::tensor_ops` NAX prefill kernels.
//!
//! Runs in its own process so it can initialize the process-global Metal engine in
//! Metal 4 + NAX mode (`MIST_FORCE_NAX=1`) without colliding with Metal 3 unit tests.

#![cfg(target_os = "macos")]

use mist::metal::{
    device_name, init_metal_with_mode, is_metal4, mist_mtl_begin_batch, mist_mtl_commit_and_wait,
    mist_mtl_enc_bf16_gemm, mist_mtl_enc_bf16_gemm_decode_off, mist_mtl_enc_bf16_gemm_off,
    mist_mtl_enc_bf16_gemv, mist_mtl_enc_mxfp4_gemm_batch, uses_nax, MtlBuf,
};

const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn f32_to_bf16(x: f32) -> u16 {
    let mut u = x.to_bits();
    let lsb = (u >> 16) & 1;
    u = u.wrapping_add(0x7FFF + lsb);
    (u >> 16) as u16
}

fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn e8m0_to_f32(s: u8) -> f32 {
    if s == 255 {
        f32::NAN
    } else if s == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits((s as u32) << 23)
    }
}

#[test]
fn metal4_nax_bf16_mxfp4_accuracy_and_decode_bit_exact_isolation() {
    // Enable NAX PSO compilation on any Metal 4 host (including M1–M4 on macOS 26+) so we can
    // exercise `bf16_gemm_nax_k`, `bf16_gemm_nax32_k`, and `mxfp4_gemm_nax_k` end-to-end.
    std::env::set_var("MIST_FORCE_NAX", "1");
    if !init_metal_with_mode(true) {
        // Skip cleanly on macOS < 26, virtualized CI without Metal 4, or restricted sandboxes.
        return;
    }

    assert!(is_metal4(), "expected Metal 4 backend active");
    assert!(uses_nax(), "expected mpp::tensor_ops NAX kernels active");
    assert!(
        device_name().contains("+NAX"),
        "expected device_name() to advertise +NAX, got '{}'",
        device_name()
    );

    // 1. bf16_gemm_nax_k (64x64 tile, T >= 32, M >= 64) on non-multiple edge shape M=73, K=128, T=67.
    {
        let (m, k, t) = (73usize, 128usize, 67usize);
        let w_u16: Vec<u16> = (0..m * k)
            .map(|i| f32_to_bf16((((i * 17) % 97) as i32 - 48) as f32 * 0.03))
            .collect();
        let w_bytes: Vec<u8> = w_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x: Vec<f32> = (0..t * k)
            .map(|i| (((i * 31) % 89) as i32 - 44) as f32 * 0.02)
            .collect();

        let bw = MtlBuf::from_bytes(&w_bytes).unwrap();
        let bx = MtlBuf::from_f32(&x).unwrap();
        let bo = MtlBuf::alloc(t * m * 4).unwrap();

        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_bf16_gemm(bw.raw(), bx.raw(), bo.raw(), m as u32, k as u32, t as u32);
            mist_mtl_commit_and_wait();
        }

        let got = bo.as_f32();
        let mut max_err = 0.0f64;
        for ti in 0..t {
            for mi in 0..m {
                let mut acc = 0.0f64;
                for ki in 0..k {
                    acc += x[ti * k + ki] as f64 * bf16_to_f32(w_u16[mi * k + ki]) as f64;
                }
                max_err = max_err.max((got[ti * m + mi] as f64 - acc).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "bf16_gemm_nax_k max_err={max_err:.3e} exceeded 1e-4"
        );
    }

    // 2. bf16_gemm_nax32_k (32x32 tile, 16 <= T < 32, non-zero x/out offsets) on M=45, K=128, T=20.
    {
        let (m, k, t) = (45usize, 128usize, 20usize);
        let pad_rows = 3usize;
        let w_u16: Vec<u16> = (0..m * k)
            .map(|i| f32_to_bf16((((i * 23) % 83) as i32 - 41) as f32 * 0.025))
            .collect();
        let w_bytes: Vec<u8> = w_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut x = vec![0.0f32; (pad_rows + t) * k];
        for i in 0..t * k {
            x[pad_rows * k + i] = (((i * 13) % 79) as i32 - 39) as f32 * 0.02;
        }

        let bw = MtlBuf::from_bytes(&w_bytes).unwrap();
        let bx = MtlBuf::from_f32(&x).unwrap();
        let bo = MtlBuf::alloc((pad_rows + t) * m * 4).unwrap();

        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_bf16_gemm_off(
                bw.raw(),
                bx.raw(),
                pad_rows * k * 4,
                bo.raw(),
                pad_rows * m * 4,
                m as u32,
                k as u32,
                t as u32,
            );
            mist_mtl_commit_and_wait();
        }

        let got = &bo.as_f32()[pad_rows * m..];
        let mut max_err = 0.0f64;
        for ti in 0..t {
            for mi in 0..m {
                let mut acc = 0.0f64;
                for ki in 0..k {
                    acc +=
                        x[(pad_rows + ti) * k + ki] as f64 * bf16_to_f32(w_u16[mi * k + ki]) as f64;
                }
                max_err = max_err.max((got[ti * m + mi] as f64 - acc).abs());
            }
        }
        assert!(
            max_err < 1e-4,
            "bf16_gemm_nax32_k max_err={max_err:.3e} exceeded 1e-4"
        );
    }

    // 3. mxfp4_gemm_nax_k (32x64x32 tile, B >= 5) with both FC_HAS_RELU=false and FC_HAS_RELU=true
    //    plus non-zero w_off/s_off/x_off/out_off on non-multiple edge shape M=73, K=128, B=37.
    for relu_limit in [0.0f32, 7.0f32] {
        let (m, k, b) = (73usize, 128usize, 37usize);
        let nb = k / 32;
        let row_wb = k / 2;
        let w_off = 64usize;
        let s_off = 16usize;
        let x_pad_rows = 2usize;

        let mut w_all = vec![0u8; w_off + m * row_wb];
        for i in 0..m * row_wb {
            w_all[w_off + i] = ((i * 29 + 7) & 0xFF) as u8;
        }
        let mut s_all = vec![127u8; s_off + m * nb];
        for i in 0..m * nb {
            s_all[s_off + i] = (124 + (i % 7)) as u8;
        }
        let mut x_all = vec![0.0f32; (x_pad_rows + b) * k];
        for i in 0..b * k {
            x_all[x_pad_rows * k + i] = (((i * 19) % 83) as i32 - 41) as f32 * 0.02;
        }

        let bw = MtlBuf::from_bytes(&w_all).unwrap();
        let bs = MtlBuf::from_bytes(&s_all).unwrap();
        let bx = MtlBuf::from_f32(&x_all).unwrap();
        let bo = MtlBuf::alloc((x_pad_rows + b) * m * 4).unwrap();

        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_mxfp4_gemm_batch(
                bw.raw(),
                w_off as u32,
                bs.raw(),
                s_off as u32,
                bx.raw(),
                x_pad_rows * k * 4,
                bo.raw(),
                x_pad_rows * m * 4,
                m as u32,
                k as u32,
                b as u32,
                relu_limit,
            );
            mist_mtl_commit_and_wait();
        }

        let got = &bo.as_f32()[x_pad_rows * m..];
        let mut max_err = 0.0f64;
        for bi in 0..b {
            for mi in 0..m {
                let mut acc = 0.0f64;
                for blk in 0..nb {
                    let sc = e8m0_to_f32(s_all[s_off + mi * nb + blk]);
                    for j in 0..32 {
                        let byte = w_all[w_off + mi * row_wb + blk * 16 + (j >> 1)];
                        let nib = if (j & 1) != 0 { byte >> 4 } else { byte & 0xF };
                        let wv = (E2M1_LUT[nib as usize] * sc) as f64;
                        acc += x_all[(x_pad_rows + bi) * k + blk * 32 + j] as f64 * wv;
                    }
                }
                let ref_val = if relu_limit > 0.0 {
                    if acc <= 0.0 {
                        0.0
                    } else {
                        let cl = relu_limit as f64 * (acc / relu_limit as f64).tanh();
                        cl * cl
                    }
                } else {
                    acc
                };
                max_err = max_err.max((got[bi * m + mi] as f64 - ref_val).abs());
            }
        }
        assert!(
            max_err < 1e-3,
            "mxfp4_gemm_nax_k (relu={relu_limit}) max_err={max_err:.3e} exceeded 1e-3"
        );
    }

    // 4. Bit-exact decode isolation: single-token GEMV (T=1) and batched decode/verify (T=4)
    //    must remain bit-identical under Metal 4 + NAX.
    {
        let (m, k, t) = (64usize, 128usize, 4usize);
        let w_u16: Vec<u16> = (0..m * k)
            .map(|i| f32_to_bf16((((i * 37) % 97) as i32 - 48) as f32 * 0.03))
            .collect();
        let w_bytes: Vec<u8> = w_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x: Vec<f32> = (0..t * k)
            .map(|i| (((i * 41) % 89) as i32 - 44) as f32 * 0.02)
            .collect();

        let bw = MtlBuf::from_bytes(&w_bytes).unwrap();
        let bx = MtlBuf::from_f32(&x).unwrap();
        let bo_gemv = MtlBuf::alloc(t * m * 4).unwrap();
        let bo_dec = MtlBuf::alloc(t * m * 4).unwrap();

        unsafe {
            mist_mtl_begin_batch();
            for ti in 0..t {
                mist_mtl_enc_bf16_gemv(
                    bw.raw(),
                    0,
                    bx.raw(),
                    ti * k * 4,
                    bo_gemv.raw(),
                    ti * m * 4,
                    m as u32,
                    k as u32,
                );
            }
            mist_mtl_enc_bf16_gemm_decode_off(
                bw.raw(),
                bx.raw(),
                0,
                bo_dec.raw(),
                0,
                m as u32,
                k as u32,
                t as u32,
            );
            mist_mtl_commit_and_wait();
        }

        for i in 0..t * m {
            assert_eq!(
                bo_gemv.as_f32()[i].to_bits(),
                bo_dec.as_f32()[i].to_bits(),
                "decode parity mismatch at idx={i} under Metal 4 + NAX"
            );
        }
    }
}
