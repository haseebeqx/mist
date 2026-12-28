//! Metal scratch-pool and kernel parity tests.

use super::*;
use crate::kernels::layer_norm;

#[test]
fn metal_scratch_buffer_pool_accounts_and_reuses() {
    use crate::memory::{self, MemoryAccount, MemoryManager};
    use std::sync::Arc;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }
    memory::clear_global();
    let mgr = MemoryManager::new(1u64 << 30, 0, 0, 0, 0, 0, 0);
    memory::install_global(Arc::clone(&mgr));
    assert_eq!(scratch_cache_bytes(), 0);

    {
        let b = MtlBuf::alloc_cached(4096).expect("cached Metal alloc");
        assert_eq!(b.byte_len(), 4096);
    }
    assert_eq!(scratch_cache_bytes(), 4096);
    assert_eq!(mgr.account_current(MemoryAccount::Backend), 4096);

    {
        let b2 = MtlBuf::alloc_cached(4096).expect("reused Metal alloc");
        assert_eq!(b2.byte_len(), 4096);
        assert_eq!(scratch_cache_bytes(), 0);
        assert_eq!(mgr.account_current(MemoryAccount::Backend), 0);
    }
    assert_eq!(scratch_cache_bytes(), 4096);
    assert_eq!(mgr.account_current(MemoryAccount::Backend), 4096);

    // Growing State beyond the hard budget must reclaim the cached scratch buffs.
    let err = mgr
        .charge_grow(MemoryAccount::State, (1u64 << 30) + 1, "test pressure")
        .unwrap_err();
    assert!(format!("{err:#}").contains("memory budget"));
    assert_eq!(scratch_cache_bytes(), 0);
    assert_eq!(mgr.account_current(MemoryAccount::Backend), 0);

    {
        let _b = MtlBuf::alloc_cached(8192).expect("cached Metal alloc 2");
    }
    assert_eq!(scratch_cache_bytes(), 8192);
    memory::clear_global();
    assert_eq!(scratch_cache_bytes(), 0);
    assert_eq!(mgr.account_current(MemoryAccount::Backend), 0);
}

#[test]
fn metal_buffer_drop_fully_releases_device_allocation() {
    use crate::memory;
    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }
    memory::clear_global();
    let size = 64 * 1024 * 1024usize;
    let before = device_allocated_bytes();
    for round in 0..3u8 {
        let mut b = MtlBuf::alloc(size).expect("alloc Metal buffer");
        // Touch contents through the Rust wrapper (exercises NS_RETURNS_INNER_POINTER path).
        unsafe {
            std::ptr::write_bytes(b.as_bytes_mut().as_mut_ptr(), round, size);
        }
        drop(b);
        flush_residency();
    }
    let after = device_allocated_bytes();
    assert!(
        after <= before + 32 * 1024 * 1024,
        "Metal buffer drop leaked device allocation: before={before} after={after}"
    );
}

#[test]
fn metal_layer_norm_matches_cpu_for_small_and_large_dims() {
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }
    let eps = 1e-6f32;
    for &dim in &[128usize, 3072usize] {
        let t = 4usize;
        let x: Vec<f32> = (0..t * dim)
            .map(|i| ((i as f32 * 0.37).sin() * 3.0) + ((i % 7) as f32 - 3.0) * 0.25)
            .collect();
        let w: Vec<f32> = (0..dim)
            .map(|i| 0.5 + (i as f32 * 0.013).cos() * 0.4)
            .collect();
        let b: Vec<f32> = (0..dim).map(|i| (i as f32 * 0.029).sin() * 0.2).collect();

        let x_m = MtlBuf::from_f32(&x).unwrap();
        let w_m = MtlBuf::from_f32(&w).unwrap();
        let b_m = MtlBuf::from_f32(&b).unwrap();
        let out_single = MtlBuf::alloc(dim * 4).unwrap();
        let out_batch = MtlBuf::alloc(t * dim * 4).unwrap();

        // Run multiple iterations to stress-test threadgroup synchronization on GPU
        for _ in 0..8 {
            unsafe {
                mist_mtl_begin_batch();
                mist_mtl_enc_layer_norm(
                    x_m.raw(),
                    w_m.raw(),
                    b_m.raw(),
                    out_single.raw(),
                    0,
                    eps,
                    dim as u32,
                );
                mist_mtl_enc_layer_norm_batch(
                    x_m.raw(),
                    0,
                    w_m.raw(),
                    b_m.raw(),
                    out_batch.raw(),
                    0,
                    eps,
                    dim as u32,
                    t as u32,
                );
                mist_mtl_commit_and_wait();
            }

            let mut ref_out = vec![0.0f32; dim];
            layer_norm(&x[..dim], &w, &b, eps, &mut ref_out);
            let got_s = out_single.as_f32();
            for d in 0..dim {
                assert!(
                    (got_s[d] - ref_out[d]).abs() < 1e-5,
                    "layer_norm_k mismatch dim={dim} d={d}: got={} ref={}",
                    got_s[d],
                    ref_out[d]
                );
            }

            let got_b = out_batch.as_f32();
            for ti in 0..t {
                layer_norm(&x[ti * dim..(ti + 1) * dim], &w, &b, eps, &mut ref_out);
                for d in 0..dim {
                    let g = got_b[ti * dim + d];
                    assert!(
                        (g - ref_out[d]).abs() < 1e-5,
                        "layer_norm_batch_k mismatch dim={dim} ti={ti} d={d}: got={g} ref={}",
                        ref_out[d]
                    );
                }
            }
        }
    }
}

#[test]
fn metal_configure_model_shapes_compiles_nano_and_flash_psos() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    // Flash-422B head shapes (40 GDP heads, 32 DSA Q heads, 8 DSA idx heads)
    assert!(configure_model_shapes(40, 32, 8));
    // Re-applying identical shapes is a zero-cost no-op
    assert!(configure_model_shapes(40, 32, 8));
    // Unsupported DSA Q head count (must be non-zero multiple of 16) is rejected
    assert!(!configure_model_shapes(24, 10, 4));
    assert!(!configure_model_shapes(0, 16, 4));
    assert!(!configure_model_shapes(24, 16, 0));
    // Restore default Nano-95B head shapes (24 GDP heads, 16 DSA Q heads, 4 DSA idx heads)
    assert!(configure_model_shapes(24, 16, 4));
}

#[test]
fn metal_dsa_topk_is_deterministic_ascending_and_bit_exact_across_paths() {
    use crate::kernels::select_topk_exact;
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    for &(n, k) in &[(2048usize, 64usize), (4096, 512), (20_000, 2048)] {
        let mut scores = Vec::with_capacity(n);
        for i in 0..n {
            // Deliberate dense exact ties, -0.0 vs +0.0, and negative values!
            let v = match i % 11 {
                0 => -0.0f32,
                1 => 0.0f32,
                2 | 3 => 1.25f32,
                4 => -3.5f32,
                _ => ((i % 97) as f32) * 0.05 - 1.0,
            };
            scores.push(v);
        }

        let mut cpu_out = Vec::new();
        select_topk_exact(&scores, k, &mut cpu_out).unwrap();
        let cpu_idx: Vec<u32> = cpu_out.iter().map(|&(idx, _)| idx as u32).collect();
        assert_eq!(cpu_idx.len(), k);
        assert!(cpu_idx.windows(2).all(|w| w[0] < w[1]));

        let scores_m = MtlBuf::from_f32(&scores).unwrap();
        let scratch_m = MtlBuf::alloc(12800 * 4).unwrap();
        let sel_multi_a = MtlBuf::alloc(k * 4).unwrap();
        let sel_multi_b = MtlBuf::alloc(k * 4).unwrap();
        let sel_batch = MtlBuf::alloc(k * 4).unwrap();

        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_dsa_topk(
                scores_m.raw(),
                0,
                scratch_m.raw(),
                sel_multi_a.raw(),
                0,
                n as u32,
                k as u32,
            );
            mist_mtl_enc_dsa_topk(
                scores_m.raw(),
                0,
                scratch_m.raw(),
                sel_multi_b.raw(),
                0,
                n as u32,
                k as u32,
            );
            mist_mtl_enc_dsa_topk_batch_tg(
                scores_m.raw(),
                sel_batch.raw(),
                0,
                1,
                (n - 1) as u32,
                n as u32,
                k as u32,
            );
            mist_mtl_commit_and_wait();
        }

        assert_eq!(
            sel_multi_a.as_u32(),
            sel_multi_b.as_u32(),
            "multi-TG top-k non-deterministic for N={n} K={k}"
        );
        assert_eq!(
            sel_multi_a.as_u32(),
            sel_batch.as_u32(),
            "multi-TG != batch-TG top-k for N={n} K={k}"
        );
        assert_eq!(
            sel_multi_a.as_u32(),
            cpu_idx.as_slice(),
            "GPU top-k != CPU select_topk_exact for N={n} K={k}"
        );
    }
}

#[test]
fn metal_dsa_mqa_single_and_batch_are_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }
    assert!(configure_model_shapes(24, 16, 4));

    let nh = 16usize;
    let hd = 256usize;
    let n_pages = 2usize;
    let kv_page_floats = 256 * 256 * 2; // 256 tokens * (K=256, V=256)
    let mut kv_slab = MtlBuf::alloc(n_pages * kv_page_floats * 4).unwrap();
    for (i, v) in kv_slab.as_f32_mut().iter_mut().enumerate() {
        *v = ((i as f32 * 0.0173).sin()) * 0.5;
    }
    let mut pt = MtlBuf::alloc(n_pages * 8).unwrap();
    let base_addr = kv_slab.gpu_addr();
    for p in 0..n_pages {
        pt.as_u64_mut()[p] = base_addr + (p * kv_page_floats * 4) as u64;
    }

    let q: Vec<f32> = (0..nh * hd)
        .map(|i| ((i as f32 * 0.031).cos()) * 0.4)
        .collect();
    let q_m = MtlBuf::from_f32(&q).unwrap();

    // 1. Dense non-split (n_kv = 137 < 256): dsa_mqa_attn_k == dsa_mqa_batch_k bit-for-bit!
    let out_single = MtlBuf::alloc(nh * hd * 4).unwrap();
    let out_batch = MtlBuf::alloc(nh * hd * 4).unwrap();
    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_dsa_mqa(
            q_m.raw(),
            pt.raw(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            out_single.raw(),
            137,
            0,
        );
        mist_mtl_enc_dsa_mqa_batch(
            q_m.raw(),
            pt.raw(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            out_batch.raw(),
            1,
            136,
            2048,
        );
        mist_mtl_commit_and_wait();
    }
    for i in 0..nh * hd {
        assert_eq!(
            out_single.as_f32()[i].to_bits(),
            out_batch.as_f32()[i].to_bits(),
            "dsa_mqa_attn_k != dsa_mqa_batch_k at elem {i}"
        );
    }

    // 2. Split-K (n_kv = 320 >= 256, n_splits = 8): dsa_mqa_split_k == dsa_mqa_split_batch_k bit-for-bit!
    let part_o = MtlBuf::alloc(8 * nh * hd * 4).unwrap();
    let part_m = MtlBuf::alloc(8 * nh * 4).unwrap();
    let part_l = MtlBuf::alloc(8 * nh * 4).unwrap();
    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_dsa_mqa_split(
            q_m.raw(),
            pt.raw(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            part_o.raw(),
            part_m.raw(),
            part_l.raw(),
            out_single.raw(),
            320,
            0,
            8,
        );
        mist_mtl_enc_dsa_mqa_split_batch(
            q_m.raw(),
            pt.raw(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            part_o.raw(),
            part_m.raw(),
            part_l.raw(),
            out_batch.raw(),
            1,
            319,
            2048,
            8,
        );
        mist_mtl_commit_and_wait();
    }
    for i in 0..nh * hd {
        assert_eq!(
            out_single.as_f32()[i].to_bits(),
            out_batch.as_f32()[i].to_bits(),
            "dsa_mqa_split_k != dsa_mqa_split_batch_k at elem {i}"
        );
    }
}

#[test]
fn metal_bf16_gemv_and_decode_gemm_are_bit_exact() {
    use crate::memory;
    use half::bf16;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let m = 96usize;
    let k = 256usize;
    let t = 20usize; // >= 16: must stay on bf16_gemm_batch_k, never switch to sg MMA!
    let mut w_u16 = Vec::with_capacity(m * k);
    for i in 0..m * k {
        w_u16.push(bf16::from_f32(((i as f32 * 0.019).sin()) * 1.5).to_bits());
    }
    let w_bytes: Vec<u8> = w_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let x: Vec<f32> = (0..t * k)
        .map(|i| ((i as f32 * 0.043).cos()) * 0.7)
        .collect();

    let w_m = MtlBuf::from_bytes(&w_bytes).unwrap();
    let x_m = MtlBuf::from_f32(&x).unwrap();
    let out_gemv = MtlBuf::alloc(t * m * 4).unwrap();
    let out_batch = MtlBuf::alloc(t * m * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        for ti in 0..t {
            mist_mtl_enc_bf16_gemv(
                w_m.raw(),
                0,
                x_m.raw(),
                ti * k * 4,
                out_gemv.raw(),
                ti * m * 4,
                m as u32,
                k as u32,
            );
        }
        mist_mtl_enc_bf16_gemm_decode_off(
            w_m.raw(),
            x_m.raw(),
            0,
            out_batch.raw(),
            0,
            m as u32,
            k as u32,
            t as u32,
        );
        mist_mtl_commit_and_wait();
    }
    for i in 0..t * m {
        assert_eq!(
            out_gemv.as_f32()[i].to_bits(),
            out_batch.as_f32()[i].to_bits(),
            "bf16_gemv_k != bf16_gemm_decode_off at elem {i}"
        );
    }
}

#[test]
fn metal_mxfp4_gemv_and_gather_batch_are_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let m = 64usize;
    let k = 256usize;
    let b = 4usize;
    let mut w = Vec::with_capacity(m * k / 2);
    let mut s = Vec::with_capacity(m * k / 32);
    for r in 0..m {
        for j in 0..k / 2 {
            let lo = ((r * 5 + j * 3) % 16) as u8;
            let hi = ((r * 7 + j * 11 + 1) % 16) as u8;
            w.push(lo | (hi << 4));
        }
        for blk in 0..k / 32 {
            s.push((122 + (r + blk) % 10) as u8);
        }
    }
    let x: Vec<f32> = (0..b * k)
        .map(|i| ((i as f32 * 0.071).sin()) * 1.2)
        .collect();

    let w_m = MtlBuf::from_bytes(&w).unwrap();
    let s_m = MtlBuf::from_bytes(&s).unwrap();
    let x_m = MtlBuf::from_f32(&x).unwrap();
    let out_gemv = MtlBuf::alloc(b * m * 4).unwrap();
    let out_gather = MtlBuf::alloc(b * m * 4).unwrap();

    for &relu in &[0.0f32, 16.0f32] {
        let wb = [w_m.raw()];
        let wo = [0u32];
        let sb = [s_m.raw()];
        let so = [0u32];
        let st = [0u32];
        let cn = [b as u32];
        unsafe {
            mist_mtl_begin_batch();
            for bi in 0..b {
                mist_mtl_enc_mxfp4_gemv(
                    w_m.raw(),
                    0,
                    s_m.raw(),
                    0,
                    x_m.raw(),
                    bi * k * 4,
                    out_gemv.raw(),
                    bi * m * 4,
                    m as u32,
                    k as u32,
                    relu,
                );
            }
            mist_mtl_enc_mxfp4_gather_gemm_batch(
                wb.as_ptr(),
                wo.as_ptr(),
                sb.as_ptr(),
                so.as_ptr(),
                st.as_ptr(),
                cn.as_ptr(),
                1,
                x_m.raw(),
                out_gather.raw(),
                m as u32,
                k as u32,
                relu,
            );
            mist_mtl_commit_and_wait();
        }
        for i in 0..b * m {
            assert_eq!(
                out_gemv.as_f32()[i].to_bits(),
                out_gather.as_f32()[i].to_bits(),
                "mxfp4_gemv != mxfp4_gather_gemm_batch (relu={relu}) at elem {i}"
            );
        }
    }
}

#[test]
fn metal_gdp_conv1d_batch_matches_ring_across_all_chunk_boundaries() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let ch = 64usize;
    let w_t: Vec<f32> = (0..4 * ch)
        .map(|i| ((i as f32 * 0.037).sin()) * 0.5)
        .collect();
    let w_m = MtlBuf::from_f32(&w_t).unwrap();

    // Test small T (1..=4) AND large T=260 (forces n_chunks=8 in gdp_conv1d_batch_k, exercising s>=1/s>=2)
    // across all initial ring heads (0, 1, 2).
    for &t in &[1usize, 2, 3, 4, 260] {
        for init_head in 0u32..3 {
            let init_ring: Vec<f32> = (0..3 * ch)
                .map(|i| ((i as f32 * 0.11 + init_head as f32).cos()) * 0.8)
                .collect();
            let fused: Vec<f32> = (0..t * ch)
                .map(|i| ((i as f32 * 0.053).sin()) * 1.1)
                .collect();

            let fused_m = MtlBuf::from_f32(&fused).unwrap();
            let ring_ref = MtlBuf::from_f32(&init_ring).unwrap();
            let ring_bat = MtlBuf::from_f32(&init_ring).unwrap();
            let out_ref = MtlBuf::alloc(t * ch * 4).unwrap();
            let out_bat = MtlBuf::alloc(t * ch * 4).unwrap();

            let mut head = init_head;
            unsafe {
                mist_mtl_begin_batch();
                for ti in 0..t {
                    mist_mtl_enc_gdp_conv1d(
                        fused_m.raw(),
                        ti * ch * 4,
                        ring_ref.raw(),
                        w_m.raw(),
                        out_ref.raw(),
                        ti * ch * 4,
                        ch as u32,
                        head,
                    );
                    head = (head + 1) % 3;
                }
                mist_mtl_enc_gdp_conv1d_batch(
                    fused_m.raw(),
                    ring_bat.raw(),
                    w_m.raw(),
                    out_bat.raw(),
                    std::ptr::null_mut(),
                    ch as u32,
                    init_head,
                    t as u32,
                    ch as u32,
                    0,
                    0,
                );
                mist_mtl_commit_and_wait();
            }

            for i in 0..t * ch {
                assert_eq!(
                    out_ref.as_f32()[i].to_bits(),
                    out_bat.as_f32()[i].to_bits(),
                    "gdp_conv1d_batch != ring (T={t}, head={init_head}) at elem {i}"
                );
            }
            // Verify final ring state (batch normalizes to head=0)
            let rr = ring_ref.as_f32();
            let rb = ring_bat.as_f32();
            for slot in 0..3 {
                let ref_slot = ((head as usize) + slot) % 3;
                for c in 0..ch {
                    assert_eq!(
                        rr[ref_slot * ch + c].to_bits(),
                        rb[slot * ch + c].to_bits(),
                        "gdp_conv1d final ring mismatch (T={t}, head={init_head}) slot={slot} c={c}"
                    );
                }
            }
        }
    }
}

#[test]
fn metal_moe_router_topk_single_and_batch_are_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let ne = 512usize;
    let topk = 10usize;
    let t = 4usize;
    let logits: Vec<f32> = (0..t * ne)
        .map(|i| ((i as f32 * 0.023).sin()) * 2.5)
        .collect();
    let biases: Vec<f32> = (0..ne).map(|i| ((i as f32 * 0.011).cos()) * 0.1).collect();

    let l_m = MtlBuf::from_f32(&logits).unwrap();
    let b_m = MtlBuf::from_f32(&biases).unwrap();
    let ids_bat = MtlBuf::alloc(t * topk * 4).unwrap();
    let wts_bat = MtlBuf::alloc(t * topk * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_moe_router_topk_batch(
            l_m.raw(),
            b_m.raw(),
            ids_bat.raw(),
            wts_bat.raw(),
            ne as u32,
            topk as u32,
            3.16,
            2,
            t as u32,
        );
        mist_mtl_commit_and_wait();
    }

    for ti in 0..t {
        let row_m = MtlBuf::from_f32(&logits[ti * ne..(ti + 1) * ne]).unwrap();
        let id_s = MtlBuf::alloc(topk * 4).unwrap();
        let wt_s = MtlBuf::alloc(topk * 4).unwrap();
        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_moe_router_topk(
                row_m.raw(),
                b_m.raw(),
                id_s.raw(),
                wt_s.raw(),
                ne as u32,
                topk as u32,
                3.16,
                2,
            );
            mist_mtl_commit_and_wait();
        }
        assert_eq!(
            id_s.as_u32(),
            &ids_bat.as_u32()[ti * topk..(ti + 1) * topk],
            "router top_ids mismatch at ti={ti}"
        );
        for k in 0..topk {
            assert_eq!(
                wt_s.as_f32()[k].to_bits(),
                wts_bat.as_f32()[ti * topk + k].to_bits(),
                "router top_wts mismatch at ti={ti} k={k}"
            );
        }
    }
}

#[test]
fn metal_vision_gelu_exact_matches_cpu() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let n = 1024usize;
    let input: Vec<f32> = (0..n).map(|i| (i as f32 - 512.0) * 0.02).collect();
    let buf = MtlBuf::from_f32(&input).unwrap();
    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_vision_gelu_exact(buf.raw(), n as u32);
        mist_mtl_commit_and_wait();
    }
    let got = buf.as_f32();
    for (i, &x) in input.iter().enumerate() {
        let z = x * std::f32::consts::FRAC_1_SQRT_2;
        let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
        let ax = z.abs();
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let y = 1.0
            - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_72) * t
                + 0.254_829_6)
                * t
                * (-ax * ax).exp();
        let want = 0.5 * x * (1.0 + sign * y);
        assert!(
            (got[i] - want).abs() < 1e-6,
            "vision_gelu_exact mismatch at i={i} x={x}: got={} want={want}",
            got[i]
        );
    }
}
