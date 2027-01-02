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
        mist_mtl_enc_use_resource_read(kv_slab.raw());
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
    assert!(
        out_single.as_f32().iter().any(|&v| v != 0.0),
        "dsa_mqa_attn_k produced all zeros (possible missing Metal buffer residency)"
    );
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
        mist_mtl_enc_use_resource_read(kv_slab.raw());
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

#[test]
fn metal_bf16_gemm_batch_2row_matches_gemv_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    for &(m, k, t) in &[(64usize, 128usize, 4usize), (67, 131, 3), (33, 64, 2)] {
        let w_u16: Vec<u16> = (0..m * k)
            .map(|i| {
                let f = (((i * 29) % 97) as i32 - 48) as f32 * 0.03;
                (f.to_bits() >> 16) as u16
            })
            .collect();
        let w_bytes: Vec<u8> = w_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x: Vec<f32> = (0..t * k)
            .map(|i| (((i * 37) % 89) as i32 - 44) as f32 * 0.02)
            .collect();

        let bw = MtlBuf::from_bytes(&w_bytes).unwrap();
        let bx = MtlBuf::from_f32(&x).unwrap();
        let out_ref = MtlBuf::alloc(t * m * 4).unwrap();
        let out_bat = MtlBuf::alloc(t * m * 4).unwrap();

        unsafe {
            mist_mtl_begin_batch();
            for ti in 0..t {
                mist_mtl_enc_bf16_gemv(
                    bw.raw(),
                    0,
                    bx.raw(),
                    ti * k * 4,
                    out_ref.raw(),
                    ti * m * 4,
                    m as u32,
                    k as u32,
                );
            }
            mist_mtl_enc_bf16_gemm_decode_off(
                bw.raw(),
                bx.raw(),
                0,
                out_bat.raw(),
                0,
                m as u32,
                k as u32,
                t as u32,
            );
            mist_mtl_commit_and_wait();
        }

        let r = out_ref.as_f32();
        let b = out_bat.as_f32();
        for i in 0..t * m {
            assert_eq!(
                r[i].to_bits(),
                b[i].to_bits(),
                "bf16_gemm_batch_k (2-row) != bf16_gemv_k for M={m} K={k} T={t} at idx={i}"
            );
        }
    }
}

#[test]
fn metal_verify_gpu_bucket_and_indexed_mxfp4_match_gemv_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let ne = 16usize;
    let t = 4usize;
    let topk = 3usize;
    let total_slots = t * topk;
    let lat = 64usize;
    let eh = 73usize; // odd M exercises has_r1 edge path!

    // Construct deterministic router top_ids with cnt = 1, 2, 3, and 4 collisions across experts.
    let top_ids: Vec<u32> = vec![
        5, 1, 9, // ti=0
        1, 5, 2, // ti=1
        5, 1, 7, // ti=2
        5, 2,
        11, // ti=3  (eid 5 -> cnt=4, eid 1 -> cnt=3, eid 2 -> cnt=2, eids 7/9/11 -> cnt=1)
    ];
    let top_wts: Vec<f32> = (0..total_slots).map(|i| 0.15 + i as f32 * 0.04).collect();

    // Allocate synthetic MXFP4 W1/S1 and W2/S2 for all `ne` experts, placed in layer slot 1 (non-zero table_off!).
    let w1_row_wb = lat / 2;
    let w1_nb = lat / 32;

    let mut w1_bufs = Vec::with_capacity(ne);
    let mut s1_bufs = Vec::with_capacity(ne);
    let mut w2_bufs = Vec::with_capacity(ne);
    let mut s2_bufs = Vec::with_capacity(ne);
    for eid in 0..ne {
        let w1: Vec<u8> = (0..eh * w1_row_wb)
            .map(|i| ((i * 17 + eid * 31 + 3) & 0xFF) as u8)
            .collect();
        let s1: Vec<u8> = (0..eh * w1_nb)
            .map(|i| (124 + ((i + eid) % 7)) as u8)
            .collect();
        // W2 has M=65 (odd), K=64 (multiple of 32)
        let w2: Vec<u8> = (0..65 * (64 / 2))
            .map(|i| ((i * 23 + eid * 13 + 5) & 0xFF) as u8)
            .collect();
        let s2: Vec<u8> = (0..65 * (64 / 32))
            .map(|i| (125 + ((i + eid) % 6)) as u8)
            .collect();
        w1_bufs.push(MtlBuf::from_bytes(&w1).unwrap());
        s1_bufs.push(MtlBuf::from_bytes(&s1).unwrap());
        w2_bufs.push(MtlBuf::from_bytes(&w2).unwrap());
        s2_bufs.push(MtlBuf::from_bytes(&s2).unwrap());
    }

    // Populate layer slot 1 (non-zero table_off) of a 2-layer table.
    let layer_idx = 1usize;
    let mut table = MtlBuf::alloc(2 * ne * 4 * 8).unwrap();
    {
        let tbl = table.as_u64_mut();
        let base = layer_idx * ne * 4;
        for eid in 0..ne {
            tbl[base + eid * 4] = w1_bufs[eid].gpu_addr();
            tbl[base + eid * 4 + 1] = s1_bufs[eid].gpu_addr();
            tbl[base + eid * 4 + 2] = w2_bufs[eid].gpu_addr();
            tbl[base + eid * 4 + 3] = s2_bufs[eid].gpu_addr();
        }
    }
    let table_off = layer_idx * ne * 4 * 8;

    let ids_m = MtlBuf::from_bytes(&bytemuck_u32_bytes(&top_ids)).unwrap();
    let wts_m = MtlBuf::from_f32(&top_wts).unwrap();
    let slot_tok_m = MtlBuf::alloc(total_slots * 4).unwrap();
    let tok_slots_m = MtlBuf::alloc(total_slots * 4).unwrap();
    let tok_wts_m = MtlBuf::alloc(total_slots * 4).unwrap();
    let entries_m = MtlBuf::alloc(total_slots * 16).unwrap();
    let meta_m = MtlBuf::alloc(16).unwrap();

    let x_in: Vec<f32> = (0..t * lat)
        .map(|i| (((i * 19) % 83) as i32 - 41) as f32 * 0.025)
        .collect();
    let x_in_m = MtlBuf::from_f32(&x_in).unwrap();
    let x_pack_m = MtlBuf::alloc(total_slots * lat * 4).unwrap();
    let out_idx_m = MtlBuf::alloc(total_slots * eh * 4).unwrap();
    let out_ref_m = MtlBuf::alloc(total_slots * eh * 4).unwrap();
    let out_bat_m = MtlBuf::alloc(total_slots * eh * 4).unwrap();

    for relu_limit in [0.0f32, 7.0f32] {
        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_moe_verify_bucket(
                ids_m.raw(),
                wts_m.raw(),
                slot_tok_m.raw(),
                tok_slots_m.raw(),
                tok_wts_m.raw(),
                entries_m.raw(),
                meta_m.raw(),
                t as u32,
                topk as u32,
                ne as u32,
            );
            mist_mtl_enc_moe_gather(
                x_in_m.raw(),
                slot_tok_m.raw(),
                x_pack_m.raw(),
                lat as u32,
                total_slots as u32,
            );
            if has_residency_set() {
                mist_mtl_enc_mxfp4_gather_indexed_verify(
                    table.raw(),
                    table_off,
                    entries_m.raw(),
                    meta_m.raw(),
                    x_pack_m.raw(),
                    out_idx_m.raw(),
                    eh as u32,
                    lat as u32,
                    total_slots as u32,
                    1,
                    relu_limit,
                );
            }
            mist_mtl_commit_and_wait();
        }

        // Verify GPU bucketing matches CPU ascending-eid bucketing bit-for-bit.
        let mut cpu_buckets: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); ne];
        for ti in 0..t {
            for k in 0..topk {
                let eid = top_ids[ti * topk + k] as usize;
                cpu_buckets[eid].push((ti, k, top_wts[ti * topk + k]));
            }
        }
        let mut cpu_slot_tok = vec![0u32; total_slots];
        let mut cpu_tok_slots = vec![0u32; total_slots];
        let mut cpu_entries: Vec<(usize, usize, usize)> = Vec::new();
        let mut cursor = 0usize;
        for (eid, items) in cpu_buckets.iter().enumerate() {
            if items.is_empty() {
                continue;
            }
            let st = cursor;
            for &(ti, k, _) in items {
                cpu_slot_tok[cursor] = ti as u32;
                cpu_tok_slots[ti * topk + k] = cursor as u32;
                cursor += 1;
            }
            cpu_entries.push((eid, st, items.len()));
        }
        assert_eq!(meta_m.as_u32()[0] as usize, cpu_entries.len());
        assert_eq!(&slot_tok_m.as_u32()[..total_slots], &cpu_slot_tok[..]);
        assert_eq!(&tok_slots_m.as_u32()[..total_slots], &cpu_tok_slots[..]);

        // Run single-token `mxfp4_gemv_k` reference AND 2-row `mxfp4_gather_gemm_batch_k`.
        let mut wb = Vec::new();
        let mut wo = Vec::new();
        let mut sb = Vec::new();
        let mut so = Vec::new();
        let mut st = Vec::new();
        let mut cn = Vec::new();
        for &(eid, start_slot, cnt) in &cpu_entries {
            wb.push(w1_bufs[eid].raw());
            wo.push(0u32);
            sb.push(s1_bufs[eid].raw());
            so.push(0u32);
            st.push(start_slot as u32);
            cn.push(cnt as u32);
        }
        unsafe {
            mist_mtl_begin_batch();
            for &(eid, start_slot, cnt) in &cpu_entries {
                for j in 0..cnt {
                    let sl = start_slot + j;
                    mist_mtl_enc_mxfp4_gemv(
                        w1_bufs[eid].raw(),
                        0,
                        s1_bufs[eid].raw(),
                        0,
                        x_pack_m.raw(),
                        sl * lat * 4,
                        out_ref_m.raw(),
                        sl * eh * 4,
                        eh as u32,
                        lat as u32,
                        relu_limit,
                    );
                }
            }
            mist_mtl_enc_mxfp4_gather_gemm_batch(
                wb.as_ptr(),
                wo.as_ptr(),
                sb.as_ptr(),
                so.as_ptr(),
                st.as_ptr(),
                cn.as_ptr(),
                cpu_entries.len() as u32,
                x_pack_m.raw(),
                out_bat_m.raw(),
                eh as u32,
                lat as u32,
                relu_limit,
            );
            mist_mtl_commit_and_wait();
        }

        let r = out_ref_m.as_f32();
        let b = out_bat_m.as_f32();
        let g = out_idx_m.as_f32();
        for i in 0..total_slots * eh {
            assert_eq!(
                r[i].to_bits(),
                b[i].to_bits(),
                "mxfp4_gather_gemm_batch_k (2-row, relu={relu_limit}) != mxfp4_gemv_k at idx={i}"
            );
            if has_residency_set() {
                assert_eq!(
                    r[i].to_bits(),
                    g[i].to_bits(),
                    "mxfp4_gather_indexed_verify_k (relu={relu_limit}) != mxfp4_gemv_k at idx={i}"
                );
            }
        }
    }
}

fn bytemuck_u32_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn metal_dsa_topk_multi_batch_matches_single_and_batch_tg_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let t = 4usize;
    let base_pos = 8192usize;
    let stride = base_pos + t;
    let k = 2048usize;

    // Include heavy exact 0.0f density (simulating ReLU Lightning Indexer) + tie values.
    let mut scores = vec![0.0f32; t * stride];
    for ti in 0..t {
        let n = base_pos + ti + 1;
        for p in 0..n {
            if (p + ti) % 3 == 0 {
                scores[ti * stride + p] = 0.0f32;
            } else if p % 17 == 0 {
                scores[ti * stride + p] = 1.25f32;
            } else {
                scores[ti * stride + p] = (((p * 31 + ti * 7) % 1009) as f32) * 0.005;
            }
        }
    }

    let scores_m = MtlBuf::from_f32(&scores).unwrap();
    let scratch_b = MtlBuf::alloc(t * 12800 * 4).unwrap();
    let sel_multi = MtlBuf::alloc(t * k * 4).unwrap();
    let sel_tg = MtlBuf::alloc(t * k * 4).unwrap();
    let sel_single = MtlBuf::alloc(t * k * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_dsa_topk_multi_batch(
            scores_m.raw(),
            scratch_b.raw(),
            sel_multi.raw(),
            0,
            t as u32,
            base_pos as u32,
            stride as u32,
            k as u32,
        );
        mist_mtl_enc_dsa_topk_batch_tg(
            scores_m.raw(),
            sel_tg.raw(),
            0,
            t as u32,
            base_pos as u32,
            stride as u32,
            k as u32,
        );
        for ti in 0..t {
            mist_mtl_enc_dsa_topk(
                scores_m.raw(),
                ti * stride * 4,
                scratch_b.raw(),
                sel_single.raw(),
                ti * k * 4,
                (base_pos + ti + 1) as u32,
                k as u32,
            );
        }
        mist_mtl_commit_and_wait();
    }

    assert_eq!(
        sel_multi.as_u32(),
        sel_single.as_u32(),
        "dsa_topk_multi_batch != single-token dsa_topk"
    );
    assert_eq!(
        sel_multi.as_u32(),
        sel_tg.as_u32(),
        "dsa_topk_multi_batch != dsa_topk_batch_tg"
    );
}

#[test]
fn metal_mxfp4_4lane_e8m0_boundaries_and_gather_parity_are_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    // Nano W1 K=768 (24 blocks < 32 lanes) + odd M=73 exercises 4-row/SG tail and zero idle lanes.
    let m = 73usize;
    let k = 768usize;
    let nb = k / 32;
    let row_wb = k / 2;

    // Exercise ALL 16 E2M1 nibbles and boundary E8M0 exponents (0=2^-127, 1, 127, 240, 241, 250).
    let scale_pool: [u8; 8] = [0, 1, 118, 125, 127, 130, 240, 241];
    let mut w = Vec::with_capacity(m * row_wb);
    let mut s = Vec::with_capacity(m * nb);
    for r in 0..m {
        for j in 0..row_wb {
            let lo = ((r * 3 + j) & 0xF) as u8;
            let hi = ((r * 7 + j * 5 + 3) & 0xF) as u8;
            w.push(lo | (hi << 4));
        }
        for blk in 0..nb {
            // Keep e=241 only on small x rows or moderate values so dot doesn't overflow F32
            let sc = if r == 0 && blk == 0 {
                241u8
            } else {
                scale_pool[(r + blk) % 7]
            };
            s.push(sc);
        }
    }
    let mut x: Vec<f32> = (0..k)
        .map(|i| (((i * 23) % 97) as i32 - 48) as f32 * 0.005)
        .collect();
    // Keep block 0 tiny so e=241 (2^114) * x stays finite and tests exact two-step scaling!
    for v in &mut x[..32] {
        *v *= 1e-34;
    }

    let w_m = MtlBuf::from_bytes(&w).unwrap();
    let s_m = MtlBuf::from_bytes(&s).unwrap();
    let x_m = MtlBuf::from_f32(&x).unwrap();
    let out_gemv = MtlBuf::alloc(m * 4).unwrap();
    let out_gather = MtlBuf::alloc(m * 4).unwrap();
    let out_indexed = MtlBuf::alloc(m * 4).unwrap();
    let out_batch = MtlBuf::alloc(m * 4).unwrap();

    let mut table = MtlBuf::alloc(4 * 8).unwrap();
    {
        let tbl = table.as_u64_mut();
        tbl[0] = w_m.gpu_addr();
        tbl[1] = s_m.gpu_addr();
        tbl[2] = w_m.gpu_addr();
        tbl[3] = s_m.gpu_addr();
    }
    let top_ids_m = MtlBuf::from_bytes(&bytemuck_u32_bytes(&[0u32])).unwrap();
    let wb = [w_m.raw()];
    let wo = [0u32];
    let sb = [s_m.raw()];
    let so = [0u32];
    let sl = [0u32];
    let cn = [1u32];

    for relu in [0.0f32, 16.0f32] {
        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_mxfp4_gemv(
                w_m.raw(),
                0,
                s_m.raw(),
                0,
                x_m.raw(),
                0,
                out_gemv.raw(),
                0,
                m as u32,
                k as u32,
                relu,
            );
            mist_mtl_enc_mxfp4_gather_gemv(
                wb.as_ptr(),
                wo.as_ptr(),
                sb.as_ptr(),
                so.as_ptr(),
                sl.as_ptr(),
                1,
                x_m.raw(),
                out_gather.raw(),
                m as u32,
                k as u32,
                1,
                relu,
            );
            if has_residency_set() {
                mist_mtl_enc_mxfp4_gather_indexed_gemv(
                    table.raw(),
                    0,
                    top_ids_m.raw(),
                    x_m.raw(),
                    out_indexed.raw(),
                    m as u32,
                    k as u32,
                    1,
                    1,
                    relu,
                );
            }
            mist_mtl_enc_mxfp4_gather_gemm_batch(
                wb.as_ptr(),
                wo.as_ptr(),
                sb.as_ptr(),
                so.as_ptr(),
                sl.as_ptr(),
                cn.as_ptr(),
                1,
                x_m.raw(),
                out_batch.raw(),
                m as u32,
                k as u32,
                relu,
            );
            mist_mtl_commit_and_wait();
        }
        let r = out_gemv.as_f32();
        let g = out_gather.as_f32();
        let ix = out_indexed.as_f32();
        let b = out_batch.as_f32();
        for i in 0..m {
            assert!(r[i].is_finite(), "non-finite output at row {i}");
            assert_eq!(
                r[i].to_bits(),
                g[i].to_bits(),
                "mxfp4_gather_gemv (4r) != mxfp4_gemv (relu={relu}) at row {i}"
            );
            if has_residency_set() {
                assert_eq!(
                    r[i].to_bits(),
                    ix[i].to_bits(),
                    "mxfp4_gather_indexed_gemv (4r) != mxfp4_gemv (relu={relu}) at row {i}"
                );
            }
            assert_eq!(
                r[i].to_bits(),
                b[i].to_bits(),
                "mxfp4_gather_gemm_batch != mxfp4_gemv (relu={relu}) at row {i}"
            );
        }
    }
}

#[test]
fn metal_moe_router_topk_simd_tie_breaks_lowest_index() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let ne = 512usize;
    let topk = 10usize;
    // All tied at 0.0 except 4 experts tied at +2.0 across different simdgroups!
    let mut logits = vec![0.0f32; ne];
    for &eid in &[7usize, 133, 259, 411] {
        logits[eid] = 2.0;
    }
    let biases = vec![0.0f32; ne];
    let l_m = MtlBuf::from_f32(&logits).unwrap();
    let b_m = MtlBuf::from_f32(&biases).unwrap();
    let ids = MtlBuf::alloc(topk * 4).unwrap();
    let wts = MtlBuf::alloc(topk * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_moe_router_topk(
            l_m.raw(),
            b_m.raw(),
            ids.raw(),
            wts.raw(),
            ne as u32,
            topk as u32,
            3.16,
            2,
        );
        mist_mtl_commit_and_wait();
    }
    // Highest 4 must be [7, 133, 259, 411] in ascending index order, followed by [0, 1, 2, 3, 4, 5].
    assert_eq!(
        &ids.as_u32()[..topk],
        &[7u32, 133, 259, 411, 0, 1, 2, 3, 4, 5]
    );
}

#[test]
fn metal_prefill_bf16_sg64_full_and_boundary_parity() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    // Exercise BOTH the full 64x64 direct-store tile AND partial boundary tiles (T=70, M=130, K=96).
    let t = 70usize;
    let m = 130usize;
    let k = 96usize;
    let w_u16: Vec<u16> = (0..m * k)
        .map(|i| {
            let f = (((i * 17 + 5) % 97) as i32 - 48) as f32 * 0.02;
            (f.to_bits() >> 16) as u16
        })
        .collect();
    let x_f32: Vec<f32> = (0..t * k)
        .map(|i| (((i * 23 + 3) % 89) as i32 - 44) as f32 * 0.03)
        .collect();

    let w_bytes: Vec<u8> = w_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w_m = MtlBuf::from_bytes(&w_bytes).unwrap();
    let x_m = MtlBuf::from_f32(&x_f32).unwrap();
    let out_m = MtlBuf::alloc(t * m * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_bf16_gemm(
            w_m.raw(),
            x_m.raw(),
            out_m.raw(),
            m as u32,
            k as u32,
            t as u32,
        );
        mist_mtl_commit_and_wait();
    }

    let got = out_m.as_f32();
    let mut max_diff = 0.0f32;
    for ti in 0..t {
        for mi in 0..m {
            let mut acc = 0.0f32;
            for ki in 0..k {
                let wf = f32::from_bits((w_u16[mi * k + ki] as u32) << 16);
                acc += wf * x_f32[ti * k + ki];
            }
            let d = (got[ti * m + mi] - acc).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
    }
    assert!(
        max_diff < 1e-4,
        "bf16_gemm_sg64 max_diff={max_diff:.3e} exceeds 1e-4"
    );
}

#[test]
fn metal_prefill_mxfp4_grouped_4tier_is_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    // 4 experts exercising every tile tier (64, 32, 16, 8) + odd tails + cnt=1 + odd M=133.
    let cnts: [u32; 4] = [125, 41, 13, 1]; // 125 = 64+32+16+8+5, 41 = 32+8+1, 13 = 13(sg16), 1 = 1(sg8)
    let total: usize = cnts.iter().map(|&c| c as usize).sum();
    let starts: [u32; 4] = [0, 125, 166, 179];
    let m = 133usize;
    let k = 96usize;
    let row_wb = k / 2;
    let nb = k / 32;

    let mut w_bufs = Vec::new();
    let mut s_bufs = Vec::new();
    for e in 0..4usize {
        let w: Vec<u8> = (0..m * row_wb)
            .map(|i| ((i * 29 + e * 53 + 7) & 0xFF) as u8)
            .collect();
        let s: Vec<u8> = (0..m * nb)
            .map(|i| (120 + ((i + e * 3) % 13)) as u8)
            .collect();
        w_bufs.push(MtlBuf::from_bytes(&w).unwrap());
        s_bufs.push(MtlBuf::from_bytes(&s).unwrap());
    }
    let x_f32: Vec<f32> = (0..total * k)
        .map(|i| (((i * 19 + 11) % 83) as i32 - 41) as f32 * 0.03)
        .collect();
    let x_m = MtlBuf::from_f32(&x_f32).unwrap();
    let out_grp = MtlBuf::alloc(total * m * 4).unwrap();
    let out_ref = MtlBuf::alloc(total * m * 4).unwrap();

    let w_ptrs: Vec<*mut std::ffi::c_void> = w_bufs.iter().map(|b| b.raw()).collect();
    let s_ptrs: Vec<*mut std::ffi::c_void> = s_bufs.iter().map(|b| b.raw()).collect();
    let zeros = [0u32; 4];

    for relu in [0.0f32, 16.0f32] {
        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_mxfp4_grouped_prefill(
                w_ptrs.as_ptr(),
                zeros.as_ptr(),
                s_ptrs.as_ptr(),
                zeros.as_ptr(),
                starts.as_ptr(),
                cnts.as_ptr(),
                4,
                x_m.raw(),
                out_grp.raw(),
                m as u32,
                k as u32,
                relu,
            );
            for e in 0..4usize {
                let st = starts[e] as usize;
                let cnt = cnts[e];
                // Force sg64 reference for cnt>=5, compare against CPU/gemv for cnt=1
                if cnt >= 5 {
                    mist_mtl_enc_mxfp4_gemm_batch(
                        w_bufs[e].raw(),
                        0,
                        s_bufs[e].raw(),
                        0,
                        x_m.raw(),
                        st * k * 4,
                        out_ref.raw(),
                        st * m * 4,
                        m as u32,
                        k as u32,
                        cnt,
                        relu,
                    );
                } else {
                    mist_mtl_enc_mxfp4_gemv(
                        w_bufs[e].raw(),
                        0,
                        s_bufs[e].raw(),
                        0,
                        x_m.raw(),
                        st * k * 4,
                        out_ref.raw(),
                        st * m * 4,
                        m as u32,
                        k as u32,
                        relu,
                    );
                }
            }
            mist_mtl_commit_and_wait();
        }
        let g = out_grp.as_f32();
        let r = out_ref.as_f32();
        // Experts 0..3 (cnt=125,41,13) use MMA in both grouped and sg64 -> BIT-EXACT!
        for i in 0..(179 * m) {
            assert_eq!(
                g[i].to_bits(),
                r[i].to_bits(),
                "grouped MXFP4 != sg64 (relu={relu}) at elem {i}"
            );
        }
        // Expert 3 (cnt=1) compares MMA vs gemv reduction order -> strict F32 relative parity
        for i in (179 * m)..(total * m) {
            let d = (g[i] - r[i]).abs();
            let tol = 1e-5 * r[i].abs().max(1.0);
            assert!(
                d <= tol,
                "grouped MXFP4 cnt=1 diff={d:.3e} > tol={tol:.3e} (relu={relu}) at elem {i}"
            );
        }
    }
}

#[test]
fn metal_prefill_gdp_nobarrier_is_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }
    assert!(configure_model_shapes(24, 16, 4));

    let t = 96usize;
    let h = 24usize;
    let fstr = h * (128 + 3 * 128 + 3 * 64 + 3 + 1 + 64);
    let b_off = (h * (128 + 3 * 128 + 3 * 64)) as u32;
    let d_off = b_off + (h * 3) as u32;
    let g_off = d_off + h as u32;

    let qc: Vec<f32> = (0..t * h * 128)
        .map(|i| (((i * 13 + 7) % 89) as i32 - 44) as f32 * 0.01)
        .collect();
    let kc: Vec<f32> = (0..t * h * 3 * 128)
        .map(|i| (((i * 17 + 3) % 97) as i32 - 48) as f32 * 0.01)
        .collect();
    let vc: Vec<f32> = (0..t * h * 3 * 64)
        .map(|i| (((i * 19 + 5) % 83) as i32 - 41) as f32 * 0.01)
        .collect();
    let fused: Vec<f32> = (0..t * fstr)
        .map(|i| (((i * 23 + 11) % 79) as i32 - 39) as f32 * 0.02)
        .collect();
    let neg_a = vec![-0.45f32; h];
    let dt_b = vec![0.12f32; h];
    let o_norm = vec![1.0f32; h * 64];

    let ssm0 = MtlBuf::from_f32(&vec![0.0f32; h * 64 * 128]).unwrap();
    let ssm1 = MtlBuf::from_f32(&vec![0.0f32; h * 64 * 128]).unwrap();
    let qc0 = MtlBuf::from_f32(&qc).unwrap();
    let qc1 = MtlBuf::from_f32(&qc).unwrap();
    let kc0 = MtlBuf::from_f32(&kc).unwrap();
    let kc1 = MtlBuf::from_f32(&kc).unwrap();
    let vc_m = MtlBuf::from_f32(&vc).unwrap();
    let fused_m = MtlBuf::from_f32(&fused).unwrap();
    let na_m = MtlBuf::from_f32(&neg_a).unwrap();
    let dt_m = MtlBuf::from_f32(&dt_b).unwrap();
    let on_m = MtlBuf::from_f32(&o_norm).unwrap();
    let gb_m = MtlBuf::alloc(t * h * 4 * 4).unwrap();
    let out0 = MtlBuf::alloc(t * h * 64 * 4).unwrap();
    let out1 = MtlBuf::alloc(t * h * 64 * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_gdp_recurrent_batch_split(
            ssm0.raw(),
            qc0.raw(),
            kc0.raw(),
            vc_m.raw(),
            fused_m.raw(),
            na_m.raw(),
            dt_m.raw(),
            on_m.raw(),
            out0.raw(),
            std::ptr::null_mut(),
            t as u32,
            fstr as u32,
            b_off,
            d_off,
            g_off,
            1e-6,
            -20.0,
        );
        mist_mtl_enc_gdp_recurrent_batch_nobarrier(
            ssm1.raw(),
            qc1.raw(),
            kc1.raw(),
            vc_m.raw(),
            fused_m.raw(),
            na_m.raw(),
            dt_m.raw(),
            gb_m.raw(),
            out1.raw(),
            t as u32,
            fstr as u32,
            b_off,
            d_off,
            g_off,
            -20.0,
        );
        mist_mtl_commit_and_wait();
    }

    for (i, (&a, &b)) in out0.as_f32().iter().zip(out1.as_f32().iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "gdp nobarrier out != split at elem {i}"
        );
    }
    for (i, (&a, &b)) in ssm0.as_f32().iter().zip(ssm1.as_f32().iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "gdp nobarrier ssm != split at elem {i}"
        );
    }
}

#[test]
fn metal_prefill_dsa_mqa_flash_sg_parity() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }
    assert!(configure_model_shapes(24, 16, 4));

    // T=32 (>=16) triggers strict-F32 simdgroup_float8x8 Flash-MQA; test both dense & sparse sel_idx!
    let t = 32usize;
    let base_pos = 180usize;
    let n_kv_max = base_pos + t;
    let topk = 192usize; // first 12 tokens dense (n_kv <= 192), last 20 tokens sparse (sel_idx)!

    let mut page_f32 = vec![0.0f32; 256 * 256 * 2];
    for p in 0..n_kv_max {
        for d in 0..256 {
            page_f32[p * 256 + d] = (((p * 37 + d * 13 + 3) % 97) as i32 - 48) as f32 * 0.03;
            page_f32[65536 + p * 256 + d] =
                (((p * 29 + d * 17 + 7) % 89) as i32 - 44) as f32 * 0.03;
        }
    }
    let kv_page = MtlBuf::from_f32(&page_f32).unwrap();
    let kv_tbl = MtlBuf::from_bytes(&kv_page.gpu_addr().to_le_bytes()).unwrap();

    let q_f32: Vec<f32> = (0..t * 16 * 256)
        .map(|i| (((i * 19 + 5) % 83) as i32 - 41) as f32 * 0.03)
        .collect();
    let q_m = MtlBuf::from_f32(&q_f32).unwrap();

    let mut sel = vec![0u32; t * topk];
    for ti in 0..t {
        let n_kv = base_pos + ti + 1;
        for k in 0..topk {
            sel[ti * topk + k] = ((k * 7 + ti) % n_kv) as u32;
        }
    }
    let sel_m = MtlBuf::from_bytes(&bytemuck_u32_bytes(&sel)).unwrap();
    let out_sg = MtlBuf::alloc(t * 16 * 256 * 4).unwrap();
    let out_ref = MtlBuf::alloc(t * 16 * 256 * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_use_resource_read(kv_page.raw());
        mist_mtl_enc_dsa_mqa_batch(
            q_m.raw(),
            kv_tbl.raw(),
            sel_m.raw(),
            std::ptr::null_mut(),
            out_sg.raw(),
            t as u32,
            base_pos as u32,
            topk as u32,
        );
        for ti in 0..t {
            let n_kv = base_pos + ti + 1;
            let use_sel = u32::from(n_kv > topk);
            let n_act = if use_sel != 0 { topk } else { n_kv };
            mist_mtl_enc_dsa_mqa_off(
                q_m.raw(),
                ti * 16 * 256 * 4,
                kv_tbl.raw(),
                sel_m.raw(),
                ti * topk * 4,
                std::ptr::null_mut(),
                out_ref.raw(),
                ti * 16 * 256 * 4,
                n_act as u32,
                use_sel,
            );
        }
        mist_mtl_commit_and_wait();
    }

    assert!(
        out_sg.as_f32().iter().any(|&v| v != 0.0),
        "dsa_mqa_batch_sg_k produced all zeros (possible missing Metal buffer residency)"
    );
    let mut max_diff = 0.0f32;
    for (&a, &b) in out_sg.as_f32().iter().zip(out_ref.as_f32().iter()) {
        assert!(a.is_finite(), "non-finite Flash-MQA output");
        let d = (a - b).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    assert!(
        max_diff < 1e-5,
        "dsa_mqa_batch_sg_k max_diff={max_diff:.3e} exceeds 1e-5"
    );
}

#[test]
fn metal_moe_verify_bucket_chunks_over_4_matches_gemv_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    // T = 8 tokens, topk = 2 -> expert 3 gets cnt = 7 (> 4, forcing <= 4 chunking into 4 + 3),
    // expert 1 gets cnt = 5 (chunked into 4 + 1), expert 6 gets cnt = 4, others get 0.
    let ne = 8usize;
    let t = 8usize;
    let topk = 2usize;
    let total_slots = t * topk;
    let lat = 64usize;
    let eh = 73usize;

    let top_ids: Vec<u32> = vec![
        3, 1, // ti=0
        3, 6, // ti=1
        3, 1, // ti=2
        3, 6, // ti=3
        3, 1, // ti=4
        3, 6, // ti=5
        3, 1, // ti=6
        1, 6, // ti=7  (eid 3 -> 7, eid 1 -> 5, eid 6 -> 4)
    ];
    let top_wts: Vec<f32> = (0..total_slots).map(|i| 0.1 + i as f32 * 0.03).collect();

    let w1_row_wb = lat / 2;
    let w1_nb = lat / 32;
    let mut w1_bufs = Vec::with_capacity(ne);
    let mut s1_bufs = Vec::with_capacity(ne);
    let mut w2_bufs = Vec::with_capacity(ne);
    let mut s2_bufs = Vec::with_capacity(ne);
    for eid in 0..ne {
        let w1: Vec<u8> = (0..eh * w1_row_wb)
            .map(|i| ((i * 13 + eid * 29 + 7) & 0xFF) as u8)
            .collect();
        let s1: Vec<u8> = (0..eh * w1_nb)
            .map(|i| (124 + ((i + eid) % 7)) as u8)
            .collect();
        let w2: Vec<u8> = (0..lat * (64 / 2))
            .map(|i| ((i * 19 + eid * 11 + 3) & 0xFF) as u8)
            .collect();
        let s2: Vec<u8> = (0..lat * (64 / 32))
            .map(|i| (125 + ((i + eid) % 5)) as u8)
            .collect();
        w1_bufs.push(MtlBuf::from_bytes(&w1).unwrap());
        s1_bufs.push(MtlBuf::from_bytes(&s1).unwrap());
        w2_bufs.push(MtlBuf::from_bytes(&w2).unwrap());
        s2_bufs.push(MtlBuf::from_bytes(&s2).unwrap());
    }

    let mut table = MtlBuf::alloc(ne * 4 * 8).unwrap();
    {
        let tbl = table.as_u64_mut();
        for eid in 0..ne {
            tbl[eid * 4] = w1_bufs[eid].gpu_addr();
            tbl[eid * 4 + 1] = s1_bufs[eid].gpu_addr();
            tbl[eid * 4 + 2] = w2_bufs[eid].gpu_addr();
            tbl[eid * 4 + 3] = s2_bufs[eid].gpu_addr();
        }
    }

    let ids_m = MtlBuf::from_bytes(&bytemuck_u32_bytes(&top_ids)).unwrap();
    let wts_m = MtlBuf::from_f32(&top_wts).unwrap();
    let slot_tok_m = MtlBuf::alloc(total_slots * 4).unwrap();
    let tok_slots_m = MtlBuf::alloc(total_slots * 4).unwrap();
    let tok_wts_m = MtlBuf::alloc(total_slots * 4).unwrap();
    let entries_m = MtlBuf::alloc(total_slots * 16).unwrap();
    let meta_m = MtlBuf::alloc(16).unwrap();

    let x_in: Vec<f32> = (0..t * lat)
        .map(|i| (((i * 23) % 79) as i32 - 39) as f32 * 0.02)
        .collect();
    let x_in_m = MtlBuf::from_f32(&x_in).unwrap();
    let x_pack_m = MtlBuf::alloc(total_slots * lat * 4).unwrap();
    let out_idx_m = MtlBuf::alloc(total_slots * eh * 4).unwrap();
    let out_ref_m = MtlBuf::alloc(total_slots * eh * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_moe_verify_bucket(
            ids_m.raw(),
            wts_m.raw(),
            slot_tok_m.raw(),
            tok_slots_m.raw(),
            tok_wts_m.raw(),
            entries_m.raw(),
            meta_m.raw(),
            t as u32,
            topk as u32,
            ne as u32,
        );
        mist_mtl_enc_moe_gather(
            x_in_m.raw(),
            slot_tok_m.raw(),
            x_pack_m.raw(),
            lat as u32,
            total_slots as u32,
        );
        if has_residency_set() {
            mist_mtl_enc_mxfp4_gather_indexed_verify(
                table.raw(),
                0,
                entries_m.raw(),
                meta_m.raw(),
                x_pack_m.raw(),
                out_idx_m.raw(),
                eh as u32,
                lat as u32,
                total_slots as u32,
                1,
                7.0,
            );
        }
        mist_mtl_commit_and_wait();
    }

    // Expected chunked entries: eid 1 -> (4, 1), eid 3 -> (4, 3), eid 6 -> (4) => 5 entries total.
    assert_eq!(meta_m.as_u32()[0], 5);

    if has_residency_set() {
        let mut cursor = 0usize;
        unsafe {
            mist_mtl_begin_batch();
            for (eid, cnt) in [(1usize, 5usize), (3usize, 7usize), (6usize, 4usize)] {
                for j in 0..cnt {
                    let sl = cursor + j;
                    mist_mtl_enc_mxfp4_gemv(
                        w1_bufs[eid].raw(),
                        0,
                        s1_bufs[eid].raw(),
                        0,
                        x_pack_m.raw(),
                        sl * lat * 4,
                        out_ref_m.raw(),
                        sl * eh * 4,
                        eh as u32,
                        lat as u32,
                        7.0,
                    );
                }
                cursor += cnt;
            }
            mist_mtl_commit_and_wait();
        }
        for (i, (&a, &b)) in out_idx_m
            .as_f32()
            .iter()
            .zip(out_ref_m.as_f32().iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "chunked >4 verify mismatch at elem {i}: got {a} vs ref {b}"
            );
        }
    }
}

#[test]
fn metal_bf16_gemm_batch_4r_and_flash_lm_batch_4r_match_single_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    // Exercise M >= 1536 (triggers 4-row-shared bf16_gemm_batch_4r_k) with unaligned M & K!
    let m = 1541usize;
    let k = 131usize;
    let w_u16: Vec<u16> = (0..m * k)
        .map(|i| {
            let f = (((i * 17 + 5) % 97) as i32 - 48) as f32 * 0.015;
            (f.to_bits() >> 16) as u16
        })
        .collect();
    let w_bytes: Vec<u8> = w_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
    let w_m = MtlBuf::from_bytes(&w_bytes).unwrap();

    for t in [2usize, 3, 4, 5] {
        let x: Vec<f32> = (0..t * k)
            .map(|i| (((i * 29 + 11) % 83) as i32 - 41) as f32 * 0.025)
            .collect();
        let x_m = MtlBuf::from_f32(&x).unwrap();
        let out_batch = MtlBuf::alloc(t * m * 4).unwrap();
        let out_ref = MtlBuf::alloc(t * m * 4).unwrap();

        unsafe {
            mist_mtl_begin_batch();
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
            for ti in 0..t {
                mist_mtl_enc_bf16_gemv(
                    w_m.raw(),
                    0,
                    x_m.raw(),
                    ti * k * 4,
                    out_ref.raw(),
                    ti * m * 4,
                    m as u32,
                    k as u32,
                );
            }
            mist_mtl_commit_and_wait();
        }
        for (i, (&a, &b)) in out_batch
            .as_f32()
            .iter()
            .zip(out_ref.as_f32().iter())
            .enumerate()
        {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "bf16_gemm_batch_4r (T={t}) mismatch at idx {i}: got {a} vs gemv {b}"
            );
        }

        // Also test 4-row-shared flash_sampling_lm_batch_k for T=1..=4 (unaligned V=m, K=k)
        if t <= 4 {
            let n_tg = m.div_ceil(32);
            let blk_max = MtlBuf::alloc(t * n_tg * 4).unwrap();
            let blk_idx = MtlBuf::alloc(t * n_tg * 4).unwrap();
            unsafe {
                mist_mtl_begin_batch();
                mist_mtl_enc_flash_lm_batch(
                    w_m.raw(),
                    x_m.raw(),
                    blk_max.raw(),
                    blk_idx.raw(),
                    m as u32,
                    k as u32,
                    t as u32,
                );
                mist_mtl_commit_and_wait();
            }
            let r_f32 = out_ref.as_f32();
            let bm = blk_max.as_f32();
            let bi = blk_idx.as_u32();
            for ti in 0..t {
                // Exact lowest-ID argmax from bit-exact bf16_gemv_k reference
                let mut ref_best = f32::NEG_INFINITY;
                let mut ref_id = 0u32;
                for row in 0..m {
                    let v = r_f32[ti * m + row];
                    if v > ref_best {
                        ref_best = v;
                        ref_id = row as u32;
                    }
                }
                let mut gpu_best = f32::NEG_INFINITY;
                let mut gpu_id = 0u32;
                for g in 0..n_tg {
                    let v = bm[ti * n_tg + g];
                    if v > gpu_best {
                        gpu_best = v;
                        gpu_id = bi[ti * n_tg + g];
                    }
                }
                assert_eq!(
                    gpu_id, ref_id,
                    "flash_sampling_lm_batch_k (4r, T={t}, ti={ti}) argmax mismatch: gpu={gpu_id} ({gpu_best}) vs ref={ref_id} ({ref_best})"
                );
                assert_eq!(
                    gpu_best.to_bits(),
                    ref_best.to_bits(),
                    "flash_sampling_lm_batch_k (4r, T={t}, ti={ti}) max logit bit mismatch"
                );
            }
        }
    }
}

#[test]
fn metal_dsa_indexer_sg_h4_and_gdp_40h_nobarrier_are_bit_exact() {
    use crate::memory;

    let _lock = memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    // 1. Verify 12 KiB dsa_indexer_score_batch_sg_h4_k (FC_DSA_IDX_HEADS=4) vs exact CPU reference
    assert!(configure_model_shapes(24, 16, 4));
    let t = 65usize;
    let base_pos = 256usize;
    let max_n_kv = base_pos + t;
    let n_pages = max_n_kv.div_ceil(256);
    let idx_q: Vec<f32> = (0..t * 4 * 128)
        .map(|i| (((i * 19) % 73) as i32 - 36) as f32 * 0.03)
        .collect();
    let idx_w: Vec<f32> = (0..t * 4)
        .map(|i| (((i * 13) % 41) as i32 - 15) as f32 * 0.05)
        .collect();
    let mut page_bufs = Vec::with_capacity(n_pages);
    let mut page_ptrs = Vec::with_capacity(n_pages);
    for p in 0..n_pages {
        let ik: Vec<f32> = (0..256 * 128)
            .map(|i| (((i * 23 + p * 7) % 89) as i32 - 44) as f32 * 0.03)
            .collect();
        let b = MtlBuf::from_f32(&ik).unwrap();
        page_ptrs.push(b.gpu_addr());
        page_bufs.push(b);
    }
    let page_ptr_bytes: Vec<u8> = page_ptrs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let kv_pages_m = MtlBuf::from_bytes(&page_ptr_bytes).unwrap();
    let iq_m = MtlBuf::from_f32(&idx_q).unwrap();
    let iw_m = MtlBuf::from_f32(&idx_w).unwrap();
    let sc_sg = MtlBuf::alloc(t * max_n_kv * 4).unwrap();
    let sc_ref = MtlBuf::alloc(t * max_n_kv * 4).unwrap();

    // Compute exact CPU reference for causal scores
    let mut cpu_sc = vec![0.0f32; t * max_n_kv];
    let ws = (512.0f32).sqrt().recip();
    for ti in 0..t {
        let n = base_pos + ti + 1;
        for p in 0..n {
            let pb = page_bufs[p >> 8].as_f32();
            let po = (p & 255) * 128;
            let mut tot = 0.0f32;
            for h in 0..4 {
                let mut dot = 0.0f32;
                let qo = (ti * 4 + h) * 128;
                for d in 0..128 {
                    dot += idx_q[qo + d] * pb[po + d];
                }
                tot += (idx_w[ti * 4 + h] * ws) * dot.max(0.0);
            }
            cpu_sc[ti * max_n_kv + p] = tot;
        }
    }

    unsafe {
        mist_mtl_begin_batch();
        for b in &page_bufs {
            mist_mtl_enc_use_resource_read(b.raw());
        }
        // `*_off` with T >= 16 dispatches the 12 KiB `dsa_indexer_score_batch_sg_h4_k` kernel.
        mist_mtl_enc_dsa_indexer_batch_off(
            iq_m.raw(),
            0,
            iw_m.raw(),
            0,
            kv_pages_m.raw(),
            sc_sg.raw(),
            t as u32,
            base_pos as u32,
            max_n_kv as u32,
        );
        // Also validate the non-tiled `dsa_indexer_score_batch_k` path against CPU.
        mist_mtl_enc_dsa_indexer_batch(
            iq_m.raw(),
            iw_m.raw(),
            kv_pages_m.raw(),
            sc_ref.raw(),
            t as u32,
            base_pos as u32,
            max_n_kv as u32,
        );
        mist_mtl_commit_and_wait();
    }
    let sg_out = sc_sg.as_f32();
    let ref_out = sc_ref.as_f32();
    for ti in 0..t {
        for p in 0..(base_pos + ti + 1) {
            let idx = ti * max_n_kv + p;
            let diff_sg = (sg_out[idx] - cpu_sc[idx]).abs();
            assert!(
                diff_sg < 1e-4,
                "dsa_indexer_score_batch_sg_h4_k mismatch at ({ti},{p}): gpu={} cpu={} diff={diff_sg}",
                sg_out[idx],
                cpu_sc[idx]
            );
            let diff_ref = (ref_out[idx] - cpu_sc[idx]).abs();
            assert!(
                diff_ref < 1e-4,
                "dsa_indexer_score_batch_k mismatch at ({ti},{p}): gpu={} cpu={} diff={diff_ref}",
                ref_out[idx],
                cpu_sc[idx]
            );
        }
    }

    // 2. Verify Flash-422B (40-head) 4-TG/head GDP nobarrier vs split_k bit-exactness!
    assert!(configure_model_shapes(40, 32, 8));
    let h = 40usize;
    let tg = 19usize;
    let fstr = h * 772;
    let boff = h * 704;
    let doff = h * 707;
    let goff = h * 708;
    let q_init: Vec<f32> = (0..tg * h * 128)
        .map(|i| (((i * 17) % 61) as i32 - 30) as f32 * 0.02)
        .collect();
    let k_init: Vec<f32> = (0..tg * h * 3 * 128)
        .map(|i| (((i * 23) % 59) as i32 - 29) as f32 * 0.02)
        .collect();
    let v_init: Vec<f32> = (0..tg * h * 3 * 64)
        .map(|i| (((i * 31) % 53) as i32 - 26) as f32 * 0.02)
        .collect();
    let fused: Vec<f32> = (0..tg * fstr)
        .map(|i| (((i * 13) % 47) as i32 - 23) as f32 * 0.03)
        .collect();
    let ssm_init: Vec<f32> = (0..h * 64 * 128)
        .map(|i| (((i * 11) % 37) as i32 - 18) as f32 * 0.01)
        .collect();
    let neg_a = vec![-0.45f32; h];
    let dt_b = vec![0.12f32; h];
    let o_norm = vec![1.0f32; h * 64];

    let ssm_ref = MtlBuf::from_f32(&ssm_init).unwrap();
    let ssm_nb = MtlBuf::from_f32(&ssm_init).unwrap();
    let q_ref_m = MtlBuf::from_f32(&q_init).unwrap();
    let k_ref_m = MtlBuf::from_f32(&k_init).unwrap();
    let q_nb_m = MtlBuf::from_f32(&q_init).unwrap();
    let k_nb_m = MtlBuf::from_f32(&k_init).unwrap();
    let v_m = MtlBuf::from_f32(&v_init).unwrap();
    let fus_m = MtlBuf::from_f32(&fused).unwrap();
    let na_m = MtlBuf::from_f32(&neg_a).unwrap();
    let dt_m = MtlBuf::from_f32(&dt_b).unwrap();
    let on_m = MtlBuf::from_f32(&o_norm).unwrap();
    let gb_m = MtlBuf::alloc(tg * h * 4 * 4).unwrap();
    let out_ref = MtlBuf::alloc(tg * h * 64 * 4).unwrap();
    let out_nb = MtlBuf::alloc(tg * h * 64 * 4).unwrap();

    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_gdp_recurrent_batch_split(
            ssm_ref.raw(),
            q_ref_m.raw(),
            k_ref_m.raw(),
            v_m.raw(),
            fus_m.raw(),
            na_m.raw(),
            dt_m.raw(),
            on_m.raw(),
            out_ref.raw(),
            std::ptr::null_mut(),
            tg as u32,
            fstr as u32,
            boff as u32,
            doff as u32,
            goff as u32,
            1e-5,
            -20.0,
        );
        mist_mtl_enc_gdp_recurrent_batch_nobarrier(
            ssm_nb.raw(),
            q_nb_m.raw(),
            k_nb_m.raw(),
            v_m.raw(),
            fus_m.raw(),
            na_m.raw(),
            dt_m.raw(),
            gb_m.raw(),
            out_nb.raw(),
            tg as u32,
            fstr as u32,
            boff as u32,
            doff as u32,
            goff as u32,
            -20.0,
        );
        mist_mtl_commit_and_wait();
    }

    for (i, (&a, &b)) in out_nb
        .as_f32()
        .iter()
        .zip(out_ref.as_f32().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "gdp_nobarrier (40h Flash 4-TG/h) out mismatch at {i}: got {a} vs split {b}"
        );
    }
    for (i, (&a, &b)) in ssm_nb
        .as_f32()
        .iter()
        .zip(ssm_ref.as_f32().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "gdp_nobarrier (40h Flash 4-TG/h) ssm mismatch at {i}: got {a} vs split {b}"
        );
    }

    // Restore default Nano-95B head specialization for subsequent tests
    assert!(configure_model_shapes(24, 16, 4));
}
