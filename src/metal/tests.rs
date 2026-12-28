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
