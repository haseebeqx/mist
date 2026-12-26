//! State accounting, snapshot roundtrip, SplitZip and prefix-cache tests.

use super::serialize::*;
use super::*;

#[test]
fn histate_v2_roundtrips_mtp_dsa() {
    let prefix = [11u32, 22, 33];
    let mut dsa0 = DsaLayerState {
        len: 2,
        head_dim: 4,
        idx_head_dim: 2,
        kv_bf16: false,
        k_cache: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        v_cache: vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0],
        k_cache_bf16: Vec::new(),
        v_cache_bf16: Vec::new(),
        idx_k_cache: vec![0.1, 0.2, 0.3, 0.4],
        charged_bytes: 0,
    };
    let mut mtp_dsa = dsa0.clone();
    mtp_dsa.k_cache[0] = 42.5;
    dsa0.len = 2;

    let snap = StateSnapshot {
        pos: 3,
        gdp: vec![],
        dsa: vec![dsa0],
        mtp_dsa,
        last_hidden_pre_norm: vec![0.5, -0.5, 1.25],
    };
    let bytes = serialize_snapshot(&prefix, &snap);
    assert_eq!(&bytes[..8], b"MISTHS02");
    let got = deserialize_snapshot(&bytes, &prefix).unwrap();
    assert_eq!(got.pos, 3);
    assert_eq!(got.mtp_dsa.len, 2);
    assert_eq!(got.mtp_dsa.k_cache[0], 42.5);
    assert_eq!(got.mtp_dsa.idx_k_cache, vec![0.1, 0.2, 0.3, 0.4]);
    assert_eq!(got.last_hidden_pre_norm, vec![0.5, -0.5, 1.25]);
}

#[test]
fn blake3_matches_official_test_vectors() {
    let empty = blake3_hash(b"");
    let empty_hex: String = empty.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        empty_hex,
        "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    );
    let abc = blake3_hash(b"abc");
    let abc_hex: String = abc.iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(
        abc_hex,
        "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"
    );
}

#[test]
fn histate_ram_cache_is_bounded() {
    let cache = HiStatePrefixCache::with_max_ram_bytes(None, 256);
    for i in 0u32..20 {
        let prefix = vec![i, i + 1, i + 2];
        let key = HiStatePrefixCache::hash_tokens_blake3(&prefix);
        let snap = StateSnapshot {
            pos: 3,
            gdp: vec![],
            dsa: vec![],
            mtp_dsa: DsaLayerState {
                len: 0,
                head_dim: 4,
                idx_head_dim: 2,
                kv_bf16: false,
                k_cache: Vec::new(),
                v_cache: Vec::new(),
                k_cache_bf16: Vec::new(),
                v_cache_bf16: Vec::new(),
                idx_k_cache: Vec::new(),
                charged_bytes: 0,
            },
            last_hidden_pre_norm: vec![1.0f32; 16], // 64 bytes + 12 bytes prefix = 76 bytes
        };
        cache.insert_ram_bounded(key, prefix, snap).unwrap();
        assert!(cache.ram_resident_bytes() <= 256);
    }
    assert!(cache.ram_entry_count() <= 3);
    assert!(cache.ram_resident_bytes() <= 256);
}

#[test]
fn dsa_kv_growth_reclaims_experts_and_fails_cleanly() {
    use crate::memory::{ClaimClass, MemoryAccount, MemoryManager};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    let mgr = MemoryManager::new(1500, 0, 600, 400, 100, 100, 100);
    mgr.charge(MemoryAccount::Experts, 400, "test experts")
        .unwrap();
    let freed_total = Arc::new(AtomicU64::new(0));
    let freed_h = Arc::clone(&freed_total);
    mgr.register_reclaimer(MemoryAccount::Experts, move |_want| {
        // One-shot eviction of the 400-byte expert cache.
        freed_h.swap(400, Ordering::Relaxed)
    });
    memory::install_global(Arc::clone(&mgr));

    let mut d = DsaLayerState {
        len: 0,
        head_dim: 1,
        idx_head_dim: 1,
        kv_bf16: false,
        k_cache: Vec::new(),
        v_cache: Vec::new(),
        k_cache_bf16: Vec::new(),
        v_cache_bf16: Vec::new(),
        idx_k_cache: Vec::new(),
        charged_bytes: 0,
    };
    // First 64-token CPU KV capacity = (64 + 64 + 64) * 4 = 768 bytes; growing State
    // from 256 to 512 bytes must evict the 400-byte expert cache.
    d.push(&[1.0], &[2.0], &[3.0]).unwrap();
    assert_eq!(d.len, 1);
    assert_eq!(freed_total.load(Ordering::Relaxed), 400);
    assert_eq!(mgr.account_current(MemoryAccount::Experts), 0);
    assert_eq!(mgr.account_current(MemoryAccount::State), 768);
    assert!(mgr.snapshot().claims.is_empty());

    // Without reclaimable memory left, further growth returns a clean error and no change.
    memory::clear_global();
    let tight = MemoryManager::new(1000, 0, 600, 400, 100, 100, 100);
    tight
        .charge(MemoryAccount::Experts, 400, "test experts")
        .unwrap();
    memory::install_global(Arc::clone(&tight));
    let mut d2 = DsaLayerState {
        len: 0,
        head_dim: 1,
        idx_head_dim: 1,
        kv_bf16: false,
        k_cache: Vec::new(),
        v_cache: Vec::new(),
        k_cache_bf16: Vec::new(),
        v_cache_bf16: Vec::new(),
        idx_k_cache: Vec::new(),
        charged_bytes: 0,
    };
    // Exercise lifecycle claims too (must balance on drop).
    let claim = tight.mark_claim(ClaimClass::InService, 1).unwrap();
    assert_eq!(tight.snapshot().claims.len(), 1);
    drop(claim);
    let err = d2.push(&[1.0], &[2.0], &[3.0]).unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("memory budget") || msg.contains("alloc"),
        "{msg}"
    );
    assert_eq!(d2.len, 0);
    let err = d2.push(&[1.0], &[2.0], &[3.0]).unwrap_err();
    assert!(format!("{err:#}").contains("memory budget"));

    memory::clear_global();
}

#[test]
fn dsa_estimate_growth_matches_capacity_rounding() {
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    let mut d = DsaLayerState {
        len: 0,
        head_dim: 4,
        idx_head_dim: 2,
        kv_bf16: false,
        k_cache: Vec::new(),
        v_cache: Vec::new(),
        k_cache_bf16: Vec::new(),
        v_cache_bf16: Vec::new(),
        idx_k_cache: Vec::new(),
        charged_bytes: 0,
    };
    // F32: (2 * 4 + 2) * 4 = 40 bytes/token; 16 tokens = 640 bytes.
    assert_eq!(d.estimate_growth_bytes(16), 640);
    d.ensure_for_tokens(16, "test estimate").unwrap();
    // `ensure_for_tokens` rounds the target to next power-of-two >= 64 tokens.
    assert_eq!(d.memory_bytes(), 64 * 40);
    assert_eq!(d.estimate_growth_bytes(64), 0);
    assert_eq!(d.estimate_growth_bytes(128), 64 * 40);

    let bf16 = DsaLayerState {
        len: 0,
        head_dim: 4,
        idx_head_dim: 2,
        kv_bf16: true,
        k_cache: Vec::new(),
        v_cache: Vec::new(),
        k_cache_bf16: Vec::new(),
        v_cache_bf16: Vec::new(),
        idx_k_cache: Vec::new(),
        charged_bytes: 0,
    };
    // BF16: K/V = 2 * 4 * 2 = 16 bytes/token + idx 2 * 4 = 8 => 24 bytes/token.
    assert_eq!(bf16.estimate_growth_bytes(10), 240);
}

#[test]
fn model_state_scratch_and_kv_are_accounted_and_released() {
    use crate::memory::{MemoryAccount, MemoryManager};
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    let mgr = MemoryManager::new(
        100_000_000,
        0,
        1_000_000,
        10_000_000,
        1_000_000,
        1_000_000,
        1_000_000,
    );
    memory::install_global(std::sync::Arc::clone(&mgr));
    let json = serde_json::json!({
        "dim": 3072, "n_layers": 2, "head_dim": 256, "hidden_dim": 12288,
        "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 1000,
        "tied_embeddings": false, "max_position_embeddings": 1048576,
        "nope": "nope",
        "dsa": { "topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "norm_eps": 1e-6 },
        "moe": {
            "num_experts": 8, "num_experts_per_tok": 2, "routed_scale": 3.16,
            "expert_hidden_dim": 4096, "num_shared_experts": 1,
            "expert_latent_dim": 768, "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "hybrid_layer_pattern": "M*", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
        "gdp": {
            "n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128,
            "v_head_dim": 64, "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": null },
            "num_householder": 3
        },
        "residual": { "wide_residual": {
            "num_residuals": 3, "wide_embedding": false,
            "retention": { "max_forget": 0.1 }
        }},
        "converted": { "PackMxfp4RoutedExperts": true }
    });
    let p: MistralParams = serde_json::from_value(json).unwrap();
    let mut state = ModelState::new(&p, 1, 1, 64, false, false).unwrap();
    let accounted = mgr.account_current(MemoryAccount::State);
    assert!(accounted > 0);
    assert_eq!(accounted, state.state_memory_bytes() as u64);
    assert!(state.estimate_growth_bytes(4096) > state.estimate_growth_bytes(64));
    assert!(state.estimated_snapshot_bytes() > 0);
    // Oversized snapshots are skipped instead of allocating a giant transient copy.
    let mut cache = HiStatePrefixCache::with_max_ram_bytes(None, 1);
    cache.save_prefix(&[1u32, 2, 3], &mut state).unwrap();
    assert_eq!(cache.ram_entry_count(), 0);
    assert_eq!(state.pos, 0);
    drop(state);
    assert_eq!(mgr.account_current(MemoryAccount::State), 0);
    memory::clear_global();
}

#[test]
fn splitzip_f32_is_bit_exact_and_compresses_kv() {
    let mut src = Vec::with_capacity(8192);
    for i in 0..8192usize {
        let v = ((i as f32 * 0.017).sin() * 1.5) + ((i as f32 * 0.003).cos() * 0.5);
        src.push(v);
    }
    src[0] = 0.0;
    src[1] = -0.0;
    src[2] = 1e-40; // subnormal
    src[3] = -12345.678;

    let comp = splitzip_f32_compress(&src).unwrap();
    let raw_bytes = src.len() * 4;
    assert!(
        comp.len() < raw_bytes * 90 / 100,
        "expected >10% lossless F32 compression, got {} vs {}",
        comp.len(),
        raw_bytes
    );
    let mut out = vec![0.0f32; src.len()];
    splitzip_f32_decompress(&comp, &mut out).unwrap();
    for i in 0..src.len() {
        assert_eq!(out[i].to_bits(), src[i].to_bits(), "bit mismatch at {i}");
    }
}
