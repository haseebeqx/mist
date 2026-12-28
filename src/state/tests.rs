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
        k_cache: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        v_cache: vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0, -7.0, -8.0],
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
                k_cache: Vec::new(),
                v_cache: Vec::new(),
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
        k_cache: Vec::new(),
        v_cache: Vec::new(),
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
        k_cache: Vec::new(),
        v_cache: Vec::new(),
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
        k_cache: Vec::new(),
        v_cache: Vec::new(),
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
    let mut state = ModelState::new(&p, 1, 1, 64, false).unwrap();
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

fn tiny_test_params() -> MistralParams {
    let json = serde_json::json!({
        "dim": 16, "n_layers": 2, "head_dim": 8, "hidden_dim": 32,
        "n_heads": 2, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 128,
        "tied_embeddings": false, "max_position_embeddings": 16384,
        "nope": "nope",
        "dsa": { "topk": 32, "n_heads": 2, "head_dim": 4, "rope_head_dim": 0, "norm_eps": 1e-6 },
        "moe": {
            "num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 1.0,
            "expert_hidden_dim": 16, "num_shared_experts": 1,
            "expert_latent_dim": 8, "expert_latent_rms_norm": true,
            "shortcut_moe_pos1": true, "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID", "use_load_balancing_bias": true,
            "router_bias_space": "score"
        },
        "hybrid_layer_pattern": "M*", "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
        "gdp": {
            "n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 4,
            "v_head_dim": 4, "conv_kernel_size": 4, "output_gate": "mamba2",
            "decay": { "activation": "softplus", "lower_bound": null },
            "num_householder": 2
        },
        "residual": { "wide_residual": {
            "num_residuals": 3, "wide_embedding": false,
            "retention": { "max_forget": 0.1 }
        }},
        "converted": { "PackMxfp4RoutedExperts": true }
    });
    serde_json::from_value(json).unwrap()
}

fn populate_test_state_to(state: &mut ModelState, target_pos: usize) {
    let hd = state.dsa[0].head_dim;
    let id = state.dsa[0].idx_head_dim;
    while state.pos < target_pos {
        let p = state.pos as f32;
        let k: Vec<f32> = (0..hd).map(|j| p * 0.1 + j as f32).collect();
        let v: Vec<f32> = (0..hd).map(|j| -p * 0.05 + j as f32).collect();
        let ik: Vec<f32> = (0..id).map(|j| p * 0.01 + j as f32).collect();
        state.dsa[0].push(&k, &v, &ik).unwrap();
        state.mtp_dsa.push(&k, &v, &ik).unwrap();
        state.pos += 1;
    }
    state.gdp[0].q_head = target_pos % 3;
    state.gdp[0].k_head = (target_pos + 1) % 3;
    state.gdp[0].v_head = (target_pos + 2) % 3;
    for (i, x) in state.gdp[0].ssm.iter_mut().enumerate() {
        *x = target_pos as f32 + i as f32 * 0.25;
    }
    for (i, x) in state.scratch.last_hidden_pre_norm.iter_mut().enumerate() {
        *x = target_pos as f32 * 0.5 + i as f32;
    }
}

#[test]
fn try_restore_longest_prefers_longer_disk_radix_and_exact_over_shorter_ram() {
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    let pt = HiStatePrefixCache::RADIX_PAGE_TOKENS;
    let tmp = std::env::temp_dir().join(format!(
        "mist_prefix_cache_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let mut cache = HiStatePrefixCache::with_max_ram_bytes(Some(tmp.clone()), 64 * 1024 * 1024);

    let params = tiny_test_params();
    let tokens: Vec<u32> = (100..(100 + 3 * pt + 500) as u32).collect();

    let mut state = ModelState::new(&params, 1, 1, 64, false).unwrap();

    // 1. Save radix page 0 at 1,024 tokens.
    populate_test_state_to(&mut state, pt);
    let k0 = cache
        .save_radix_page(&tokens[..pt], &[0u8; 32], &state)
        .unwrap();

    // 2. Save a shorter in-RAM snapshot at 1,500 tokens (like a small Turn 1).
    populate_test_state_to(&mut state, pt + 476);
    cache.save_prefix(&tokens[..pt + 476], &mut state).unwrap();

    // 3. Also save an exact disk snapshot at 1,600 tokens, then remove it from RAM so only disk
    //    holds it while RAM still holds the 1,500-token prefix.
    populate_test_state_to(&mut state, pt + 576);
    let exact_len = pt + 576;
    let mut exact_cache =
        HiStatePrefixCache::with_max_ram_bytes(Some(tmp.clone()), 64 * 1024 * 1024);
    exact_cache
        .save_prefix(&tokens[..exact_len], &mut state)
        .unwrap();

    // 4. Skip saving page 1 (2,048) on disk, advance to 3,072 (page 2), and save page 2.
    //    `save_radix_page` must backfill missing page 1 KV from `state`.
    let k1 = HiStatePrefixCache::chain_page_key(&k0, &tokens[pt..2 * pt]).unwrap();
    populate_test_state_to(&mut state, 3 * pt);
    let _k2 = cache
        .save_radix_page(&tokens[..3 * pt], &k1, &state)
        .unwrap();
    let expected_last_hidden = state.scratch.last_hidden_pre_norm.clone();
    let expected_ssm = state.gdp[0].ssm.clone();
    let expected_k_page1 = state.dsa[0].k_cache[pt * 8..(pt + 1) * 8].to_vec();

    // A) Prompt of length 3*pt + 200: must pick 3*pt disk radix over shorter 1,500-token RAM hit.
    let mut restored = ModelState::new(&params, 1, 1, 64, false).unwrap();
    let skipped = cache
        .try_restore_longest(&tokens[..3 * pt + 200], &mut restored)
        .unwrap();
    assert_eq!(skipped, 3 * pt);
    assert_eq!(restored.pos, 3 * pt);
    assert_eq!(restored.dsa[0].len, 3 * pt);
    assert_eq!(restored.mtp_dsa.len, 3 * pt);
    assert_eq!(restored.scratch.last_hidden_pre_norm, expected_last_hidden);
    assert_eq!(restored.gdp[0].ssm, expected_ssm);
    assert_eq!(
        &restored.dsa[0].k_cache[pt * 8..(pt + 1) * 8],
        expected_k_page1.as_slice()
    );

    // B) Prompt of length exact_len + 1: must pick exact disk snapshot (1,600) over RAM (1,500).
    let mut restored_exact = ModelState::new(&params, 1, 1, 64, false).unwrap();
    let skipped_exact = cache
        .try_restore_longest(&tokens[..exact_len + 1], &mut restored_exact)
        .unwrap();
    assert_eq!(skipped_exact, exact_len);
    assert_eq!(restored_exact.pos, exact_len);

    // C) Prompt of length 1,800 (no exact disk match, only 1,024 radix page < 1,500 RAM):
    //    must pick the longer 1,500-token RAM entry.
    let mut restored_ram = ModelState::new(&params, 1, 1, 64, false).unwrap();
    let skipped_ram = cache
        .try_restore_longest(&tokens[..pt + 776], &mut restored_ram)
        .unwrap();
    assert_eq!(skipped_ram, pt + 476);
    assert_eq!(restored_ram.pos, pt + 476);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn radix_chunk_range_grows_past_64k_with_unaligned_phase_and_force_gdp() {
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    let pt = HiStatePrefixCache::RADIX_PAGE_TOKENS;
    let tmp = std::env::temp_dir().join(format!(
        "mist_prefix_cache_64k_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache = HiStatePrefixCache::with_max_ram_bytes(Some(tmp.clone()), 0);
    let params = tiny_test_params();
    let total_prompt = 85_428usize;
    let tokens: Vec<u32> = (0..total_prompt as u32)
        .map(|i| i.wrapping_mul(31) ^ 7)
        .collect();

    let mut state = ModelState::new(&params, 1, 1, 64, false).unwrap();

    // Seed radix cache up to 61 * 1,024 = 62,464 (odd page count just under 64K).
    let base_pos = 61 * pt;
    populate_test_state_to(&mut state, base_pos);
    let mut prev_key = cache
        .save_radix_chunk_range(&tokens[..base_pos], 0, &[0u8; 32], &state, true)
        .unwrap();

    // Chunk 1: 62,464 -> 70,656 (+8K). Crosses 65,536 (64K) boundary even though 70,656 % 16K != 0.
    let pos1 = base_pos + 8 * pt; // 70,656
    populate_test_state_to(&mut state, pos1);
    prev_key = cache
        .save_radix_chunk_range(&tokens[..pos1], base_pos, &prev_key, &state, false)
        .unwrap();

    let mut restored1 = ModelState::new(&params, 1, 1, 64, false).unwrap();
    let skipped1 = cache.try_restore_longest(&tokens, &mut restored1).unwrap();
    assert_eq!(
        skipped1, pos1,
        "crossing 64K must emit a GDP checkpoint even when end_tok is not a multiple of 16K"
    );

    // Chunk 2: 70,656 -> 78,848 (+8K). Same 16K bucket, force_gdp=false -> KV written, no GDP.
    let pos2 = pos1 + 8 * pt; // 78,848
    populate_test_state_to(&mut state, pos2);
    prev_key = cache
        .save_radix_chunk_range(&tokens[..pos2], pos1, &prev_key, &state, false)
        .unwrap();

    let mut restored2 = ModelState::new(&params, 1, 1, 64, false).unwrap();
    let skipped2 = cache.try_restore_longest(&tokens, &mut restored2).unwrap();
    assert_eq!(skipped2, pos1);

    // Chunk 3: 78,848 -> 84,992 (+6K, final radix boundary before 435-token tail), force_gdp=true.
    let pos3 = 83 * pt; // 84,992
    populate_test_state_to(&mut state, pos3);
    let key3 = cache
        .save_radix_chunk_range(&tokens[..pos3], pos2, &prev_key, &state, true)
        .unwrap();

    let mut restored3 = ModelState::new(&params, 1, 1, 64, false).unwrap();
    let skipped3 = cache.try_restore_longest(&tokens, &mut restored3).unwrap();
    assert_eq!(skipped3, pos3);
    assert_eq!(restored3.pos, pos3);

    // Mismatched state.pos (> end_tok) must not emit a corrupt GDP checkpoint.
    let pos4 = 84 * pt; // 86,016
    let tokens_long: Vec<u32> = (0..(pos4 + 500) as u32)
        .map(|i| i.wrapping_mul(31) ^ 7)
        .collect();
    populate_test_state_to(&mut state, pos4 + 100);
    let _key4 = cache
        .save_radix_chunk_range(&tokens_long[..pos4], pos3, &key3, &state, true)
        .unwrap();
    let mut restored4 = ModelState::new(&params, 1, 1, 64, false).unwrap();
    let skipped4 = cache
        .try_restore_longest(&tokens_long, &mut restored4)
        .unwrap();
    assert_eq!(
        skipped4, pos3,
        "GDP checkpoint must be skipped when state.pos != end_tok"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gdp_only_snapshot_and_truncate_roundtrips_frontier_rollback() {
    let params = tiny_test_params();
    let mut state = ModelState::new(&params, 1, 1, 64, false).unwrap();
    populate_test_state_to(&mut state, 16);
    state.gdp[0].q_head = 2;
    state.gdp[0].ssm[0] = 3.25;
    state.gdp[0].q_conv[0] = -1.5;

    let gdp_snap = state.snapshot_gdp_only().unwrap();
    let dsa_lens = state.dsa_lens();
    let mtp_len = state.mtp_dsa_len();
    assert_eq!(state.kv_spill_stats(), (false, 0, 0));

    // Mutate state as a decode probe would.
    populate_test_state_to(&mut state, 24);
    state.gdp[0].q_head = 0;
    state.gdp[0].ssm[0] = 999.0;
    state.gdp[0].q_conv[0] = 42.0;

    // Roll back to frontier checkpoint.
    state.restore_gdp_only(&gdp_snap);
    state.truncate_dsa(&dsa_lens);
    state.truncate_mtp_dsa(mtp_len);
    state.pos = 16;

    assert_eq!(state.pos, 16);
    assert_eq!(state.dsa_lens(), vec![16]);
    assert_eq!(state.mtp_dsa_len(), mtp_len);
    assert_eq!(state.gdp[0].q_head, 2);
    assert_eq!(state.gdp[0].ssm[0], 3.25);
    assert_eq!(state.gdp[0].q_conv[0], -1.5);
}

#[test]
fn histate_prefix_cache_isolates_different_model_fingerprints() {
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    let pt = HiStatePrefixCache::RADIX_PAGE_TOKENS;
    let tmp = std::env::temp_dir().join(format!(
        "mist_fp_isolation_test_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp);

    let params = tiny_test_params();
    let tokens: Vec<u32> = (10..(10 + pt + 32) as u32).collect();
    let fp_a = blake3_hash(b"model-a-checkpoint");
    let fp_b = blake3_hash(b"model-b-checkpoint");

    let mut cache_a =
        HiStatePrefixCache::with_model_fingerprint(Some(tmp.clone()), 64 * 1024 * 1024, fp_a);
    let cache_b =
        HiStatePrefixCache::with_model_fingerprint(Some(tmp.clone()), 64 * 1024 * 1024, fp_b);

    let mut state_a = ModelState::new(&params, 1, 1, 64, false).unwrap();
    populate_test_state_to(&mut state_a, pt);
    cache_a
        .save_radix_page(&tokens[..pt], cache_a.model_fingerprint(), &state_a)
        .unwrap();
    cache_a
        .save_prefix(&tokens[..pt + 16], &mut state_a)
        .unwrap();

    // Same model fingerprint restores cleanly from disk.
    let cache_a_cold = HiStatePrefixCache::with_model_fingerprint(Some(tmp.clone()), 0, fp_a);
    let mut restored_a = ModelState::new(&params, 1, 1, 64, false).unwrap();
    assert_eq!(
        cache_a_cold
            .try_restore_longest(&tokens, &mut restored_a)
            .unwrap(),
        pt
    );

    // Different model fingerprint sharing the same directory MUST NOT collide!
    let mut restored_b = ModelState::new(&params, 1, 1, 64, false).unwrap();
    assert_eq!(
        cache_b
            .try_restore_longest(&tokens, &mut restored_b)
            .unwrap(),
        0
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn histate_rejects_legacy_bf16_snapshots() {
    let prefix = [1u32, 2, 3];
    let dsa0 = DsaLayerState {
        len: 1,
        head_dim: 4,
        idx_head_dim: 2,
        k_cache: vec![1.0, 2.0, 3.0, 4.0],
        v_cache: vec![-1.0, -2.0, -3.0, -4.0],
        idx_k_cache: vec![0.1, 0.2],
        charged_bytes: 0,
    };
    let snap = StateSnapshot {
        pos: 1,
        gdp: vec![],
        dsa: vec![dsa0.clone()],
        mtp_dsa: dsa0,
        last_hidden_pre_norm: vec![0.5; 4],
    };
    let mut bytes = serialize_snapshot(&prefix, &snap);
    // Flip the kv_bf16 flag byte in the first DSA layer header (magic 8 + plen 8 + 3*4 + pos 8 + n_gdp 8 + n_dsa 8 + len 8 + hd 4 + id 4 = offset 68).
    bytes[68] = 1;
    assert!(deserialize_snapshot(&bytes, &prefix).is_err());
}
