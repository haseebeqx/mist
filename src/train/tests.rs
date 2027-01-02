//! Unit tests and end-to-end synthetic 2-block NemoChonk finite-difference gradchecks,
//! convergence/overfit verification, and PEFT export/load round-trip parity tests.

use super::*;
use crate::config::*;
use crate::lora::LoraBlockSlot;

#[test]
fn target_modules_presets_and_validation() {
    let all = TargetModules::parse("all-trunk", false).unwrap();
    assert_eq!(all, TargetModules::AllTrunk);
    assert!(all.includes_slot(LoraBlockSlot::GdpWq));
    assert!(all.includes_slot(LoraBlockSlot::DsaWo));
    assert!(all.includes_slot(LoraBlockSlot::DenseW1));
    assert!(all.includes_slot(LoraBlockSlot::MoeDownProj));
    assert!(all.includes_slot(LoraBlockSlot::MoeSharedW2));
    assert!(!all.includes_slot(LoraBlockSlot::MoeGate));
    assert!(!all.includes_lm_head());

    let attn = TargetModules::parse("attn-only", true).unwrap();
    assert!(attn.includes_slot(LoraBlockSlot::GdpWq));
    assert!(attn.includes_slot(LoraBlockSlot::DsaWq));
    assert!(!attn.includes_slot(LoraBlockSlot::MoeDownProj));
    assert!(attn.includes_lm_head());

    let custom = TargetModules::parse("q_proj,down_proj,lm_head", false).unwrap();
    assert!(custom.includes_slot(LoraBlockSlot::GdpWq));
    assert!(custom.includes_slot(LoraBlockSlot::DsaWq));
    assert!(custom.includes_slot(LoraBlockSlot::MoeDownProj));
    assert!(!custom.includes_slot(LoraBlockSlot::MoeUpProj));
    assert!(custom.includes_lm_head());

    // Frozen MoE gate & unknown module must fail cleanly
    assert!(TargetModules::parse("gate", false).is_err());
    assert!(TargetModules::parse("nonexistent_proj", false).is_err());
}

#[test]
fn lr_schedule_warmup_and_cosine() {
    let sched = LrSchedule {
        peak_lr: 2e-4,
        min_lr: 2e-5,
        warmup_steps: 10,
        total_steps: 110,
    };
    // Warmup ramps strictly in (0, peak_lr) over steps 0..10 and hits peak_lr at step 10.
    assert!((sched.lr_at(0) - (2e-4 / 11.0)).abs() < 1e-7);
    assert!((sched.lr_at(9) - (2e-4 * 10.0 / 11.0)).abs() < 1e-7);
    assert!((sched.lr_at(10) - 2e-4).abs() < 1e-7);
    // Midpoint of 100 decay steps is step 60 (progress = 50/100 = 0.5).
    let mid = sched.lr_at(60);
    assert!((mid - 1.1e-4).abs() < 1e-6, "midpoint lr={mid}");
    // Final step 109 has progress = 99/100 < 1.0 (approaches min_lr without hitting dead 0).
    let last = sched.lr_at(109);
    assert!(last > 2e-5 && last < 2.1e-5, "final lr={last}");
    // Past total_steps clamps cleanly to min_lr.
    assert!((sched.lr_at(110) - 2e-5).abs() < 1e-7);
}

#[test]
fn lr_schedule_edge_cases_single_and_short_runs() {
    // Single-step schedule with min_lr = 0.0 MUST run at peak_lr, never 0.0!
    assert_eq!(LrSchedule::warmup_steps_for(1, 0.05), 0);
    let one = LrSchedule {
        peak_lr: 2e-4,
        min_lr: 0.0,
        warmup_steps: LrSchedule::warmup_steps_for(1, 0.05),
        total_steps: 1,
    };
    assert!(
        (one.lr_at(0) - 2e-4).abs() < 1e-7,
        "1-step lr={}",
        one.lr_at(0)
    );

    // 2-step schedule without warmup: step 0 = peak_lr, step 1 = 0.5 * peak_lr > 0.
    let two_no_wu = LrSchedule {
        peak_lr: 2e-4,
        min_lr: 0.0,
        warmup_steps: LrSchedule::warmup_steps_for(2, 0.0),
        total_steps: 2,
    };
    assert_eq!(two_no_wu.warmup_steps, 0);
    assert!((two_no_wu.lr_at(0) - 2e-4).abs() < 1e-7);
    assert!((two_no_wu.lr_at(1) - 1e-4).abs() < 1e-7);

    // 2-step schedule with warmup_ratio = 0.1: 1 warmup step (0.5 * peak), then peak.
    assert_eq!(LrSchedule::warmup_steps_for(2, 0.1), 1);
    let two_wu = LrSchedule {
        peak_lr: 2e-4,
        min_lr: 0.0,
        warmup_steps: 1,
        total_steps: 2,
    };
    assert!((two_wu.lr_at(0) - 1e-4).abs() < 1e-7);
    assert!((two_wu.lr_at(1) - 2e-4).abs() < 1e-7);

    // 6-step schedule with min_lr = 0.0: every single step is strictly positive!
    let wu6 = LrSchedule::warmup_steps_for(6, 0.1);
    assert_eq!(wu6, 1);
    let six = LrSchedule {
        peak_lr: 5e-4,
        min_lr: 0.0,
        warmup_steps: wu6,
        total_steps: 6,
    };
    assert!((six.lr_at(0) - 2.5e-4).abs() < 1e-7);
    assert!((six.lr_at(1) - 5e-4).abs() < 1e-7);
    for s in 0..6 {
        assert!(six.lr_at(s) > 0.0, "step {s} had zero lr!");
    }
    for s in 1..5 {
        assert!(six.lr_at(s) > six.lr_at(s + 1));
    }
}

#[test]
fn planned_steps_clamps_max_steps_and_matches_batch_counts() {
    let examples: Vec<TokenizedExample> = (0..7)
        .map(|i| {
            let len = 4 + (i % 3) * 2;
            let mut targets = vec![IGNORE_INDEX; len];
            targets[len - 2] = 10 + i as i32;
            TokenizedExample {
                input_ids: vec![1; len],
                targets,
            }
        })
        .collect();

    for pack in [false, true] {
        for seed in [1u64, 42, 999] {
            let built = build_epoch_batches(&examples, 12, pack, Some(seed)).len();
            let counted = count_epoch_batches(&examples, 12, pack, Some(seed));
            assert_eq!(built, counted, "pack={pack} seed={seed}");
        }
    }

    // 1 packed batch/epoch × 1 epoch = 1 total step; max_steps=5 MUST clamp to 1!
    let tiny = vec![TokenizedExample {
        input_ids: vec![1, 10, 11, 2],
        targets: vec![IGNORE_INDEX, 11, 2, IGNORE_INDEX],
    }];
    let (planned, total) = compute_planned_steps(&tiny, 256, true, 42, 1, 1, Some(5));
    assert_eq!(total, 1);
    assert_eq!(planned, 1);

    // max_steps below total_epoch_steps caps cleanly.
    let (planned2, total2) = compute_planned_steps(&tiny, 256, true, 42, 4, 1, Some(2));
    assert_eq!(total2, 4);
    assert_eq!(planned2, 2);
}

#[test]
fn validate_train_config_rejects_invalid_arguments() {
    let tmp_dir = std::env::temp_dir().join(format!("mist_train_cfg_val_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let ds = tmp_dir.join("train.jsonl");
    std::fs::write(&ds, "{\"text\": \"hello\"}\n").unwrap();

    let base_cfg = || TrainConfig {
        model_dir: None,
        headroom_bytes: None,
        dataset_path: ds.clone(),
        eval_dataset_path: None,
        output_dir: tmp_dir.join("out"),
        resume_from: None,
        init_from: None,
        rank: 8,
        alpha: 16.0,
        use_rslora: true,
        target_modules: TargetModules::AllTrunk,
        seq_len: 128,
        pack: true,
        train_on_inputs: false,
        act_dtype: ActivationDtype::F32,
        epochs: 1,
        max_steps: None,
        grad_accum_steps: 1,
        lr: 2e-4,
        min_lr: 0.0,
        warmup_ratio: 0.05,
        weight_decay: 0.01,
        max_grad_norm: 1.0,
        save_steps: 0,
        save_best: false,
        eval_steps: 0,
        log_steps: 1,
        profile: false,
        seed: 42,
    };

    assert!(validate_train_config(&base_cfg()).is_ok());

    let mut c = base_cfg();
    c.max_steps = Some(0);
    assert!(validate_train_config(&c).is_err());

    for bad_alpha in [0.0, -4.0, f32::NAN, f32::INFINITY] {
        let mut c = base_cfg();
        c.alpha = bad_alpha;
        assert!(validate_train_config(&c).is_err());
    }

    let mut c = base_cfg();
    c.min_lr = 3e-4; // > lr
    assert!(validate_train_config(&c).is_err());

    let mut c = base_cfg();
    c.min_lr = -1e-5;
    assert!(validate_train_config(&c).is_err());

    for bad_wu in [-0.01, 0.51, f32::NAN] {
        let mut c = base_cfg();
        c.warmup_ratio = bad_wu;
        assert!(validate_train_config(&c).is_err());
    }

    let mut c = base_cfg();
    c.weight_decay = -0.01;
    assert!(validate_train_config(&c).is_err());

    let mut c = base_cfg();
    c.max_grad_norm = -1.0;
    assert!(validate_train_config(&c).is_err());

    let mut c = base_cfg();
    c.dataset_path = tmp_dir.join("nonexistent.jsonl");
    assert!(validate_train_config(&c).is_err());

    let mut c = base_cfg();
    c.eval_dataset_path = Some(tmp_dir.join("nonexistent_eval.jsonl"));
    assert!(validate_train_config(&c).is_err());

    let mut c = base_cfg();
    c.resume_from = Some(tmp_dir.join("nonexistent_ckpt"));
    assert!(validate_train_config(&c).is_err());

    let mut c = base_cfg();
    c.init_from = Some(tmp_dir.join("nonexistent_init"));
    assert!(validate_train_config(&c).is_err());

    let mut c = base_cfg();
    c.save_best = true;
    assert!(
        validate_train_config(&c).is_err(),
        "--save-best without --eval-dataset must fail"
    );

    let mut c = base_cfg();
    c.resume_from = Some(tmp_dir.clone());
    c.init_from = Some(tmp_dir.clone());
    assert!(
        validate_train_config(&c).is_err(),
        "--resume-from and --init-from together must fail"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn dataset_formats_truncation_and_dropped_stats() {
    let tok = crate::tokenizer::TekkenTokenizer::for_unit_test();
    let tmp_dir = std::env::temp_dir().join(format!("mist_train_ds_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let ds_path = tmp_dir.join("mixed.jsonl");
    // 1. chat messages (short, kept)
    // 2. prompt+completion (long prompt truncated so completion is dropped!)
    // 3. instruction+input+output (kept, partially truncated)
    // 4. text (kept)
    // 5. chat messages with no assistant turn (skipped empty, NOT truncated)
    let content = [
        r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}]}"#,
        r#"{"prompt":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","completion":"yes"}"#,
        r#"{"instruction":"sum","input":"1+1","output":"0123456789abcdef"}"#,
        r#"{"text":"hello world"}"#,
        r#"{"messages":[{"role":"user","content":"no reply"}]}"#,
    ]
    .join("\n");
    std::fs::write(&ds_path, content).unwrap();

    let (examples, stats) = load_jsonl_dataset(&ds_path, &tok, 20, false).unwrap();
    assert_eq!(examples.len(), 3);
    assert_eq!(stats.num_examples, 3);
    assert_eq!(stats.num_dropped_truncated, 1);
    assert_eq!(stats.num_truncated, 2); // 1 kept truncated + 1 dropped truncated
    assert_eq!(stats.num_skipped_empty, 1);
    assert!(stats.trainable_tokens > 0 && stats.trainable_tokens < stats.total_tokens);

    // With train_on_inputs=true, the long-prompt record retains trainable prompt tokens!
    let (examples_all, stats_all) = load_jsonl_dataset(&ds_path, &tok, 20, true).unwrap();
    assert_eq!(examples_all.len(), 5);
    assert_eq!(stats_all.num_dropped_truncated, 0);
    assert_eq!(stats_all.num_skipped_empty, 0);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn sequence_packing_preserves_doc_boundaries_and_ignore_index() {
    let ex1 = TokenizedExample {
        input_ids: vec![1, 10, 11, 2],
        targets: vec![IGNORE_INDEX, 11, 2, IGNORE_INDEX],
    };
    let ex2 = TokenizedExample {
        input_ids: vec![1, 20, 21, 22, 2],
        targets: vec![IGNORE_INDEX, IGNORE_INDEX, 22, 2, IGNORE_INDEX],
    };
    let ex3 = TokenizedExample {
        input_ids: vec![1, 30, 31, 2],
        targets: vec![IGNORE_INDEX, 31, 2, IGNORE_INDEX],
    };
    let batches = build_epoch_batches(&[ex1, ex2, ex3], 10, true, None);
    // ex1 (4) + ex2 (5) = 9 <= 10 fit together; ex3 (4) starts batch 2.
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].input_ids.len(), 9);
    assert_eq!(batches[0].num_docs, 2);
    assert_eq!(batches[0].doc_ids, vec![0, 0, 0, 0, 1, 1, 1, 1, 1]);
    // Boundary token at index 3 (end of doc 0) MUST remain IGNORE_INDEX!
    assert_eq!(batches[0].targets[3], IGNORE_INDEX);
    assert_eq!(batches[0].targets[8], IGNORE_INDEX);
    assert_eq!(batches[0].valid_tokens, 4);
    assert_eq!(batches[1].doc_ids, vec![0, 0, 0, 0]);
}

#[cfg(target_os = "macos")]
mod gpu_tests {
    use std::sync::Arc;

    use half::bf16;
    use rand::Rng;
    use rand_chacha::rand_core::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::*;
    use crate::lora::LoraAdapter;
    use crate::metal::{self, MtlBuf};
    use crate::model::{
        BlockWeights, DenseFfnWeights, DsaWeights, FfnWeights, GdpWeights, MixerWeights,
        MoeWeights, NemoChonkModel, WideConnection,
    };
    use crate::weights::{
        Bf16Matrix, EmbeddingTable, ExpertBlob, ExpertStore, ExpertStoreStats, ExpertWeights,
    };

    struct InMemExpertStore {
        blobs: Vec<Vec<Arc<ExpertBlob>>>,
        lat: usize,
        eh: usize,
    }

    impl ExpertStore for InMemExpertStore {
        fn get_expert(&self, moe_idx: usize, expert_id: usize) -> Result<ExpertWeights<'_>> {
            Ok(ExpertWeights::from_blob_for_test(
                Arc::clone(&self.blobs[moe_idx][expert_id]),
                self.lat,
                self.eh,
            ))
        }
        fn is_cached(&self, _moe_idx: usize, _expert_id: usize) -> bool {
            true
        }
        fn stats(&self) -> ExpertStoreStats {
            ExpertStoreStats::default()
        }
        fn reset_stats(&self) {}
        fn total_expert_bytes(&self) -> u64 {
            0
        }
    }

    fn rand_bf16_mat(
        rows: usize,
        cols: usize,
        scale: f32,
        rng: &mut ChaCha8Rng,
    ) -> Bf16Matrix<'static> {
        let mut bytes = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows * cols {
            let v = bf16::from_f32(rng.gen_range(-scale..scale));
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Bf16Matrix::from_owned(bytes, rows, cols, true).unwrap()
    }

    fn rand_f32_mtl(len: usize, lo: f32, hi: f32, rng: &mut ChaCha8Rng) -> MtlBuf {
        let v: Vec<f32> = (0..len).map(|_| rng.gen_range(lo..hi)).collect();
        MtlBuf::from_f32(&v).unwrap()
    }

    fn build_synthetic_two_block_model(
        rng: &mut ChaCha8Rng,
    ) -> (NemoChonkModel<'static, InMemExpertStore>, Vec<BlockSpec>) {
        // 2-block NemoChonk exercising EVERY training kernel simultaneously:
        //   Block 0: "ME" -> GDP (H=1, d=128, v=64, r=3) + Shortcut MXFP4 MoE (4 experts, topk=2, lat=64, eh=128)
        //   Block 1: "*-" -> DSA (nh=2, hd=256) + Dense FFN (hidden=192)
        let json = serde_json::json!({
            "dim": 128,
            "n_layers": 4,
            "head_dim": 256,
            "hidden_dim": 192,
            "n_heads": 2,
            "n_kv_heads": 1,
            "norm_eps": 1e-5,
            "vocab_size": 64,
            "tied_embeddings": false,
            "max_position_embeddings": 2048,
            "nope": "nope",
            "dsa": { "topk": 2048, "n_heads": 1, "head_dim": 64, "rope_head_dim": 0, "norm_eps": 1e-6 },
            "moe": {
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "routed_scale": 1.5,
                "expert_hidden_dim": 128,
                "num_shared_experts": 1,
                "expert_latent_dim": 64,
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4",
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "score"
            },
            "hybrid_layer_pattern": "ME*-",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": 1,
                "n_v_heads": 1,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": { "activation": "softplus", "lower_bound": -20.0 },
                "num_householder": 3
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": false,
                    "retention": { "max_forget": 0.1 }
                }
            },
            "converted": { "PackMxfp4RoutedExperts": true }
        });
        let params: MistralParams = serde_json::from_value(json).unwrap();
        params.validate().unwrap();
        let blocks_spec = params.parse_blocks().unwrap();
        assert_eq!(blocks_spec.len(), 2);

        let dim = params.dim;
        let h = params.gdp.n_qk_heads;
        let d = params.gdp.qk_head_dim;
        let v = params.gdp.v_head_dim;
        let r = params.gdp.num_householder;
        let gdp_fused = h * d + h * r * d + h * r * v + h * r + h + h * v;
        let nh = params.n_heads;
        let hd = params.head_dim;
        let lat = params.moe.expert_latent_dim;
        let eh = params.moe.expert_hidden_dim;
        let ne = params.moe.num_experts;

        let mut emb_bytes = Vec::with_capacity(params.vocab_size * dim * 2);
        for _ in 0..params.vocab_size * dim {
            emb_bytes.extend_from_slice(&bf16::from_f32(rng.gen_range(-0.3f32..0.3)).to_le_bytes());
        }
        let tok_embeddings =
            EmbeddingTable::from_raw_bf16_for_test(emb_bytes, params.vocab_size, dim);

        let make_conn = |rng: &mut ChaCha8Rng| WideConnection {
            read: vec![
                rng.gen_range(0.2..0.6),
                rng.gen_range(0.2..0.6),
                rng.gen_range(0.2..0.6),
            ],
            write: vec![
                rng.gen_range(0.2..0.6),
                rng.gen_range(0.2..0.6),
                rng.gen_range(0.2..0.6),
            ],
            retain: vec![
                rng.gen_range(0.9..1.0),
                rng.gen_range(0.9..1.0),
                rng.gen_range(0.9..1.0),
            ],
        };

        // Block 0: GDP + Shortcut MoE
        let block0 = BlockWeights {
            attn_conn: make_conn(rng),
            m_attn_norm: Some(rand_f32_mtl(dim, 0.8, 1.2, rng)),
            mixer: MixerWeights::Gdp {
                gdp_idx: 0,
                w: GdpWeights {
                    w_fused: rand_bf16_mat(gdp_fused, dim, 0.15, rng),
                    wo: rand_bf16_mat(dim, h * v, 0.15, rng),
                    m_q_conv_t: Some(rand_f32_mtl(4 * h * d, -0.3, 0.3, rng)),
                    m_k_conv_t: Some(rand_f32_mtl(4 * h * r * d, -0.3, 0.3, rng)),
                    m_v_conv_t: Some(rand_f32_mtl(4 * h * r * v, -0.3, 0.3, rng)),
                    m_neg_exp_a: Some(rand_f32_mtl(h, -0.7, -0.2, rng)),
                    m_dt_bias: Some(rand_f32_mtl(h, -0.3, 0.3, rng)),
                    m_o_norm: Some(rand_f32_mtl(h * v, 0.8, 1.2, rng)),
                },
            },
            ffn: FfnWeights::Moe {
                conn: make_conn(rng),
                m_norm: Some(rand_f32_mtl(dim, 0.8, 1.2, rng)),
                w: MoeWeights {
                    moe_idx: 0,
                    shortcut_read: vec![0.4, 0.3, 0.3],
                    m_shortcut_pre_norm: Some(rand_f32_mtl(dim, 0.8, 1.2, rng)),
                    gate: rand_bf16_mat(ne, dim, 0.2, rng),
                    router_biases: vec![0.0; ne],
                    m_router_biases: Some(MtlBuf::from_f32(&vec![0.0; ne]).unwrap()),
                    down_proj: rand_bf16_mat(lat, dim, 0.15, rng),
                    m_routed_norm: Some(rand_f32_mtl(lat, 0.8, 1.2, rng)),
                    up_proj: rand_bf16_mat(dim, lat, 0.15, rng),
                    shared_w1: rand_bf16_mat(eh, dim, 0.15, rng),
                    shared_w2: rand_bf16_mat(dim, eh, 0.15, rng),
                },
            },
        };

        // Block 1: DSA + Dense FFN
        let block1 = BlockWeights {
            attn_conn: make_conn(rng),
            m_attn_norm: Some(rand_f32_mtl(dim, 0.8, 1.2, rng)),
            mixer: MixerWeights::Dsa {
                dsa_idx: 0,
                w: DsaWeights {
                    wq: rand_bf16_mat(nh * hd, dim, 0.15, rng),
                    wk: rand_bf16_mat(hd, dim, 0.15, rng),
                    wv: rand_bf16_mat(hd, dim, 0.15, rng),
                    wo: rand_bf16_mat(dim, nh * hd, 0.15, rng),
                    idx_wq_b: rand_bf16_mat(64, dim, 0.05, rng),
                    idx_wk: rand_bf16_mat(64, dim, 0.05, rng),
                    idx_weights_proj: rand_bf16_mat(1, dim, 0.05, rng),
                    m_idx_q_norm_w: None,
                    m_idx_q_norm_b: None,
                    m_idx_k_norm_w: None,
                    m_idx_k_norm_b: None,
                },
            },
            ffn: FfnWeights::Dense {
                conn: make_conn(rng),
                m_norm: Some(rand_f32_mtl(dim, 0.8, 1.2, rng)),
                w: DenseFfnWeights {
                    w1: rand_bf16_mat(params.hidden_dim, dim, 0.15, rng),
                    w2: rand_bf16_mat(dim, params.hidden_dim, 0.15, rng),
                },
            },
        };

        // 4 synthetic MXFP4 experts for MoE layer 0 (small scales ~2^-4 so activations stay well-scaled)
        let mut layer0_blobs = Vec::with_capacity(ne);
        for _ in 0..ne {
            let w1_w: Vec<u8> = (0..eh * (lat / 2)).map(|_| rng.gen::<u8>()).collect();
            let w1_s: Vec<u8> = (0..eh * (lat / 32))
                .map(|_| rng.gen_range(121u8..125))
                .collect();
            let w2_w: Vec<u8> = (0..lat * (eh / 2)).map(|_| rng.gen::<u8>()).collect();
            let w2_s: Vec<u8> = (0..lat * (eh / 32))
                .map(|_| rng.gen_range(121u8..125))
                .collect();
            layer0_blobs
                .push(ExpertBlob::from_raw_mxfp4_for_test(&w1_w, &w1_s, &w2_w, &w2_s).unwrap());
        }
        let expert_store = InMemExpertStore {
            blobs: vec![layer0_blobs],
            lat,
            eh,
        };

        let out_norm_v: Vec<f32> = (0..dim).map(|_| rng.gen_range(0.8..1.2)).collect();
        let model = NemoChonkModel {
            params,
            blocks_spec: blocks_spec.clone(),
            n_gdp: 1,
            n_dsa: 1,
            n_moe: 1,
            mtp_pre_norm: false,
            prof_verify: false,
            prof_prefill: false,
            tok_embeddings,
            blocks: vec![block0, block1],
            readout_read: vec![0.4, 0.3, 0.3],
            output_norm: out_norm_v.clone(),
            m_output_norm: Some(MtlBuf::from_f32(&out_norm_v).unwrap()),
            output: rand_bf16_mat(64, dim, 0.15, rng),
            mtp: None,
            expert_store,
        };
        (model, blocks_spec)
    }

    #[test]
    fn synthetic_two_block_nemochonk_end_to_end_gradcheck_overfit_and_peft_roundtrip() {
        let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
        if !metal::init_metal() || !metal::init_train_kernels() {
            eprintln!("skipping Metal training GPU test (no Metal device in sandbox)");
            return;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(1337);
        let (model, blocks_spec) = build_synthetic_two_block_model(&mut rng);
        let targets_sel = TargetModules::parse("all-trunk", true).unwrap();

        let mut lora =
            TrainableLora::new(&model.params, &blocks_spec, &targets_sel, 4, 8.0, true, 777)
                .unwrap();
        assert_eq!(
            lora.num_modules(),
            18,
            "expected 7 GDP + 4 MoE + 4 DSA + 2 Dense + 1 LM head"
        );

        // Perturb B^T away from zero so BOTH dA and dBT are non-trivial across all 18 slots!
        for l in lora.all_linears_mut() {
            for v in l.bt.as_f32_mut() {
                *v = rng.gen_range(-0.15f32..0.15);
            }
        }

        // Packed 2-document sequence with IGNORE_INDEX boundaries!
        let tokens: Vec<u32> = vec![1, 5, 12, 23, 34, 2, 1, 7, 19, 41, 55, 2];
        let doc_ids: Vec<u32> = vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
        let targets: Vec<i32> = vec![-100, 12, 23, 34, 2, -100, -100, -100, 41, 55, 2, -100];

        // 1. Run exact forward + backward once to capture all 18 analytical gradients!
        let ckpt = forward_train(&model, &lora, &tokens, &doc_ids, ActivationDtype::F32).unwrap();
        let loss_res = backward_train(&model, &lora, &ckpt, &targets).unwrap();
        assert!(loss_res.mean_loss.is_finite() && loss_res.mean_loss > 0.0);
        assert_eq!(loss_res.valid_tokens, 7);

        let saved_grads: Vec<(Vec<f32>, Vec<f32>)> = lora
            .all_linears()
            .iter()
            .map(|l| (l.da.as_f32().to_vec(), l.dbt.as_f32().to_vec()))
            .collect();

        // 2. Central finite-difference check on BOTH A and B^T for EVERY ONE of the 18 LoRA modules!
        let fd_eps = 1e-3f32;
        let eval_loss_only = |lora_ref: &TrainableLora| -> f64 {
            let c =
                forward_train(&model, lora_ref, &tokens, &doc_ids, ActivationDtype::F32).unwrap();
            let (res, _) =
                backward::compute_cut_cross_entropy(&model, lora_ref, &c, &targets, false).unwrap();
            res.mean_loss
        };

        for (m_idx, (ga, gbt)) in saved_grads.iter().enumerate() {
            // Pick largest-magnitude gradient entry in A and B^T for crisp signal-to-noise in F32 FD!
            let (ia, &ana_a) = ga
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();
            let (ib, &ana_b) = gbt
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap();

            // Check A[ia]
            let orig_a = lora.all_linears()[m_idx].a.as_f32()[ia];
            lora.all_linears_mut()[m_idx].a.as_f32_mut()[ia] = orig_a + fd_eps;
            let lp = eval_loss_only(&lora);
            lora.all_linears_mut()[m_idx].a.as_f32_mut()[ia] = orig_a - fd_eps;
            let lm = eval_loss_only(&lora);
            lora.all_linears_mut()[m_idx].a.as_f32_mut()[ia] = orig_a;
            let num_a = (lp - lm) / (2.0 * fd_eps as f64);
            let rel_a = ((ana_a as f64) - num_a).abs() / num_a.abs().max(1e-3);
            assert!(
                rel_a < 2e-2,
                "module {m_idx} A[{ia}] FD mismatch: ana={ana_a:.6e}, num={num_a:.6e}, rel={rel_a:.3e}"
            );

            // Check BT[ib]
            let orig_b = lora.all_linears()[m_idx].bt.as_f32()[ib];
            lora.all_linears_mut()[m_idx].bt.as_f32_mut()[ib] = orig_b + fd_eps;
            let lp = eval_loss_only(&lora);
            lora.all_linears_mut()[m_idx].bt.as_f32_mut()[ib] = orig_b - fd_eps;
            let lm = eval_loss_only(&lora);
            lora.all_linears_mut()[m_idx].bt.as_f32_mut()[ib] = orig_b;
            let num_b = (lp - lm) / (2.0 * fd_eps as f64);
            let rel_b = ((ana_b as f64) - num_b).abs() / num_b.abs().max(1e-3);
            assert!(
                rel_b < 2e-2,
                "module {m_idx} BT[{ib}] FD mismatch: ana={ana_b:.6e}, num={num_b:.6e}, rel={rel_b:.3e}"
            );
        }

        // 3. Convergence / Overfit check with fused GPU AdamW (from standard zero-B init!)
        let mut train_lora =
            TrainableLora::new(&model.params, &blocks_spec, &targets_sel, 4, 8.0, true, 999)
                .unwrap();
        let adamw_cfg = AdamWConfig::default();
        let mut first_loss = 0.0;
        let mut last_loss = 0.0;
        for step in 0..35 {
            let c = forward_train(
                &model,
                &train_lora,
                &tokens,
                &doc_ids,
                ActivationDtype::Bf16,
            )
            .unwrap();
            let lr_res = backward_train(&model, &train_lora, &c, &targets).unwrap();
            if step == 0 {
                first_loss = lr_res.mean_loss;
            }
            last_loss = lr_res.mean_loss;
            let gnorm = adamw_step(&mut train_lora, &adamw_cfg, 5e-3, step, 1).unwrap();
            assert!(gnorm.is_finite(), "non-finite grad norm at step {step}");
        }
        assert!(
            last_loss < first_loss * 0.25,
            "expected strong overfit drop: first_loss={first_loss:.4} -> last_loss={last_loss:.4}"
        );

        // 4. PEFT export -> production `LoraAdapter::load` round-trip + resume parity!
        let tmp_dir = std::env::temp_dir().join(format!("mist_train_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        save_peft_adapter(&tmp_dir, "synthetic/nemochonk-2blk", &train_lora).unwrap();
        let meta = TrainerResumeMeta {
            step: 35,
            epoch: 2,
            sample_cursor: 7,
            total_tokens_seen: 420,
            best_eval_loss: Some(last_loss),
            rank: Some(4),
            alpha: Some(8.0),
            use_rslora: Some(true),
            train_lm_head: Some(true),
            target_modules: Some(targets_sel.canonical_slot_names()),
            seq_len: Some(12),
            pack: Some(true),
            train_on_inputs: Some(false),
            seed: Some(999),
            grad_accum_steps: Some(1),
            lr: Some(5e-3),
            min_lr: Some(0.0),
            warmup_ratio: Some(0.05),
            planned_steps: Some(50),
            dataset_blake3: None,
        };
        save_trainer_state(&tmp_dir, &train_lora, &meta).unwrap();

        let loaded = LoraAdapter::load(
            "trained".to_string(),
            &tmp_dir,
            1.0,
            &model.params,
            &blocks_spec,
        )
        .unwrap();
        assert_eq!(loaded.info.num_modules, 18);
        assert_eq!(loaded.max_rank, 4);
        assert!(loaded.has_lm_head());
        for (bi, blk) in train_lora.blocks.iter().enumerate() {
            for (slot, tlin) in blk.iter_slots() {
                let llin = loaded
                    .block_slot(bi, slot)
                    .unwrap_or_else(|| panic!("missing slot ({bi}, {slot:?}) in loaded PEFT"));
                assert!((llin.scale - tlin.scale).abs() < 1e-6);
                assert_eq!(llin.a.as_f32(), tlin.a.as_f32());
                assert_eq!(llin.bt.as_f32(), tlin.bt.as_f32());
            }
        }
        let lo = loaded.output.as_ref().unwrap();
        let to = train_lora.output.as_ref().unwrap();
        assert_eq!(lo.a.as_f32(), to.a.as_f32());
        assert_eq!(lo.bt.as_f32(), to.bt.as_f32());

        // Verify exact resume restoration of weights + AdamW moments + metadata
        let mut resumed_lora = TrainableLora::new(
            &model.params,
            &blocks_spec,
            &targets_sel,
            4,
            8.0,
            true,
            12345,
        )
        .unwrap();
        let loaded_meta = load_resume_checkpoint(&tmp_dir, &mut resumed_lora).unwrap();
        assert_eq!(loaded_meta.step, 35);
        assert_eq!(loaded_meta.epoch, 2);
        assert_eq!(loaded_meta.sample_cursor, 7);
        assert_eq!(loaded_meta.total_tokens_seen, 420);
        for (orig, res) in train_lora
            .all_linears()
            .iter()
            .zip(resumed_lora.all_linears().iter())
        {
            assert_eq!(orig.a.as_f32(), res.a.as_f32());
            assert_eq!(orig.bt.as_f32(), res.bt.as_f32());
            assert_eq!(orig.ma.as_f32(), res.ma.as_f32());
            assert_eq!(orig.va.as_f32(), res.va.as_f32());
            assert_eq!(orig.mbt.as_f32(), res.mbt.as_f32());
            assert_eq!(orig.vbt.as_f32(), res.vbt.as_f32());
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn resume_validation_rejects_mismatched_lm_head_optim_and_config() {
        let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
        if !metal::init_metal() || !metal::init_train_kernels() {
            return;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(4242);
        let (model, blocks_spec) = build_synthetic_two_block_model(&mut rng);

        // Save a trunk-only checkpoint (NO lm_head).
        let trunk_only = TargetModules::parse("all-trunk", false).unwrap();
        let with_lm = TargetModules::parse("all-trunk", true).unwrap();
        let lora_trunk =
            TrainableLora::new(&model.params, &blocks_spec, &trunk_only, 4, 8.0, true, 11).unwrap();

        let tmp_dir =
            std::env::temp_dir().join(format!("mist_train_resume_val_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let ds_file = tmp_dir.join("dummy.jsonl");
        std::fs::create_dir_all(&tmp_dir).unwrap();
        std::fs::write(&ds_file, "{\"text\":\"hi\"}\n").unwrap();
        let ds_hash = dataset_file_fingerprint(&ds_file).unwrap();

        save_peft_adapter(&tmp_dir, "synthetic/nemochonk-2blk", &lora_trunk).unwrap();
        let meta = TrainerResumeMeta {
            step: 3,
            epoch: 0,
            sample_cursor: 3,
            total_tokens_seen: 120,
            best_eval_loss: None,
            rank: Some(4),
            alpha: Some(8.0),
            use_rslora: Some(true),
            train_lm_head: Some(false),
            target_modules: Some(trunk_only.canonical_slot_names()),
            seq_len: Some(128),
            pack: Some(true),
            train_on_inputs: Some(false),
            seed: Some(42),
            grad_accum_steps: Some(1),
            lr: Some(5e-4),
            min_lr: Some(0.0),
            warmup_ratio: Some(0.1),
            planned_steps: Some(6),
            dataset_blake3: Some(ds_hash),
        };
        save_trainer_state(&tmp_dir, &lora_trunk, &meta).unwrap();

        // Check `TrainableLora::estimate_bytes` matches actual allocated `total_bytes()`.
        assert_eq!(
            TrainableLora::estimate_bytes(&model.params, &blocks_spec, &trunk_only, 4),
            lora_trunk.total_bytes()
        );

        // 1. Resuming a trunk-only checkpoint with `--train-lm-head` MUST fail!
        let mut lora_with_lm =
            TrainableLora::new(&model.params, &blocks_spec, &with_lm, 4, 8.0, true, 12).unwrap();
        assert_eq!(
            TrainableLora::estimate_bytes(&model.params, &blocks_spec, &with_lm, 4),
            lora_with_lm.total_bytes()
        );
        assert!(
            load_resume_checkpoint(&tmp_dir, &mut lora_with_lm).is_err(),
            "expected resume to fail when checkpoint lacks lm_head"
        );

        // 2. Resuming with wrong alpha or rslora MUST fail!
        let mut lora_bad_alpha =
            TrainableLora::new(&model.params, &blocks_spec, &trunk_only, 4, 16.0, true, 13)
                .unwrap();
        assert!(load_resume_checkpoint(&tmp_dir, &mut lora_bad_alpha).is_err());

        let mut lora_bad_rslora =
            TrainableLora::new(&model.params, &blocks_spec, &trunk_only, 4, 8.0, false, 14)
                .unwrap();
        assert!(load_resume_checkpoint(&tmp_dir, &mut lora_bad_rslora).is_err());

        // 3. Resuming with fewer target modules (attn-only vs all-trunk checkpoint) MUST fail!
        let attn_only = TargetModules::parse("attn-only", false).unwrap();
        let mut lora_attn =
            TrainableLora::new(&model.params, &blocks_spec, &attn_only, 4, 8.0, true, 15).unwrap();
        assert!(
            load_resume_checkpoint(&tmp_dir, &mut lora_attn).is_err(),
            "expected resume to fail when checkpoint has extra non-selected modules"
        );

        // 4. Upfront config directory validator catches lr / grad_accum / lm_head / target_modules / dataset swap!
        let mk_cfg = || TrainConfig {
            model_dir: None,
            headroom_bytes: None,
            dataset_path: ds_file.clone(),
            eval_dataset_path: None,
            output_dir: tmp_dir.join("out"),
            resume_from: Some(tmp_dir.clone()),
            init_from: None,
            rank: 4,
            alpha: 8.0,
            use_rslora: true,
            target_modules: trunk_only.clone(),
            seq_len: 128,
            pack: true,
            train_on_inputs: false,
            act_dtype: ActivationDtype::F32,
            epochs: 2,
            max_steps: None,
            grad_accum_steps: 1,
            lr: 5e-4,
            min_lr: 0.0,
            warmup_ratio: 0.1,
            weight_decay: 0.01,
            max_grad_norm: 1.0,
            save_steps: 0,
            save_best: false,
            eval_steps: 0,
            log_steps: 1,
            profile: false,
            seed: 42,
        };
        assert!(validate_resume_checkpoint_dir(&tmp_dir, &mk_cfg()).is_ok());

        let mut bad = mk_cfg();
        bad.target_modules = with_lm.clone();
        assert!(validate_resume_checkpoint_dir(&tmp_dir, &bad).is_err());

        // Upfront target_modules mismatch (all-trunk checkpoint vs attn-only request)!
        let mut bad = mk_cfg();
        bad.target_modules = attn_only.clone();
        assert!(
            validate_resume_checkpoint_dir(&tmp_dir, &bad).is_err(),
            "expected upfront validation to catch all-trunk vs attn-only mismatch"
        );

        // Upfront dataset content swap detection!
        let other_ds = tmp_dir.join("different.jsonl");
        std::fs::write(&other_ds, "{\"text\":\"different\"}\n").unwrap();
        let mut bad = mk_cfg();
        bad.dataset_path = other_ds.clone();
        assert!(
            validate_resume_checkpoint_dir(&tmp_dir, &bad).is_err(),
            "expected upfront validation to catch swapped dataset file"
        );

        let mut bad = mk_cfg();
        bad.lr = 1e-4;
        assert!(validate_resume_checkpoint_dir(&tmp_dir, &bad).is_err());

        let mut bad = mk_cfg();
        bad.grad_accum_steps = 2;
        assert!(validate_resume_checkpoint_dir(&tmp_dir, &bad).is_err());

        // 5. Missing trainer_optim.safetensors MUST fail `--resume-from`,
        //    but `--init-from` succeeds with fresh zero AdamW moments & new LR/dataset!
        std::fs::remove_file(tmp_dir.join("trainer_optim.safetensors")).unwrap();
        let mut lora_ok =
            TrainableLora::new(&model.params, &blocks_spec, &trunk_only, 4, 8.0, true, 16).unwrap();
        assert!(load_resume_checkpoint(&tmp_dir, &mut lora_ok).is_err());

        let mut init_cfg = mk_cfg();
        init_cfg.resume_from = None;
        init_cfg.init_from = Some(tmp_dir.clone());
        init_cfg.lr = 1e-4;
        init_cfg.dataset_path = other_ds;
        assert!(validate_init_adapter_dir(&tmp_dir, &init_cfg).is_ok());
        load_init_adapter_weights(&tmp_dir, &mut lora_ok).unwrap();
        for (orig, loaded) in lora_trunk
            .all_linears()
            .into_iter()
            .zip(lora_ok.all_linears())
        {
            assert_eq!(orig.a.as_f32(), loaded.a.as_f32());
            assert_eq!(orig.bt.as_f32(), loaded.bt.as_f32());
            assert!(loaded.ma.as_f32().iter().all(|&v| v == 0.0));
            assert!(loaded.va.as_f32().iter().all(|&v| v == 0.0));
        }

        // 6. Runtime NaN/Inf gradient guard: adamw_step MUST reject non-finite grads without
        //    mutating any weights or AdamW moments!
        let snap_a: Vec<f32> = lora_ok.all_linears()[0].a.as_f32().to_vec();
        let snap_ma: Vec<f32> = lora_ok.all_linears()[0].ma.as_f32().to_vec();
        lora_ok.all_linears_mut()[0].da.as_f32_mut()[0] = f32::NAN;
        assert!(
            adamw_step(&mut lora_ok, &AdamWConfig::default(), 1e-3, 0, 1).is_err(),
            "expected adamw_step to abort on NaN gradient"
        );
        assert_eq!(lora_ok.all_linears()[0].a.as_f32(), snap_a.as_slice());
        assert_eq!(lora_ok.all_linears()[0].ma.as_f32(), snap_ma.as_slice());
        assert!(lora_ok.all_linears()[0]
            .da
            .as_f32()
            .iter()
            .all(|&v| v == 0.0));

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn token_weighted_grad_accum_matches_packed_multi_doc_batch() {
        let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
        if !metal::init_metal() || !metal::init_train_kernels() {
            return;
        }
        let mut rng = ChaCha8Rng::seed_from_u64(2027);
        let (model, blocks_spec) = build_synthetic_two_block_model(&mut rng);
        let targets_sel = TargetModules::parse("all-trunk", true).unwrap();

        let mut lora_packed =
            TrainableLora::new(&model.params, &blocks_spec, &targets_sel, 4, 8.0, true, 55)
                .unwrap();
        let mut lora_accum =
            TrainableLora::new(&model.params, &blocks_spec, &targets_sel, 4, 8.0, true, 55)
                .unwrap();
        for (lp, la) in lora_packed
            .all_linears_mut()
            .into_iter()
            .zip(lora_accum.all_linears_mut())
        {
            for (vp, va) in lp
                .bt
                .as_f32_mut()
                .iter_mut()
                .zip(la.bt.as_f32_mut().iter_mut())
            {
                let v = rng.gen_range(-0.1f32..0.1);
                *vp = v;
                *va = v;
            }
        }

        // Doc A has 2 valid tokens; Doc B has 6 valid tokens (3x imbalance!).
        let tok_a: Vec<u32> = vec![1, 5, 12, 23, 2];
        let tgt_a: Vec<i32> = vec![-100, -100, 23, 2, -100]; // 2 valid
        let doc_a: Vec<u32> = vec![0; tok_a.len()];

        let tok_b: Vec<u32> = vec![1, 7, 19, 41, 55, 14, 29, 2];
        let tgt_b: Vec<i32> = vec![-100, 19, 41, 55, 14, 29, 2, -100]; // 6 valid
        let doc_b: Vec<u32> = vec![0; tok_b.len()];

        let mut tok_ab = tok_a.clone();
        tok_ab.extend_from_slice(&tok_b);
        let mut tgt_ab = tgt_a.clone();
        tgt_ab.extend_from_slice(&tgt_b);
        let mut doc_ab = vec![0u32; tok_a.len()];
        doc_ab.extend(vec![1u32; tok_b.len()]);

        // Reference: single doc-isolated packed batch with all 8 valid tokens.
        let ckpt_ab =
            forward_train(&model, &lora_packed, &tok_ab, &doc_ab, ActivationDtype::F32).unwrap();
        let res_ab = backward_train(&model, &lora_packed, &ckpt_ab, &tgt_ab).unwrap();
        assert_eq!(res_ab.valid_tokens, 8);

        // Accumulated across 2 imbalanced microbatches with valid-token scale = 1 / 8.
        let scale = 1.0f32 / 8.0f32;
        let ckpt_a =
            forward_train(&model, &lora_accum, &tok_a, &doc_a, ActivationDtype::F32).unwrap();
        let res_a =
            backward_train_with_scale(&model, &lora_accum, &ckpt_a, &tgt_a, Some(scale)).unwrap();
        let ckpt_b =
            forward_train(&model, &lora_accum, &tok_b, &doc_b, ActivationDtype::F32).unwrap();
        let res_b =
            backward_train_with_scale(&model, &lora_accum, &ckpt_b, &tgt_b, Some(scale)).unwrap();

        let weighted_loss = (res_a.mean_loss * res_a.valid_tokens as f64
            + res_b.mean_loss * res_b.valid_tokens as f64)
            / (res_a.valid_tokens + res_b.valid_tokens) as f64;
        assert!(
            (weighted_loss - res_ab.mean_loss).abs() < 1e-5,
            "weighted loss {weighted_loss} != packed loss {}",
            res_ab.mean_loss
        );

        for (idx, (lp, la)) in lora_packed
            .all_linears()
            .into_iter()
            .zip(lora_accum.all_linears())
            .enumerate()
        {
            for (&gp, &ga) in lp.da.as_f32().iter().zip(la.da.as_f32().iter()) {
                let err = (gp - ga).abs();
                let tol = 1e-4 * gp.abs().max(1.0);
                assert!(
                    err < tol,
                    "module {idx} dA mismatch: packed={gp} accum={ga}"
                );
            }
            for (&gp, &ga) in lp.dbt.as_f32().iter().zip(la.dbt.as_f32().iter()) {
                let err = (gp - ga).abs();
                let tol = 1e-4 * gp.abs().max(1.0);
                assert!(
                    err < tol,
                    "module {idx} dBT mismatch: packed={gp} accum={ga}"
                );
            }
        }
    }
}
