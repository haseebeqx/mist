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
    assert!((sched.lr_at(0) - 2e-5).abs() < 1e-7);
    assert!((sched.lr_at(9) - 2e-4).abs() < 1e-7);
    let mid = sched.lr_at(59);
    assert!((mid - 1.1e-4).abs() < 1e-6, "midpoint lr={mid}");
    let end = sched.lr_at(109);
    assert!((end - 2e-5).abs() < 1e-7, "final lr={end}");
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
            let gnorm = adamw_step(&mut train_lora, &adamw_cfg, 5e-3, step, 1);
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
}
