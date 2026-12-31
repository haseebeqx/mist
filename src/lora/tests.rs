use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use half::{bf16, f16};

use crate::config::{
    BlockSpec, DsaConfig, GdpConfig, GdpDecayConfig, MistralParams, MoeConfig, ResidualConfig,
    RetentionConfig, WideResidualConfig,
};
use crate::state::{HiStatePrefixCache, ModelState};

use super::{
    load_lora_adapter_with_metal, LoraAdapter, LoraBlockSlot, LoraRegistry, LoraSpec,
    ModelResolution,
};

static TEST_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_test_dir(tag: &str) -> PathBuf {
    let seq = TEST_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "mist_lora_test_{}_{}_{}",
        tag,
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Compact synthetic NemoChonk params with 3 blocks:
/// - block 0: `M-` (GDP mixer at layer 0, Dense FFN at layer 1)
/// - block 1: `*E` (DSA mixer at layer 2, MoE FFN at layer 2)
/// - block 2: `ME` (GDP mixer at layer 3, MoE FFN at layer 3)
fn test_params() -> (MistralParams, Vec<BlockSpec>) {
    let params = MistralParams {
        dim: 64,
        n_layers: 4,
        head_dim: 16,
        hidden_dim: 128,
        n_heads: 4,
        n_kv_heads: 1,
        norm_eps: 1e-5,
        vocab_size: 256,
        tied_embeddings: false,
        max_position_embeddings: 4096,
        nope: None,
        dsa: DsaConfig {
            topk: 8,
            n_heads: 2,
            head_dim: 8,
            rope_head_dim: 0,
            norm_eps: 1e-5,
        },
        moe: MoeConfig {
            num_experts: 8,
            num_experts_per_tok: 2,
            routed_scale: 1.0,
            expert_hidden_dim: 32,
            num_shared_experts: 1,
            expert_latent_dim: 16,
            expert_latent_rms_norm: true,
            shortcut_moe_pos1: true,
            experts_fake_quant: "mxfp4".to_string(),
            renorm_strategy: "sigmoid".to_string(),
            use_load_balancing_bias: true,
            router_bias_space: "prob".to_string(),
        },
        hybrid_layer_pattern: "M-*EME".to_string(),
        ffn_type: "squared_relu".to_string(),
        squared_relu_tanh_clamp_scale: 10.0,
        unemb_logits_in_fp32: true,
        gdp: GdpConfig {
            n_qk_heads: 2,
            n_v_heads: 2,
            qk_head_dim: 8,
            v_head_dim: 8,
            conv_kernel_size: 4,
            output_gate: "silu".to_string(),
            decay: GdpDecayConfig {
                activation: "softplus".to_string(),
                lower_bound: None,
            },
            num_householder: 3,
        },
        residual: ResidualConfig {
            wide_residual: WideResidualConfig {
                num_residuals: 3,
                wide_embedding: false,
                retention: RetentionConfig { max_forget: 0.99 },
            },
        },
        vision_encoder: None,
        mtp: None,
        converted: None,
    };
    let blocks = params.parse_blocks().expect("parse test blocks");
    assert_eq!(blocks.len(), 3);
    assert_eq!(blocks[0].mixer_layer_idx, 0);
    assert_eq!(blocks[0].ffn_layer_idx, Some(1));
    assert_eq!(blocks[1].mixer_layer_idx, 2);
    assert_eq!(blocks[1].ffn_layer_idx, Some(2));
    assert_eq!(blocks[2].mixer_layer_idx, 4);
    assert_eq!(blocks[2].ffn_layer_idx, Some(4));
    (params, blocks)
}

fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut payload = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = payload.len() as u64;
        payload.extend_from_slice(bytes);
        let end = payload.len() as u64;
        header.insert(
            (*name).to_string(),
            serde_json::json!({
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    }
    let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
    let mut f = File::create(path).unwrap();
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(&hdr_bytes).unwrap();
    f.write_all(&payload).unwrap();
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn f16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
    }
    out
}

fn write_gguf_string(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// Write a minimal valid GGUF v3 LoRA adapter file with F32 (ggml type 0) or F16 (ggml type 1) tensors.
fn write_gguf_lora(
    path: &Path,
    alpha: f32,
    tensors: &[(&str, u32, &[usize], Vec<u8>)], // (name, ggml_type, row_major_shape, raw_bytes)
) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes()); // version 3
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&3u64.to_le_bytes()); // 3 kv entries

    // general.type = "adapter"
    write_gguf_string(&mut hdr, "general.type");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_string(&mut hdr, "adapter");

    // adapter.type = "lora"
    write_gguf_string(&mut hdr, "adapter.type");
    hdr.extend_from_slice(&8u32.to_le_bytes());
    write_gguf_string(&mut hdr, "lora");

    // adapter.lora.alpha = f32
    write_gguf_string(&mut hdr, "adapter.lora.alpha");
    hdr.extend_from_slice(&6u32.to_le_bytes());
    hdr.extend_from_slice(&alpha.to_le_bytes());

    let align = 32usize;
    let mut data = Vec::new();
    for (name, ggml_type, shape_rm, raw) in tensors {
        while !data.len().is_multiple_of(align) {
            data.push(0);
        }
        let rel_off = data.len() as u64;
        data.extend_from_slice(raw);

        write_gguf_string(&mut hdr, name);
        hdr.extend_from_slice(&(shape_rm.len() as u32).to_le_bytes());
        // GGUF writes column-major `ne` (reverse of row-major).
        for &d in shape_rm.iter().rev() {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&ggml_type.to_le_bytes());
        hdr.extend_from_slice(&rel_off.to_le_bytes());
    }

    while !hdr.len().is_multiple_of(align) {
        hdr.push(0);
    }
    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

#[test]
fn lora_spec_parse_variants() {
    let s1 = LoraSpec::parse("sql=/tmp/sql-lora").unwrap();
    assert_eq!(s1.name.as_deref(), Some("sql"));
    assert_eq!(s1.path, PathBuf::from("/tmp/sql-lora"));
    assert_eq!(s1.scale, 1.0);
    assert_eq!(s1.resolved_name().unwrap(), "sql");

    let s2 = LoraSpec::parse("coder=/tmp/coder.gguf@0.75").unwrap();
    assert_eq!(s2.name.as_deref(), Some("coder"));
    assert_eq!(s2.path, PathBuf::from("/tmp/coder.gguf"));
    assert!((s2.scale - 0.75).abs() < 1e-6);

    let s3 = LoraSpec::parse("/tmp/adapters/my-adapter.gguf@1.25").unwrap();
    assert_eq!(s3.name, None);
    assert_eq!(s3.resolved_name().unwrap(), "my-adapter");
    assert!((s3.scale - 1.25).abs() < 1e-6);

    let s4 = LoraSpec::parse("/tmp/adapters/my-peft-dir").unwrap();
    assert_eq!(s4.resolved_name().unwrap(), "my-peft-dir");

    assert!(LoraSpec::parse("bad:name=/tmp/x").is_err());
    assert!(LoraSpec::parse("bad name=/tmp/x").is_err());
    assert!(LoraSpec::parse("neg=/tmp/x@-0.5").is_err());
    assert!(LoraSpec::parse("").is_err());
}

#[test]
fn load_peft_safetensors_all_targets_and_scaling() {
    let (params, blocks) = test_params();
    let dir = temp_test_dir("peft");
    let cfg = serde_json::json!({
        "r": 4,
        "lora_alpha": 8.0,
        "use_rslora": true,
        "alpha_pattern": {
            "layers.0.attention.wq": 16.0
        }
    });
    fs::write(
        dir.join("adapter_config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    // Rank 4 matrices across GDP (layer 0), Dense FFN (layer 1), DSA + MoE (layer 2),
    // embeddings, and LM head, mixing F32 / BF16 / F16 and native + HF PEFT names.
    let mut a_wq = vec![0.0f32; 4 * 64];
    a_wq[0] = 1.0;
    let mut b_wq = vec![0.0f32; 16 * 4];
    b_wq[3 * 4] = 2.5; // row 3, rank 0 -> bt[3] = 2.5

    let a_w1 = vec![0.5f32; 4 * 64];
    let b_w1 = vec![0.25f32; 128 * 4];

    let a_dsa_q = vec![0.125f32; 4 * 64];
    let b_dsa_q = vec![0.5f32; 64 * 4];

    let a_gate = vec![0.25f32; 4 * 64];
    let b_gate = vec![0.5f32; 8 * 4];

    let a_down = vec![0.25f32; 4 * 64];
    let b_down = vec![0.5f32; 16 * 4];

    let a_up = vec![0.25f32; 4 * 16];
    let b_up = vec![0.5f32; 64 * 4];

    let a_sh1 = vec![0.25f32; 4 * 64];
    let b_sh1 = vec![0.5f32; 32 * 4];

    let a_idx = vec![0.25f32; 4 * 64];
    let b_idx = vec![0.5f32; 16 * 4];

    let mut a_emb = vec![0.0f32; 4 * 256]; // [r, vocab]
    a_emb[256 + 7] = 3.0; // rank 1, token 7
    let mut b_emb = vec![0.0f32; 64 * 4]; // [dim, r]
    b_emb[5 * 4 + 1] = 2.0; // dim 5, rank 1

    let a_lm = vec![0.5f32; 4 * 64];
    let b_lm = vec![0.25f32; 256 * 4];

    let tensors = vec![
        (
            "layers.0.attention.wq.lora_A.weight",
            "F32",
            vec![4, 64],
            f32_bytes(&a_wq),
        ),
        (
            "layers.0.attention.wq.lora_B.weight",
            "F32",
            vec![16, 4],
            f32_bytes(&b_wq),
        ),
        // HF PEFT alias + BF16 dtype
        (
            "base_model.model.model.layers.1.mlp.up_proj.lora_A.default.weight",
            "BF16",
            vec![4, 64],
            bf16_bytes(&a_w1),
        ),
        (
            "base_model.model.model.layers.1.mlp.up_proj.lora_B.default.weight",
            "BF16",
            vec![128, 4],
            bf16_bytes(&b_w1),
        ),
        // DSA + MoE on block 1 (layer 2), F16 dtype
        (
            "base_model.model.model.layers.2.self_attn.q_proj.lora_A.weight",
            "F16",
            vec![4, 64],
            f16_bytes(&a_dsa_q),
        ),
        (
            "base_model.model.model.layers.2.self_attn.q_proj.lora_B.weight",
            "F16",
            vec![64, 4],
            f16_bytes(&b_dsa_q),
        ),
        (
            "layers.2.gate.lora_A.weight",
            "F32",
            vec![4, 64],
            f32_bytes(&a_gate),
        ),
        (
            "layers.2.gate.lora_B.weight",
            "F32",
            vec![8, 4],
            f32_bytes(&b_gate),
        ),
        (
            "layers.2.routed_expert_down_proj.lora_A.weight",
            "F32",
            vec![4, 64],
            f32_bytes(&a_down),
        ),
        (
            "layers.2.routed_expert_down_proj.lora_B.weight",
            "F32",
            vec![16, 4],
            f32_bytes(&b_down),
        ),
        (
            "layers.2.routed_expert_up_proj.lora_A.weight",
            "F32",
            vec![4, 16],
            f32_bytes(&a_up),
        ),
        (
            "layers.2.routed_expert_up_proj.lora_B.weight",
            "F32",
            vec![64, 4],
            f32_bytes(&b_up),
        ),
        (
            "layers.2.shared_experts.w1.lora_A.weight",
            "F32",
            vec![4, 64],
            f32_bytes(&a_sh1),
        ),
        (
            "layers.2.shared_experts.w1.lora_B.weight",
            "F32",
            vec![32, 4],
            f32_bytes(&b_sh1),
        ),
        (
            "layers.2.attention.indexer.wq_b.lora_A.weight",
            "F32",
            vec![4, 64],
            f32_bytes(&a_idx),
        ),
        (
            "layers.2.attention.indexer.wq_b.lora_B.weight",
            "F32",
            vec![16, 4],
            f32_bytes(&b_idx),
        ),
        (
            "base_model.model.model.embed_tokens.lora_embedding_A",
            "F32",
            vec![4, 256],
            f32_bytes(&a_emb),
        ),
        (
            "base_model.model.model.embed_tokens.lora_embedding_B",
            "F32",
            vec![64, 4],
            f32_bytes(&b_emb),
        ),
        (
            "base_model.model.lm_head.lora_A.weight",
            "F32",
            vec![4, 64],
            f32_bytes(&a_lm),
        ),
        (
            "base_model.model.lm_head.lora_B.weight",
            "F32",
            vec![256, 4],
            f32_bytes(&b_lm),
        ),
    ];
    write_safetensors(&dir.join("adapter_model.safetensors"), &tensors);

    let adapter =
        load_lora_adapter_with_metal("test-peft".into(), &dir, 0.5, &params, &blocks, false)
            .expect("load PEFT safetensors");
    assert_eq!(adapter.info.name, "test-peft");
    assert_eq!(adapter.info.format, "safetensors");
    assert_eq!(adapter.info.max_rank, 4);
    assert_eq!(adapter.info.num_modules, 10);
    assert!(adapter.info.has_embeddings);
    assert!(adapter.info.has_lm_head);

    // rsLoRA scaling: alpha_pattern=16.0 / sqrt(4) * user_scale(0.5) = 4.0
    let wq = adapter
        .block_slot(0, LoraBlockSlot::GdpWq)
        .expect("block 0 gdp_wq");
    assert!((wq.scale - 4.0).abs() < 1e-6);
    assert!((wq.bt.as_f32()[3] - 2.5).abs() < 1e-6);

    // Default rsLoRA scaling: alpha=8.0 / sqrt(4) * user_scale(0.5) = 2.0
    let w1 = adapter
        .block_slot(0, LoraBlockSlot::DenseW1)
        .expect("block 0 dense_w1");
    assert!((w1.scale - 2.0).abs() < 1e-6);
    assert!(adapter.block_slot(1, LoraBlockSlot::DsaWq).is_some());
    assert!(adapter.block_slot(1, LoraBlockSlot::MoeGate).is_some());
    assert!(adapter.block_slot(1, LoraBlockSlot::MoeDownProj).is_some());
    assert!(adapter.block_slot(1, LoraBlockSlot::MoeUpProj).is_some());
    assert!(adapter.block_slot(1, LoraBlockSlot::MoeSharedW1).is_some());
    assert!(adapter.block_slot(1, LoraBlockSlot::DsaIdxWqB).is_some());
    assert!(adapter.output.is_some());

    // Embedding LoRA delta check: tok=7, dim=5 => scale(2.0) * 3.0 * 2.0 = 12.0
    let mut emb = vec![1.0f32; 64];
    adapter
        .tok_embeddings
        .as_ref()
        .unwrap()
        .add_to_row(7, &mut emb);
    assert!((emb[5] - 13.0).abs() < 1e-6);
    assert!((emb[0] - 1.0).abs() < 1e-6);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn load_gguf_lora_and_gdp_unreorder() {
    let (params, blocks) = test_params();
    let dir = temp_test_dir("gguf");
    let path = dir.join("test-adapter.gguf");

    // Block 0 is GDP with h=2, r=3, d=8 => wk out_features = 2*3*8 = 48.
    // GGUF stores rows in (u, head, sub) order: u in 0..3, head in 0..2, sub in 0..8.
    // Put a distinct marker value at each (u, head, sub) in lora_b [48, rank=2] (rank col 0).
    let rank = 2usize;
    let a_k = vec![1.0f32; rank * 64];
    let mut b_k_gguf = vec![0.0f32; 48 * rank];
    for u in 0..3usize {
        for head in 0..2usize {
            for sub in 0..8usize {
                let gguf_row = (u * 2 + head) * 8 + sub;
                b_k_gguf[gguf_row * rank] = (head * 100 + u * 10 + sub) as f32;
            }
        }
    }
    let a_dsa = vec![0.5f32; rank * 64];
    let b_dsa = vec![0.25f32; 64 * rank];
    // Rank-1 GGUF LoRA exported by llama.cpp omits the trailing singleton dim on lora_a (`[in]`).
    let a_out_r1 = vec![0.25f32; 64];
    let b_out_r1 = vec![0.5f32; 256];

    write_gguf_lora(
        &path,
        16.0,
        &[
            (
                "blk.0.attn_k.weight.lora_a",
                0,
                &[rank, 64],
                f32_bytes(&a_k),
            ),
            (
                "blk.0.attn_k.weight.lora_b",
                0,
                &[48, rank],
                f32_bytes(&b_k_gguf),
            ),
            (
                "blk.1.attn_q.weight.lora_a",
                1,
                &[rank, 64],
                f16_bytes(&a_dsa),
            ),
            (
                "blk.1.attn_q.weight.lora_b",
                1,
                &[64, rank],
                f16_bytes(&b_dsa),
            ),
            ("output.weight.lora_a", 1, &[64], f16_bytes(&a_out_r1)),
            ("output.weight.lora_b", 1, &[256, 1], f16_bytes(&b_out_r1)),
        ],
    );

    let adapter =
        load_lora_adapter_with_metal("gguf-test".into(), &path, 1.0, &params, &blocks, false)
            .expect("load GGUF LoRA");
    assert_eq!(adapter.info.format, "gguf");
    assert_eq!(adapter.info.num_modules, 3);
    assert_eq!(adapter.output.as_ref().expect("rank-1 output").rank, 1);

    // scale = alpha(16) / rank(2) * 1.0 = 8.0
    let wk = adapter
        .block_slot(0, LoraBlockSlot::GdpWk)
        .expect("block 0 gdp_wk");
    assert!((wk.scale - 8.0).abs() < 1e-6);

    // Verify GDP un-reordering: mistral row (head * 3 + u) * 8 + sub must equal head*100 + u*10 + sub!
    let bt = wk.bt.as_f32(); // [rank=2, 48] -> rank 0 slice is bt[0..48]
    for head in 0..2usize {
        for u in 0..3usize {
            for sub in 0..8usize {
                let mistral_row = (head * 3 + u) * 8 + sub;
                let expected = (head * 100 + u * 10 + sub) as f32;
                assert!(
                    (bt[mistral_row] - expected).abs() < 1e-6,
                    "GDP unreorder mismatch at head={head} u={u} sub={sub}: got {} expected {expected}",
                    bt[mistral_row]
                );
            }
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn lora_registry_model_resolution_and_prefix_isolation() {
    let (params, blocks) = test_params();
    let dir = temp_test_dir("reg");
    write_safetensors(
        &dir.join("a.safetensors"),
        &[
            (
                "layers.0.attention.wq.lora_A.weight",
                "F32",
                vec![2, 64],
                f32_bytes(&vec![1.0; 128]),
            ),
            (
                "layers.0.attention.wq.lora_B.weight",
                "F32",
                vec![16, 2],
                f32_bytes(&[0.5; 32]),
            ),
        ],
    );
    write_safetensors(
        &dir.join("b.safetensors"),
        &[
            (
                "layers.0.attention.wq.lora_A.weight",
                "F32",
                vec![2, 64],
                f32_bytes(&vec![2.0; 128]),
            ),
            (
                "layers.0.attention.wq.lora_B.weight",
                "F32",
                vec![16, 2],
                f32_bytes(&[0.5; 32]),
            ),
        ],
    );

    let a = Arc::new(
        load_lora_adapter_with_metal(
            "sql".into(),
            &dir.join("a.safetensors"),
            1.0,
            &params,
            &blocks,
            false,
        )
        .unwrap(),
    );
    let b = Arc::new(
        load_lora_adapter_with_metal(
            "coder".into(),
            &dir.join("b.safetensors"),
            1.0,
            &params,
            &blocks,
            false,
        )
        .unwrap(),
    );
    assert_ne!(a.fingerprint, b.fingerprint);

    let base_id = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
    let mut reg = LoraRegistry::new();
    reg.insert(base_id, Arc::clone(&a)).unwrap();
    reg.insert(base_id, Arc::clone(&b)).unwrap();
    // Duplicate name rejected
    assert!(reg.insert(base_id, Arc::clone(&a)).is_err());

    assert!(matches!(
        reg.resolve_request(base_id, None, None).unwrap(),
        ModelResolution::Base
    ));
    assert!(matches!(
        reg.resolve_request(base_id, Some(base_id), None).unwrap(),
        ModelResolution::Base
    ));
    assert!(matches!(
        reg.resolve_request(base_id, Some("claude-sonnet-4-5"), None)
            .unwrap(),
        ModelResolution::Base
    ));
    match reg.resolve_request(base_id, Some("sql"), None).unwrap() {
        ModelResolution::Lora(ad) => assert_eq!(ad.info.name, "sql"),
        ModelResolution::Base => panic!("expected LoRA 'sql'"),
    }
    match reg
        .resolve_request(base_id, Some(&format!("{base_id}:coder")), None)
        .unwrap()
    {
        ModelResolution::Lora(ad) => assert_eq!(ad.info.name, "coder"),
        ModelResolution::Base => panic!("expected LoRA 'coder'"),
    }
    assert!(reg
        .resolve_request(base_id, Some(&format!("{base_id}:missing")), None)
        .is_err());
    assert!(reg.resolve_request(base_id, None, Some("missing")).is_err());

    // Prefix cache adapter-scoping isolation (RAM + disk):
    let mut cache = HiStatePrefixCache::with_model_fingerprint(
        Some(dir.join("prefix-cache")),
        64 * 1024 * 1024,
        [7u8; 32],
    );
    let prompt: Vec<u32> = (1..=32).collect();
    let prefix = &prompt[..prompt.len() - 1];

    let mut st_base = ModelState::new(&params, 2, 1, 64, false).unwrap();
    st_base.pos = prefix.len();
    st_base.scratch.last_hidden_pre_norm.fill(1.0);
    cache
        .save_prefix_scoped(prefix, &mut st_base, None)
        .unwrap();

    let mut st_a = ModelState::new(&params, 2, 1, 64, false).unwrap();
    st_a.pos = prefix.len();
    st_a.scratch.last_hidden_pre_norm.fill(2.0);
    cache
        .save_prefix_scoped(prefix, &mut st_a, Some(&a.fingerprint))
        .unwrap();

    // Base restores base (1.0), adapter A restores A (2.0), adapter B gets a cache miss (0)!
    let mut probe = ModelState::new(&params, 2, 1, 64, false).unwrap();
    assert_eq!(
        cache
            .try_restore_longest_scoped(&prompt, &mut probe, None)
            .unwrap(),
        prefix.len()
    );
    assert_eq!(probe.scratch.last_hidden_pre_norm[0], 1.0);

    probe.reset();
    assert_eq!(
        cache
            .try_restore_longest_scoped(&prompt, &mut probe, Some(&a.fingerprint))
            .unwrap(),
        prefix.len()
    );
    assert_eq!(probe.scratch.last_hidden_pre_norm[0], 2.0);

    probe.reset();
    assert_eq!(
        cache
            .try_restore_longest_scoped(&prompt, &mut probe, Some(&b.fingerprint))
            .unwrap(),
        0
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(target_os = "macos")]
#[test]
fn metal_lora_kernels_accuracy_and_multi_batch_bit_exact_parity() {
    use crate::metal::*;
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    if !init_metal() {
        return;
    }

    let det_val = |idx: usize, salt: usize| -> f32 {
        let x = ((idx.wrapping_mul(1103515245).wrapping_add(salt * 12345)) >> 8) & 0xFFFF;
        (x as f32 / 32768.0) - 1.0
    };

    // 1. Test single-adapter `lora_a_proj_k` + `lora_b_add_k` across ranks including R=300 (>256 tile),
    //    strided GDP sub-slices (`y_stride > M`, `y_col_off > 0`), and multiple T sizes.
    for &(t_len, m, k, rank, y_stride, y_col_off, scale) in &[
        (1usize, 64usize, 128usize, 8usize, 64usize, 0usize, 1.5f32),
        (4, 48, 64, 16, 120, 32, 0.5),
        (7, 80, 13, 1, 80, 0, 2.0),       // unaligned K=13, R=1
        (3, 96, 64, 300, 128, 16, 0.125), // R=300 exercises multi-tile sh_h[256] loop!
    ] {
        let a_vec: Vec<f32> = (0..rank * k).map(|i| det_val(i, 1)).collect();
        let bt_vec: Vec<f32> = (0..rank * m).map(|i| det_val(i, 2)).collect();
        let x_vec: Vec<f32> = (0..t_len * k).map(|i| det_val(i, 3)).collect();
        let y_init: Vec<f32> = (0..t_len * y_stride).map(|i| det_val(i, 4)).collect();

        // CPU F32 reference
        let mut y_ref = y_init.clone();
        for t in 0..t_len {
            let mut h = vec![0.0f32; rank];
            for r in 0..rank {
                let mut acc = 0.0f32;
                for c in 0..k {
                    acc += a_vec[r * k + c] * x_vec[t * k + c];
                }
                h[r] = acc * scale;
            }
            for o in 0..m {
                let mut acc = 0.0f32;
                for r in 0..rank {
                    acc += bt_vec[r * m + o] * h[r];
                }
                y_ref[t * y_stride + y_col_off + o] += acc;
            }
        }

        let a_buf = MtlBuf::from_f32(&a_vec).unwrap();
        let bt_buf = MtlBuf::from_f32(&bt_vec).unwrap();
        let x_buf = MtlBuf::from_f32(&x_vec).unwrap();
        let h_buf = MtlBuf::alloc(t_len * rank * 4).unwrap();
        let y_buf = MtlBuf::from_f32(&y_init).unwrap();

        unsafe {
            mist_mtl_begin_batch();
            mist_mtl_enc_lora_add(
                a_buf.raw(),
                bt_buf.raw(),
                x_buf.raw(),
                0,
                h_buf.raw(),
                y_buf.raw(),
                0,
                m as u32,
                k as u32,
                rank as u32,
                t_len as u32,
                k as u32,
                y_stride as u32,
                y_col_off as u32,
                scale,
            );
            mist_mtl_commit_and_wait();
        }
        let got = y_buf.as_f32();
        for i in 0..y_ref.len() {
            let diff = (got[i] - y_ref[i]).abs();
            assert!(
                diff < 1e-3,
                "single LoRA mismatch at idx={i} (T={t_len}, M={m}, K={k}, R={rank}): got={} ref={} diff={diff}",
                got[i],
                y_ref[i]
            );
        }
    }

    // 2. BIT-EXACT PARITY TEST: Heterogeneous B=4 continuous multi-LoRA batch
    //    (slot 0: Base/None, slot 1: Adapter A r=8, slot 2: Adapter B r=300, slot 3: Adapter A r=8)
    //    must match 4 independent T=1 `mist_mtl_enc_lora_add` calls BIT-FOR-BIT (`to_bits()`)!
    let b = 4usize;
    let m = 96usize;
    let k = 128usize;
    let y_stride = 144usize;
    let y_col_off = 24usize;

    let r_a = 8usize;
    let scale_a = 1.75f32;
    let a_a = MtlBuf::from_f32(&(0..r_a * k).map(|i| det_val(i, 11)).collect::<Vec<_>>()).unwrap();
    let bt_a = MtlBuf::from_f32(&(0..r_a * m).map(|i| det_val(i, 12)).collect::<Vec<_>>()).unwrap();

    let r_b = 300usize;
    let scale_b = 0.25f32;
    let a_b = MtlBuf::from_f32(&(0..r_b * k).map(|i| det_val(i, 21)).collect::<Vec<_>>()).unwrap();
    let bt_b = MtlBuf::from_f32(&(0..r_b * m).map(|i| det_val(i, 22)).collect::<Vec<_>>()).unwrap();

    let x_all: Vec<f32> = (0..b * k).map(|i| det_val(i, 31)).collect();
    let y_init: Vec<f32> = (0..b * y_stride).map(|i| det_val(i, 41)).collect();

    // Multi-LoRA single-launch execution
    let x_buf = MtlBuf::from_f32(&x_all).unwrap();
    let y_multi = MtlBuf::from_f32(&y_init).unwrap();
    let h_multi = MtlBuf::alloc(b * r_b * 4).unwrap();
    let a_ptrs = [std::ptr::null_mut(), a_a.raw(), a_b.raw(), a_a.raw()];
    let bt_ptrs = [std::ptr::null_mut(), bt_a.raw(), bt_b.raw(), bt_a.raw()];
    let ranks = [0u32, r_a as u32, r_b as u32, r_a as u32];
    let scales = [0.0f32, scale_a, scale_b, scale_a];
    unsafe {
        mist_mtl_begin_batch();
        mist_mtl_enc_lora_add_multi(
            a_ptrs.as_ptr(),
            bt_ptrs.as_ptr(),
            ranks.as_ptr(),
            scales.as_ptr(),
            b as u32,
            r_b as u32,
            x_buf.raw(),
            0,
            h_multi.raw(),
            y_multi.raw(),
            0,
            m as u32,
            k as u32,
            k as u32,
            y_stride as u32,
            y_col_off as u32,
        );
        mist_mtl_commit_and_wait();
    }

    // Independent T=1 single-session execution for each slot
    let y_single = MtlBuf::from_f32(&y_init).unwrap();
    let h_single = MtlBuf::alloc(r_b * 4).unwrap();
    unsafe {
        mist_mtl_begin_batch();
        for slot in 0..b {
            if ranks[slot] == 0 {
                continue;
            }
            mist_mtl_enc_lora_add(
                a_ptrs[slot],
                bt_ptrs[slot],
                x_buf.raw(),
                slot * k * 4,
                h_single.raw(),
                y_single.raw(),
                slot * y_stride * 4,
                m as u32,
                k as u32,
                ranks[slot],
                1,
                k as u32,
                y_stride as u32,
                y_col_off as u32,
                scales[slot],
            );
        }
        mist_mtl_commit_and_wait();
    }

    let got_multi = y_multi.as_f32();
    let got_single = y_single.as_f32();
    // Base slot 0 must be 100% untouched bit-for-bit
    for i in 0..y_stride {
        assert_eq!(got_multi[i].to_bits(), y_init[i].to_bits());
    }
    // All 4 slots must be 100% BIT-FOR-BIT EQUAL between multi-LoRA and single-session decode!
    for i in 0..y_init.len() {
        assert_eq!(
            got_multi[i].to_bits(),
            got_single[i].to_bits(),
            "bit-exact multi-LoRA parity mismatch at idx={i}: multi={} single={}",
            got_multi[i],
            got_single[i]
        );
    }
}

#[test]
fn load_hf_transformers_fused_block_indexed_peft_lora() {
    let (params, blocks) = test_params();
    let dir = temp_test_dir("hf_fused");
    let cfg = serde_json::json!({
        "base_model_name_or_path": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
        "r": 2,
        "lora_alpha": 4.0,
    });
    fs::write(
        dir.join("adapter_config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    // HF transformers indexes by fused block index `0..3`:
    // - block 0 (GDP + Dense): `layers.0.self_attn.o_proj` (in=16, out=64)
    // - block 1 (DSA + MoE):   `layers.1.self_attn.o_proj` (in=64, out=64) + `layers.1.mlp.shared_experts.w2` (in=32, out=64)
    // - block 2 (GDP + MoE):   `layers.2.mlp.routed_expert_up_proj` (in=16, out=64)
    // Note: under Mistral pattern indexing, block 1 is at layer 2 and block 2 is at layer 4!
    let tensors = vec![
        (
            "base_model.model.language_model.model.layers.0.self_attn.o_proj.lora_A.weight",
            "F32",
            vec![2, 16],
            f32_bytes(&[0.5; 32]),
        ),
        (
            "base_model.model.language_model.model.layers.0.self_attn.o_proj.lora_B.weight",
            "F32",
            vec![64, 2],
            f32_bytes(&[0.25; 128]),
        ),
        (
            "base_model.model.language_model.model.layers.1.self_attn.o_proj.lora_A.weight",
            "F32",
            vec![2, 64],
            f32_bytes(&[0.5; 128]),
        ),
        (
            "base_model.model.language_model.model.layers.1.self_attn.o_proj.lora_B.weight",
            "F32",
            vec![64, 2],
            f32_bytes(&[0.25; 128]),
        ),
        (
            "base_model.model.language_model.model.layers.1.mlp.shared_experts.w2.lora_A.weight",
            "F32",
            vec![2, 32],
            f32_bytes(&[0.5; 64]),
        ),
        (
            "base_model.model.language_model.model.layers.1.mlp.shared_experts.w2.lora_B.weight",
            "F32",
            vec![64, 2],
            f32_bytes(&[0.25; 128]),
        ),
        (
            "base_model.model.language_model.model.layers.2.mlp.routed_expert_up_proj.lora_A.weight",
            "F32",
            vec![2, 16],
            f32_bytes(&[0.5; 32]),
        ),
        (
            "base_model.model.language_model.model.layers.2.mlp.routed_expert_up_proj.lora_B.weight",
            "F32",
            vec![64, 2],
            f32_bytes(&[0.25; 128]),
        ),
    ];
    write_safetensors(&dir.join("adapter_model.safetensors"), &tensors);

    let adapter =
        load_lora_adapter_with_metal("hf-fused".into(), &dir, 1.0, &params, &blocks, false)
            .expect("load HF fused-block PEFT adapter");
    assert_eq!(adapter.info.num_modules, 4);
    assert!(adapter.block_slot(0, LoraBlockSlot::GdpWo).is_some());
    assert!(adapter.block_slot(1, LoraBlockSlot::DsaWo).is_some());
    assert!(adapter.block_slot(1, LoraBlockSlot::MoeSharedW2).is_some());
    assert!(adapter.block_slot(2, LoraBlockSlot::MoeUpProj).is_some());

    let _ = fs::remove_dir_all(&dir);
}

#[allow(dead_code)]
fn _unused_btree_import_guard(_: BTreeMap<String, Arc<LoraAdapter>>) {}
