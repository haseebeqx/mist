use std::collections::BTreeMap;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};

use half::{bf16, f16};

use super::*;
use crate::kernels::sigmoid;
use crate::model::{ModelLoadOptions, NemoChonkModel};
use crate::state::HiStatePrefixCache;
use crate::tokenizer::TekkenTokenizer;
use crate::weights::{
    EmbeddingTable, ExpertBlobFile, LoadMode, LruExpertStore, MmapExpertStore,
    ScaleCompressionMode, WeightSource,
};

static GGUF_TEST_ID: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = GGUF_TEST_ID.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "mist_gguf_test_{label}_{}_{id}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct KvBuilder {
    bytes: Vec<u8>,
    count: u64,
}

impl KvBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            count: 0,
        }
    }

    fn write_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn str(&mut self, k: &str, v: &str) {
        Self::write_str(&mut self.bytes, k);
        self.bytes.extend_from_slice(&8u32.to_le_bytes());
        Self::write_str(&mut self.bytes, v);
        self.count += 1;
    }

    fn u32(&mut self, k: &str, v: u32) {
        Self::write_str(&mut self.bytes, k);
        self.bytes.extend_from_slice(&4u32.to_le_bytes());
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self.count += 1;
    }

    fn f32(&mut self, k: &str, v: f32) {
        Self::write_str(&mut self.bytes, k);
        self.bytes.extend_from_slice(&6u32.to_le_bytes());
        self.bytes.extend_from_slice(&v.to_le_bytes());
        self.count += 1;
    }

    fn bool(&mut self, k: &str, v: bool) {
        Self::write_str(&mut self.bytes, k);
        self.bytes.extend_from_slice(&7u32.to_le_bytes());
        self.bytes.push(u8::from(v));
        self.count += 1;
    }

    fn u32_arr(&mut self, k: &str, vals: &[u32]) {
        Self::write_str(&mut self.bytes, k);
        self.bytes.extend_from_slice(&9u32.to_le_bytes());
        self.bytes.extend_from_slice(&4u32.to_le_bytes());
        self.bytes
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.count += 1;
    }

    fn i32_arr(&mut self, k: &str, vals: &[i32]) {
        Self::write_str(&mut self.bytes, k);
        self.bytes.extend_from_slice(&9u32.to_le_bytes());
        self.bytes.extend_from_slice(&5u32.to_le_bytes());
        self.bytes
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for &v in vals {
            self.bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.count += 1;
    }

    fn str_arr(&mut self, k: &str, vals: &[String]) {
        Self::write_str(&mut self.bytes, k);
        self.bytes.extend_from_slice(&9u32.to_le_bytes());
        self.bytes.extend_from_slice(&8u32.to_le_bytes());
        self.bytes
            .extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            Self::write_str(&mut self.bytes, s);
        }
        self.count += 1;
    }
}

#[derive(Clone)]
struct RawTensorSpec {
    name: String,
    /// Row-major dims; serialized reversed as GGUF `ne`.
    shape: Vec<usize>,
    ty: GgmlType,
    data: Vec<u8>,
}

fn write_gguf_file(path: &Path, kvs: &[u8], kv_count: u64, tensors: &[RawTensorSpec]) {
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&kv_count.to_le_bytes());
    hdr.extend_from_slice(kvs);

    let align = 32usize;
    let mut rel_off = 0usize;
    let mut data_blob = Vec::new();
    for t in tensors {
        let aligned = rel_off.div_ceil(align) * align;
        data_blob.resize(aligned, 0);
        rel_off = aligned;
        KvBuilder::write_str(&mut hdr, &t.name);
        hdr.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for &d in t.shape.iter().rev() {
            hdr.extend_from_slice(&(d as u64).to_le_bytes());
        }
        hdr.extend_from_slice(&(t.ty as u32).to_le_bytes());
        hdr.extend_from_slice(&(rel_off as u64).to_le_bytes());
        data_blob.extend_from_slice(&t.data);
        rel_off += t.data.len();
    }
    let pad_hdr = hdr.len().div_ceil(align) * align;
    hdr.resize(pad_hdr, 0);

    let mut f = File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data_blob).unwrap();
}

fn det_f32(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
    }
    out
}

fn to_f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn to_q8_0_bytes(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut out = Vec::with_capacity((vals.len() / 32) * 34);
    for ch in vals.as_chunks::<32>().0 {
        let amax = ch.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let d = if amax == 0.0 { 0.0 } else { amax / 127.0 };
        let d_f16 = f16::from_f32(d);
        out.extend_from_slice(&d_f16.to_le_bytes());
        let inv = if d_f16.to_f32() == 0.0 {
            0.0
        } else {
            1.0 / d_f16.to_f32()
        };
        for &v in ch {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

fn pack_ggml_mxfp4(w: &[u8], s: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / 32;
    let mut out = vec![0u8; rows * nb * 17];
    for r in 0..rows {
        for b in 0..nb {
            let mut vals = [0u8; 32];
            let w_off = r * (cols / 2) + b * 16;
            for j in 0..16 {
                vals[2 * j] = w[w_off + j] & 0x0F;
                vals[2 * j + 1] = w[w_off + j] >> 4;
            }
            let o_off = (r * nb + b) * 17;
            out[o_off] = s[r * nb + b];
            for j in 0..16 {
                out[o_off + 1 + j] = vals[j] | (vals[j + 16] << 4);
            }
        }
    }
    out
}

fn reorder_updates<T: Copy>(src: &[T], h: usize, r: usize, sub: usize, stride: usize) -> Vec<T> {
    let mut dst = src.to_vec();
    let blk = sub * stride;
    for head in 0..h {
        for u in 0..r {
            let s_idx = head * r + u;
            let d_idx = u * h + head;
            dst[d_idx * blk..(d_idx + 1) * blk]
                .copy_from_slice(&src[s_idx * blk..(s_idx + 1) * blk]);
        }
    }
    dst
}

fn gpt2_bytes_to_unicode_str(bytes: &[u8]) -> String {
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for b in 0u8..=255u8 {
        if matches!(b, 33..=126 | 161..=172 | 174..=255) {
            table[b as usize] = char::from_u32(b as u32).unwrap();
        } else {
            table[b as usize] = char::from_u32(next).unwrap();
            next += 1;
        }
    }
    bytes.iter().map(|&b| table[b as usize]).collect()
}

struct TinyModelBuilder {
    st: BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>,
    exact: Vec<RawTensorSpec>,
    q8: Vec<RawTensorSpec>,
    n_streams: usize,
    max_forget: f32,
}

impl TinyModelBuilder {
    fn new(n_streams: usize, max_forget: f32) -> Self {
        Self {
            st: BTreeMap::new(),
            exact: Vec::new(),
            q8: Vec::new(),
            n_streams,
            max_forget,
        }
    }

    fn mat(
        &mut self,
        st_name: &str,
        gguf_name: &str,
        rows: usize,
        cols: usize,
        seed: u64,
        reord: Option<(usize, usize, usize)>,
    ) {
        let fvals = det_f32(seed, rows * cols, 0.25);
        let bf_bytes = to_bf16_bytes(&fvals);
        self.st.insert(
            st_name.to_string(),
            ("BF16", vec![rows, cols], bf_bytes.clone()),
        );
        let gguf_bf = if let Some((gh, gr, gsub)) = reord {
            reorder_updates(&bf_bytes, gh, gr, gsub, cols * 2)
        } else {
            bf_bytes
        };
        self.exact.push(RawTensorSpec {
            name: gguf_name.to_string(),
            shape: vec![rows, cols],
            ty: GgmlType::BF16,
            data: gguf_bf,
        });
        let fvals_reord = if let Some((gh, gr, gsub)) = reord {
            reorder_updates(&fvals, gh, gr, gsub, cols)
        } else {
            fvals
        };
        let (ty, data) = if cols.is_multiple_of(32) {
            (GgmlType::Q8_0, to_q8_0_bytes(&fvals_reord))
        } else {
            (GgmlType::BF16, to_bf16_bytes(&fvals_reord))
        };
        self.q8.push(RawTensorSpec {
            name: gguf_name.to_string(),
            shape: vec![rows, cols],
            ty,
            data,
        });
    }

    fn vec(
        &mut self,
        st_name: &str,
        gguf_name: &str,
        vals: Vec<f32>,
        gguf_vals: Option<Vec<f32>>,
        gguf_shape: Option<Vec<usize>>,
    ) {
        let len = vals.len();
        self.st
            .insert(st_name.to_string(), ("F32", vec![len], to_f32_bytes(&vals)));
        let gv = gguf_vals.unwrap_or(vals);
        let gs = gguf_shape.unwrap_or_else(|| vec![gv.len()]);
        let gb = to_f32_bytes(&gv);
        let spec = RawTensorSpec {
            name: gguf_name.to_string(),
            shape: gs,
            ty: GgmlType::F32,
            data: gb,
        };
        self.exact.push(spec.clone());
        self.q8.push(spec);
    }

    fn conn(&mut self, st_prefix: &str, bid: usize, kind: &str, seed: u64) {
        let n = self.n_streams;
        let rl = det_f32(seed, n, 0.5);
        let wl = det_f32(seed + 1, n, 0.5);
        let retl = det_f32(seed + 2, n, 0.5);
        let r_sig: Vec<f32> = rl.iter().map(|&x| sigmoid(x)).collect();
        let w_sig: Vec<f32> = wl.iter().map(|&x| 2.0 * sigmoid(x)).collect();
        let mut diag = vec![0.0f32; n * n];
        for i in 0..n {
            diag[i * n + i] = 1.0 - self.max_forget * sigmoid(-retl[i]);
        }
        self.vec(
            &format!("{st_prefix}.reader.read_logit"),
            &format!("blk.{bid}.hc_{kind}_read.weight"),
            rl,
            Some(r_sig),
            None,
        );
        self.vec(
            &format!("{st_prefix}.writer.write_logit"),
            &format!("blk.{bid}.hc_{kind}_write.weight"),
            wl,
            Some(w_sig),
            None,
        );
        self.vec(
            &format!("{st_prefix}.writer.discount.retention_logit"),
            &format!("blk.{bid}.hc_{kind}_mix.weight"),
            retl,
            Some(diag),
            Some(vec![n, n]),
        );
    }
}

fn minimal_nemochonk_kvs(
    dim: usize,
    head_dim: usize,
    n_heads: usize,
    hidden_dim: usize,
    vocab_size: usize,
) -> KvBuilder {
    let (h, d, v, k) = (24usize, 128usize, 64usize, 4usize);
    let (ih, id, ne, topk_exp, lat, eh, n_streams) =
        (4usize, 128usize, 4usize, 2usize, 32usize, 64usize, 3usize);
    let mut tok_strings = vec![
        "<unk>".to_string(),
        "<s>".to_string(),
        "</s>".to_string(),
        "[INST]".to_string(),
        "[THINK]".to_string(),
        "<SPECIAL_5>".to_string(),
    ];
    // Mix CONTROL (3), USER_DEFINED (4, e.g. [THINK]), and UNUSED (5, e.g. <SPECIAL_*>)
    let mut tok_types = vec![3i32, 3, 3, 3, 4, 5];
    for i in 0..(vocab_size - 6) {
        tok_strings.push(gpt2_bytes_to_unicode_str(&[i as u8]));
        tok_types.push(1);
    }

    let mut kv = KvBuilder::new();
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", 2);
    kv.u32("nemochonk.embedding_length", dim as u32);
    kv.u32("nemochonk.context_length", 1024);
    kv.u32("nemochonk.vocab_size", vocab_size as u32);
    kv.u32("nemochonk.attention.head_count", n_heads as u32);
    kv.u32("nemochonk.attention.key_length", head_dim as u32);
    kv.u32("nemochonk.attention.value_length", head_dim as u32);
    kv.u32_arr("nemochonk.attention.head_count_kv", &[0, 1]);
    kv.u32_arr("nemochonk.feed_forward_length", &[hidden_dim as u32, 0]);
    kv.u32_arr("nemochonk.expert_feed_forward_length", &[0, eh as u32]);
    kv.f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    kv.f32("nemochonk.attention.layer_norm_epsilon", 1e-6);
    kv.u32("nemochonk.attention.indexer.head_count", ih as u32);
    kv.u32("nemochonk.attention.indexer.key_length", id as u32);
    kv.u32("nemochonk.attention.indexer.top_k", 4);
    kv.u32("nemochonk.expert_count", ne as u32);
    kv.u32("nemochonk.expert_used_count", topk_exp as u32);
    kv.u32("nemochonk.expert_shared_count", 1);
    kv.u32("nemochonk.expert_gating_func", 2);
    kv.f32("nemochonk.expert_weights_scale", 1.5);
    kv.bool("nemochonk.expert_weights_norm", true);
    kv.str("nemochonk.router_bias_space", "score");
    kv.u32("nemochonk.moe_latent_size", lat as u32);
    kv.u32("nemochonk.ssm.conv_kernel", k as u32);
    kv.u32("nemochonk.ssm.group_count", h as u32);
    kv.u32("nemochonk.ssm.time_step_rank", h as u32);
    kv.u32("nemochonk.ssm.state_size", d as u32);
    kv.u32("nemochonk.ssm.inner_size", (h * v) as u32);
    kv.u32("nemochonk.hyper_connection.count", n_streams as u32);
    kv.str_arr("tokenizer.ggml.tokens", &tok_strings);
    kv.i32_arr("tokenizer.ggml.token_type", &tok_types);
    kv
}

fn load_metal_model<'a>(
    store: &'a WeightSource,
    path: &Path,
    ne: usize,
    lat: usize,
    eh: usize,
) -> NemoChonkModel<'a, LruExpertStore<'a>> {
    let params = MistralParams::from_source(store, path).unwrap();
    let exp = LruExpertStore::new(
        store,
        &[2],
        ne,
        lat,
        eh,
        64 * 1024 * 1024,
        ScaleCompressionMode::Raw,
        None,
    )
    .unwrap();
    NemoChonkModel::load(
        params,
        store,
        exp,
        ModelLoadOptions {
            compress_embeddings: false,
            load_mtp: false,
            fr_spec_vocab: 0,
            blob_file: None,
        },
    )
    .unwrap()
}

/// End-to-end verification: construct a tiny valid NemoChonk model (`M-*E`, GDP + Dense + DSA + MoE)
/// as BOTH a Safetensors checkpoint and a `llama.cpp`-exact GGUF v3 checkpoint (plus a 2-shard
/// Q8_0-trunk + native MXFP4-expert GGUF), load through `NemoChonkModel::load` on Metal, and assert
/// bit-exact logits parity for BF16+MXFP4 GGUF and tight accuracy for Q8_0-trunk sharded GGUF.
#[test]
fn nemochonk_gguf_end_to_end_matches_safetensors_and_supports_quant_and_sharding() {
    let _lock = crate::memory::GLOBAL_TEST_LOCK.lock().unwrap();
    let (dim, head_dim, n_heads, hidden_dim, vocab_size) = (64, 256, 16, 64, 64);
    let (h, d, v, r, k) = (24, 128, 64, 3, 4);
    let (ih, id, ne, topk_exp, lat, eh) = (4, 128, 4, 2, 32, 64);
    let (n_streams, max_forget) = (3, 0.1f32);
    let pattern = "M-*E";

    let st_dir = temp_dir("st");
    let gguf_dir = temp_dir("gguf");
    let mut b = TinyModelBuilder::new(n_streams, max_forget);

    // Top-level tensors
    b.mat(
        "tok_embeddings.weight",
        "token_embd.weight",
        vocab_size,
        dim,
        1,
        None,
    );
    b.mat("output.weight", "output.weight", vocab_size, dim, 2, None);
    b.vec(
        "norm.weight",
        "output_norm.weight",
        vec![1.0; dim],
        None,
        None,
    );
    let readout = det_f32(3, n_streams, 0.5);
    let readout_sig = readout.iter().map(|&x| sigmoid(x)).collect();
    b.vec(
        "wide_residual_readout.read_logit",
        "hc_head_read.weight",
        readout,
        Some(readout_sig),
        None,
    );

    // Block 0: M- (layer 0 = GDP, layer 1 = Dense FFN)
    b.conn("layers.0.attention_connection", 0, "attn", 10);
    b.vec(
        "layers.0.attention_norm.weight",
        "blk.0.attn_norm.weight",
        vec![1.0; dim],
        None,
        None,
    );
    b.mat(
        "layers.0.attention.wq.weight",
        "blk.0.attn_q.weight",
        h * d,
        dim,
        11,
        None,
    );
    b.mat(
        "layers.0.attention.wk.weight",
        "blk.0.attn_k.weight",
        h * r * d,
        dim,
        12,
        Some((h, r, d)),
    );
    b.mat(
        "layers.0.attention.wv.weight",
        "blk.0.attn_v.weight",
        h * r * v,
        dim,
        13,
        Some((h, r, v)),
    );
    b.mat(
        "layers.0.attention.w_beta.weight",
        "blk.0.ssm_beta.weight",
        h * r,
        dim,
        14,
        Some((h, r, 1)),
    );
    b.mat(
        "layers.0.attention.w_decay.weight",
        "blk.0.ssm_alpha.weight",
        h,
        dim,
        15,
        None,
    );
    b.mat(
        "layers.0.attention.wo_gate.weight",
        "blk.0.attn_gate.weight",
        h * v,
        dim,
        16,
        None,
    );
    b.mat(
        "layers.0.attention.wo.weight",
        "blk.0.attn_output.weight",
        dim,
        h * v,
        17,
        None,
    );
    let a_log = det_f32(18, h, 0.3);
    let neg_exp = a_log.iter().map(|&x| -x.exp()).collect();
    // Real `llama.cpp` serializes `LLM_TENSOR_SSM_A` without a `.weight` suffix (`blk.0.ssm_a`).
    b.vec(
        "layers.0.attention.decay.A_log",
        "blk.0.ssm_a",
        a_log,
        Some(neg_exp),
        None,
    );
    b.vec(
        "layers.0.attention.decay.dt_bias",
        "blk.0.ssm_dt.bias",
        det_f32(19, h, 0.3),
        None,
        None,
    );
    b.vec(
        "layers.0.attention.o_norm.weight",
        "blk.0.ssm_norm.weight",
        vec![1.0; h * v],
        None,
        None,
    );

    let (q_c, k_c, v_c) = (
        det_f32(20, h * d * k, 0.2),
        det_f32(21, h * r * d * k, 0.2),
        det_f32(22, h * r * v * k, 0.2),
    );
    b.st.insert(
        "layers.0.attention.q_conv1d.weight".into(),
        ("F32", vec![h * d, k], to_f32_bytes(&q_c)),
    );
    b.st.insert(
        "layers.0.attention.k_conv1d.weight".into(),
        ("F32", vec![h * r * d, k], to_f32_bytes(&k_c)),
    );
    b.st.insert(
        "layers.0.attention.v_conv1d.weight".into(),
        ("F32", vec![h * r * v, k], to_f32_bytes(&v_c)),
    );
    let mut conv_cat = Vec::new();
    conv_cat.extend_from_slice(&q_c);
    conv_cat.extend_from_slice(&reorder_updates(&k_c, h, r, d, k));
    conv_cat.extend_from_slice(&reorder_updates(&v_c, h, r, v, k));
    let conv_spec = RawTensorSpec {
        name: "blk.0.ssm_conv1d.weight".into(),
        shape: vec![h * d + h * r * d + h * r * v, k],
        ty: GgmlType::F32,
        data: to_f32_bytes(&conv_cat),
    };
    b.exact.push(conv_spec.clone());
    b.q8.push(conv_spec);

    b.conn("layers.1.ffn_connection", 0, "ffn", 30);
    b.vec(
        "layers.1.ffn_norm.weight",
        "blk.0.ffn_norm.weight",
        vec![1.0; dim],
        None,
        None,
    );
    b.mat(
        "layers.1.ffn.ffn.w1.weight",
        "blk.0.ffn_up.weight",
        hidden_dim,
        dim,
        31,
        None,
    );
    b.mat(
        "layers.1.ffn.ffn.w2.weight",
        "blk.0.ffn_down.weight",
        dim,
        hidden_dim,
        32,
        None,
    );

    // Block 1: *E (layer 2 = DSA + MoE)
    b.conn("layers.2.attention_connection", 1, "attn", 40);
    b.vec(
        "layers.2.attention_norm.weight",
        "blk.1.attn_norm.weight",
        vec![1.0; dim],
        None,
        None,
    );
    b.mat(
        "layers.2.attention.wq.weight",
        "blk.1.attn_q.weight",
        n_heads * head_dim,
        dim,
        41,
        None,
    );
    b.mat(
        "layers.2.attention.wk.weight",
        "blk.1.attn_k.weight",
        head_dim,
        dim,
        42,
        None,
    );
    b.mat(
        "layers.2.attention.wv.weight",
        "blk.1.attn_v.weight",
        head_dim,
        dim,
        43,
        None,
    );
    b.mat(
        "layers.2.attention.wo.weight",
        "blk.1.attn_output.weight",
        dim,
        n_heads * head_dim,
        44,
        None,
    );
    b.vec(
        "layers.2.attention.indexer.q_input_norm.weight",
        "blk.1.indexer.q_norm.weight",
        vec![1.0; dim],
        None,
        None,
    );
    b.vec(
        "layers.2.attention.indexer.q_input_norm.bias",
        "blk.1.indexer.q_norm.bias",
        vec![0.0; dim],
        None,
        None,
    );
    b.vec(
        "layers.2.attention.indexer.k_norm.weight",
        "blk.1.indexer.k_norm.weight",
        vec![1.0; id],
        None,
        None,
    );
    b.vec(
        "layers.2.attention.indexer.k_norm.bias",
        "blk.1.indexer.k_norm.bias",
        vec![0.0; id],
        None,
        None,
    );
    b.mat(
        "layers.2.attention.indexer.wq_b.weight",
        "blk.1.indexer.attn_q_b.weight",
        ih * id,
        dim,
        45,
        None,
    );
    b.mat(
        "layers.2.attention.indexer.wk.weight",
        "blk.1.indexer.attn_k.weight",
        id,
        dim,
        46,
        None,
    );
    b.mat(
        "layers.2.attention.indexer.weights_proj.weight",
        "blk.1.indexer.proj.weight",
        ih,
        dim,
        47,
        None,
    );

    b.conn("layers.2.ffn_connection", 1, "ffn", 50);
    b.vec(
        "layers.2.ffn_norm.weight",
        "blk.1.ffn_norm.weight",
        vec![1.0; dim],
        None,
        None,
    );
    let sc_read = det_f32(51, n_streams, 0.5);
    let sc_read_sig = sc_read.iter().map(|&x| sigmoid(x)).collect();
    b.vec(
        "layers.2.shortcut_moe_reader.read_logit",
        "blk.1.hc_moe_read.weight",
        sc_read,
        Some(sc_read_sig),
        None,
    );
    b.vec(
        "layers.2.shortcut_moe_pre_norm.weight",
        "blk.1.ffn_pre_exp_norm.weight",
        vec![1.0; dim],
        None,
        None,
    );
    b.mat(
        "layers.2.gate.weight",
        "blk.1.ffn_gate_inp.weight",
        ne,
        dim,
        52,
        None,
    );
    b.vec(
        "layers.2.router_biases",
        "blk.1.exp_probs_b.bias",
        det_f32(53, ne, 0.1),
        None,
        None,
    );
    b.mat(
        "layers.2.routed_expert_down_proj.weight",
        "blk.1.ffn_latent_down.weight",
        lat,
        dim,
        54,
        None,
    );
    b.vec(
        "layers.2.routed_expert_norm.weight",
        "blk.1.ffn_routed_norm.weight",
        vec![1.0; lat],
        None,
        None,
    );
    b.mat(
        "layers.2.routed_expert_up_proj.weight",
        "blk.1.ffn_latent_up.weight",
        dim,
        lat,
        55,
        None,
    );
    b.mat(
        "layers.2.shared_experts.w1.weight",
        "blk.1.ffn_up_shexp.weight",
        eh,
        dim,
        56,
        None,
    );
    b.mat(
        "layers.2.shared_experts.w2.weight",
        "blk.1.ffn_down_shexp.weight",
        dim,
        eh,
        57,
        None,
    );

    // Routed experts: split MXFP4 in Safetensors, stacked 3D MXFP4 in GGUF.
    let mut up_exps_mxfp4 = Vec::new();
    let mut dn_exps_mxfp4 = Vec::new();
    let mut up_exps_q8 = Vec::new();
    let mut dn_exps_q8 = Vec::new();
    let det_mxfp4 = |seed: u64, rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>) {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa_1234;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            (s >> 56) as u8
        };
        let w = (0..rows * (cols / 2)).map(|_| next()).collect();
        let sc = (0..rows * (cols / 32))
            .map(|_| 121 + (next() % 5))
            .collect();
        (w, sc)
    };
    for eid in 0..ne {
        let (w1, s1) = det_mxfp4(100 + eid as u64 * 2, eh, lat);
        b.st.insert(
            format!("layers.2.experts.{eid}.w1.weight"),
            ("U8", vec![eh, lat / 2], w1.clone()),
        );
        b.st.insert(
            format!("layers.2.experts.{eid}.w1.weight_scale"),
            ("U8", vec![eh, lat / 32], s1.clone()),
        );
        up_exps_mxfp4.extend_from_slice(&pack_ggml_mxfp4(&w1, &s1, eh, lat));
        up_exps_q8.extend_from_slice(&to_q8_0_bytes(&det_f32(
            100 + eid as u64 * 2,
            eh * lat,
            0.2,
        )));

        let (w2, s2) = det_mxfp4(101 + eid as u64 * 2, lat, eh);
        b.st.insert(
            format!("layers.2.experts.{eid}.w2.weight"),
            ("U8", vec![lat, eh / 2], w2.clone()),
        );
        b.st.insert(
            format!("layers.2.experts.{eid}.w2.weight_scale"),
            ("U8", vec![lat, eh / 32], s2.clone()),
        );
        dn_exps_mxfp4.extend_from_slice(&pack_ggml_mxfp4(&w2, &s2, lat, eh));
        dn_exps_q8.extend_from_slice(&to_q8_0_bytes(&det_f32(
            101 + eid as u64 * 2,
            lat * eh,
            0.2,
        )));
    }
    for list in [&mut b.exact, &mut b.q8] {
        list.push(RawTensorSpec {
            name: "blk.1.ffn_up_exps.weight".into(),
            shape: vec![ne, eh, lat],
            ty: GgmlType::MXFP4,
            data: up_exps_mxfp4.clone(),
        });
        list.push(RawTensorSpec {
            name: "blk.1.ffn_down_exps.weight".into(),
            shape: vec![ne, lat, eh],
            ty: GgmlType::MXFP4,
            data: dn_exps_mxfp4.clone(),
        });
    }

    // Write Safetensors checkpoint
    let mut st_hdr = serde_json::Map::new();
    let mut st_data = Vec::new();
    let mut weight_map = serde_json::Map::new();
    for (name, (dtype, shape, bytes)) in &b.st {
        let start = st_data.len();
        st_data.extend_from_slice(bytes);
        let end = st_data.len();
        st_hdr.insert(
            name.clone(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
        weight_map.insert(
            name.clone(),
            serde_json::Value::String("consolidated-00001.safetensors".into()),
        );
    }
    let st_hdr_bytes = serde_json::to_vec(&st_hdr).unwrap();
    let mut sf = File::create(st_dir.join("consolidated-00001.safetensors")).unwrap();
    sf.write_all(&(st_hdr_bytes.len() as u64).to_le_bytes())
        .unwrap();
    sf.write_all(&st_hdr_bytes).unwrap();
    sf.write_all(&st_data).unwrap();
    fs::write(
        st_dir.join("consolidated.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    fs::write(
        st_dir.join("params.json"),
        serde_json::to_vec(&serde_json::json!({
            "dim": dim, "n_layers": pattern.len(), "head_dim": head_dim, "hidden_dim": hidden_dim,
            "n_heads": n_heads, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": vocab_size,
            "tied_embeddings": false, "max_position_embeddings": 1024, "nope": "nope",
            "dsa": { "topk": 4, "n_heads": ih, "head_dim": id, "rope_head_dim": 0, "norm_eps": 1e-6 },
            "moe": {
                "num_experts": ne, "num_experts_per_tok": topk_exp, "routed_scale": 1.5,
                "expert_hidden_dim": eh, "num_shared_experts": 1, "expert_latent_dim": lat,
                "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
                "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true, "router_bias_space": "score"
            },
            "hybrid_layer_pattern": pattern, "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": h, "n_v_heads": h, "qk_head_dim": d, "v_head_dim": v,
                "conv_kernel_size": k, "output_gate": "mamba2",
                "decay": { "activation": "softplus", "lower_bound": null }, "num_householder": r
            },
            "residual": { "wide_residual": {
                "num_residuals": n_streams, "wide_embedding": false,
                "retention": { "max_forget": max_forget }
            }},
            "converted": { "PackMxfp4RoutedExperts": true }
        }))
        .unwrap(),
    )
    .unwrap();

    let kv = minimal_nemochonk_kvs(dim, head_dim, n_heads, hidden_dim, vocab_size);

    let exact_gguf_path = gguf_dir.join("nemochonk-exact.gguf");
    write_gguf_file(&exact_gguf_path, &kv.bytes, kv.count, &b.exact);

    let sharded_dir = temp_dir("gguf_sharded");
    let split = b.q8.len() / 2;
    write_gguf_file(
        &sharded_dir.join("nemochonk-q8-00001-of-00002.gguf"),
        &kv.bytes,
        kv.count,
        &b.q8[..split],
    );
    write_gguf_file(
        &sharded_dir.join("nemochonk-q8-00002-of-00002.gguf"),
        &[],
        0,
        &b.q8[split..],
    );

    // Non-MXFP4 routed experts must be rejected upfront.
    let bad_exp_path = gguf_dir.join("nemochonk-non-mxfp4-experts.gguf");
    write_gguf_file(
        &bad_exp_path,
        &kv.bytes,
        kv.count,
        &[
            RawTensorSpec {
                name: "blk.1.ffn_up_exps.weight".into(),
                shape: vec![ne, eh, lat],
                ty: GgmlType::Q8_0,
                data: up_exps_q8,
            },
            RawTensorSpec {
                name: "blk.1.ffn_down_exps.weight".into(),
                shape: vec![ne, lat, eh],
                ty: GgmlType::Q8_0,
                data: dn_exps_q8,
            },
        ],
    );
    let bad_err = GgufStore::open(&bad_exp_path).err().unwrap();
    assert!(
        format!("{bad_err:#}").contains("unsupported expert quantization 'Q8_0'"),
        "unexpected error for non-MXFP4 experts: {bad_err:#}"
    );

    // Non-diagonal hc_attn_mix must be rejected when loaded.
    let mut bad_diag = b.exact.clone();
    let mix = bad_diag
        .iter_mut()
        .find(|t| t.name == "blk.0.hc_attn_mix.weight")
        .unwrap();
    let mut non_diag = vec![0.0f32; n_streams * n_streams];
    for i in 0..n_streams {
        non_diag[i * n_streams + i] = 0.95;
    }
    non_diag[1] = 0.25; // off-diagonal
    mix.data = to_f32_bytes(&non_diag);
    let bad_diag_path = gguf_dir.join("nemochonk-nondiag.gguf");
    write_gguf_file(&bad_diag_path, &kv.bytes, kv.count, &bad_diag);
    let bad_diag_store = GgufStore::open(&bad_diag_path).unwrap();
    let diag_err = bad_diag_store
        .load_f32_vec(
            "layers.0.attention_connection.writer.discount.retention_logit",
            &[n_streams],
        )
        .unwrap_err();
    assert!(
        format!("{diag_err:#}").contains("non-diagonal entry"),
        "unexpected error for non-diagonal hc_mix: {diag_err:#}"
    );

    // 1. Open checkpoints and validate metadata, tokenizer, sharding, and store invariants
    //    (runs everywhere, including headless CI runners without a Metal GPU).
    let st_store = WeightSource::open(&st_dir, LoadMode::RamFNoCache).unwrap();
    let g_store = WeightSource::open(&exact_gguf_path, LoadMode::RamFNoCache).unwrap();
    assert!(g_store.is_gguf());
    assert!(g_store.gguf().unwrap().quantized_trunk_dtypes().is_empty());
    let mmap_err = MmapExpertStore::new(&g_store, &[2], ne, lat, eh)
        .err()
        .unwrap();
    assert!(format!("{mmap_err:#}").contains("does not support GGUF"));

    let g_tok = TekkenTokenizer::from_source(&g_store, &exact_gguf_path).unwrap();
    assert_eq!(g_tok.num_special_tokens, 6);
    assert_eq!(g_tok.vocab_size, vocab_size);
    // `[THINK]` (USER_DEFINED / is_control=false) must be preserved when skip_special_tokens=true.
    assert_eq!(g_tok.decode(&[4, 6 + 0x20], true), "[THINK] ");
    // Out-of-bounds expert_id must be rejected cleanly.
    assert!(g_store
        .gguf()
        .unwrap()
        .expert_slice_loc(1, ne, ne, lat, eh)
        .is_err());

    let q8_store = WeightSource::open(&sharded_dir, LoadMode::RamFNoCache).unwrap();
    assert_eq!(q8_store.shard_count(), 2);
    assert_eq!(
        q8_store.gguf().unwrap().quantized_trunk_dtypes(),
        vec!["Q8_0"]
    );

    // Some GGML writers pad every tensor to four axes. The payload and logits are identical.
    let padded_path = gguf_dir.join("nemochonk-q8-padded.gguf");
    for t in &mut b.q8 {
        while t.shape.len() < 4 {
            t.shape.insert(0, 1);
        }
    }
    write_gguf_file(&padded_path, &kv.bytes, kv.count, &b.q8);
    let padded_store = WeightSource::open(&padded_path, LoadMode::RamFNoCache).unwrap();

    // 2. End-to-end forward-pass logits parity on Direct Metal 3/4 (when a Metal GPU is available).
    if crate::metal::init_metal() {
        assert!(crate::metal::configure_model_shapes(
            h as u32,
            n_heads as u32,
            ih as u32
        ));

        let st_model = load_metal_model(&st_store, &st_dir, ne, lat, eh);
        let mut st_state = st_model.new_state(16).unwrap();
        let st_logits = st_model
            .forward_token(5, &mut st_state, true, None)
            .unwrap()
            .unwrap()
            .to_vec();

        let g_model = load_metal_model(&g_store, &exact_gguf_path, ne, lat, eh);
        let mut g_state = g_model.new_state(16).unwrap();
        let g_logits = g_model
            .forward_token(5, &mut g_state, true, None)
            .unwrap()
            .unwrap()
            .to_vec();
        for (i, (&a, &b)) in st_logits.iter().zip(g_logits.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5,
                "logit mismatch at {i}: safetensors={a} vs gguf={b}"
            );
        }

        let q8_model = load_metal_model(&q8_store, &sharded_dir, ne, lat, eh);
        let mut q8_state = q8_model.new_state(16).unwrap();
        let q8_logits = q8_model
            .forward_token(5, &mut q8_state, true, None)
            .unwrap()
            .unwrap()
            .to_vec();
        let max_diff = st_logits
            .iter()
            .zip(&q8_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dot: f32 = st_logits.iter().zip(&q8_logits).map(|(a, b)| a * b).sum();
        let n1: f32 = st_logits.iter().map(|a| a * a).sum::<f32>().sqrt();
        let n2: f32 = q8_logits.iter().map(|b| b * b).sum::<f32>().sqrt();
        let cos = dot / (n1 * n2).max(1e-12);
        assert!(
            cos > 0.995 && max_diff < 0.25,
            "Q8_0 sharded GGUF diverged too far from reference: cos={cos:.6}, max_diff={max_diff}"
        );

        let padded_model = load_metal_model(&padded_store, &padded_path, ne, lat, eh);
        let mut padded_state = padded_model.new_state(16).unwrap();
        let padded_logits = padded_model
            .forward_token(5, &mut padded_state, true, None)
            .unwrap()
            .unwrap();
        assert_eq!(padded_logits, q8_logits);
    }

    // 4. Prefix-cache & 1-blob fingerprints must distinguish different GGUFs (even same name+size).
    let fp_st = HiStatePrefixCache::compute_model_fingerprint(&st_dir);
    let fp_exact = HiStatePrefixCache::compute_model_fingerprint(&exact_gguf_path);
    let fp_sharded = HiStatePrefixCache::compute_model_fingerprint(&sharded_dir);
    assert_ne!(fp_exact, fp_st);
    assert_ne!(fp_exact, fp_sharded);
    assert_ne!(fp_sharded, fp_st);

    let alt_dir = temp_dir("gguf_same_name_size");
    let alt_path = alt_dir.join("nemochonk-exact.gguf");
    let mut exact_bytes = fs::read(&exact_gguf_path).unwrap();
    // Modify `expert_weights_scale` (1.5 -> 1.25) inside the header while preserving filename+size.
    let needle = 1.5f32.to_le_bytes();
    let repl = 1.25f32.to_le_bytes();
    let pos = exact_bytes
        .windows(4)
        .position(|w| w == needle)
        .expect("find 1.5f32 in header");
    exact_bytes[pos..pos + 4].copy_from_slice(&repl);
    fs::write(&alt_path, &exact_bytes).unwrap();
    assert_eq!(
        fs::metadata(&alt_path).unwrap().len(),
        fs::metadata(&exact_gguf_path).unwrap().len()
    );
    let fp_alt = HiStatePrefixCache::compute_model_fingerprint(&alt_path);
    assert_ne!(
        fp_alt, fp_exact,
        "same-name same-size GGUFs with different headers must not collide in prefix cache"
    );
    let alt_store = WeightSource::open(&alt_path, LoadMode::RamFNoCache).unwrap();
    assert_ne!(
        ExpertBlobFile::fingerprint(&alt_store),
        ExpertBlobFile::fingerprint(&g_store),
        "same-name same-size GGUFs with different headers must not collide in 1-blob expert cache"
    );

    // Same-name, same-size GGUFs with IDENTICAL first 64 KiB + metadata but differing tail weights
    // (as happens with two fine-tunes of the same base model) must also produce distinct hashes.
    let tail_a_dir = temp_dir("gguf_tail_a");
    let tail_b_dir = temp_dir("gguf_tail_b");
    let tail_a = tail_a_dir.join("model.gguf");
    let tail_b = tail_b_dir.join("model.gguf");
    let mut padded = fs::read(&exact_gguf_path).unwrap();
    let pad_len = (160 * 1024usize).max(padded.len() + 64 * 1024);
    padded.resize(pad_len, 0x11);
    fs::write(&tail_a, &padded).unwrap();
    let last = padded.len() - 1;
    padded[last] ^= 0xFF;
    fs::write(&tail_b, &padded).unwrap();
    assert_eq!(
        &fs::read(&tail_a).unwrap()[..65536],
        &fs::read(&tail_b).unwrap()[..65536]
    );
    assert_ne!(
        HiStatePrefixCache::compute_model_fingerprint(&tail_a),
        HiStatePrefixCache::compute_model_fingerprint(&tail_b),
        "identical-head GGUFs differing only in tail payload must not collide in prefix cache"
    );
    let ta_store = WeightSource::open(&tail_a, LoadMode::RamFNoCache).unwrap();
    let tb_store = WeightSource::open(&tail_b, LoadMode::RamFNoCache).unwrap();
    assert_ne!(
        ExpertBlobFile::fingerprint(&ta_store),
        ExpertBlobFile::fingerprint(&tb_store),
        "identical-head GGUFs differing only in tail payload must not collide in 1-blob cache"
    );

    let _ = fs::remove_dir_all(&st_dir);
    let _ = fs::remove_dir_all(&gguf_dir);
    let _ = fs::remove_dir_all(&sharded_dir);
    let _ = fs::remove_dir_all(&alt_dir);
    let _ = fs::remove_dir_all(&tail_a_dir);
    let _ = fs::remove_dir_all(&tail_b_dir);
}

#[test]
fn rejects_unsupported_gguf_architecture_and_metadata_invariants() {
    let dir = temp_dir("bad_meta");

    let llama_path = dir.join("llama.gguf");
    let mut kv = KvBuilder::new();
    kv.str("general.architecture", "llama");
    write_gguf_file(&llama_path, &kv.bytes, kv.count, &[]);
    let err = GgufStore::open(&llama_path).err().unwrap();
    assert!(format!("{err:#}").contains("unsupported GGUF architecture 'llama'"));

    // value_length != key_length rejected
    let vlen_path = dir.join("bad_vlen.gguf");
    let mut kv = KvBuilder::new();
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", 2);
    kv.u32("nemochonk.embedding_length", 32);
    kv.u32("nemochonk.attention.key_length", 16);
    kv.u32("nemochonk.attention.value_length", 32);
    write_gguf_file(&vlen_path, &kv.bytes, kv.count, &[]);
    let err = GgufStore::open(&vlen_path).err().unwrap();
    assert!(format!("{err:#}").contains("value_length (32) != key_length (16)"));

    // expert_gating_func != 2 rejected
    let gate_path = dir.join("bad_gate.gguf");
    let mut kv = KvBuilder::new();
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", 2);
    kv.u32("nemochonk.embedding_length", 32);
    kv.u32("nemochonk.attention.key_length", 16);
    kv.u32("nemochonk.expert_gating_func", 1);
    write_gguf_file(&gate_path, &kv.bytes, kv.count, &[]);
    let err = GgufStore::open(&gate_path).err().unwrap();
    assert!(format!("{err:#}").contains("expert_gating_func=1"));

    // Directory with only an auxiliary mmproj GGUF must not be treated as a model dir.
    let aux_dir = temp_dir("only_mmproj");
    fs::write(aux_dir.join("mmproj-BF16.gguf"), b"GGUF").unwrap();
    assert!(!is_gguf_path(&aux_dir));
    assert!(discover_gguf_shards(&aux_dir).is_err());

    // Unsloth 1-level quant subdirectory layout with uppercase `.GGUF` + root mmproj must resolve.
    let unsloth_dir = temp_dir("unsloth_subdir");
    fs::write(unsloth_dir.join("mmproj-BF16.gguf"), b"GGUF").unwrap();
    let quant_sub = unsloth_dir.join("UD-Q4_K_XL");
    fs::create_dir_all(&quant_sub).unwrap();
    let s1 = quant_sub.join("NemoChonk-00001-of-00002.GGUF");
    let s2 = quant_sub.join("NemoChonk-00002-of-00002.GGUF");
    fs::write(&s1, b"GGUF").unwrap();
    fs::write(&s2, b"GGUF").unwrap();
    assert!(is_gguf_path(&unsloth_dir));
    assert_eq!(discover_gguf_shards(&unsloth_dir).unwrap(), vec![s1, s2]);

    // Huge block_count must fail cleanly without OOM.
    let huge_blocks_path = dir.join("huge_blocks.gguf");
    let mut kv = KvBuilder::new();
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", u32::MAX);
    write_gguf_file(&huge_blocks_path, &kv.bytes, kv.count, &[]);
    assert!(GgufStore::open(&huge_blocks_path).is_err());

    // Heterogeneous head_count_kv must be rejected instead of silently keeping last entry.
    let hetero_path = dir.join("hetero_kv.gguf");
    let mut kv = KvBuilder::new();
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", 2);
    kv.u32("nemochonk.embedding_length", 32);
    kv.u32("nemochonk.attention.head_count", 2);
    kv.u32("nemochonk.attention.key_length", 16);
    kv.u32_arr("nemochonk.attention.head_count_kv", &[4, 1]);
    kv.u32_arr("nemochonk.feed_forward_length", &[64, 0]);
    kv.u32_arr("nemochonk.expert_feed_forward_length", &[0, 64]);
    write_gguf_file(&hetero_path, &kv.bytes, kv.count, &[]);
    let err = GgufStore::open(&hetero_path).err().unwrap();
    assert!(format!("{err:#}").contains("heterogeneous"));

    // GgmlType::row_bytes must catch multiplication overflow cleanly.
    assert!(GgmlType::F64.row_bytes((usize::MAX / 8) + 1).is_err());

    // Non-MXFP4 MTP (`nextn`) experts must disable embedded MTP gracefully while keeping trunk valid.
    let mtp_dir = temp_dir("mtp_non_mxfp4");
    let mtp_path = mtp_dir.join("nemochonk-mtp-bf16.gguf");
    let mut kv = KvBuilder::new();
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", 3); // 2 trunk + 1 nextn
    kv.u32("nemochonk.nextn_predict_layers", 1);
    kv.u32("nemochonk.embedding_length", 32);
    kv.u32("nemochonk.context_length", 1024);
    kv.u32("nemochonk.vocab_size", 64);
    kv.u32("nemochonk.attention.head_count", 2);
    kv.u32("nemochonk.attention.key_length", 16);
    kv.u32_arr("nemochonk.attention.head_count_kv", &[0, 1, 1]);
    kv.u32_arr("nemochonk.feed_forward_length", &[64, 0, 0]);
    kv.u32_arr("nemochonk.expert_feed_forward_length", &[0, 64, 64]);
    kv.f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5);
    kv.u32("nemochonk.attention.indexer.head_count", 2);
    kv.u32("nemochonk.attention.indexer.key_length", 16);
    kv.u32("nemochonk.attention.indexer.top_k", 4);
    kv.u32("nemochonk.expert_count", 4);
    kv.u32("nemochonk.expert_used_count", 2);
    kv.u32("nemochonk.moe_latent_size", 32);
    kv.u32("nemochonk.ssm.group_count", 2);
    kv.u32("nemochonk.ssm.state_size", 8);
    kv.u32("nemochonk.ssm.inner_size", 16);
    let mtp_exp_q8 = to_q8_0_bytes(&det_f32(77, 4 * 64 * 32, 0.2));
    write_gguf_file(
        &mtp_path,
        &kv.bytes,
        kv.count,
        &[RawTensorSpec {
            name: "blk.2.ffn_up_exps.weight".into(),
            shape: vec![4, 64, 32],
            ty: GgmlType::Q8_0,
            data: mtp_exp_q8,
        }],
    );
    let mtp_store = GgufStore::open(&mtp_path).unwrap();
    assert!(mtp_store.mtp_block_id().is_none());
    assert!(mtp_store.extract_params().unwrap().mtp.is_none());

    // Tiered GGUF rare-token embedding lookups must be bit-identical between cache miss and hit.
    let emb_vocab = EmbeddingTable::HOT_PREFIX_ROWS + 2;
    let emb_dim = 32usize;
    let emb_vals = det_f32(99, emb_vocab * emb_dim, 0.5);
    let emb_q8 = to_q8_0_bytes(&emb_vals);
    let emb_path = dir.join("tiered_emb_q8.gguf");
    let kv = minimal_nemochonk_kvs(emb_dim, 16, 2, 64, emb_vocab);
    write_gguf_file(
        &emb_path,
        &kv.bytes,
        kv.count,
        &[RawTensorSpec {
            name: "token_embd.weight".into(),
            shape: vec![emb_vocab, emb_dim],
            ty: GgmlType::Q8_0,
            data: emb_q8,
        }],
    );
    let emb_ws = WeightSource::open(&emb_path, LoadMode::RamFNoCache).unwrap();
    let emb_tbl =
        EmbeddingTable::from_store_tiered(&emb_ws, "tok_embeddings.weight", emb_vocab, emb_dim)
            .unwrap();
    let rare_id = EmbeddingTable::HOT_PREFIX_ROWS + 1;
    let mut miss_out = vec![0.0f32; emb_dim];
    let mut hit_out = vec![0.0f32; emb_dim];
    emb_tbl.lookup_f32(rare_id, &mut miss_out).unwrap();
    emb_tbl.lookup_f32(rare_id, &mut hit_out).unwrap();
    assert_eq!(
        miss_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        hit_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "tiered GGUF rare-token miss and cache hit must be bit-identical"
    );

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&aux_dir);
    let _ = fs::remove_dir_all(&unsloth_dir);
    let _ = fs::remove_dir_all(&mtp_dir);
}

#[test]
fn gguf_4d_padded_shapes_match_llama_gguf_split() {
    let dir = temp_dir("gguf_4d_padded");
    let path = dir.join("padded4d.gguf");

    let (dim, head_dim, n_heads, hidden_dim, vocab_size) = (32, 16, 2, 64, 64);
    let (h, d, v, r, k) = (24usize, 128usize, 64usize, 3usize, 4usize);
    let (ne, lat, eh) = (4usize, 32usize, 64usize);
    let total_conv_ch = h * d + h * r * d + h * r * v;

    let kv = minimal_nemochonk_kvs(dim, head_dim, n_heads, hidden_dim, vocab_size);

    let norm_vals = det_f32(1, dim, 1.0);
    let mix_vals = vec![0.91f32, 0.0, 0.0, 0.0, 0.92, 0.0, 0.0, 0.0, 0.93];
    let emb_q8 = to_q8_0_bytes(&det_f32(2, vocab_size * dim, 0.5));
    let conv_vals = det_f32(3, total_conv_ch * k, 0.25);

    let w1_raw = vec![0x35u8; ne * eh * (lat / 2)];
    let s1_raw = vec![127u8; ne * eh * (lat / 32)];
    let w2_raw = vec![0x71u8; ne * lat * (eh / 2)];
    let s2_raw = vec![128u8; ne * lat * (eh / 32)];
    let up_mxfp4 = pack_ggml_mxfp4(&w1_raw, &s1_raw, ne * eh, lat);
    let dn_mxfp4 = pack_ggml_mxfp4(&w2_raw, &s2_raw, ne * lat, eh);

    // Every tensor is serialized with `n_dims = 4` (trailing `ne[i] == 1` padding), matching
    // `llama-gguf-split` / Unsloth `UD-Q4_K_XL` and `UD-Q8_K_XL` shards.
    let tensors = vec![
        RawTensorSpec {
            name: "output_norm.weight".into(),
            shape: vec![1, 1, 1, dim],
            ty: GgmlType::F32,
            data: to_f32_bytes(&norm_vals),
        },
        RawTensorSpec {
            name: "blk.0.hc_attn_mix.weight".into(),
            shape: vec![1, 1, 3, 3],
            ty: GgmlType::F32,
            data: to_f32_bytes(&mix_vals),
        },
        RawTensorSpec {
            name: "token_embd.weight".into(),
            shape: vec![1, 1, vocab_size, dim],
            ty: GgmlType::Q8_0,
            data: emb_q8,
        },
        RawTensorSpec {
            name: "blk.0.ssm_conv1d.weight".into(),
            shape: vec![1, 1, total_conv_ch, k],
            ty: GgmlType::F32,
            data: to_f32_bytes(&conv_vals),
        },
        RawTensorSpec {
            name: "blk.1.ffn_up_exps.weight".into(),
            shape: vec![1, ne, eh, lat],
            ty: GgmlType::MXFP4,
            data: up_mxfp4,
        },
        RawTensorSpec {
            name: "blk.1.ffn_down_exps.weight".into(),
            shape: vec![1, ne, lat, eh],
            ty: GgmlType::MXFP4,
            data: dn_mxfp4,
        },
    ];
    write_gguf_file(&path, &kv.bytes, kv.count, &tensors);

    let ws = WeightSource::open(&path, LoadMode::RamFNoCache).unwrap();
    let g = ws.gguf().unwrap();

    // Parsed shapes strip trailing GGUF `ne == 1` padding down to canonical row-major rank.
    assert_eq!(g.get_tensor("output_norm.weight").unwrap().shape, vec![dim]);
    assert_eq!(
        g.get_tensor("blk.0.hc_attn_mix.weight").unwrap().shape,
        vec![3, 3]
    );
    assert_eq!(
        g.get_tensor("token_embd.weight").unwrap().shape,
        vec![vocab_size, dim]
    );
    assert_eq!(
        g.get_tensor("blk.1.ffn_up_exps.weight").unwrap().shape,
        vec![ne, eh, lat]
    );
    assert_eq!(
        g.get_tensor("blk.1.ffn_down_exps.weight").unwrap().shape,
        vec![ne, lat, eh]
    );

    // Every loader path succeeds on 4D-padded tensors.
    assert_eq!(g.load_f32_vec("norm.weight", &[dim]).unwrap(), norm_vals);
    assert_eq!(
        g.load_f32_vec(
            "layers.0.attention_connection.writer.discount.retention_logit",
            &[3]
        )
        .unwrap(),
        vec![0.91, 0.92, 0.93]
    );
    let _ = g
        .load_bf16_raw("tok_embeddings.weight", vocab_size, dim)
        .unwrap();
    let _ = ws
        .bf16_matrix_shaped(
            "tok_embeddings.weight",
            &[vocab_size, dim],
            vocab_size,
            dim,
            false,
        )
        .unwrap();
    let mut row_out = vec![0.0f32; dim];
    g.read_row_f32("tok_embeddings.weight", vocab_size - 1, dim, &mut row_out)
        .unwrap();
    let (q_c, k_c, v_c) = g.load_gdp_conv1d_qkv(0, h, d, v, r, k).unwrap();
    assert_eq!(q_c.len(), h * d * k);
    assert_eq!(k_c.len(), h * r * d * k);
    assert_eq!(v_c.len(), h * r * v * k);

    let (s1, s2) = g.expert_slice_loc(1, 2, ne, lat, eh).unwrap();
    let mut dst_w1 = vec![0u8; eh * (lat / 2)];
    let mut dst_s1 = vec![0u8; eh * (lat / 32)];
    g.read_expert_slice_mxfp4(&s1, &mut dst_w1, &mut dst_s1)
        .unwrap();
    assert!(dst_w1.iter().all(|&b| b == 0x35));
    assert!(dst_s1.iter().all(|&b| b == 127));
    let mut dst_w2 = vec![0u8; lat * (eh / 2)];
    let mut dst_s2 = vec![0u8; lat * (eh / 32)];
    g.read_expert_slice_mxfp4(&s2, &mut dst_w2, &mut dst_s2)
        .unwrap();
    assert!(dst_w2.iter().all(|&b| b == 0x71));
    assert!(dst_s2.iter().all(|&b| b == 128));

    // Genuine leading-1 expected shapes match trimmed tensors, while inner/trailing-1
    // dimension mismatches are still rejected.
    let t_1d = g.get_tensor("output_norm.weight").unwrap();
    assert!(t_1d.shape_matches(&[1, dim]));
    assert!(t_1d.shape_matches(&[1, 1, dim]));
    assert!(!t_1d.shape_matches(&[dim, 1]));
    let t_3d = g.get_tensor("blk.1.ffn_up_exps.weight").unwrap();
    assert!(t_3d.shape_matches(&[1, ne, eh, lat]));
    assert!(!t_3d.shape_matches(&[ne, lat, eh]));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn gguf_sidecar_mtp_and_vision_discovery_loading_and_validation() {
    let root = temp_dir("gguf_sidecars");
    let quant_dir = root.join("UD-Q8_K_XL");
    let mtp_dir = root.join("mtp");
    fs::create_dir_all(&quant_dir).unwrap();
    fs::create_dir_all(&mtp_dir).unwrap();

    let (dim, head_dim, n_heads, hidden_dim, vocab_size) = (32, 16, 2, 64, 64);
    let (ne, lat, eh) = (4usize, 32usize, 64usize);
    let (vd, vinter, vheads, vps, vs) = (16usize, 32usize, 4usize, 4usize, 2usize);

    // Build main GGUF in Unsloth quant subdirectory (`UD-Q8_K_XL/`), without embedded MTP/vision.
    let main_path = quant_dir.join("NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL.gguf");
    let mut main_kv = minimal_nemochonk_kvs(dim, head_dim, n_heads, hidden_dim, vocab_size);
    main_kv.str("general.name", "NemoChonk-Nano-95B-A7B-Preview");
    main_kv.str("general.quantized_by", "Unsloth");
    main_kv.str("general.repo_url", "https://huggingface.co/unsloth");
    let main_emb_vals = det_f32(11, vocab_size * dim, 0.5);
    let main_emb_bf16 = to_bf16_bytes(&main_emb_vals);
    let main_out_bf16 = to_bf16_bytes(&det_f32(12, vocab_size * dim, 0.5));
    write_gguf_file(
        &main_path,
        &main_kv.bytes,
        main_kv.count,
        &[
            RawTensorSpec {
                name: "token_embd.weight".into(),
                shape: vec![vocab_size, dim],
                ty: GgmlType::BF16,
                data: main_emb_bf16.clone(),
            },
            RawTensorSpec {
                name: "output.weight".into(),
                shape: vec![vocab_size, dim],
                ty: GgmlType::BF16,
                data: main_out_bf16,
            },
        ],
    );

    // 1. Without sidecars: MTP & vision are absent, and repo/dir hints are populated.
    let base_ws = WeightSource::open(&quant_dir, LoadMode::RamFNoCache).unwrap();
    let base_g = base_ws.gguf().unwrap();
    assert!(base_g.mtp_block_id().is_none());
    assert!(base_g.mtp_sidecar_path().is_none());
    assert!(base_g.vision_sidecar_path().is_none());
    let base_params = base_g.extract_params().unwrap();
    assert!(base_params.mtp.is_none());
    assert!(base_params.vision_encoder.is_none());
    assert_eq!(
        base_g.suggested_hf_repo().as_deref(),
        Some("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF")
    );
    assert_eq!(base_g.sidecar_download_dir(), Some(root.as_path()));
    let base_blob_fp = ExpertBlobFile::fingerprint(&base_ws);

    // 2. Add a Pixtral `mmproj-BF16.gguf` + a lower-priority `mmproj-F16.gguf` + a mismatched-dim
    //    `mmproj-wrong-BF16.gguf` at the repo root.
    let build_mmproj = |path: &Path, proj_dim: usize, blk_ty: GgmlType, seed: u64| {
        let mut vkv = KvBuilder::new();
        vkv.str("general.architecture", "clip");
        vkv.str("general.type", "mmproj");
        vkv.bool("clip.has_vision_encoder", true);
        vkv.str("clip.projector_type", "pixtral");
        vkv.u32("clip.vision.projection_dim", proj_dim as u32);
        vkv.u32("clip.vision.image_size", 32);
        vkv.u32("clip.vision.preproc_image_size", 32);
        vkv.u32("clip.vision.patch_size", vps as u32);
        vkv.u32("clip.vision.embedding_length", vd as u32);
        vkv.u32("clip.vision.feed_forward_length", vinter as u32);
        vkv.u32("clip.vision.block_count", 1);
        vkv.u32("clip.vision.attention.head_count", vheads as u32);
        vkv.u32("clip.vision.spatial_merge_size", vs as u32);
        vkv.f32("clip.rope.freq_base", 10000.0);

        let patch_vals = det_f32(seed, vd * 3 * vps * vps, 0.25);
        let pre_ln = det_f32(seed + 1, vd, 1.0);
        let mm_norm = det_f32(seed + 2, vd, 1.0);
        let pm_vals = det_f32(seed + 3, vd * vd * vs * vs, 0.2);
        let w_in_vals = det_f32(seed + 4, proj_dim * vd, 0.2);
        let w_out_vals = det_f32(seed + 5, proj_dim * proj_dim, 0.2);
        let attn_vals = det_f32(seed + 6, vd * vd, 0.2);
        let ffn_up_vals = det_f32(seed + 7, vinter * vd, 0.2);
        let ffn_dn_vals = det_f32(seed + 8, vd * vinter, 0.2);
        let ln_vals = det_f32(seed + 9, vd, 1.0);

        let encode_mat = |vals: &[f32]| -> Vec<u8> {
            match blk_ty {
                GgmlType::BF16 => to_bf16_bytes(vals),
                GgmlType::F32 => to_f32_bytes(vals),
                _ => to_bf16_bytes(vals),
            }
        };

        write_gguf_file(
            path,
            &vkv.bytes,
            vkv.count,
            &[
                RawTensorSpec {
                    name: "v.patch_embd.weight".into(),
                    shape: vec![vd, 3, vps, vps],
                    ty: GgmlType::F32,
                    data: to_f32_bytes(&patch_vals),
                },
                RawTensorSpec {
                    name: "v.pre_ln.weight".into(),
                    shape: vec![vd],
                    ty: GgmlType::F32,
                    data: to_f32_bytes(&pre_ln),
                },
                RawTensorSpec {
                    name: "mm.input_norm.weight".into(),
                    shape: vec![vd],
                    ty: GgmlType::F32,
                    data: to_f32_bytes(&mm_norm),
                },
                RawTensorSpec {
                    name: "mm.patch_merger.weight".into(),
                    shape: vec![vd, vd * vs * vs],
                    ty: GgmlType::F32,
                    data: to_f32_bytes(&pm_vals),
                },
                RawTensorSpec {
                    name: "mm.1.weight".into(),
                    shape: vec![proj_dim, vd],
                    ty: blk_ty,
                    data: encode_mat(&w_in_vals),
                },
                RawTensorSpec {
                    name: "mm.2.weight".into(),
                    shape: vec![proj_dim, proj_dim],
                    ty: blk_ty,
                    data: encode_mat(&w_out_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.ln1.weight".into(),
                    shape: vec![vd],
                    ty: GgmlType::F32,
                    data: to_f32_bytes(&ln_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.ln2.weight".into(),
                    shape: vec![vd],
                    ty: GgmlType::F32,
                    data: to_f32_bytes(&ln_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.attn_q.weight".into(),
                    shape: vec![vd, vd],
                    ty: blk_ty,
                    data: encode_mat(&attn_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.attn_k.weight".into(),
                    shape: vec![vd, vd],
                    ty: blk_ty,
                    data: encode_mat(&attn_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.attn_v.weight".into(),
                    shape: vec![vd, vd],
                    ty: blk_ty,
                    data: encode_mat(&attn_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.attn_out.weight".into(),
                    shape: vec![vd, vd],
                    ty: blk_ty,
                    data: encode_mat(&attn_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.ffn_gate.weight".into(),
                    shape: vec![vinter, vd],
                    ty: blk_ty,
                    data: encode_mat(&ffn_up_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.ffn_up.weight".into(),
                    shape: vec![vinter, vd],
                    ty: blk_ty,
                    data: encode_mat(&ffn_up_vals),
                },
                RawTensorSpec {
                    name: "v.blk.0.ffn_down.weight".into(),
                    shape: vec![vd, vinter],
                    ty: blk_ty,
                    data: encode_mat(&ffn_dn_vals),
                },
            ],
        );
        patch_vals
    };

    let wrong_mmproj = root.join("mmproj-00-wrong-BF16.gguf");
    let _ = build_mmproj(&wrong_mmproj, dim + 16, GgmlType::BF16, 100);
    let f16_mmproj = root.join("mmproj-F16.gguf");
    let _ = build_mmproj(&f16_mmproj, dim, GgmlType::F32, 200);
    let bf16_mmproj = root.join("mmproj-BF16.gguf");
    let expected_patch = build_mmproj(&bf16_mmproj, dim, GgmlType::BF16, 300);

    // Vision-only sidecar attaches `mmproj-BF16.gguf` (skipping wrong dim & preferring BF16)
    // and MUST NOT change the 1-blob expert cache fingerprint.
    let vis_ws = WeightSource::open(&quant_dir, LoadMode::RamFNoCache).unwrap();
    let vis_g = vis_ws.gguf().unwrap();
    assert_eq!(vis_g.vision_sidecar_path(), Some(bf16_mmproj.as_path()));
    assert_eq!(ExpertBlobFile::fingerprint(&vis_ws), base_blob_fp);
    let vis_params = vis_g.extract_params().unwrap();
    let vcfg = vis_params.vision_encoder.as_ref().unwrap();
    assert_eq!(vcfg.hidden_size, vd);
    assert_eq!(vcfg.intermediate_size, vinter);
    assert_eq!(vcfg.num_hidden_layers, 1);
    assert_eq!(vcfg.num_attention_heads, vheads);
    assert_eq!(vcfg.patch_size, vps);
    assert_eq!(vcfg.spatial_merge_size, vs);
    assert_eq!(vcfg.num_channels, 3);
    assert!(vcfg.add_pre_mm_projector_layer_norm);

    // 4D `vision_encoder.patch_conv.weight` loads bit-exactly through `bf16_matrix_shaped`.
    let patch_mat = vis_ws
        .bf16_matrix_shaped(
            "vision_encoder.patch_conv.weight",
            &[vd, 3, vps, vps],
            vd,
            3 * vps * vps,
            false,
        )
        .unwrap();
    assert_eq!(patch_mat.bytes(), to_bf16_bytes(&expected_patch));
    let _ = vis_ws
        .bf16_matrix("patch_merger.merging_layer.weight", vd, vd * vs * vs, false)
        .unwrap();
    let _ = vis_ws
        .bf16_matrix("vision_language_adapter.w_in.weight", dim, vd, false)
        .unwrap();
    let _ = vis_ws
        .bf16_matrix("vision_language_adapter.w_out.weight", dim, dim, false)
        .unwrap();
    let _ = vis_ws
        .bf16_matrix(
            "vision_encoder.transformer.layers.0.attention.wq.weight",
            vd,
            vd,
            false,
        )
        .unwrap();
    let _ = vis_ws
        .bf16_matrix(
            "vision_encoder.transformer.layers.0.feed_forward.w1.weight",
            vinter,
            vd,
            false,
        )
        .unwrap();

    // Explicit wrong-dim `--mmproj` must return an error.
    let err = GgufStore::open_with_sidecars(&quant_dir, Some(&wrong_mmproj), None)
        .err()
        .unwrap();
    assert!(format!("{err:#}").contains("projection_dim"));

    // 3. Add MTP sidecars: Q8_0 at repo root, BF16 in `mtp/` subdir, and non-MXFP4 invalid file.
    let build_mtp =
        |path: &Path, exp_ty: GgmlType, trunk_ty: GgmlType, w1_byte: u8, s1_byte: u8| {
            let mut mkv = KvBuilder::new();
            mkv.str("general.architecture", "nemochonk");
            mkv.u32("nemochonk.block_count", 3);
            mkv.u32("nemochonk.nextn_predict_layers", 1);
            mkv.u32("nemochonk.embedding_length", dim as u32);
            mkv.u32("nemochonk.expert_count", ne as u32);
            mkv.u32("nemochonk.moe_latent_size", lat as u32);

            let w1_raw = vec![w1_byte; ne * eh * (lat / 2)];
            let s1_raw = vec![s1_byte; ne * eh * (lat / 32)];
            let w2_raw = vec![0x42u8; ne * lat * (eh / 2)];
            let s2_raw = vec![126u8; ne * lat * (eh / 32)];
            let (up_data, dn_data) = if exp_ty == GgmlType::MXFP4 {
                (
                    pack_ggml_mxfp4(&w1_raw, &s1_raw, ne * eh, lat),
                    pack_ggml_mxfp4(&w2_raw, &s2_raw, ne * lat, eh),
                )
            } else {
                (
                    to_q8_0_bytes(&det_f32(55, ne * eh * lat, 0.2)),
                    to_q8_0_bytes(&det_f32(56, ne * lat * eh, 0.2)),
                )
            };
            let eh_vals = det_f32(70, dim * dim * 2, 0.2);
            let eh_data = if trunk_ty == GgmlType::Q8_0 {
                to_q8_0_bytes(&eh_vals)
            } else {
                to_bf16_bytes(&eh_vals)
            };
            // Include a decoy `token_embd.weight` filled with zeros to verify the main model's
            // embeddings are never overwritten by the sidecar MTP GGUF.
            let decoy_emb = vec![0u8; vocab_size * dim * 2];

            write_gguf_file(
                path,
                &mkv.bytes,
                mkv.count,
                &[
                    RawTensorSpec {
                        name: "token_embd.weight".into(),
                        shape: vec![vocab_size, dim],
                        ty: GgmlType::BF16,
                        data: decoy_emb,
                    },
                    RawTensorSpec {
                        name: "blk.2.nextn.eh_proj.weight".into(),
                        shape: vec![1, 1, dim, dim * 2],
                        ty: trunk_ty,
                        data: eh_data,
                    },
                    RawTensorSpec {
                        name: "blk.2.nextn.enorm.weight".into(),
                        shape: vec![dim],
                        ty: GgmlType::F32,
                        data: to_f32_bytes(&det_f32(71, dim, 1.0)),
                    },
                    RawTensorSpec {
                        name: "blk.2.nextn.hnorm.weight".into(),
                        shape: vec![dim],
                        ty: GgmlType::F32,
                        data: to_f32_bytes(&det_f32(72, dim, 1.0)),
                    },
                    RawTensorSpec {
                        name: "blk.2.nextn.shared_head_norm.weight".into(),
                        shape: vec![dim],
                        ty: GgmlType::F32,
                        data: to_f32_bytes(&det_f32(73, dim, 1.0)),
                    },
                    RawTensorSpec {
                        name: "blk.2.ffn_pre_exp_norm.weight".into(),
                        shape: vec![dim],
                        ty: GgmlType::F32,
                        data: to_f32_bytes(&det_f32(74, dim, 1.0)),
                    },
                    RawTensorSpec {
                        name: "blk.2.ffn_up_exps.weight".into(),
                        shape: vec![1, ne, eh, lat],
                        ty: exp_ty,
                        data: up_data,
                    },
                    RawTensorSpec {
                        name: "blk.2.ffn_down_exps.weight".into(),
                        shape: vec![1, ne, lat, eh],
                        ty: exp_ty,
                        data: dn_data,
                    },
                ],
            );
        };

    let bad_mtp = root.join("mtp-00-invalid-BF16.gguf");
    build_mtp(&bad_mtp, GgmlType::Q8_0, GgmlType::BF16, 0x11, 125);
    let q8_mtp = root.join("mtp-NemoChonk-Nano-Q8_0.gguf");
    build_mtp(&q8_mtp, GgmlType::MXFP4, GgmlType::Q8_0, 0x22, 126);
    let bf16_mtp = mtp_dir.join("mtp-NemoChonk-Nano-BF16.gguf");
    build_mtp(&bf16_mtp, GgmlType::MXFP4, GgmlType::BF16, 0x5A, 129);

    let full_ws = WeightSource::open(&quant_dir, LoadMode::RamFNoCache).unwrap();
    let full_g = full_ws.gguf().unwrap();
    // Auto-discovery skips non-MXFP4 MTP and prefers BF16 (`mtp/`) over Q8_0 in the same tier.
    assert_eq!(full_g.mtp_sidecar_path(), Some(bf16_mtp.as_path()));
    assert_eq!(full_g.vision_sidecar_path(), Some(bf16_mmproj.as_path()));
    assert_eq!(full_g.mtp_block_id(), Some(2));
    assert!(full_ws.has_tensor("mtp_linear.weight"));
    assert!(full_ws.has_tensor("mtp_layers.0.experts.0.w1.weight"));
    let full_params = full_g.extract_params().unwrap();
    assert!(full_params.mtp.as_ref().is_some_and(|m| m.shortcut_moe));
    assert!(full_params.vision_encoder.is_some());

    // Attaching MTP changes the 1-blob cache fingerprint so MTP experts get packed cleanly.
    assert_ne!(ExpertBlobFile::fingerprint(&full_ws), base_blob_fp);

    // Main `tok_embeddings.weight` was NOT overwritten by the MTP sidecar's decoy tensor.
    let loaded_emb = full_ws
        .bf16_matrix_raw("tok_embeddings.weight", vocab_size, dim)
        .unwrap();
    assert_eq!(loaded_emb, main_emb_bf16);

    // Sidecar MTP experts unpack bit-exactly.
    let mtp_locs = full_ws.build_mtp_expert_locs(ne, lat, eh).unwrap();
    let mut dst_w1 = vec![0u8; eh * (lat / 2)];
    let mut dst_s1 = vec![0u8; eh * (lat / 32)];
    full_ws
        .read_expert_matrix_into(&mtp_locs[1].0, &mut dst_w1, &mut dst_s1)
        .unwrap();
    assert!(dst_w1.iter().all(|&b| b == 0x5A));
    assert!(dst_s1.iter().all(|&b| b == 129));

    // Explicit `--mtp-model` override selects Q8_0 sidecar, and rejects non-MXFP4 MTP.
    let q8_override = GgufStore::open_with_sidecars(&quant_dir, None, Some(&q8_mtp)).unwrap();
    assert_eq!(q8_override.mtp_sidecar_path(), Some(q8_mtp.as_path()));
    let bad_err = GgufStore::open_with_sidecars(&quant_dir, None, Some(&bad_mtp))
        .err()
        .unwrap();
    assert!(format!("{bad_err:#}").contains("native MXFP4"));

    let _ = fs::remove_dir_all(&root);
}
