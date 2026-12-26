//! Checkpoint weight loading for [`super::NemoChonkModel`].

use anyhow::{Context, Result};
use rayon::prelude::*;

use crate::config::{FfnKind, MistralParams, MixerKind};
use crate::kernels::{sigmoid, ScreenedLmHead};
use crate::memory;
use crate::metal::MtlBuf;
use crate::mtp::MtpHead;
use crate::weights::{Bf16Matrix, EmbeddingTable, SafetensorsStore};

use super::{
    BlockWeights, DenseFfnWeights, DsaWeights, ExpertStore, FfnWeights, GdpWeights, MixerWeights,
    ModelLoadOptions, MoeWeights, NemoChonkModel, WideConnection,
};
fn transpose_conv4(w: &[f32], ch: usize) -> Result<Vec<f32>> {
    let mut out = memory::try_vec(ch * 4, 0.0f32, "GDP conv transpose")?;
    for c in 0..ch {
        for tap in 0..4 {
            out[tap * ch + c] = w[c * 4 + tap];
        }
    }
    Ok(out)
}

impl<'a, E: ExpertStore> NemoChonkModel<'a, E> {
    pub fn load(
        params: MistralParams,
        store: &'a SafetensorsStore,
        expert_store: E,
        opts: ModelLoadOptions,
    ) -> Result<Self> {
        let blocks_spec = params.parse_blocks()?;
        let dim = params.dim;
        let n_streams = params.num_streams();
        let max_forget = params.max_forget();
        let to_mtl = opts.use_metal;

        let use_tiered_emb =
            !opts.compress_embeddings && std::env::var("MIST_FULL_EMBEDDINGS").is_err();
        let (tok_embeddings, output) = rayon::join(
            // Exp 11B: Hot-Prefix Tiered tok_embeddings (96 MiB hot 0..16384 + 12 MiB rare LRU)
            // saves ~1.39 GiB RAM (+447 cached MXFP4 experts) with 0% loss and faster startup!
            || -> Result<EmbeddingTable<'a>> {
                if use_tiered_emb {
                    EmbeddingTable::from_store_tiered(
                        store,
                        "tok_embeddings.weight",
                        params.vocab_size,
                        dim,
                    )
                } else {
                    let mat = store.bf16_matrix(
                        "tok_embeddings.weight",
                        params.vocab_size,
                        dim,
                        false,
                    )?;
                    EmbeddingTable::from_bf16(mat, opts.compress_embeddings)
                }
            },
            || store.bf16_matrix("output.weight", params.vocab_size, dim, to_mtl),
        );
        let tok_embeddings = tok_embeddings?;
        let output = output?;
        let output_norm = store.load_f32_vec("norm.weight", &[dim])?;
        let m_output_norm = if to_mtl {
            Some(MtlBuf::from_f32(&output_norm).context("alloc Metal norm buffer")?)
        } else {
            None
        };
        let readout_read: Vec<f32> = store
            .load_f32_vec("wide_residual_readout.read_logit", &[n_streams])?
            .into_iter()
            .map(sigmoid)
            .collect();

        let n_gdp = blocks_spec
            .iter()
            .filter(|b| b.mixer == MixerKind::Gdp)
            .count();
        let n_dsa = blocks_spec
            .iter()
            .filter(|b| b.mixer == MixerKind::Dsa)
            .count();
        let n_moe = blocks_spec.iter().filter(|b| b.ffn == FfnKind::Moe).count();

        let blocks: Vec<BlockWeights<'a>> = blocks_spec
            .par_iter()
            .map(|spec| -> Result<BlockWeights<'a>> {
                let ml = spec.mixer_layer_idx;
                let attn_conn = WideConnection::load(
                    store,
                    &format!("layers.{ml}.attention_connection"),
                    n_streams,
                    max_forget,
                )?;
                let attn_norm =
                    store.load_f32_vec(&format!("layers.{ml}.attention_norm.weight"), &[dim])?;
                let m_attn_norm = if to_mtl {
                    Some(MtlBuf::from_f32(&attn_norm).context("alloc Metal norm buffer")?)
                } else {
                    None
                };

                let mixer = match spec.mixer {
                    MixerKind::Gdp => {
                        let gdp_idx = spec.gdp_idx.unwrap();
                        let h = params.gdp.n_qk_heads;
                        let d = params.gdp.qk_head_dim;
                        let v = params.gdp.v_head_dim;
                        let r = params.gdp.num_householder;
                        let k = params.gdp.conv_kernel_size;
                        let p = format!("layers.{ml}.attention");

                        // Stage 4: Concatenate 6 GDP input projections into 1 fused matrix!
                        let total_rows = h * d + h * r * d + h * r * v + h * r + h + h * v;
                        let mut fused_bytes = memory::try_vec_with_capacity(
                            total_rows * dim * 2,
                            "GDP fused projection bytes",
                        )?;
                        fused_bytes.extend_from_slice(&store.bf16_matrix_raw(
                            &format!("{p}.wq.weight"),
                            h * d,
                            dim,
                        )?);
                        fused_bytes.extend_from_slice(&store.bf16_matrix_raw(
                            &format!("{p}.wk.weight"),
                            h * r * d,
                            dim,
                        )?);
                        fused_bytes.extend_from_slice(&store.bf16_matrix_raw(
                            &format!("{p}.wv.weight"),
                            h * r * v,
                            dim,
                        )?);
                        fused_bytes.extend_from_slice(&store.bf16_matrix_raw(
                            &format!("{p}.w_beta.weight"),
                            h * r,
                            dim,
                        )?);
                        fused_bytes.extend_from_slice(&store.bf16_matrix_raw(
                            &format!("{p}.w_decay.weight"),
                            h,
                            dim,
                        )?);
                        fused_bytes.extend_from_slice(&store.bf16_matrix_raw(
                            &format!("{p}.wo_gate.weight"),
                            h * v,
                            dim,
                        )?);
                        let w_fused = Bf16Matrix::from_owned(fused_bytes, total_rows, dim, to_mtl)?;

                        let mut neg_exp_a =
                            store.load_f32_vec(&format!("{p}.decay.A_log"), &[h])?;
                        for x in &mut neg_exp_a {
                            *x = -x.exp();
                        }
                        let dt_bias = store.load_f32_vec(&format!("{p}.decay.dt_bias"), &[h])?;
                        let o_norm = store.load_f32_vec(&format!("{p}.o_norm.weight"), &[h * v])?;

                        let q_c =
                            store.load_f32_vec(&format!("{p}.q_conv1d.weight"), &[h * d, k])?;
                        let k_c =
                            store.load_f32_vec(&format!("{p}.k_conv1d.weight"), &[h * r * d, k])?;
                        let v_c =
                            store.load_f32_vec(&format!("{p}.v_conv1d.weight"), &[h * r * v, k])?;
                        let q_conv1d_t = transpose_conv4(&q_c, h * d)?;
                        let k_conv1d_t = transpose_conv4(&k_c, h * r * d)?;
                        let v_conv1d_t = transpose_conv4(&v_c, h * r * v)?;

                        MixerWeights::Gdp {
                            gdp_idx,
                            w: GdpWeights {
                                w_fused,
                                wo: store.bf16_matrix(
                                    &format!("{p}.wo.weight"),
                                    dim,
                                    h * v,
                                    to_mtl,
                                )?,
                                m_q_conv_t: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&q_conv1d_t)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                m_k_conv_t: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&k_conv1d_t)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                m_v_conv_t: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&v_conv1d_t)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                m_neg_exp_a: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&neg_exp_a)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                m_dt_bias: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&dt_bias)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                m_o_norm: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&o_norm)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                q_conv1d_t,
                                k_conv1d_t,
                                v_conv1d_t,
                                neg_exp_a,
                                dt_bias,
                                o_norm,
                            },
                        }
                    }
                    MixerKind::Dsa => {
                        let dsa_idx = spec.dsa_idx.unwrap();
                        let p = format!("layers.{ml}.attention");
                        let ih = params.dsa.n_heads;
                        let id = params.dsa.head_dim;
                        let idx_q_norm_w = store
                            .load_f32_vec(&format!("{p}.indexer.q_input_norm.weight"), &[dim])?;
                        let idx_q_norm_b = store
                            .load_f32_vec(&format!("{p}.indexer.q_input_norm.bias"), &[dim])?;
                        let idx_k_norm_w =
                            store.load_f32_vec(&format!("{p}.indexer.k_norm.weight"), &[id])?;
                        let idx_k_norm_b =
                            store.load_f32_vec(&format!("{p}.indexer.k_norm.bias"), &[id])?;

                        MixerWeights::Dsa {
                            dsa_idx,
                            w: DsaWeights {
                                wq: store.bf16_matrix(
                                    &format!("{p}.wq.weight"),
                                    params.n_heads * params.head_dim,
                                    dim,
                                    to_mtl,
                                )?,
                                wk: store.bf16_matrix(
                                    &format!("{p}.wk.weight"),
                                    params.head_dim,
                                    dim,
                                    to_mtl,
                                )?,
                                wv: store.bf16_matrix(
                                    &format!("{p}.wv.weight"),
                                    params.head_dim,
                                    dim,
                                    to_mtl,
                                )?,
                                wo: store.bf16_matrix(
                                    &format!("{p}.wo.weight"),
                                    dim,
                                    params.n_heads * params.head_dim,
                                    to_mtl,
                                )?,
                                m_idx_q_norm_w: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&idx_q_norm_w)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                m_idx_q_norm_b: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&idx_q_norm_b)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                m_idx_k_norm_w: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&idx_k_norm_w)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                m_idx_k_norm_b: if to_mtl {
                                    Some(
                                        MtlBuf::from_f32(&idx_k_norm_b)
                                            .context("alloc Metal norm buffer")?,
                                    )
                                } else {
                                    None
                                },
                                idx_q_norm_w,
                                idx_q_norm_b,
                                idx_k_norm_w,
                                idx_k_norm_b,
                                idx_wq_b: store.bf16_matrix(
                                    &format!("{p}.indexer.wq_b.weight"),
                                    ih * id,
                                    dim,
                                    to_mtl,
                                )?,
                                idx_wk: store.bf16_matrix(
                                    &format!("{p}.indexer.wk.weight"),
                                    id,
                                    dim,
                                    to_mtl,
                                )?,
                                idx_weights_proj: store.bf16_matrix(
                                    &format!("{p}.indexer.weights_proj.weight"),
                                    ih,
                                    dim,
                                    to_mtl,
                                )?,
                            },
                        }
                    }
                };

                let ffn = match spec.ffn {
                    FfnKind::None => FfnWeights::None,
                    FfnKind::Dense => {
                        let fl = spec.ffn_layer_idx.unwrap();
                        let conn = WideConnection::load(
                            store,
                            &format!("layers.{fl}.ffn_connection"),
                            n_streams,
                            max_forget,
                        )?;
                        let norm =
                            store.load_f32_vec(&format!("layers.{fl}.ffn_norm.weight"), &[dim])?;
                        let m_norm = if to_mtl {
                            Some(MtlBuf::from_f32(&norm).context("alloc Metal norm buffer")?)
                        } else {
                            None
                        };
                        let w = DenseFfnWeights {
                            w1: store.bf16_matrix(
                                &format!("layers.{fl}.ffn.ffn.w1.weight"),
                                params.hidden_dim,
                                dim,
                                to_mtl,
                            )?,
                            w2: store.bf16_matrix(
                                &format!("layers.{fl}.ffn.ffn.w2.weight"),
                                dim,
                                params.hidden_dim,
                                to_mtl,
                            )?,
                        };
                        FfnWeights::Dense {
                            conn,
                            norm,
                            m_norm,
                            w,
                        }
                    }
                    FfnKind::Moe => {
                        let fl = spec.ffn_layer_idx.unwrap();
                        let moe_idx = spec.moe_idx.unwrap();
                        let conn = WideConnection::load(
                            store,
                            &format!("layers.{fl}.ffn_connection"),
                            n_streams,
                            max_forget,
                        )?;
                        let norm =
                            store.load_f32_vec(&format!("layers.{fl}.ffn_norm.weight"), &[dim])?;
                        let m_norm = if to_mtl {
                            Some(MtlBuf::from_f32(&norm).context("alloc Metal norm buffer")?)
                        } else {
                            None
                        };
                        let shortcut_read: Vec<f32> = store
                            .load_f32_vec(
                                &format!("layers.{fl}.shortcut_moe_reader.read_logit"),
                                &[n_streams],
                            )?
                            .into_iter()
                            .map(sigmoid)
                            .collect();
                        let shortcut_pre_norm = store.load_f32_vec(
                            &format!("layers.{fl}.shortcut_moe_pre_norm.weight"),
                            &[dim],
                        )?;
                        let lat = params.moe.expert_latent_dim;
                        let eh = params.moe.expert_hidden_dim;
                        let ne = params.moe.num_experts;
                        let routed_norm = store.load_f32_vec(
                            &format!("layers.{fl}.routed_expert_norm.weight"),
                            &[lat],
                        )?;

                        let router_biases =
                            store.load_f32_vec(&format!("layers.{fl}.router_biases"), &[ne])?;
                        let w = MoeWeights {
                            moe_idx,
                            shortcut_read,
                            m_shortcut_pre_norm: if to_mtl {
                                Some(
                                    MtlBuf::from_f32(&shortcut_pre_norm)
                                        .context("alloc Metal norm buffer")?,
                                )
                            } else {
                                None
                            },
                            shortcut_pre_norm,
                            gate: store.bf16_matrix(
                                &format!("layers.{fl}.gate.weight"),
                                ne,
                                dim,
                                to_mtl,
                            )?,
                            m_router_biases: if to_mtl {
                                Some(
                                    MtlBuf::from_f32(&router_biases)
                                        .context("alloc Metal norm buffer")?,
                                )
                            } else {
                                None
                            },
                            router_biases,
                            down_proj: store.bf16_matrix(
                                &format!("layers.{fl}.routed_expert_down_proj.weight"),
                                lat,
                                dim,
                                to_mtl,
                            )?,
                            m_routed_norm: if to_mtl {
                                Some(
                                    MtlBuf::from_f32(&routed_norm)
                                        .context("alloc Metal norm buffer")?,
                                )
                            } else {
                                None
                            },
                            routed_norm,
                            up_proj: store.bf16_matrix(
                                &format!("layers.{fl}.routed_expert_up_proj.weight"),
                                dim,
                                lat,
                                to_mtl,
                            )?,
                            shared_w1: store.bf16_matrix(
                                &format!("layers.{fl}.shared_experts.w1.weight"),
                                eh,
                                dim,
                                to_mtl,
                            )?,
                            shared_w2: store.bf16_matrix(
                                &format!("layers.{fl}.shared_experts.w2.weight"),
                                dim,
                                eh,
                                to_mtl,
                            )?,
                        };
                        FfnWeights::Moe {
                            conn,
                            norm,
                            m_norm,
                            w,
                        }
                    }
                };

                Ok(BlockWeights {
                    attn_conn,
                    attn_norm,
                    m_attn_norm,
                    mixer,
                    ffn,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let screened_lm = if opts.build_screened_lm_head && !to_mtl {
            Some(ScreenedLmHead::build(output.as_view()))
        } else {
            None
        };

        let mtp = if opts.load_mtp {
            MtpHead::try_load(store, &params, to_mtl, opts.fr_spec_vocab, opts.blob_file)?
        } else {
            None
        };

        Ok(Self {
            params,
            blocks_spec,
            n_gdp,
            n_dsa,
            n_moe,
            metal_enabled: to_mtl,
            mtp_pre_norm: std::env::var("MIST_MTP_PRE_NORM").is_ok(),
            prof_verify: std::env::var("MIST_PROFILE_VERIFY").is_ok(),
            prof_prefill: std::env::var("MIST_PROFILE_PREFILL").is_ok(),
            tok_embeddings,
            blocks,
            readout_read,
            output_norm,
            m_output_norm,
            output,
            screened_lm,
            mtp,
            expert_store,
        })
    }
}
