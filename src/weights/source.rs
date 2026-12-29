//! Clean backend enum separating the untouched official `SafetensorsStore` from `GgufStore`.
//!
//! `SafetensorsStore` remains completely dedicated to official unmodified BF16 + split-MXFP4
//! Mistral checkpoints. `WeightSource` dispatches cleanly at the boundary when a user provides
//! a NemoChonk GGUF checkpoint whose routed experts are native `GGML_TYPE_MXFP4`.

use std::path::Path;

use anyhow::{anyhow, Result};

use crate::kernels::sigmoid;

use super::gguf::{is_gguf_path, GgufExpertSlice, GgufStore};
use super::matrix::Bf16Matrix;
use super::memory::LoadMode;
use super::safetensors::{
    build_expert_locs as build_st_expert_locs, build_mtp_expert_locs as build_st_mtp_expert_locs,
    Mxfp4Loc, SafetensorsStore,
};

/// Unified weight-storage backend: official Safetensors or MXFP4-expert NemoChonk GGUF.
pub enum WeightSource {
    Safetensors(SafetensorsStore),
    Gguf(Box<GgufStore>),
}

/// Location of one routed-expert matrix (`w1` or `w2`) in either backend.
#[derive(Debug, Clone, Copy)]
pub enum ExpertMatrixLoc {
    Safetensors(Mxfp4Loc),
    Gguf(GgufExpertSlice),
}

impl ExpertMatrixLoc {
    #[inline]
    pub fn w_len(&self) -> usize {
        match *self {
            Self::Safetensors(l) => l.w_end - l.w_start,
            Self::Gguf(s) => s.rows * (s.cols / 2),
        }
    }

    #[inline]
    pub fn s_len(&self) -> usize {
        match *self {
            Self::Safetensors(l) => l.s_end - l.s_start,
            Self::Gguf(s) => s.rows * (s.cols / 32),
        }
    }

    #[inline]
    pub fn byte_len(&self) -> u64 {
        (self.w_len() + self.s_len()) as u64
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SourceExpertLoc {
    pub(super) w1: ExpertMatrixLoc,
    pub(super) w2: ExpertMatrixLoc,
}

impl SourceExpertLoc {
    #[inline]
    pub(super) fn weights_byte_len(&self) -> u64 {
        (self.w1.w_len() + self.w2.w_len()) as u64
    }

    #[inline]
    pub(super) fn byte_len(&self) -> u64 {
        self.w1.byte_len() + self.w2.byte_len()
    }
}

impl WeightSource {
    pub fn open(model_path: &Path, load_mode: LoadMode) -> Result<Self> {
        Self::open_with_sidecars(model_path, load_mode, None, None)
    }

    pub fn open_with_sidecars(
        model_path: &Path,
        load_mode: LoadMode,
        mmproj_path: Option<&Path>,
        mtp_path: Option<&Path>,
    ) -> Result<Self> {
        if is_gguf_path(model_path) {
            Ok(Self::Gguf(Box::new(GgufStore::open_with_sidecars(
                model_path,
                mmproj_path,
                mtp_path,
            )?)))
        } else {
            anyhow::ensure!(
                mmproj_path.is_none() && mtp_path.is_none(),
                "--mmproj and --mtp-model are only used with GGUF checkpoints (official Safetensors checkpoints already bundle vision and MTP weights)"
            );
            Ok(Self::Safetensors(SafetensorsStore::open(
                model_path, load_mode,
            )?))
        }
    }

    #[inline]
    pub fn safetensors(&self) -> Option<&SafetensorsStore> {
        match self {
            Self::Safetensors(s) => Some(s),
            Self::Gguf(_) => None,
        }
    }

    #[inline]
    pub fn gguf(&self) -> Option<&GgufStore> {
        match self {
            Self::Gguf(g) => Some(g.as_ref()),
            Self::Safetensors(_) => None,
        }
    }

    #[inline]
    pub fn is_gguf(&self) -> bool {
        matches!(self, Self::Gguf(_))
    }

    #[inline]
    pub fn load_mode(&self) -> LoadMode {
        match self {
            Self::Safetensors(s) => s.load_mode(),
            Self::Gguf(_) => LoadMode::RamFNoCache,
        }
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        match self {
            Self::Safetensors(s) => s.shard_count(),
            Self::Gguf(g) => g.shard_count(),
        }
    }

    #[inline]
    pub fn tensor_count(&self) -> usize {
        match self {
            Self::Safetensors(s) => s.tensor_count(),
            Self::Gguf(g) => g.tensor_count(),
        }
    }

    #[inline]
    pub fn total_shard_bytes(&self) -> u64 {
        match self {
            Self::Safetensors(s) => s.total_shard_bytes(),
            Self::Gguf(g) => g.total_shard_bytes(),
        }
    }

    #[inline]
    pub fn shard_names(&self) -> &[String] {
        match self {
            Self::Safetensors(s) => s.shard_names(),
            Self::Gguf(g) => g.shard_names(),
        }
    }

    #[inline]
    pub fn has_tensor(&self, name: &str) -> bool {
        match self {
            Self::Safetensors(s) => s.has_tensor(name),
            Self::Gguf(g) => g.has_mistral_tensor(name),
        }
    }

    pub fn bf16_matrix_raw(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<u8>> {
        match self {
            Self::Safetensors(s) => s.bf16_matrix_raw(name, rows, cols),
            Self::Gguf(g) => g.load_bf16_raw(name, rows, cols),
        }
    }

    pub fn bf16_matrix(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        to_metal: bool,
    ) -> Result<Bf16Matrix<'_>> {
        match self {
            Self::Safetensors(s) => s.bf16_matrix(name, rows, cols, to_metal),
            Self::Gguf(g) => {
                let data = g.load_bf16_raw(name, rows, cols)?;
                Bf16Matrix::from_owned(data, rows, cols, to_metal)
            }
        }
    }

    pub fn bf16_matrix_shaped(
        &self,
        name: &str,
        expected_shape: &[usize],
        rows: usize,
        cols: usize,
        to_metal: bool,
    ) -> Result<Bf16Matrix<'_>> {
        match self {
            Self::Safetensors(s) => {
                s.bf16_matrix_shaped(name, expected_shape, rows, cols, to_metal)
            }
            Self::Gguf(g) => {
                let data = g.load_bf16_raw_shaped(name, expected_shape, rows, cols)?;
                Bf16Matrix::from_owned(data, rows, cols, to_metal)
            }
        }
    }

    pub fn load_f32_vec(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        match self {
            Self::Safetensors(s) => s.load_f32_vec(name, expected_shape),
            Self::Gguf(g) => g.load_f32_vec(name, expected_shape),
        }
    }

    pub fn load_wide_connection_params(
        &self,
        prefix: &str,
        n_streams: usize,
        max_forget: f32,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        match self {
            Self::Safetensors(s) => {
                let read_logit =
                    s.load_f32_vec(&format!("{prefix}.reader.read_logit"), &[n_streams])?;
                let write_logit =
                    s.load_f32_vec(&format!("{prefix}.writer.write_logit"), &[n_streams])?;
                let ret_logit = s.load_f32_vec(
                    &format!("{prefix}.writer.discount.retention_logit"),
                    &[n_streams],
                )?;
                Ok((
                    read_logit.into_iter().map(sigmoid).collect(),
                    write_logit.into_iter().map(|x| 2.0 * sigmoid(x)).collect(),
                    ret_logit
                        .into_iter()
                        .map(|x| 1.0 - max_forget * sigmoid(-x))
                        .collect(),
                ))
            }
            Self::Gguf(g) => {
                let read = g.load_f32_vec(&format!("{prefix}.reader.read_logit"), &[n_streams])?;
                let write =
                    g.load_f32_vec(&format!("{prefix}.writer.write_logit"), &[n_streams])?;
                let retain = g.load_f32_vec(
                    &format!("{prefix}.writer.discount.retention_logit"),
                    &[n_streams],
                )?;
                Ok((read, write, retain))
            }
        }
    }

    pub fn load_sigmoid_vec(&self, name: &str, expected_len: usize) -> Result<Vec<f32>> {
        match self {
            Self::Safetensors(s) => Ok(s
                .load_f32_vec(name, &[expected_len])?
                .into_iter()
                .map(sigmoid)
                .collect()),
            Self::Gguf(g) => g.load_f32_vec(name, &[expected_len]),
        }
    }

    pub fn load_neg_exp_a(&self, name: &str, expected_len: usize) -> Result<Vec<f32>> {
        match self {
            Self::Safetensors(s) => {
                let mut v = s.load_f32_vec(name, &[expected_len])?;
                for x in &mut v {
                    *x = -x.exp();
                }
                Ok(v)
            }
            Self::Gguf(g) => g.load_f32_vec(name, &[expected_len]),
        }
    }

    pub fn load_gdp_conv1d_qkv(
        &self,
        layer_idx: usize,
        h: usize,
        d: usize,
        v: usize,
        r: usize,
        k: usize,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        match self {
            Self::Safetensors(s) => {
                let p = format!("layers.{layer_idx}.attention");
                let q_c = s.load_f32_vec(&format!("{p}.q_conv1d.weight"), &[h * d, k])?;
                let k_c = s.load_f32_vec(&format!("{p}.k_conv1d.weight"), &[h * r * d, k])?;
                let v_c = s.load_f32_vec(&format!("{p}.v_conv1d.weight"), &[h * r * v, k])?;
                Ok((q_c, k_c, v_c))
            }
            Self::Gguf(g) => g.load_gdp_conv1d_qkv(layer_idx, h, d, v, r, k),
        }
    }

    pub(super) fn build_expert_locs(
        &self,
        moe_layer_indices: &[usize],
        num_experts: usize,
        latent_dim: usize,
        hidden_dim: usize,
    ) -> Result<Vec<SourceExpertLoc>> {
        match self {
            Self::Safetensors(s) => {
                let locs = build_st_expert_locs(
                    s,
                    moe_layer_indices,
                    num_experts,
                    latent_dim,
                    hidden_dim,
                )?;
                Ok(locs
                    .into_iter()
                    .map(|l| SourceExpertLoc {
                        w1: ExpertMatrixLoc::Safetensors(l.w1),
                        w2: ExpertMatrixLoc::Safetensors(l.w2),
                    })
                    .collect())
            }
            Self::Gguf(g) => {
                let mut locs = Vec::with_capacity(moe_layer_indices.len() * num_experts);
                for &layer_idx in moe_layer_indices {
                    let bid = g.block_id_for_layer(layer_idx).ok_or_else(|| {
                        anyhow!("missing GGUF block id for MoE layer {layer_idx}")
                    })?;
                    for eid in 0..num_experts {
                        let (s1, s2) =
                            g.expert_slice_loc(bid, eid, num_experts, latent_dim, hidden_dim)?;
                        locs.push(SourceExpertLoc {
                            w1: ExpertMatrixLoc::Gguf(s1),
                            w2: ExpertMatrixLoc::Gguf(s2),
                        });
                    }
                }
                Ok(locs)
            }
        }
    }

    pub fn build_mtp_expert_locs(
        &self,
        num_experts: usize,
        latent_dim: usize,
        hidden_dim: usize,
    ) -> Result<Vec<(ExpertMatrixLoc, ExpertMatrixLoc)>> {
        match self {
            Self::Safetensors(s) => {
                let locs = build_st_mtp_expert_locs(s, num_experts, latent_dim, hidden_dim)?;
                Ok(locs
                    .into_iter()
                    .map(|(a, b)| {
                        (
                            ExpertMatrixLoc::Safetensors(a),
                            ExpertMatrixLoc::Safetensors(b),
                        )
                    })
                    .collect())
            }
            Self::Gguf(g) => {
                let bid = g
                    .mtp_block_id()
                    .ok_or_else(|| anyhow!("GGUF checkpoint has no MTP block"))?;
                let mut locs = Vec::with_capacity(num_experts);
                for eid in 0..num_experts {
                    let (s1, s2) =
                        g.expert_slice_loc(bid, eid, num_experts, latent_dim, hidden_dim)?;
                    locs.push((ExpertMatrixLoc::Gguf(s1), ExpertMatrixLoc::Gguf(s2)));
                }
                Ok(locs)
            }
        }
    }

    /// Read one routed-expert matrix into native split MXFP4 `(dst_w, dst_s)` buffers.
    /// Direct `pread` for official Safetensors; lossless bit-exact de-interleave for GGUF MXFP4.
    #[inline]
    pub fn read_expert_matrix_into(
        &self,
        loc: &ExpertMatrixLoc,
        dst_w: &mut [u8],
        dst_s: &mut [u8],
    ) -> Result<()> {
        match (self, loc) {
            (Self::Safetensors(s), ExpertMatrixLoc::Safetensors(l)) => {
                s.read_range_into(l.w_shard, l.w_start, dst_w)?;
                s.read_range_into(l.s_shard, l.s_start, dst_s)?;
                Ok(())
            }
            (Self::Gguf(g), ExpertMatrixLoc::Gguf(slice)) => {
                g.read_expert_slice_mxfp4(slice, dst_w, dst_s)
            }
            _ => unreachable!("ExpertMatrixLoc backend must match WeightSource"),
        }
    }

    #[inline]
    pub(super) fn mmap_slices(&self, loc: &ExpertMatrixLoc) -> (&[u8], &[u8]) {
        match (self, loc) {
            (Self::Safetensors(s), ExpertMatrixLoc::Safetensors(l)) => s.mmap_slices(l),
            _ => panic!("MmapExpertStore requires SafetensorsStore in Mmap mode"),
        }
    }
}
