//! Model weights, expert stores and memory planning.
//!
//! This module is split by responsibility:
//! - `scales`: E8M0 scale compression codecs and representation modes
//! - `memory`: host memory detection and the top-level RAM budget plan
//! - `matrix`: BF16/MXFP4 matrix views and tiered token embeddings
//! - `expert`: expert weight blobs and the `ExpertStore` trait
//! - `safetensors`: safetensors shard indexing and tensor lookup
//! - `store`: the on-disk expert blob pack and its LRU/mmap stores

mod expert;
mod matrix;
mod memory;
mod safetensors;
mod scales;
mod store;

#[cfg(target_os = "macos")]
pub use expert::FullLayerGpuSnapshot;
pub use expert::{ExpertBlob, ExpertStore, ExpertStoreStats, ExpertWeights};
pub use matrix::{Bf16Backing, Bf16Matrix, Bf16MatrixView, EmbeddingTable, Mxfp4Matrix};
pub use memory::{
    detect_auto_headroom_bytes, detect_total_ram_bytes, detect_volume_space, enable_nocache,
    macos_memory_pressure_level, parse_byte_size, routed_expert_byte_size,
    routed_expert_region_bytes, LoadMode, MemoryPlan,
};
pub use safetensors::{default_model_dir, resolve_model_dir, SafetensorsStore, TensorMeta};
pub use scales::{Pezzulli3Scales, ScaleCompressionMode};
pub use store::{AnyExpertStore, ExpertBlobFile, LruExpertStore, MmapExpertStore};

pub use safetensors::{build_mtp_expert_locs, Mxfp4Loc};
