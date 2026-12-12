//! Transformer building blocks: the ternary linear, the ReLU² MLP, and the
//! decoder block that wires attention + MLP together.
//!
//! These compose the ops in [`crate::ops`] with weights from
//! [`crate::model::weights`]. Real forward math lands in WF-3; today they are
//! documented stubs so the per-op waves can fill them in disjoint files.

mod activation_basis;
mod dense;
mod host_q8;
mod hyper_connection;
mod linear;
mod mlp;
mod moe;
mod packed_salt;
mod ple_ngram;
mod projection;
mod q2;
#[cfg(feature = "host-qtea")]
mod qtea;
#[cfg(feature = "cuda")]
mod qtea_cuda;
mod qwen35_deltanet;
mod qwen35_full_attention;
mod qwen4_qsa;
mod salt;
mod salt_v2_host;
mod tensor;
mod token_embedding;
mod transformer_block;

pub(crate) use packed_salt::{PackedSaltMatrix, PackedSaltMatrixBuilder};
pub(crate) use qwen35_deltanet::RecurrentStateObserver;

pub use activation_basis::SignedBlockHadamard;
pub use dense::DenseLinear;
pub use host_q8::HostQ8Linear;
pub(crate) use host_q8::{
    IQ4_NL_BLOCK_BYTES, Q8_0_BLOCK, Q8_0_BLOCK_BYTES, dequantize_bf16, dequantize_iq4_nl,
    iq4_nl_row_bytes, q8_0_row_bytes,
};
pub use hyper_connection::Qwen4HyperConnection;
pub use linear::TernaryLinear;
pub use mlp::{Mlp, Relu2Mlp, SwiGluMlp};
pub use moe::{ExpertStore, MoeRouting, Qwen4MoeRouter, Qwen4SparseMoe, SwiGluExpertStore};
pub use ple_ngram::{
    Qwen4Ple, Qwen4PleCache, Qwen4PleEmbeddingTable, Qwen4PleF32Table, Qwen4PleNgramHasher,
    Qwen4PleWeights,
};
pub use projection::{Projection, ProjectionActivationMode};
pub use q2::Q2Linear;
#[cfg(feature = "host-qtea")]
pub use qtea::HostQteaLinear;
#[cfg(feature = "cuda")]
pub use qtea_cuda::CudaQteaLinear;
pub use qwen4_qsa::{
    Qwen4QsaGeometry, Qwen4QsaIndexer, Qwen4QsaIndexerCache, Qwen4QsaSelection,
    qwen4_qsa_attention, qwen4_qsa_block_scores, qwen4_qsa_select, qwen4_qsa_top_blocks,
};
pub use qwen35_deltanet::{Qwen35DeltaNet, Qwen35DeltaNetCache, Qwen35DeltaNetWeights};
pub use qwen35_full_attention::{
    Qwen35FullAttention, Qwen35FullAttentionCache, Qwen35FullAttentionWeights,
};
pub use salt::{ActivationPrecision, SaltLinear};
pub use salt_v2_host::HostSaltV2Linear;
pub use tensor::{Linear, TensorLoader};
pub use token_embedding::TokenEmbedding;
pub use transformer_block::{BlockDump, BlockScratch, TransformerBlock};
