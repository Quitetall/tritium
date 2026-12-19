//! # tritium-nn
//!
//! The inference layer that turns the ternary mpGEMM primitive into a running
//! model. It sits above [`tritium_spec::TernaryBackend`]: ternary linear layers
//! call `backend.mpgemm`, while norms, softmax, RoPE, and sampling run in fp32.
//!
//! v0.20 scope (see ADR 0004): RMSNorm, RoPE, GQA attention, KV cache, sampling,
//! a transformer block, and a [`ModelConfig`]-driven model runner that loads
//! **BitNet b1.58 2B4T** from GGUF and generates tokens. This module is the
//! foundation (config + the simplest ops); the remaining ops + runner land in the
//! per-op and integration waves.
//!
//! No `unsafe` here — the numerics are plain Rust; the backend owns the SIMD/GPU.
#![forbid(unsafe_code)]

pub mod calibrate;
mod config;
#[cfg(feature = "cuda")]
mod dflash;
mod error;
mod evaluation;
mod kv_cache;
mod layers;
mod model;
mod ops;
#[cfg(feature = "cuda")]
mod pv_recovery;
mod qwen35_config;
mod qwen4_moe_config;
#[cfg(feature = "cuda")]
mod recovery;
pub mod salt_fit;
mod salt_v2_growth;
mod teacher_cache;
mod tensor;
mod training;

#[cfg(feature = "tokenizer")]
pub use model::{
    ModelLoadPlan, StreamedModelLoadPlan, TensorLoadPlan, inspect_trit_file,
    inspect_trit_file_streamed, inspect_trit_file_streamed_resident,
};

pub use config::{ArchSpec, MlpKind, ModelConfig};
#[cfg(feature = "cuda")]
pub use dflash::{attach_dflash_drafter, dflash_config};
pub use error::NnError;
#[cfg(feature = "cuda")]
pub use error::ResidentOpError;
pub use evaluation::{TeacherForcedPerplexity, teacher_forced_perplexity_windows};
pub use kv_cache::KvCache;
#[cfg(feature = "cuda")]
pub use layers::CudaQteaLinear;
#[cfg(feature = "host-qtea")]
pub use layers::HostQteaLinear;
pub use layers::{
    ActivationPrecision, BlockDump, BlockScratch, DenseLinear, ExpertStore, HostQ8Linear,
    HostSaltV2Linear, Linear, Mlp, MoeRouting, Projection, ProjectionActivationMode, Q2Linear,
    Qwen4HyperConnection, Qwen4MoeRouter, Qwen4Ple, Qwen4PleCache, Qwen4PleEmbeddingTable,
    Qwen4PleF32Table, Qwen4PleNgramHasher, Qwen4PleWeights, Qwen4SparseMoe, Qwen35DeltaNet,
    Qwen35DeltaNetCache, Qwen35DeltaNetWeights, Qwen35FullAttention, Qwen35FullAttentionCache,
    Qwen35FullAttentionWeights, Relu2Mlp, SaltLinear, SignedBlockHadamard, SwiGluExpertStore,
    SwiGluMlp, TensorLoader, TernaryLinear, TokenEmbedding, TransformerBlock,
};
pub use layers::{
    Qwen4QsaGeometry, Qwen4QsaIndexer, Qwen4QsaIndexerCache, Qwen4QsaSelection,
    qwen4_qsa_attention, qwen4_qsa_block_scores, qwen4_qsa_select, qwen4_qsa_top_blocks,
};
#[cfg(all(feature = "host-qtea", feature = "cuda"))]
pub use model::CudaQteaModelLimits;
#[cfg(all(feature = "host-qtea", feature = "tokenizer"))]
pub use model::HostQteaHybridModelLimits;
#[cfg(feature = "host-qtea")]
pub use model::HostQteaModelLimits;
pub use model::QWEN4_DISTILLED_DENSE_EXTENSION;
#[cfg(all(feature = "host-qtea", feature = "tokenizer"))]
pub use model::QteaLoadConfig;
pub use model::{ArchitectureSpec, CacheAdmission, LayerKind, Runner, StreamLimits};
pub use model::{
    ChatRenderOptions, ForwardDump, LayerWeights, ModelRunner, ModelSource, ModelWeights,
    QWEN35_HF_SOURCE_ARCHITECTURE, QWEN35_MTP_UNVERIFIED_REASON, QWEN35_MTP_VLLM_ORACLE_REVISION,
    QWEN35_MTP_VLLM_SOURCE_SHA256, QWEN35_REFERENCE_STATE_MAX_BYTES, Qwen35ContentVerifiedHfSource,
    Qwen35ExecutionBlockOutputBatch, Qwen35ExecutionOutputBatch, Qwen35ExecutionVisitError,
    Qwen35GgufLanguageModel, Qwen35GgufLoadReceipt, Qwen35HfLanguageModel,
    Qwen35HfLanguageMtpModel, Qwen35HfLanguageMtpReceipt, Qwen35HfLanguageReceipt, Qwen35HfSource,
    Qwen35HfSourceIdentity, Qwen35HfTensorMetadata, Qwen35MtpCache, Qwen35MtpInputPlan,
    Qwen35MtpLayerWeights, Qwen35MtpOracleCoverageProfile, Qwen35MtpOracleEvidenceClass,
    Qwen35MtpOutput, Qwen35MtpParityReceipt, Qwen35MtpPromotionError, Qwen35MtpRunner,
    Qwen35MtpStatus, Qwen35MtpWeights, Qwen35ReferenceState, Qwen35SaltV2BundleAdmission,
    Qwen35SaltV2LanguageMtpModel, Qwen35SaltV2LoadReceipt, Qwen35TensorSchemaEntry,
    Qwen35TensorSchemaRole, Qwen35TensorStreamError, Qwen35TextCache, Qwen35TextLayerWeights,
    Qwen35TextMixerWeights, Qwen35TextOutput, Qwen35TextRunner, Qwen35TextWeights,
    Qwen35TritReadLimits, Qwen35UntrustedOutputScopeTranscript, Qwen35UntrustedRuntimeTranscript,
    Qwen35VerifiedHfLanguageMtpModel, Tokenizer, UnverifiedQwen35Mtp,
    qwen35_language_mtp_tensor_schema, qwen36_27b_canonical_source_config,
};
#[cfg(feature = "tokenizer")]
pub use model::{
    GgufBpeTokenizer, HfJsonTokenizer, LoadedModel, ModelLoadResources, ModelResourceAdmission,
    TypedLoadConfig, load, load_streamed_with_resources, load_with_limits, load_with_resources,
};
pub use model::{QWEN4_EXPERT_EXTRA_PLANES_EXTENSION, Qwen4ExpertExtraPlanes};
pub use model::{QWEN4_LOWRANK_EXTENSION, QWEN4_LOWRANK_MAX_RANK, Qwen4LowRankCorrection};
pub use model::{
    QWEN4_PLE_INT8_FORMAT, QWEN4_Q8_EXTENSION, QWEN4_TERNARY_FORMAT, Qwen4Linear,
    Qwen4PleInt8Residency, Qwen4PleInt8Table, Qwen4PleShardTable, Qwen4Q8Tensor,
    Qwen4TernaryCheckpoint, Qwen4TernaryTensor,
};
pub use model::{QWEN4_PLE_T2_B3_EXTENSION, QWEN4_PLE_T2_EXTENSION};
pub use model::{
    QWEN4_ROTATION_EXTENSION, QWEN4_ROTATION_KIND, QWEN4_ROTATION_SIGN_GENERATOR,
    Qwen4InputRotation, qwen4_rotation_signs,
};
pub use model::{QteaModelInventory, QteaModelProfile};
pub use model::{
    Qwen4ExpertStore, Qwen4F32Embedding, Qwen4MoeCache, Qwen4MoeGgufLanguageModel,
    Qwen4MoeGgufLoadReceipt, Qwen4MoeLayer, Qwen4MoeMixer, Qwen4MoeTextRunner, Qwen4MoeWeights,
    Qwen4Q8Embedding, Qwen4TokenEmbedding, qwen4_gguf_ple_table_in_memory, qwen4_mixer_config,
};
#[cfg(feature = "cuda")]
pub use model::{Qwen4MtpPolicy, Qwen4ResidentLoadOptions, Qwen4TernaryResident};
#[cfg(feature = "cuda")]
pub use model::{
    SaltV2LoadedTensorReceipt, SaltV2ModelAllocationReceipt, SaltV2PreservedTensorReceipt,
};
pub use model::{
    TRAINING_SALT_COMPLETED_STEP_KEY, TRAINING_SALT_FORMAT_KEY, TRAINING_SALT_FORMAT_VALUE,
    TRAINING_SALT_GROWTH_RECEIPT_KEY, TRAINING_SALT_HF_CONFIG_KEY,
    TRAINING_SALT_INITIAL_STUDENT_DIGEST_KEY, TRAINING_SALT_PLAN_FINGERPRINT_KEY,
    TRAINING_SALT_PLANES_KEY, TRAINING_SALT_SOURCE_MODEL_DIGEST_KEY,
    TRAINING_SALT_UNTIED_FORMAT_VALUE, TrainingSaltArtifactMetadata, TrainingSaltGrowthReceipt,
    parse_training_salt_artifact_metadata,
};
pub use ops::{
    QB, gqa_attention, quantize_activation_int8, quantize_activation_int8_grouped,
    quantize_activation_ternary, rmsnorm, rmsnorm_zero_centered, rope_apply,
    rope_apply_partial_neox, sample_categorical, sample_greedy, sample_top_k, sample_top_p,
    softmax_rows, truncated_top_k, truncated_top_p,
};
#[cfg(feature = "cuda")]
pub use pv_recovery::{
    DEFAULT_PV_HOST_GRADIENT_BLOCK_ELEMENTS, DevicePvRecoveryCheckpointArtifact,
    DevicePvRecoveryError, DevicePvRecoveryParentContext, DevicePvRecoverySession,
    DevicePvRecoveryStepReceipt, DevicePvRecoveryWeightVisitError,
};
pub use qwen4_moe_config::{
    QWEN4_MOE_DEFAULT_NGRAM_SEED, Qwen4MoeCheckpointConfig, Qwen4MoeExpertConfig,
    Qwen4MoeHyperConnectionConfig, Qwen4MoeIndexerConfig, Qwen4MoeLayerType, Qwen4MoePleConfig,
    Qwen4MoeTextConfig,
};
pub use qwen35_config::{
    QWEN36_27B_REPOSITORY, QWEN36_27B_REVISION, Qwen35CheckpointConfig, Qwen35DeltaNetConfig,
    Qwen35Dtype, Qwen35FullAttentionConfig, Qwen35LayerType, Qwen35MtpConfig,
    Qwen35NormWeightSemantics, Qwen35OutputGate, Qwen35RopeConfig, Qwen35RopeType,
    Qwen35TextConfig, Qwen35VisionScope,
};
#[cfg(feature = "cuda")]
pub use recovery::{
    DeviceRecoveryConfig, DeviceRecoveryError, DeviceRecoveryEstimator, DeviceRecoveryPhase,
    DeviceRecoverySession, DeviceRecoveryStepReceipt,
};
pub use salt_v2_growth::{
    AppliedIntermediateGrowthReceipt, DENSE_GROWTH_ORACLE_ALGORITHM_V1,
    DENSE_GROWTH_ORACLE_TOLERANCE, FixedEmbeddingPolicy, GrowthFunctionPreservationEvidence,
    GrowthPlanError, GrowthReceiptDigest, GrowthResultModelId, GrowthSourceModelId, GrowthTarget,
    GrowthTrackedFp32PayloadEstimate, IntermediateGrowthPlan, MAX_ADDITIVE_PLANES,
    MAX_STAGE1_RECEIPT_WIDTH, PlaneWeightHistogram, ProjectionCoefficientLedger,
    ProjectionGeometry, ProjectionPlaneCounts, Stage2Requirement,
    WHOLE_HEAD_AND_HIDDEN_COEFFICIENT_THRESHOLD,
};
pub use teacher_cache::{
    TeacherCacheError, TeacherCacheReader, TeacherCacheWriter, hash_teacher_corpus,
    hash_teacher_weights,
};
pub use tensor::f16_bytes_to_f32;
#[cfg(feature = "cuda")]
pub use training::{
    HestiaTrainingForward, PackedTrainingForward, ResidentTrainingForward, hestia_device_forward,
    packed_device_forward, resident_device_forward,
};
pub use training::{
    SwiGluTrainingArchitecture, SwiGluTrainingModel, TiedSwiGluTrainingArchitecture,
    TiedSwiGluTrainingModel, TrainingAdapterError, TrainingAttentionConstants, TrainingParameter,
    semantic_training_model_digest,
};
/// (cuda) The CUDA types this crate's own public API returns
/// ([`ModelRunner::new_batch`](model::ModelRunner::new_batch) and friends) —
/// re-exported so downstream code can name them without a direct,
/// version-matched `tritium-cuda` dependency.
#[cfg(feature = "cuda")]
pub use tritium_cuda::{BatchKv, CudaDecodeModel, SaltV2ResidentTensor, TREE_BUCKETS};
