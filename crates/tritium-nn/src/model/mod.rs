//! Model assembly: GGUF weight loading, the tokenizer contract, and the runner
//! that ties config + weights + ops into token generation.
//!
//! This is the top of the inference spine; the heavy integration (full forward,
//! the fidelity ladder, the acceptance gate) lands in WF-4 as documented stubs.

#[cfg(feature = "tokenizer")]
mod bpe_tokenizer;
#[cfg(feature = "tokenizer")]
mod chat_renderer;
mod hf;
#[cfg(feature = "tokenizer")]
mod hf_json_tokenizer;
mod hf_shards;
#[cfg(feature = "tokenizer")]
mod host;
mod limits;
mod qtea_inventory;
pub use qtea_inventory::{QteaModelInventory, QteaModelProfile};
#[cfg(feature = "tokenizer")]
mod load_config;
#[cfg(feature = "host-qtea")]
mod qtea;
#[cfg(feature = "host-qtea")]
mod qtea_execution;
#[cfg(all(feature = "host-qtea", feature = "tokenizer"))]
mod qtea_hybrid;
#[cfg(all(feature = "host-qtea", feature = "tokenizer"))]
mod qtea_load_config;
#[cfg(feature = "host-qtea")]
mod qtea_owners;
#[cfg(all(feature = "host-qtea", feature = "cuda"))]
pub use qtea_execution::CudaQteaModelLimits;
#[cfg(all(feature = "host-qtea", feature = "tokenizer"))]
pub use qtea_hybrid::HostQteaHybridModelLimits;
#[cfg(all(feature = "host-qtea", feature = "tokenizer"))]
pub use qtea_load_config::QteaLoadConfig;
mod qwen35;
mod qwen4_moe;
mod qwen4_moe_gguf;
mod qwen4_rotation;
mod qwen4_ternary;
#[cfg(feature = "host-qtea")]
pub use qtea::HostQteaModelLimits;
mod qwen35_execution;
mod qwen35_gguf;
mod qwen35_hf;
mod qwen35_hf_source;
mod qwen35_mtp;
mod qwen35_mtp_oracle;
mod qwen35_reference;
mod qwen35_salt_v2;
mod qwen35_trit;
#[cfg(feature = "tokenizer")]
pub(crate) mod resident;
#[cfg(feature = "tokenizer")]
mod resident_metadata;
#[cfg(feature = "tokenizer")]
mod resources;
#[cfg(feature = "tokenizer")]
mod retained;
#[cfg(feature = "tokenizer")]
mod retained_plan;
mod runner;
#[cfg(feature = "cuda")]
mod salt_v2;
mod source;
mod staged_calibration;
mod standard;
#[cfg(feature = "tokenizer")]
mod tensor_stream;
mod tokenizer;
mod training_salt;
mod unified;
mod weights;

#[cfg(feature = "tokenizer")]
pub use bpe_tokenizer::GgufBpeTokenizer;
// The tensor-name schema the SALT loader resolves tensors by. Crate-visible so `calibrate` can
// label a converted artifact with the same spellings, instead of a second copy of the convention
// living in whichever crate writes the file. Deliberately not feature-gated: naming has nothing to
// do with tokenizers, and it was briefly captured by the `tokenizer` cfg above.
pub(crate) use hf::NameSchema;
#[cfg(feature = "tokenizer")]
pub use hf_json_tokenizer::HfJsonTokenizer;
pub use limits::{CacheAdmission, StreamLimits};
#[cfg(feature = "tokenizer")]
pub use load_config::TypedLoadConfig;
pub use qwen4_moe::{
    Qwen4ExpertStore, Qwen4F32Embedding, Qwen4MoeCache, Qwen4MoeLayer, Qwen4MoeMixer,
    Qwen4MoeTextRunner, Qwen4MoeWeights, Qwen4Q8Embedding, Qwen4TokenEmbedding, qwen4_mixer_config,
};
pub use qwen4_moe_gguf::{
    Qwen4MoeGgufLanguageModel, Qwen4MoeGgufLoadReceipt, qwen4_gguf_ple_table_in_memory,
};
pub use qwen4_rotation::{
    QWEN4_ROTATION_EXTENSION, QWEN4_ROTATION_KIND, QWEN4_ROTATION_SIGN_GENERATOR,
    Qwen4InputRotation, qwen4_rotation_signs,
};
pub use qwen4_ternary::QWEN4_DISTILLED_DENSE_EXTENSION;
pub use qwen4_ternary::{QWEN4_EXPERT_EXTRA_PLANES_EXTENSION, Qwen4ExpertExtraPlanes};
pub use qwen4_ternary::{QWEN4_LOWRANK_EXTENSION, QWEN4_LOWRANK_MAX_RANK, Qwen4LowRankCorrection};
pub use qwen4_ternary::{
    QWEN4_PLE_INT8_FORMAT, QWEN4_Q8_EXTENSION, QWEN4_TERNARY_FORMAT, Qwen4Linear,
    Qwen4PleInt8Residency, Qwen4PleInt8Table, Qwen4PleShardTable, Qwen4Q8Tensor,
    Qwen4TernaryCheckpoint, Qwen4TernaryTensor,
};
pub use qwen4_ternary::{QWEN4_PLE_T2_B3_EXTENSION, QWEN4_PLE_T2_EXTENSION};
#[cfg(feature = "cuda")]
pub use qwen4_ternary::{Qwen4MtpPolicy, Qwen4ResidentLoadOptions, Qwen4TernaryResident};
pub use qwen35::{
    Qwen35TextCache, Qwen35TextLayerWeights, Qwen35TextMixerWeights, Qwen35TextOutput,
    Qwen35TextRunner, Qwen35TextWeights,
};
pub use qwen35_execution::{
    Qwen35ExecutionBlockOutputBatch, Qwen35ExecutionOutputBatch, Qwen35ExecutionVisitError,
    Qwen35UntrustedOutputScopeTranscript, Qwen35UntrustedRuntimeTranscript,
};
pub use qwen35_gguf::{Qwen35GgufLanguageModel, Qwen35GgufLoadReceipt};
pub use qwen35_hf::{
    Qwen35HfLanguageModel, Qwen35HfLanguageMtpModel, Qwen35HfLanguageMtpReceipt,
    Qwen35HfLanguageReceipt, Qwen35MtpPromotionError, Qwen35TensorSchemaEntry,
    Qwen35TensorSchemaRole, Qwen35VerifiedHfLanguageMtpModel, qwen35_language_mtp_tensor_schema,
};
pub use qwen35_hf_source::{
    QWEN35_HF_SOURCE_ARCHITECTURE, Qwen35ContentVerifiedHfSource, Qwen35HfSource,
    Qwen35HfSourceIdentity, Qwen35HfTensorMetadata, Qwen35TensorStreamError,
    qwen36_27b_canonical_source_config,
};
pub use qwen35_mtp::{
    QWEN35_MTP_UNVERIFIED_REASON, QWEN35_MTP_VLLM_ORACLE_REVISION, QWEN35_MTP_VLLM_SOURCE_SHA256,
    Qwen35MtpCache, Qwen35MtpInputPlan, Qwen35MtpLayerWeights, Qwen35MtpOracleCoverageProfile,
    Qwen35MtpOracleEvidenceClass, Qwen35MtpOutput, Qwen35MtpParityReceipt, Qwen35MtpRunner,
    Qwen35MtpStatus, Qwen35MtpWeights, UnverifiedQwen35Mtp,
};
pub use qwen35_reference::{QWEN35_REFERENCE_STATE_MAX_BYTES, Qwen35ReferenceState};
pub use qwen35_salt_v2::{
    Qwen35SaltV2BundleAdmission, Qwen35SaltV2LanguageMtpModel, Qwen35SaltV2LoadReceipt,
};
pub use qwen35_trit::Qwen35TritReadLimits;
#[cfg(feature = "tokenizer")]
pub use resources::{ModelLoadResources, ModelResourceAdmission};
#[cfg(feature = "tokenizer")]
pub use retained_plan::{
    ModelLoadPlan, StreamedModelLoadPlan, TensorLoadPlan, inspect_trit_file,
    inspect_trit_file_streamed, inspect_trit_file_streamed_resident,
};
pub use runner::{ForwardDump, ModelRunner};
#[cfg(feature = "cuda")]
pub use salt_v2::{
    SaltV2LoadedTensorReceipt, SaltV2ModelAllocationReceipt, SaltV2PreservedTensorReceipt,
};
pub use source::ModelSource;
#[cfg(feature = "tokenizer")]
pub use source::{
    LoadedModel, load, load_streamed_with_resources, load_with_limits, load_with_resources,
};
pub(crate) use staged_calibration::{dense_source_weights, dense_stage_weights};
pub use tokenizer::{ChatRenderOptions, Tokenizer};
pub use training_salt::{
    TRAINING_SALT_COMPLETED_STEP_KEY, TRAINING_SALT_FORMAT_KEY, TRAINING_SALT_FORMAT_VALUE,
    TRAINING_SALT_GROWTH_RECEIPT_KEY, TRAINING_SALT_HF_CONFIG_KEY,
    TRAINING_SALT_INITIAL_STUDENT_DIGEST_KEY, TRAINING_SALT_PLAN_FINGERPRINT_KEY,
    TRAINING_SALT_PLANES_KEY, TRAINING_SALT_SOURCE_MODEL_DIGEST_KEY,
    TRAINING_SALT_UNTIED_FORMAT_VALUE, TrainingSaltArtifactMetadata, TrainingSaltGrowthReceipt,
    parse_training_salt_artifact_metadata,
};
pub use unified::{ArchitectureSpec, LayerKind, Runner};
pub use weights::{LayerWeights, ModelWeights};
