# Load hybrid language/MTP QTEA through the existing Qwen assembler

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0165;
not original-source custody, official Qwen execution or MTP verification.

Add the explicitly selected `tritium.qtea-hybrid-model.v1` manifest profile.
Reuse the seek-backed envelope, named QTEA matrices and preserved vectors, but add
an exact-shaped `Preserved` floating-point tensor role for non-matrix state such
as depthwise convolution. Do not flatten convolution into an invented norm vector
or treat a dense matrix as an allowed fallback. The original standard profile,
encoder and reader still reject hybrid profiles and the new preserved role;
their existing bytes and limits keep their meanings.

The hybrid receiver has its own mandatory positive preserved-tensor element cap,
in addition to existing source/metadata/owner/asset/vector/QTEA limits. Retain
exact rank/dimensions and finite F16/BF16/F32 decode; checked rank/product/byte
length admission precedes owned reads. The new variant is additive on the wire
but source-breaking for exhaustive matches on the pre-release Rust enum:
downstream consumers must explicitly handle or reject it. No released standard
artifact migration or silent reinterpretation is authorized. Rollback removes
the hybrid entry points/new role and continues rejecting hybrid artifacts.

Add `LoadedModel::load_qtea_hybrid` with explicit hybrid limits and one retained
source handle. Validate exact Qwen checkpoint configuration and complete canonical
language-plus-MTP names, roles and original shapes through the existing schema
before numerical materialization. Require QTEA for every schema Matrix (including
embedding/head/MTP), Vector for rank-one preserved state, and exact-shaped
Preserved for higher-rank preserved state. Reject missing/extra/wrong-role/shape
owners. The architecture's existing supported one-layer/shared-embedding MTP and
untied language-head constraints remain binding; vision remains deferred.

Use the existing Qwen tensor-source seam, language/MTP weight assembler,
Qwen35TextRunner, UnverifiedQwen35Mtp and common Runner. All QTEA matrices remain
packed/shared; preserved state alone widens to finite F32. Reuse aggregate actual
unique packed capacities plus each preserved F32 capacity accounting; keep source,
metadata, transient decode, staging, cache and physical RSS separate. Validate
stream/cache and real source tokenizer before weights; terminal source verification
and complete graph construction precede the final honest ModelLoaded observation.
MTP remains retained and Unverified, not executable speculative authority.

Extend the existing shared QteaLoadConfig with an explicit hybrid host-load
profile and positive `max_preserved_tensor_elements`. Omission preserves the
standard request; explicit null/zero or supplying this field with the standard
profile refuses. CLI/loopback serving retain their existing CPU-only candidate,
template, no-fallback and readiness restrictions. No new parallel chat runner,
GPU claim, source authentication, public trust promotion or quality receipt.

Verify both profiles' strict separation, exact preserved shapes/caps/numerics,
complete language/MTP coverage, native-fit tiny mixed DeltaNet/attention graph
execution against a decoded test oracle, cache reset/segmentation, source-bound
text/identity and Unverified MTP status. Run actual CLI/HTTP/SSE on the resulting
synthetic hybrid carrier where supported. These checks do not qualify pretrained
Qwen, original-source capture, physical memory/performance, security or Stage7.
