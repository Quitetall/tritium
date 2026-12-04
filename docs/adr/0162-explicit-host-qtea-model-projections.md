# Execute packed QTEA through an explicit host model projection

Status: **PROPOSED implementation candidate**, 2026-10-24. Continues ADR0161;
not human acceptance, pretrained-model qualification or release clearance.

Behind explicit `host-qtea`, add `HostQteaLinear` and `Projection::HostQtea` to the existing model projection
seam. Retain one immutable checked `QteaTensor`, shared by `Arc` when requested,
and call the existing packed CPU arithmetic rather than expanding a dense weight
matrix, dropping the FP8 corrections, or interpreting QTEA as additive SALT.
Use the existing `tritium-cpu` dependency as an optional normal dependency for
this arithmetic, keeping its test dependency; do not duplicate the numeric implementation in the model crate.
Unconditional CPU linkage would pull host-only backend registration into the
default portable dependency graph. Default builds therefore retain that graph;
host-QTEA tests/examples explicitly require the feature. This feature is not a
browser backend and cannot be reported as browser training or inference support.
No new backend capability, wire format, model package or trust promotion follows.

The host name is deliberate: this is scalar host execution with F32 activations,
even when other graph projections use a backend. It is not GPU acceleration,
A16/A8, a `DeviceBuffer`, a resident graph, or a pure additive-ternary projection.
Existing requested-resident compilation must refuse it rather than silently
dequantize or claim device execution. Inspectable-master training must likewise
refuse it, not recover a latent FP32 master from a hard artifact.

Read with the strict existing QTEA reader and explicit encoded/validation limits,
or consume an already checked tensor without copying its byte buffer. Retained
storage is packed bytes plus handle metadata, not allocator/RSS measurement.
Each projection has an explicit maximum staging-byte count. Validate exact input,
output and checked batch geometry before allocation; allocate at most one fallible
`batch * rows` F32 staging buffer, check its actual element capacity against the
ceiling, and preserve the CPU kernel's unchanged-output failure contract. Offer
the same checked arithmetic with caller-owned exact staging for allocation-free
use. Caps are per call, not aggregate model/process admission or a concurrency
budget. Immutable storage and per-call workspace allow concurrent calls without
shared mutable scratch or a mutex.

Exercise actual cold-read packed projections through both the projection seam
and a complete tiny standard transformer runner, including prefill, decode and
reset against a separately constructed decoded numerical reference. The reference
is test-only and must not be retained by the packed runner. Include sparse FP8,
nonzero affine centers/column multipliers, zero and nonzero residual ratios,
batch zero, malformed bytes, nonfinite/overflow, shape/cap refusal and unchanged
outputs. Check clone sharing, no full-weight expansion, unsupported latent-master
training and resident refusal. These are synthetic software checks, not original
checkpoint authentication, full Qwen conversion, quality or physical performance.

Model-level inventory/source/owner binding, a portable QTEA model package,
packed embedding gather, pretrained hybrid/MTP loading and actual capture/quality
remain required. An already checked tensor's embedded digest assertions do not
authenticate an original source or a declared owner. No automatic model-family
fallback or new official-source assertion is introduced. Rollback removes this
additive opt-in host projection and its optional CPU dependency; existing
SALT/dense models and all wire bytes remain unchanged.
