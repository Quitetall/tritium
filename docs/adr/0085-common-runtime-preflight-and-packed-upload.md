# ADR0085 — Common runtime preflight and bounded packed upload

Status: PROPOSED (2026-10-13). Extends ADR0044/0068/0074/0079. Implemented
candidates are described below; no owner acceptance or empirical release
clearance is inferred.

The recovered original compact package is now published and cold-replayed, but
portable loading still collects each encoded tensor, decodes a full additive
trit buffer, and asks the backend to repack it. Separate source/decode, payload,
cache and resident ceilings do not establish a whole-model admission. Deepen
the common loader with one retained-source plan and a bounded packed-upload
seam shared by CPU/CUDA and other backends, rather than a Qwen-specific loader.

## Decision and scope

1. Prepare one non-forgeable internal plan from the actual retained reader,
   selected complete level, config, exact standard/hybrid language/MTP inventory,
   tokenizer/vocabulary requirements and requested execution/context. Ordinary
   loading and read-only inspection must use the same plan. Inspection cannot
   emit ModelLoaded, upload weights, bind a listener or claim model quality.
   Retain the file handle; preserve terminal package/source checks and external
   immutable custody requirements. Hashes are not an atomic writer snapshot.
2. Report separately: encoded source/metadata, largest tensor decode/working
   overlap, retained native/emulated payload, preserved widened values, tokenizer,
   host KV/Delta state, device graph/state/scratch and uncovered allocator/driver
   costs. Compute checked conservative sums/maxima over actual upload order,
   graph lifetimes and sharing (including tied embedding/head and MTP). No
   compressed file size is substituted for decoded or peak memory. Unknown
   backend cost stays unknown, never zero or a permissive assumed fit.
3. Admit aggregate logical payload and bounded working storage before the first
   tensor read/decode/upload. Backend-specific native costs must reuse that
   backend's real layout/index/scale planners, not duplicate guessed formulas.
   Read-only inspection can describe unsupported execution without initializing
   a GPU. A successful logical plan is not physical RAM/VRAM qualification;
   run limits and independently measured physical gates remain required.
4. Add an explicit checked packed-source adapter at the common upload seam.
   Stream validated codec windows into the backend's real native layout; avoid
   a complete intermediate i8 trit buffer and avoid collecting a whole encoded
   tensor when bounded streaming is available. CPU B3 and CUDA D2/native layouts
   are real distinct adapters: scale widening, plane padding, variable counts,
   per-tile indices, basis order and endian/layout transforms must be explicit.
   Do not memcpy portable container bytes into incompatible device structures.
   The existing decoded TensorView path remains a numerical oracle/explicit
   compatibility route, not an unreported fallback for native-only requests.
5. Shared reservations cover lifetime and rollback of retained payload and
   workspace separately. Reserve before allocation, release transient storage
   before the next upload, drop unpublished partial handles on any failure,
   and preserve evidence recording semantics. Late mutation/fault refusal must
   not yield an admitted model or production readiness.
6. CLI/typed serving/inspection expose explicit bounds and compact plan summaries,
   not giant count arrays or a second full-manifest JSON tree. Typed candidates
   remain loopback-only with production false, MTP unverified, and original
   completeness/official-authentication flags unchanged. No serving-format or
   independent-release receipt is manufactured from a load plan.
   Report actual selected-level names from the manifest, including in migration
   inspection/import/replay JSON: original profile names are not target level
   names. This additive discovery change is the first small implementation slice.

## Shared source-preparation interface candidate

The next slice adds `tritium_nn::inspect_trit_file(path, level, receiving,
read_decode_limits, optional_stream_limits) -> ModelLoadPlan` behind tokenizer
support. Its immutable descriptive plan is produced by the same private graph/
tokenizer preparation consumed by ordinary retained-file/borrowed loading.
Hybrid schema/config/cap preparation is shared with the existing weights-only
entrypoint; prepared assembly preserves terminal source guards, leases and
ModelLoaded emission only after successful runtime construction.

`ModelLoadPlan` exposes actual source identity/architecture/file length,
per-selected-tensor encoded and logical full-decoding bytes, checked sums,
maximum encoded+decoded payload pair, tokenizer encoded lengths and optional
logical host-cache admission. This does not add a second manifest/count tree.
Backend payload remains None/unknown. The pair excludes metadata, allocation
slack, backend copies, preserved retained values and cache/device costs; neither
it nor the sums is a whole-runtime fit/peak-RSS claim. Aggregate backend/working
reservations and packed upload remain subsequent required slices, not completed.

`tritium inspect-trit` publishes status source-prepared-not-runtime-admitted,
weights_uploaded:false and explicit unknown physical/backend costs. Source,
manifest/directory/config/tensor/decode caps remain explicit; stream bounds are
all-or-none. Bounded borrowed serialization limits the entire JSON plus newline
(default1MiB) and publishes no partial stdout on overflow. Final source verify
precedes publication. Format canonical codec-window checks remain, without a
full matrix materialization, backend initialization or model-load event.

Ordinary source inspection does not substitute joined ancestry. The existing
original-captured C fixture is refused by the ordinary retained reader with
Schema("Semantic(None, invalid type: sequence, expected map)"); its separate
joined carrier still drives existing generation tests. This limitation is
recorded, not changed into a bypass or claimed as a precise authority diagnosis.
Positive CLI tests instead use actual public KeepDense conversion artifacts.

## Backend planning and workspace interface candidate

Add sealed, allocation-free `AdditiveMetadata` over existing UniformPlan,
PerTilePlan or validated decoded views, and `TensorMetadata` for dense/additive
geometry. No coefficient/count/index copy or backend initialization is required.
`TernaryBackend::tensor_upload_plan` returns optional `TensorUploadPlan` containing
structural TensorCaps and explicit host/device upload-workspace ceilings. Default
None is unknown/unsupported, never a zero-byte fit. Metadata does not certify
values, S34 zero patterns, finite decoded weights or physical/device execution.

CPU planning and actual upload share the canonical plane/scale/index/plane-start
ledger; numerical/S34 checks remain on the actual path. CUDA planning and actual
upload share header/codec/scale/row-index/count offset and u32 ABI geometry.
`CudaBackend::plan_tensor_metadata` is a pure associated interface without device
initialization. CUDA explicit host workspace conservatively covers packed staging
and the overflow-risk finite-check row, which have sequential lifetimes. Driver,
allocator/pinned staging and execution state/scratch remain excluded/unknown.

`upload_tensor_logged_with_resources` extends the existing common upload module
with separate logical payload/host-workspace/device-workspace ledgers. Reserve
workspace and payload before actual numeric capability validation/transfer;
require actual caps/payload equal the plan before successful evidence. On failure
release all reservations/private buffers; on success retain only payload with
the returned handle. Shared ledger reuse intentionally charges overlapping
domains to one limit. Unknown planning refuses this explicit path without fallback.
Existing decoded/legacy upload interfaces retain their prior behavior and do not
gain whole-memory claims. The source decoded buffers already exist at this seam:
model-level pre-decode aggregate planning/reservations and streaming upload are
still required next, not completed by this candidate.

Verify all admitted CPU laws/codecs, Uniform/PerTile/ragged/pruned layouts, basis,
scale types and actual upload bytes. Test budget refusal before numeric/transfer
calls, capability changes, transfer/recording failures and final-owner release.
Pure CUDA metadata tests and check-only compilation are software evidence, not
physical VRAM/performance/native qualification. Existing numerical gates remain.

## Implementation sequence and observable verification

### Aggregate retained-loader resource admission candidate

`load_with_resources` opts retained typed file/borrowed callers into five shared
logical ledgers: matrix payload, current source encoded+decoded workspace,
explicit backend host/device upload workspaces, and retained preserved-f32 plus
host language-cache payload. It requires explicit StreamLimits. Ordinary source
metadata/config/tokenizer preparation still occurs first; the reader's bounded
canonical codec validation can read source windows. Aggregate admission precedes
complete tensor collection, decoding, upload and graph cache construction.

Use the authoritative standard graph requests (tied head charged once) and exact
hybrid language/MTP roles, not tensor rank alone: preserved convolution tensors
remain host-owned. Backend plans use sealed borrowed metadata with no coefficient
or per-tile index allocation. Check per-tensor policy and checked aggregate sums,
then reserve every domain. Reusing one ledger charges simultaneous domains to one
cap. Reserve maximum source/backend workspace for the whole serial assembly;
this conservative envelope avoids a probe/drop race with concurrent loads.

`TensorPayloadBudget::partition` holds one whole-model parent reservation before
decoding; child upload handles keep it alive until their final owner drops.
`reserve_storage` returns an opaque non-cloneable lifetime guard. Bind the retained
host guard to Runner, after its executor in drop order, so moving the runner out
of LoadedModel preserves custody. Source/backend workspace partitions release at
the end of successful assembly; every failure rolls back guards/private handles.
Freeze expected upload plans and refuse changed plans/caps or aggregate byte
differences. Earlier successful upload observations are not ModelLoaded success.

`Runner::resource_admission` reports only these covered logical domains. Missing
backend planning, resident graph planning and non-retained carriers refuse this
explicit route without fallback. Existing compatibility loading is unchanged.
This does not certify complete physical fit: metadata/tokenizer heaps, allocation
slack, driver/pinned staging, runtime activation scratch and device resident graph
costs remain excluded/unknown. Full-trit decoding still exists; packed streaming,
CLI/serving adoption and measured full-model qualification remain required.

1. Extract current retained metadata/config/inventory/cache planning into a
   private prepared module; run existing public standard/hybrid loader tests.
2. Add bounded inspection using that module and report the actual recovered
   compact package. Test zero uploads/readiness/listeners, exact shapes and
   overflow/missing/unsupported costs, output caps and source mutation.
3. Bind real native payload/workspace planning to CPU packed upload. Test public
   file load versus decoded oracle for D2/B3/S34, Uniform/PerTile, all supported
   scale types, pruned planes, padding and SignedRht basis. Verify peak overlap,
   no whole-trit allocation, aggregate refusal before upload and fault cleanup.
4. Implement CUDA streaming/transcode behind the same checked seam; compare
   actual native gather/matmul and standard/hybrid graph outputs, no fallback,
   measured host/VRAM peaks, cancellation, source mutation and lease recovery.
5. Run the real provisional package under admitted local memory limits, first
   load-only then bounded prefill/one-token decode/chat. Record exact package,
   source, binary, device, settings and logs. Coherence/quality/performance and
   official source identity require their separate frozen gates.

### Encoded streaming upload interface candidate

Add TensorStreamSource at the backend seam: sealed TensorMetadata, explicit
CanonicalRawAdditive or DenseLittleEndian precision, exact encoded length, and
a synchronous repeatable bounded byte visitor. Source implementations own their
digest/source checks; effects remain private until visit and enclosing source
verification succeed. Default tensor_stream_plan is None and default streaming
upload refuses; never collect/decode implicitly as a compatibility fallback.
The runtime reserves planned payload/upload work before invoking the source,
checks returned bytes and stable planning, and records the existing upload
observation only after success. Logical decoded_source_bytes retains its existing
scalar-payload meaning; it does not claim a decoded buffer was allocated.

The retained format reader exposes a borrowed named tensor stream by splitting
immutable binding metadata from the retained package handle. No count array or
second tensor metadata tree is cloned. CPU builds its canonical native packed
buffer directly from bounded bytes, validates that buffer using AdditivePayload's
bounded canonical codec/scale validator, and builds owned PerTile indices once.
This copying route is specific to CPU's exact plane/scale ordering and precision;
CUDA must explicitly transcode its different header/indices/layout and may not
inherit CPU's copying assumption. Dense f16/bf16/f32 streams widen directly into
the one final f32 backend vector, with scalar carry across arbitrary chunk splits
and finite checks. Source windows are at most64KiB, independently of tensor size.

load_streamed_with_resources opts the same retained loader into mandatory encoded
streaming for every matrix, including embedding and MTP. Preserved host tensors
still use their existing bounded full-vector decoding. Plan source workspace as
the maximum bounded source window or preserved encoded+decoded pair, not the
largest matrix's full-decoding pair. Reserve all aggregate covered domains first;
freeze per-matrix stream plans and preserve terminal ModelLoaded/source checks.
Existing compatibility/resource-decoded loading is unchanged. Missing streaming
support refuses without fallback. Physical memory, resident graph, performance,
quality, serving adoption and all other release gates remain open.

### CUDA native-envelope streaming candidate

Current CUDA kernels already consume canonical D2/B3/S34 and F16/F32 scales.
Reuse that exact codec/scale planner, rebuilding its60-byte header, per-plane
row/scale prefix indices and count trailer around streamed canonical bytes.
Share native-envelope construction with the decoded oracle rather than copy a
complete portable blob into a differently indexed device buffer. Validate the
private canonical region and preserve actual finite-decoded-weight checks,
including accepting finite cancellation when a conservative bound overflows.
Only transfer after source/numerical validation succeeds; no full trit master.

This candidate retains one native host staging buffer for H2D transfer. Streaming
host-work planning conservatively covers staging plus concurrent bounded codec
scratch. Exceptional finite-weight validation uses small per-plane scalar cursors
over the native row indices, not a full f32 row or dense matrix. Existing
decoded planning's sequential max remains unchanged. No claim of fully bounded
constant-size CUDA staging or driver/pinned/physical costs is made. Dense
little-endian f16/bf16/f32 widens into a single host f32 staging vector. A shared
format DensePayloadDecoder writes caller-owned scalar storage with constant
carry, finite/length/poison checks; CPU and CUDA reuse it instead of divergent
conversion loops. Pure planning/host-envelope parity is separate from physical
CUDA gather/matmul, graph, peak-memory and performance qualification.

### Typed serving adoption candidate

Add optional `streamed_resources` to the bounded typed load JSON with explicit
source, host-upload, device-upload and retained-host byte ceilings; existing
max_payload_bytes covers aggregate matrix payload. Require explicit stream_limits
and Host graph selection. Device workspace may be zero only as an enforced
ceiling for explicitly zero-cost plans; other ceilings must be positive.
Select the common load_streamed_with_resources route without decoded fallback.
Unknown backend planning, exceeded budgets or source/transfer faults refuse
before listener construction and drop unpublished handles. Resource guards follow
the Runner into the existing serving worker. Omission retains compatibility.

Add nullable resource_admission to RunnerRuntimeInfo and /readyz.runtime_info,
containing the five covered logical byte domains. Serialize a small diagnostic
snapshot, not receipts or full tensor arrays. Non-serving/no-tokenizer and
compatibility loads report None/null, never fabricated zero cost. Preserve
loopback-only launch restrictions, production_artifact:false, startup_receipt:null,
MTP Unverified and original provenance/completeness rules. This is not complete
physical fit, resident graph, actual-Qwen quality or independent release clearance.
Verify the real binary's standard/hybrid dense/additive chat/SSE fixtures,
contract and covered-budget refusals, compatibility null diagnostics, plus a
separate required-device CUDA fixture test. CLI generation adoption remains owed.

### Shared typed configuration and CLI generation candidate

Move the existing typed JSON parser/validation/execution/resource selection into
tritium_nn::TypedLoadConfig, behind tokenizer support, with bounded read and
caller-owned backend/evidence. Preserve the serving JSON, compatibility/resident
behavior and loopback/readiness rules. Frontends own diagnostics and lifecycle;
no shared loader initializes a backend or listener. Private fields and load-time
validation prevent policy mutation bypass; require_encoded_streaming explicitly
refuses absent resources instead of falling back.

Add tritium generate --typed LOAD_JSON [--backend NAME] --eos ID and exactly one
prompt source. It conflicts with legacy --model and joined-capture selection.
Typed CLI requires streamed_resources and stream_limits, defaults the registry
backend to cpu, validates configuration before backend initialization, and keeps
explicit EOS sentinel policy. Legacy/joined defaults and ancestry remain unchanged.
Typed token JSON has a16MiB read ceiling and ID-count/output-capacity check before
backend initialization; legacy token-file behavior remains unchanged.
Generated text/IDs retain existing output shape; stderr logical diagnostics do
not grant source authentication, MTP, physical-memory or release authority.

Runner::prefill_segmented_cancellable centralizes existing serving segment and
single-token cached DeltaNet continuation, validating the entire prompt first.
Runner::generate_bounded validates prompt/output capacity before reset/work,
refuses context overflow instead of silently clamping, and omits the unused final
forward. Zero requested output skips graph work; execution errors reset the
private stream. Legacy generate/prefill semantics remain unchanged. Serving uses
the shared segmented helper with its existing cancellation/reset policy.
Verify segment splitting, exact context boundary, EOS, zero output, invalid IDs,
refusal/rollback and CPU/CUDA fixtures independently of full-Qwen quality gates.

### Bounded CUDA transfer candidate

Add AdditiveStreamValidator in format, sharing canonical codec/scalar checks with
the existing range validator. Borrow counts, retain only u8-bounded plane ranges
and fixed codeword/scalar scratch, support arbitrary chunk boundaries, exact
length and poison-after-error. finish reports maximum stored scale, not validated
decoded sums. It does not own source authentication/custody. Add explicit
StreamPoisoned error rather than allowing ignored failures to finish successfully.

Build the private CUDA allocation directly through bounded byte/scalar windows,
generating native header/index/count suffix from metadata without a whole host
envelope. Canonical validation accompanies upload, but bytes remain unpublished
until source visit, canonical finish, numerical checks and explicit stream
synchronization succeed. On any failure drop the private allocation. The earlier
candidate's pre-transfer validation order becomes pre-publication validation;
no unvalidated handle or successful observation escapes.

Use the same device stored-weight decoder as gather for exceptional finite-sum
validation when the conservative bound overflows, preserving finite cancellation.
Additive stream planning charges a conservative constant128KiB host workspace
and4-byte device validation flag; zero device-work ceilings now intentionally
refuse additive CUDA requests. Migrate illustrative CUDA configurations/tests
to include that declared cost; CPU and dense zero-work declarations remain real.
Dense widening uses bounded encoded/f32 scratch, not a whole host f32 matrix.
Driver/pinned/compiler scratch/allocator and physical peaks remain excluded or
unknown. No claim of full graph residency, real-model performance or physical
qualification follows from logical constant workspace.
The initial transfer uses ordinary host windows and explicitly synchronizes each
copy before reusing them: pinned cudarc0.19.9 HostSlice for slices/Vec supplies no
source-lifetime synchronization guard. This correctness baseline does not claim
asynchronous overlap or optimal transfer throughput. A bounded pinned/event-aware
pipeline is a subsequent optimization with its own accounting and physical gates.

### Pinned double-window transfer candidate

Replace per-window global stream drains with two bounded pinned windows and
checked, explicitly recorded per-window completion events. Reuse the existing
PinnedPrefix owner adapter; initialize all pinned elements via raw writes before
typed slices, wait before any DMA source is mutated, and retain each window until
its own completion. Alternate slots so host validation/filling can run while the
preceding copy is queued. A private cached pointer avoids driver synchronization
for every four-byte suffix append, guarded by exclusive Rust borrowing and
completion state. The event mechanism does not depend on cudarc automatic
tracking being enabled. In-progress graph capture refuses, not retained host
pointers in a future graph; concurrent capture/load remains outside qualification.

Mark enqueue pending before calling the driver. If enqueue or event recording
fails, drain before dropping source memory rather than trusting a stale event.
Cleanup records errors and attempts a fallback drain; normal completion checks
remain fallible and precede exposure. Check the context's deferred error channel
after pinned owners drop, so cleanup errors cannot accompany successful exposure.
Keep terminal stream checks, source and
canonical/numerical validation, rollback and readiness restrictions unchanged.

Declare192KiB additive/384KiB dense host-work ceilings, including both pinned
buffers and bounded decoder/metadata scratch; additive device flag remains4 bytes.
These ceilings replace the synchronized candidate's128KiB/192KiB declarations.
Driver registration/page rounding/compiler/allocator overhead, real physical
peaks and performance remain unknown. Actual overlap and speedup need separate
measurement, not inference from use of asynchronous calls. No model-quality,
whole-graph residency or public release claim follows.

### Read-only aggregate streaming plan candidate

Extract the loader's aggregate resource calculation from reservation into one
private module. Loading continues to reserve and freeze its per-tensor plans;
read-only inspection uses the identical graph requests, tied-handle accounting,
preserved convolution/vector roles, bounded source-window/preserved-pair maxima,
backend workspace maxima and retained-host cache sum, without reservations or
uploads. Add inspect_trit_file_streamed with an injected pure streaming planner,
explicit stream limits and tensor upload policy. Return an immutable descriptive
StreamedModelLoadPlan with source plan and five covered logical cost getters,
not a ModelResourceAdmission, loaded model or receipt. Unknown backend plans,
encoded geometry/policy errors, arithmetic overflow and terminal source mutation
refuse; no decoded or guessed-zero fallback.

Extend inspect-trit with optional --backend cpu|cuda requiring the complete stream
limits. Optional --native-only and --max-tensor-payload-bytes enforce the selected
backend's per-matrix structural policy; they require --backend. CPU uses its
existing structural planner, CUDA its pure associated
planner without GPU/context initialization. CUDA feature absence refuses rather
than probing a runtime registry. Keep source-only defaults and bounded output;
report resource-planned-not-runtime-admitted, weights_uploaded:false,
backend_initialized:false and the five logical costs. No payload is allocated,
ledger reserved, listener bound or readiness/quality/source-auth claim emitted.
Metadata/tokenizer heap, allocation/driver/activation costs and physical fit remain
unknown. Test standard tied/untied and hybrid language/MTP/preserved roles against
actual streamed loader admissions, plus unknown/cap/policy/geometry/mutation
refusals and CPU/CUDA CLI inspection with CUDA_VISIBLE_DEVICES empty.

## Alternatives and rollback

Raising caps and relying on cgroup OOM preserves giant transient buffers and
cannot explain fit before loading. A separate legacy/Qwen fast loader fragments
semantics and authority. Mmap alone does not remove decoded expansion or device
transcode. Use the common prepared/upload modules instead; rollback removes new
selection/inspection and restores the existing decoded route without rewriting
artifacts, qualifications, identities or frozen gates. Entropy/sharding and
out-of-core residency must extend the same plan, not invent a parallel loader.

Source basis: code839426db, model/retained.rs, model/qwen35_trit.rs,
model/source.rs::upload_matrix, layers/tensor.rs, runtime/tensor_upload.rs and
cpu/semantic/packed.rs. The original compact migration checkpoint records the
7.68GB actual package and cold replay; this ADR does not claim chat currently works.
