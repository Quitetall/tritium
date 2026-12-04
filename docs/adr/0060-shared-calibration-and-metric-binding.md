# ADR 0060 — Shared calibration and metric binding

Status: **PROPOSED** (implementation design candidate, 2026-10-10)

- Decider: Brian Lam; no profile freeze, empirical clearance or activation recorded.
- Implements accepted ADR0044 D1/D3/D5/D11/D12; follows candidates ADR0056–0059.
- Source inspected: `b1b9cce5c0bc5a820fe1ab3af9e8a44ebd3a4e41`.

## Current gap

The numerical primitives already exist in `salt_v2_curvature.rs`: deterministic,
source-bound InputGram and dense/indexed OutputFisher accumulation, selection
matching, shard merging and `build_kfac_metric`. `salt_v2_evidence.rs` already
owns a transactional grouped producer, but its S2KF contract fixes G128,
requires aligned columns and persists a legacy record. It must not become a
new generic wrapper that silently imposes those restrictions on `.trit`.

The model engine currently admits Identity or one requested raw full input Gram
whose numerical content digest is checked. That check does not bind calibration
source/data/tokenizer/masks/selection, nor does it admit row-specific K-FAC.
`calibrate_tapped` emits only three input roles through an internally owned tape;
it does not emit OProj/Head or give callers a post-backward gradient phase.
The existence of Tap enum variants or a Fisher accumulator is not coverage.

## Decision candidate

### One collector, existing numerical reductions

Put calibration orchestration at the quantization engine's seam, not in each
CLI/Python/Qwen surface. The collector owns validated per-tensor plans, source
and selection binding, admission, paired accumulation and finalization. Reuse
the existing Gram/Fisher/reduction/metric implementations; do not copy their
loops, hash domains or numerical validation into adapters or tests.

Plans and finalized binding vocabulary live in `tritium-schema`, with generated
projections. Keep the numerical arrays owned by quantization/format rather than
embedding large arrays in schema observations. A calibration plan explicitly
selects input partition (full or declared grouped approximation), output factor
(absent, dense Fisher, indexed Fisher), original tensor geometry, consumer,
sample domain, source/data/tokenizer identities, weights/masks and damping.
Statistics partition is independent of weight scale group and basis block.
Unsupported geometry/estimator combinations fail before accumulation. There
is no silent full-to-grouped, Fisher-to-Identity or missing-tap fallback.

The existing reducers hash source identity into each sample selection leaf;
their legacy bound evidence cannot be rebound after accumulation. Replay binds
the verified cache identity before the first batch. For live tap production,
finalize a bounded immutable activation/gradient cache or spool and its actual
manifest/content identity first, then reduce that stream. This is an additional
read/reduction pass, not a second neural forward or invented placeholder hash.
A future direct live-stream binding protocol requires a separately versioned
candidate and parity/provenance tests; do not retrofit it by mutating old IDs.

The first finalized-cache candidate is owned in memory, with pre-copy logical
byte/sample/window limits and immutable payloads after finish. It captures exact
tokenizer/declared objective-recipe bytes, one actual token ID per sample, paired
f32 activation/output-gradient buffers or explicit gather/indexed factors, f64
weights and masks. Malformed masked values reject too; failed capture must not
advance windows, bytes or identities. Identity reduction starts only after
finalization, using the existing shared collector with the actual finalized IDs.
No fake bootstrap source/cache/token hash, copied Gram/Fisher algorithm or new
forward pass is admitted. Replay chunking may differ from declared model-context
windows and must preserve selection/factor content with the same finalized IDs.

Candidate cache domain `tritium.calibration.cache.v1` uses BLAKE3 derive-key over
original model ID, length-prefixed UTF-8 tensor name, rank/dimensions, precision
(F16=0/BF16=1/F32=2), consumer (Matmul=0/GatherIdentity=1), output encoding
(None=0/Dense=1/Indexed=2), first sample ordinal, tokenizer and objective byte
digests, window count, then each window's sample count, u32 token IDs, f32 input
bits (absent for gather), output bits (indexed row u64 then f32 factor per sample),
f64 weight bits and byte masks. Counts/lengths/dimensions/ordinals are u64 LE;
scalars/token IDs are LE; digests are 32 bytes. Absent weights/masks canonicalize
to actual all-one/all-true buffers. Limits, physical replay chunking and numerical
partition/damping are excluded from cache content identity. Token context domain
`tritium.calibration.tokens.v1` hashes tokenizer digest, first ordinal, window
count, each window length and actual u32 tokens. Context boundaries are semantic,
not physical chunks. No legacy curvature hash domain or evidence v1 field changes.

This establishes ownership/byte binding, not independent proof that a tokenizer,
declared objective/teacher recipe or supplied gradients were executed. Model-source
equality, typed audited recipe/metric observations, actual full-model tap coverage,
persisted/shared/mmap/spooled cache verification, aggregate process/metadata/RSS
admission and independent empirical reproduction remain required. The in-memory
candidate is not substituted for that final scope and introduces no binary magic
or independent receipt file. Legacy caches/producers remain unchanged.

The first durable transport uses the existing `.trit` envelope, blob hashes,
canonical CBOR parser and bounded writer. Its canonical manifest is the two-item
array `["tritium.calibration-cache.v1", CalibrationCacheManifest]`, where the
Rust-owned manifest contains the actual binding and ordered nonzero window sample
counts. Manifest bytes are capped at 1 MiB; counts must match the bound total.
Exact tokenizer/objective bytes and per-window little-endian tokens, inputs,
dense gradients or interleaved u64 row/f32 indexed factors, f64 weights and byte
0/1 masks are ordinary named Asset blobs. Names are `tokenizer`, `objective` and
`window/{decimal-index}/{tokens,input,output,weights,mask}`; input is absent for
gather and output absent for input-only. Duplicate, missing, extra or wrong-kind
blobs reject, as do mismatched lengths, profile/context identities or admission.
Readers check package, metadata and logical limits before payload copies, then
replay through the same builder and recompute every existing identity; a stored
binding alone is not trusted. No parallel hash or Gram/Fisher implementation is
introduced. Physical PackageId is distinct from logical CalibrationCacheId.
This additive candidate is a whole-package in-memory transport, not the required
streaming/spooled/mmap or aggregate RSS path. An additive export adapter may
write through ADR0058's common caller-owned `Write` interface instead of retaining
the complete output package. Both buffered and writer exports share one actual
manifest/scalar/blob preparation; no copied encoder, hash or layout is allowed.
The complete physical bound is checked before the first destination write;
short writes and Interrupted are handled by the common writer. A typed I/O error
may leave partial output and returns no PackageId. The adapter does not flush,
sync, seek, publish or remove caller files. Actual input cache, scalar staging and
metadata remain retained: this is not source/window spooling, mmap, streaming
decode or aggregate RSS qualification. Those remain in scope and
must preserve this logical identity/replay contract rather than replace it with
a weaker cache or recipe claim. No independent evidence receipt is introduced.

Bounded paired batch mutation is atomic, using the existing transactional
accumulator mechanisms. Invalid gradients must not leave an advanced Gram;
invalid activations must not advance Fisher. Validate masked values too. Keep
canonical global ordinals and the current batch/resume/shard-order-independent
selection/content properties. Independent factor production is admitted only
when complete source and selection identities agree, not just sample counts.

Finalization exposes the normalized Gram and its diagonal from the same
reduction, optional output factors, and an immutable observation binding their
actual content. Missing factors are explicit, never invented gradients. K-FAC
metrics remain row-specific and use the existing `build_kfac_metric` scaling
and damping semantics. Preserve zero-Fisher behavior and finite/PSD rejection;
do not average output rows or multiply once to pretend a shared metric is K-FAC.

An initial numerical consumer accepts a DirectFitPlan, actual original f32
weights, explicit expected original tensor/model context and a read-only
CalibratedTensor. Context/geometry and aggregate existing direct-fit limits are
checked before output/metric allocation. It assembles full or explicitly
block-diagonal grouped source-basis metrics from the actual normalized inputs;
when Fisher is present each group's existing build_kfac_metric supplies the
actual row-specific scaling/damping. It holds one row metric at a time, calls
the unchanged direct controller on that original row for all named levels, and
installs the resulting already-rounded trits/scales in the existing owned tensor.
Basis transforms stay in the same controller, not a second implementation.
Input-only factors remain input-only; no gradient or identity fallback is added.
This is numerical/runtime context admission, not independent verification that
caller weights match original raw files or an audited calibrated fit event.
Existing v1 events are not relabeled. Registered observations, complete engine
source equality and log/package replay remain the next required integration.
Logical counts do not admit all solver/factor/copy/metadata/RSS workspaces.
This dense row consumer is a conformance bridge, not the final SOTA scheduling
or memory implementation. The optimized path must reuse verified factors through
a structured/lazy row-metric seam and avoid repeated dense materialization/PSD
factorization at frontier model widths. It must preserve the existing builder's
source/selection, scaling/damping, finite/PSD and explicit zero-metric rejection
contracts, with numerical/artifact parity or a separately versioned admitted
profile. It may not skip validation and call that optimization. GPU/out-of-core
execution and complete measured workspace/RSS admission remain required.

### One forward/backward tap mechanism

Refactor the real neural forward so a caller-owned tape can expose typed tensor
input and output ValueIds through one mechanism. The existing forward and fold
helpers become adapters over that implementation after logits/diagonal parity.
The collector consumes input values at their real projection/gather seam and
output gradients only after a declared objective's backward pass. Record the
objective/teacher/recovery recipe identity; squared activations are not Fisher.
Callback lifetimes must not retain borrowed tape storage after it is dropped.

Emit actual OProj/Head taps and required embedding/MTP/hybrid taps with explicit
consumer/geometry. One shared activation may feed multiple projection records;
reuse its actual values/reduction while retaining each tensor's identity.
Coverage is checked against the requested plan's complete tensor inventory.
Unsupported architectures or missing required taps stay blocked/UNKNOWN for
release, and conversion fails closed if it requests unavailable calibration.
Do not mark language/MTP coverage complete from a SmolLM-only fixture.

### Bind calibration through fitting and package replay

Raw numerical Gram equality is insufficient provenance. Define one canonical
original-source content inventory identity from actual original tensor/asset
bytes and geometry/precision; it is distinct from fitted ModelId/PackageId.
The engine verifies this against calibration's source identity before publishing,
including when streaming requires completing source observation after fitting.
Caller-supplied hashes or a model display name alone cannot establish this match.

The candidate original inventory uses a separate `OriginalSourceId` type.
The common `tritium-evidence::original_source_id` implementation validates
sorted/unique names, original geometry and precision, then incrementally hashes
the preimage with BLAKE3 derive-key context `tritium.trit.original-source.v1`.
Encoding is length-prefixed UTF-8 architecture, tensor count, each tensor's name,
rank, dimensions, one-byte original precision tag (F16=0, BF16=1, F32=2) and exact
raw-byte BLAKE3 digest, asset count, each asset name and exact-byte digest. Counts,
lengths and dimensions are u64 little-endian; digests are fixed 32 bytes.
It excludes fitted levels/recipes, paths, container offsets and shard boundaries.
Producer and receipt view share this implementation; no format dependency is
added to the evidence crate and no original v1 event payload/root is changed.
The engine can observe actual original bytes before calibration without fitting,
and conversion exposes its independently observed actual source identity.
The caller's equality check is not yet enforced calibration/package admission;
that remains the next integration, with fail-closed mismatch tests required.

An intermediate engine runtime guard may accept the observed preparation
OriginalSourceId and check the independently consumed conversion inventory before
final package allocation/publication. A mismatch returns an error without calling
the sink; no second source read or Identity fallback is allowed. This detects
changed consumed bytes but is not immutable-file admission. It leaves original
v1 events and sealed roots unchanged: the expectation is a runtime control, not
a recorded/audited calibration claim. Strict calibration must subsequently bind
the actual verified cache/recipe to the same source in typed recorded observations
and package replay; neither the runtime guard nor an unguarded conversion may
pretend to clear that missing binding.
Immutable-source admission and concurrent mutation/reproduction checks remain
separate required work; a content observation does not itself lock source files.

Extend the candidate QuantPlan metric request and typed recorded observations
to bind the actual calibration profile, source/selection/content, factors,
partition, consumer/basis and damping. Every level still fits directly from the
original source. Package/log verification checks all metric references and
complete inventories, so swapping corpora, gradients or factor rows is detected.
Plain diagnostic tracing cannot substitute for a registered observation.

Existing Identity/raw-Gram candidate requests keep their declared semantics
and are never relabeled as audited calibrated/K-FAC evidence. Legacy S2KF
remains byte/identity-stable during the gated migration/dual-write window.
No new independent receipt file or binary magic is introduced. Do not delete
legacy producers until every committed fixture and known campaign converts
with its numerical values, provenance and receipt views verified.

### Admission is not a logical record-size claim

Budget reduction segments, transactional copies, batches, final arrays,
per-row metric workspaces, basis transforms and fitter/Rayon state before
allocating or mutating. Full Gram is quadratic; an explicit insufficient budget
rejects it rather than quietly changing the approximation. Reuse/spool actual
factors without materializing one full matrix per output row. GPU/out-of-core
adapters must preserve the same numerical/provenance interface and conformance.
Source/cache/tokenizer/driver/KV/full-process RSS admission remains required;
passing a collector's byte arithmetic is not total-memory qualification.

## Implementation sequence and checks

1. Add Rust-owned plan/binding vocabulary and derive projections. Wire the
   common collector to existing reducers; test full/grouped/ragged cases,
   source/selection mismatches, atomic invalid updates, zero weights, overflow,
   masks, shards/resume, dense/indexed factors and pre-allocation budget rejects.
2. Refactor the actual forward/tape seam with existing logits and diagonal
   parity. Exercise every emitted role and post-backward gradient on real
   fixture execution, not a copied neural forward or a hand-authored Fisher.
3. Connect collector output to row-aware direct fitting, registered observations,
   Engine source binding, sealed log and actual package replay. Negative tests
   swap source/corpus/selection/gradient/factor-row/basis/damping and must reject.
4. Move convert, quantize, Qwen and Python/HF onto those same interfaces one at
   a time, with legacy fixture/receipt parity before retirement. Run actual
   model-backed input-Gram/K-FAC/PTQ/refinement quality A/Bs and independent
   reproduction afterward; no unit test substitutes for those gates.

This design does not complete P3 or SALT/QTEA/ExTernD/TWLA integration. Shared
shipping-ladder feedback parity, direct-fit allocation, full f64 joint fitting,
full RSS/streaming/GPU/out-of-core fitting, profile freeze/all projections and
migration; native backend/resident/architecture/MTP; official Qwen quality,
runtime, physical bytes and reproduction; physical browser/training/serving/
security/RC/zoo/community and explicit human release activation remain open.
No law/group/plane cap, golden tolerance, performance or release gate changes.

Rollback removes only the additive candidate and its adapters. It never
rewrites existing calibration artifacts, identities, receipts or release status.
