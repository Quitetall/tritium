# ADR 0066 — Compact per-tile additive payload and migration admission

Status: **PROPOSED** (implementation design, 2026-10-11)

- Decider: Brian Lam; no profile acceptance or empirical clearance recorded.
- Implements accepted ADR0044 D2–D9/D13 and plan0055 P2/P3/P6.
- Extends the candidate ADR0054 payload/identity interpretation and ADR0065
  import prerequisite. It does not change any existing uniform artifact.
- Inspected source: `8ed89edd5d452180f96557803f2849f7e03a390a`.

## Baseline blockers, verified in source `8ed89edd`

`tritium-schema::PlaneCounts::PerTile` already represents exactly
`rows * ceil(cols/256)` row-major tile counts, including zero for pruning.
`AdditiveView::new` rejects that allocation; owned `AdditiveTensor`, its codec
and typed model payload reader support only uniform planes. The semantic digest
always constructs Uniform metadata, and imported-prefix verification decodes
through the same uniform-only reader. Metadata serialization is not execution.

CPU packed storage divides the trit count by `plane_count()` and assumes every
plane has the same matrix size. Merely removing the core allocation rejection
would therefore introduce wrong indexing and an all-pruned division-by-zero.
Every direct uniform-plane consumer must be checked before capability admission.

Legacy `SaltV2Tensor::new_with_layout` uses flattened 256-coefficient tiles,
whereas the accepted new geometry is row-aligned. For shape `[2,257]`, legacy
tiles have lengths `[256,256,2]`; canonical tiles have `[256,1,256,1]`. A new
tile can straddle legacy tiles with different counts/scales. This is not fixed
by renaming tile indices or copying counts. SignedRht without a block, currently
unadmitted groups/caps, and such nonrepresentable partitions remain blockers to
complete migration; no padding, dense substitution or refitting is authorized
as a bit-preserving import.

## Proposed shared module

Keep one `AdditiveView`, one owned `AdditiveTensor`, the existing codec primitives,
shared basis/reference operations, tensor/model identity domains and backend
seam. Add a compact allocation interpretation, not a legacy tensor class,
second decoder/fitter, caller-side scale routine or model-specific runtime.

The core owns one checked per-tile index builder. It accepts declared layout,
borrowed counts and explicitly sized caller-provided index storage on no_std;
an alloc convenience constructor calls the same builder. Its sealed result is
borrowed by the existing semantic view. Owned format tensors retain counts and
the derived index under fallible reservations; no self-referential owned view,
unsafe invariant bypass or duplicate geometry validator is introduced.

The index records per-plane row starts for trits and stored scales, requiring
O(rows * actual maximum count) offsets, not an offset per coefficient or a dense
shadow. Tile counts provide the within-row cursor. Each row operation scans only
its own tiles after lookup; it must not repeatedly scan all preceding matrix
tiles. Exact index sizing, overflow, all-pruned data and caller-storage errors
are checked before output allocation/mutation. Index/count memory participates
in admission; this alone does not establish full process RSS.

## Candidate canonical interpretation

Uniform construction, payload bytes, scalar operation order, semantic preimages
and errors remain unchanged. Existing `new` does not silently infer per-tile data.
The new constructor explicitly binds the validated counts/index to compact data.
`plane_count()` on a per-tile view denotes its actual maximum count and may be
zero; consumers must use allocation-aware geometry rather than divide by it.

For each plane, visit rows and their tiles in increasing order. A tile contributes
its logical coefficients only if its count exceeds that plane. Ragged tails use
their real length; pruned/absent tiles contribute no stored trits or scale data.
This is **plane-major compact** storage, without fabricated zero planes.

- Group/Free scales follow the same active-plane/tile/group order, with each
  final group bounded by the logical tile/row tail.
- Group/Tied stores only base scales for nonpruned tiles; higher scales use the
  unchanged admitted relation and scalar operation order.
- Tensor/Free stores one global scale per actually present plane, not one scale
  per tile. An all-pruned tensor has neither trits nor scales.
- The admitted law/group/cap registry remains unchanged. Arbitrary laws, G64/G256
  and higher plane counts require their own reference/conformance admission.

Encode each compact plane with the existing codec's exact ledger/pack/unpack,
including canonical terminal padding; append exact stored scale bits in the
order above. D2/B3 require no new transport or magic. Other codecs remain subject
to their actual structural constraints and conformance, not automatic admission.
Count metadata stays in the authenticated Rust-owned model manifest. Derived
runtime indexes are not wire data and do not enter semantic identity.

Semantic hashing binds PerTile counts and the same logical compact trit/scale
sequence, independent of codec/transport. Do not replace it with physical blob,
package or legacy IDs. Uniform preimages stay byte-identical. Prefix checking
uses both tensors' shared allocation-aware views: per-tile counts cannot exceed
the parent's, and every retained logical trit/exact stored scale must agree.
Missing child planes are not Direct fits. Dense prefix handling is unchanged.

The candidate hashes the Rust-owned tagged count variant: `Uniform(n)` and
`PerTile([n, ...])` remain distinct identities even when their payload bytes are
identical. Exact profile metadata identity is not mathematical weight equivalence.
Derived index storage is still excluded. This candidate interpretation requires
the same independent vectors/profile and owner acceptance gates before freeze.

The shared allocation-free `AdditiveView::is_logical_prefix_of(parent)` compares
shape, tile/group geometry, law, basis and retained logical data; it excludes
physical codec/allocation/transport and unused capacity from that content check.
The model reader applies the existing additional layout contract first: codecs
may differ, Uniform/PerTile allocations may differ, but child maximum capacity
must not exceed the parent's and every other layout field must match. The
capacity constraint remains binding even when a compact child's actual counts
would fit a smaller-capacity parent. All four allocation pairs use monotonic
row/tile cursors, not flat compact-buffer prefixes. Stored anchor bits are
compared directly, including tied laws; equal dequantized values do not establish
a prefix if trits or stored scale bits differ.

Matmul retains plane-major/group-major scalar accumulation and the existing
forward input basis; gather retains inverse basis semantics. Mixed/pruned tiles
do not invent scales, access omitted data or allocate a whole dense matrix.
All-pruned matmul/gather returns correctly shaped zero results after normal
shape/basis validation. No speed claim follows from this reference support.

## Executable sequence and gates

### Candidate packed-execution interface (2026-10-11)

Expose a checked `PerTileIndex::tiles_in_row(plane, row)` iterator through
opaque tiles with logical column ranges and absolute compact trit/stored-scale
offsets. It shares the existing reference cursor; callers cannot forge offsets.
Invalid rows/planes return typed errors, including an all-pruned index. No
preceding-row scan, decoded coefficient shadow or second geometry validator is
introduced. `PerTilePlan` and `PerTileIndex::buffer_len_bytes` report checked
count/row-span **logical buffer lengths**. The owned index's existing
`storage_bytes` remains a separate capacity measurement.

CPU packed allocation uses mutually exclusive Uniform/PerTile geometry. Compact
planes use the existing codec ledger and packing, with per-plane byte/trit starts;
scales remain exact f16/f32 bits. Native here means direct packed ternary
add/subtract/skip, not measured speed. Existing uniform bytes, operation order,
identities, upload errors and payload-budget interpretation remain unchanged.

For compact CPU handles, advertised/reported `payload_bytes` includes packed
coefficients/scales **and the lengths of all owned count, row-span and plane
offset buffers**. Admission preflights these lengths without allocation and
checked upload must match the actual handle's reported length. Vector capacity
slack, handle/allocator overhead, source view, transformed inputs, thread pools,
KV and driver state are not included: this is not full RSS admission or a
physical-memory reduction claim. Fallible reservations and the owned index's
capacity measurement remain required; complete runtime-memory qualification
stays open. Do not change `decoded_payload_bytes` to mean auxiliary buffers.

Extend the shared testkit with separately named **candidate** compact backend
conformance cases using the shared core reference, exact scale bits, all admitted
laws/groups, all three bases, variable/pruned/all-zero counts, ragged codec
constraints and error-before-mutation. Existing frozen Uniform vectors are
unchanged. Candidate parity does not freeze a profile or clear an independent
vector, physical performance, quality, migration or owner-activation gate.

### Candidate production reference seam (2026-10-11)

Move semantic ReferenceBackend ownership into `tritium-runtime`, using the same
core matmul/gather and owned AdditiveTensor, not a second arithmetic oracle.
`Registry::init` appends this built-in provider under reserved name `reference`
after discovered hardware providers; an external registration cannot impersonate
that name. Existing hardware order/lookup remains unchanged. A linked host runtime
therefore has a reference provider even with no accelerator; this does not clear
WASM/MCU registration, no_std trait portability or physical device gates.

The actual wasm testkit check rejected linkme's distributed slice as unsupported.
Keep linker discovery on non-wasm hosts only. `Registry::with_entries` builds the
same registry from an explicit borrowed registration list on every std target,
and always appends the reserved reference. On wasm, `BACKENDS` is an empty static
list and `init` registers the reference; callers supply their wasm adapters with
`with_entries` instead of host linker macros. This does not claim automatic wasm
hardware discovery, no_std/MCU registry support or physical browser execution.
The host's existing discovered order/lookup and constructor errors stay unchanged;
explicit registration gets the same reserved-name protection. Check both wasm
targets, actual reference/native admission and existing host discovery before
calling this software seam verified. Browser execution/117-op gates stay open.

Retain the testkit's public hidden ReferenceBackend/doctest names as a thin
compatibility adapter. Its old TQ1/TQ2 conformance-only path remains in testkit;
the production reference rejects legacy packed operations explicitly. In
particular, the harness's discarded unit block scales must not become a silent
production decoder for arbitrary GGUF weights. Production reference inference
uses the semantic tensor law/basis interface; complete legacy migration remains
required. No native device is silently replaced by this host provider.

Add allocation-free `AdditiveView::auxiliary_buffer_len_bytes`, returning zero
for Uniform and the checked count/row-span logical lengths for PerTile. Reference
capability/owned-buffer reporting includes decoded trits, stored f32 scale
values and these owned logical auxiliary buffers. This reuses the sealed index
without geometry rescans. Existing `decoded_payload_bytes`, Uniform payload
receipts, identity/profile semantics and all frozen vectors remain unchanged;
capacity/handle/allocator/source/KV/scratch/thread/driver memory is still separate.
Native describes direct additive reference arithmetic, not packing, speed,
compression or accelerator qualification. Dense buffers reserve fallibly, and
raw semantic upload refuses undeclared combinations. Checked and logged upload
must preserve native-only, exact/shared budgets, failure-before-mutation,
ownership, evidence emission and reservation release. Replay the unchanged
frozen corpus and candidate compact corpus through this actual production module.
No software pass self-clears the independent compact profile/freeze/release gates.

### Candidate compact source-loader integration (2026-10-11)

The actual shared `model/source.rs::upload_matrix` still matches only Uniform
counts even though inventory and the typed model reader accept PerTile. Promote
the format reader's existing private allocation-aware decoder to the documented
`trit_model::decode_additive_payload(meta, bytes)` seam, reused by model semantic
validation, prefix checks, NN upload and package test oracles. This validates
declared raw layout/counts/physical payload and returns the existing owned
AdditiveTensor under fallible reservations; it is not a container/authentication
or provenance verifier. Non-additive metadata, unsupported transport/allocation
and malformed payload keep the existing typed errors. No second decoder, dense
substitution, per-model loader or manual count/index interpretation is added.

NN first authenticates/validates the complete typed package and existing model
inventory/assets, then decodes and uploads one matrix at a time through the
same TensorLoader and owned handle. Uniform semantics, source identity, selected
level provenance, native-only/logged/shared-budget behavior, tied embeddings and
the existing Runner remain unchanged. Failed assembly/evidence emission drops
all unpublished handles; earlier tensor observations are not whole-model success.
No whole decoded/dense master is retained as a new execution fallback. Borrowed
container bytes and transient decoded matrix/index/capacity costs still require
the complete memory-admission work; payload budgets alone do not prove full RSS.

Test actual complete small model packages across the admitted laws, G32/G128,
D2/B3/legal S34, Identity/Hadamard/SignedRht, varied/pruned/all-zero counts,
row-aligned ragged multi-tile matrices, tied/untied embedding heads and existing
Llama/Qwen2/Qwen3 architectures. CPU/reference logits must agree at the shared
ternary seam; the unchanged legacy dense runner is a separate numerical oracle
with existing tolerances, not a newly relaxed compact gate. Include real asset/
tokenizer loading, source-drop ownership, exact total payload accounting and
partial-load/corrupt-count/corrupt-payload/unregistered-evidence rollback without
a success receipt. Keep every existing Uniform fixture and frozen vector.
Qwen hybrid/MTP, shards/entropy, all other backend admission, both campaign
migrations, independent compact profile/quality gates and physical deployment
remain open. NN/CUDA changes remain subject to ADR0044 D14's actual measured
decode/per-kernel gates; source or CPU checks do not self-clear them.

### Next migration seam: exact variable/pruned legacy rows

The current ADR0065 `import_salt_rows` requires equal positive row plane counts
and Uniform output; actual `SaltRow`/`PackedSaltRow` also represent variable
counts and fully pruned rows. Extend that same importer with explicit PerTile
output, not another decoder or a padded Uniform substitute. A row's retained
count applies to each of its row-aligned 256-coefficient tiles. Preserve each
logical trit and independently rounded FP16 block scale; replicate exact scale
bits into admitted G32/G128 subgroups using the existing TQ2 decoder. Keep every
Uniform byte, result, limit and rejection unchanged. Basis still comes from
verified container metadata; no missing SignedRht block is inferred.

Validate every actual row/plane/block, overflow and source/trit/scale bound
before retaining count metadata. Admit that count buffer under a checked
max_owned_bytes bound with coefficient/scale bytes already accounted for; then
use the shared allocation-free PerTilePlan for exact count/index admission
before coefficient, scale or index output allocation. Rejecting this later
admission frees the bounded count buffer. Use the same owned index and canonical
codec constructor for compact ordering and storage, without a parallel index
geometry validator. For PerTile only, max_owned_bytes must include
logical count/index buffers in addition to trits and stored widened scales.
Uniform's auxiliary contribution remains zero. Fallible reservations, vector
capacity and whole-process/source/transient memory remain separate obligations.
Exercise real dense/progressive readers with variable/all-pruned rows, and the
joint reader with its actual positive uniform-T domain. TSLJ explicitly rejects
zero planes and mixed counts; assert these existing typed refusals, never invent
planes or change its frozen wire format to manufacture pruned fixtures. The
new compact importer must still preserve variable/all-pruned data from the
legacy containers that actually represent it. Include ragged widths, exact
subgroup scale bits, D2/B3 roundtrips, exact/one-byte-short limits and errors
before publication; existing Uniform regressions remain.

This does not solve flattened SALT V2. Its canonical row tile may intersect
several original allocation tiles, and its scale group may cross original scale
partitions. A V2 importer must first prove that every canonical tile has one
exact original presence count and every retained canonical subgroup has one
exact original FP16 scale bit pattern; otherwise reject as nonrepresentable.
Copy retained trits without inventing absent planes, changing bits, padding rows,
zeroing real weights, dense substitution or refitting. Original SignedRht without
an admitted block binding remains unsupported. Bit-preserving representability,
full container/model identity custody, both campaign migrations, legacy/new
execution gates and later reader retirement are separate required steps, not
closed by a representable variable-row subset.

### Next migration seam: bounded flattened-V2 import

The actual strict `SaltV2PackageReader` already exposes `tensor_info`, an
exact-size `tensor_plane_counts` iterator and `visit_packed_tensor` with bounded
staging and terminal selected-tensor digest checks. Reuse it directly for a
format-owned `import_salt_v2_tensor(reader, name, layout, limits)` adapter returning
the same AdditiveTensor. Do not materialize a legacy SaltV2Tensor/dense model or
add another parser, geometry index or decoder. This remains a proposed migration
interface; the implementation checkpoint below is not full campaign migration
or admission of a new law/basis/profile.

Bind the innermost source dimension to columns and the checked product of the
remaining dimensions to rows (rank one has one row); require exact agreement
with the declared layout. Preserve original dimensions/name/legacy semantic and
package identities in the caller's migration record rather than equating old
and new digest domains. Initially require source transform None and target
Identity; a source SignedRht has no recorded block and must not be guessed.
Support the already admitted Group/Free/F16 G32/G128, explicit PerTile and raw
D2/B3 output. Source D2/B3/legal S34 are decoded through their existing codec;
source G64/G128/G256 partitions are tested for exact representability, not
automatically admitted as new execution groups. Uniform conversion can use its
unchanged constructor only after proving every target tile has the same count.

1. Preflight checked shape, actual encoded coefficient-plus-scale source bytes,
   output/count/index bounds and source transform. The presence-map iterator
   proves each canonical row-aligned tile intersects only source tiles with the
   same exact plane count. Retain bounded counts, then use PerTilePlan for exact
   output/index admission. Mismatched partitions reject without invented planes.
2. Visit actual packed planes to prove every retained canonical scale subgroup
   intersects only equal original FP16 scale bit patterns. Split source runs at
   source-scale, row and target-subgroup boundaries; a bounded per-plane frontier
   suffices, not an offset or scale shadow per coefficient. Selected-tensor digest
   success is required after the callbacks; private staged proof/output is not
   publishable before that success. Reject scale partitions even when all trits
   happen to be zero or dequantized weights happen to match.
3. Fallibly reserve exact output and reuse the shared sealed index/cursors to
   place actual decoded trits and exact widened scales in canonical plane-major
   order. Use the existing per-plane bounded decoder scratch, not a complete
   decoded source master. A verified fill pass must agree with the proven count/
   scale partitions; every failed visit drops unpublished output. Re-open and
   verify the resulting typed payload/package through the same shared reader.
4. A model migration stages all outputs and calls `verify_unchanged` once after
   its final source reads and before publication. Do not rescan a complete 27B
   package once per tensor. Preserve dense assets, old IDs and Imported lineage;
   no Direct fit is fabricated. Container-reader staging, vector capacities,
   allocator/source/transient/device memory and full-model admission remain
   separately bounded/qualified, not covered by one tensor's logical limits.

Before large model migration, a format example may inventory a supplied legacy
package using only SaltV2PackageReader::new_strict, its existing metadata/count/
semantic interfaces and one final verify_unchanged. Require exact agreement with
the expected legacy package ID; serialize no successful inventory until terminal
source verification passes. Record actual tensor dimensions, groups, transform
seed/domain, presence histogram and cached legacy semantic digests without a
complete decoded coefficient/scale master or a second parser. A SignedRht report
must explicitly retain the missing block as unresolved, not derive it from group
size. This is a read-only diagnostic example, not a canonical release receipt,
profile admission, representability proof or model-migration authorization.
Exercise real codec packages, wrong IDs, malformed unselected data and source
mutation with no success output, then run the exact committed example against
all four populated provisional profiles with durable process/log/source custody.
The whole source must be read for strict identity/validation; report actual job
state rather than presenting a metadata-only stat as full integrity.

### Retained seek-backed package reader (proposed implementation seam)

Large-model migration must reopen its staged output without a complete source
Vec. Add `TritPackageReader<R: Read + Seek>` to the existing format module,
retaining the caller-supplied File or Cursor by ownership. Explicit limits cap
complete source bytes and encoded manifest/directory bytes before buffer
allocation or payload scans. They do not claim a parsed metadata heap, aggregate
runtime, allocator, page-cache or physical RSS bound. No wire/profile/identity
or existing borrowed-reader limit/error contract changes.

Both adapters share envelope preflight, canonical metadata codecs and the same
blob range/dedup/overlap/alignment/zero-padding checks. Only range access differs:
borrowed bytes versus fixed64KiB seek/read scratch. Retain bounded metadata and
directory inventory, not payloads, decoded coefficients or a dense model.
Admission computes the existing exact PackageId from all source bytes and
rechecks the complete identity and terminal length before returning the reader.
Header/footer and metadata checks must remain bound to those actually scanned
bytes; source mutation/fault/short read/wrong seek cannot become success.

`visit_blob(index, visitor)` accepts only an admitted directory index, streams
bounded chunks, rehashes that blob and checks terminal source length. Visitor
failures remain typed; callbacks are nontransactional and must stage privately
until the operation succeeds. No full-package scan is repeated per tensor.
`verify()` rechecks the full admitted PackageId/length for caller terminal
publication. The initial identity is not a claim about current mutable source
state. Exclusive Rust ownership does not create an atomic snapshot against an
external concurrent writer; immutable source custody remains caller-owned.
This is package integrity, not typed-model semantic/prefix/runtime admission.

Tests use actual File and Cursor adapters plus bounded/fault/mutation adapters:
borrowed/seek parity for all blob kinds, dedup and empty payloads; exact caps and
one-byte-short refusals before body reads; malformed headers/footer/metadata,
padding/ranges/digests and invalid indices; visitor/source failures and same-size
mutation during admission or visits; retained-file/path replacement and exact
terminal verify. Allocation probes must separate prepared caller source data
from metadata/scratch and show no allocation proportional to payload size.
Frozen semantic/package vectors and the original borrowed-reader tests remain.
All real profile/model reopening, logical/runtime parity, atomic no-clobber
publication and source/caller/aggregate memory qualification still remain.

### Typed retained model reader (proposed implementation seam)

Add `TritModelReader<R: Read + Seek>::open(source, TritPackageReadLimits)` over
the retained package reader, not an owned package Vec or per-tensor payload Vec.
Ordinary typed metadata is admitted by the existing canonical Rust manifest
codec. Both public borrowed and retained readers call one typed binding,
payload/semantic-digest and imported-prefix validator. One checked payload plan
owns additive geometry, plane ranges and exact stored-scale ordering; only
bounded range access varies. It uses the original core Uniform/PerTile plans
and codec primitives, including terminal padding, original error offsets,
finite/sign/tied-scale checks and capacity/layout prefix constraints. Dense
shape/precision/finite validation and semantic hashing remain shared too.

The borrowed range adapter reads existing slices. The retained adapter reads
only ranges of admitted directory indices through the retained handle, with
at most two fixed64KiB cache windows for child/parent visits. No full encoded
payload, decoded coefficient/scale master or dense model is retained. Derived
metadata/count/index storage is still separate from encoded source limits;
this is not an aggregate allocator, device, KV, page-cache or RSS admission.
Caches are private staging discarded after constructor validation. The reader
re-verifies the complete initial PackageId and source length before returning
typed success; source custody/ABA limitations remain as in the package reader.

Retain only decoded manifest, shared binding index, per-tensor candidate
semantic digests and per-level candidate ModelIds. Expose immutable manifest,
PackageId/ModelId/tensor digest, complete-inventory check, bounded tensor/asset
visits and complete terminal verify. Visits reuse package blob digest/length
validation, preserve visitor errors and are nontransactional; callers stage
privately until success plus terminal verify. Distinct nonexhaustive model-read
and model-visit errors preserve original typed-model and package-source errors.
Existing borrowed interfaces, accepted/refused capabilities, bytes, identities,
metadata version and provenance/release gates do not change. Shards/entropy and
mandatory joined-profile admission remain explicit future capability work,
not silently admitted by this ordinary-profile reader.

Gate through actual borrowed/File/Cursor interfaces: same manifests, exact IDs,
all admitted codecs/laws/bases/count allocations and imported prefixes, dense
precision/negative-zero bits and assets; exact refusal parity for malformed
codes/padding/scales/metadata/prefixes and unsupported profiles; source faults,
growth/truncation/mutation and retained File/path replacement; streaming raw
visits and visitor failures; prepared-source allocation probes whose heap does
not grow with tensor payload size. Frozen semantic vectors and existing
borrowed/owned/prefix tests remain binding. Actual four-profile Qwen migration,
runtime/model quality, complete memory, independently reviewed empirical gates
and owner activation stay open.

### Typed model spool staging (proposed implementation seam)

Add `stage_trit_model_from_spool(manifest, blobs, spool, limits, destination,
source_guard)` to the existing typed model module. It composes the shared Rust
manifest encoder, canonical spool writer and retained typed reader; it is not a
second migrator, encoder or model validator. File and Cursor are actual owned
read/write/seek destination adapters. Require an empty pending destination and
checked zero position before emission, so existing staged bytes cannot be
overwritten. The complete source limit also caps emitted package bytes. Metadata
receiving limits still apply on reopen; encoded limits do not claim heap/RSS.

Flush the emitted pending stream, reopen through the same retained handle,
require complete typed payload inventory and require the exact PackageId to
equal the incremental writer's ID. Invoke the caller's whole-source guard exactly
once only after complete model admission, then reverify the entire output again
before returning the retained reader. Preserve the original guard error type.
For legacy imports the guard uses the original strict reader's final
`verify_unchanged`, not another per-tensor/full-package parser or fabricated
source receipt. Late guard/output/source failures return no staged success.

An error after writes may leave an unpublished partial destination; the caller
owns cleanup, source/spool custody and disk/aggregate admission. Flush is not
fsync or publication. Directory/file durability, exact original shape/assets/
legacy lineage, independent bit/runtime proof and atomic no-clobber publication
remain caller obligations. The interface does not create an atomic snapshot
against external writers or authenticate Direct fit provenance. Unsupported
shards/entropy/joined profiles retain the ordinary reader's explicit refusals.

Gate through actual File/Cursor destinations: exact borrowed/spool bytes and
all typed identities/inventory, dense/assets plus compact/Uniform and imported
prefix levels, strict legacy-import/guard integration, empty-destination
refusal, size/metadata caps, malformed/unreferenced bindings, short I/O and
read/write/seek/flush failures, valid replacement bytes with a different emitted
identity, original guard failures and post-guard output mutations. Exercise an
actual private pending File followed by caller-owned no-clobber hard-link commit
and terminal verification, with existing destination preservation. Allocation
probes exclude prepared source/caller output and distinguish retained metadata,
bounded staging, whole-process RSS and physical/runtime qualification.

### Directory publication of typed spool output (proposed implementation seam)

Reuse `DirectoryTensorSink`'s existing create-new directory/log/pending File,
File sync, hard-link commit, owned-path cleanup and post-commit warning path.
Admit read access on the typed method's pending File; existing ordinary writer
callbacks retain their write-only handle/permission contract. Add `publish_spooled_model(manifest,
blobs, spool, limits, evidence, source_guard)` returning the retained
`TritModelReader<File>` plus the unchanged publication warnings. The same private
emitter implementation serves this method and the existing
`publish_with_writer`; do not create a second filesystem publisher or weaken
existing callback/output behavior.

The typed method invokes `stage_trit_model_from_spool` on a cloned pending File
handle, not a pathname reopen or complete output Vec. Staging returns only after
complete inventory, emitted PackageId, original source guard and terminal output
verification. Only then may the common publisher sync and no-clobber link the
artifact. Preserve original generic staging/guard errors separately from
filesystem publication errors in `TritModelPublicationError<E>`; existing writer
callers still receive their unchanged QuantEngineError. Failed stage/source/output
admission must leave no model/log/pending success, cleaning only owned paths.
Preexisting directories, model destinations and unexpected foreign files remain
untouched. Commit succeeded with cleanup/directory-sync trouble still returns
the existing explicit warnings, never a fabricated durable-success claim.

The supplied sealed log remains the caller's actual original evidence; this sink
does not fabricate a fit/import receipt or verify external model/log provenance.
Caller must admit that binding and source/parent-directory custody before calling.
Ordinary structural publication does not admit a mandatory joined profile,
authorize distribution or clear quality/security/power-loss/physical-memory gates.

Gate through the actual public sink using the actual engine's fitted fixture,
sealed log and original source guard: File spool -> typed pending File -> commit
-> retained/reopened ID/byte/log replay. Exercise source/staging/cap/metadata
refusals, missing/unreferenced/prefix payloads, existing destination and injected
foreign-file preservation, once-only guard, original error variants, late output
mutation and cleanup warnings. Keep existing plain and joined-stage publication
tests unchanged. Physical filesystem faults/power-loss/security and real Qwen
migration remain separately required qualification.

### Complete SALT V2 model import caller (proposed implementation seam)

Add one `import_salt_v2_model` controller in the existing quantization engine.
Its request contains a single-level KeepDense companion QuantPlan, explicit
target D2/B3 codec/group, tensor spool limits, complete spool byte cap and typed
receiving limits. Inputs are the original strict SALT V2 reader, actual companion
WeightSource, empty caller-owned read/write/seek spool, existing directory sink
and a fresh registered recorder. Reuse ObservedWeightSource for original dense/
asset reads and terminal revalidation, existing tile-wise V2 import, typed model
encoding/staging and shared directory publication. Do not fit, infer missing
transforms, fabricate assets or create another decoder/publisher.

Derive every additive matrix shape/count from that original reader. Refuse rank
other than two at this model caller: current additive TensorMeta has rows/cols,
so silently flattening original leading axes would lose shape. Dense companions
retain exact original shape, precision and bytes. Require complete unique union
of legacy and companion names, preserve all observed assets, source legacy ID
and Imported lineage, and use actual present maximum/counts without inventing
planes or prefixes. Companion plan needs a nonempty dense inventory under the
existing raw-source identity profile; assets-only companions remain explicitly
unsupported here, not represented with a fake tensor/source ID. Unsupported
source transform/geometry/group/scale profiles retain existing refusals.

Only an empty spool may be filled; explicit complete spool cap applies to every
append and tensor import. Failure after writes may leave an unpublished caller
spool tail, but no published model/log success. No decoded legacy master or final
package Vec is required. Existing WeightSource companion adapters can allocate
one bounded original dense payload; their memory, all retained metadata/counts,
capacity slack, page cache and aggregate RSS are not admitted by encoded caps.

Add Rust-owned `LegacyModelImportPrepared` observation and generated projection,
registered as `tritium.migrate.legacy_model_import_prepared@1`. It binds the exact
Imported manifest, legacy package identity and actual companion tensor/asset
bindings plus their original raw-source identity. It records prepared inputs,
not publication/completion/quality or an original fit. Fold rechecks log chain/
root/version/strict payload, manifest/Imported/legacy/dense/asset/source identity
agreement; no available independent source/quality proof is invented. Use one
fresh recorder event, seal/fold before publication, and verify the published
retained model against the same recorded manifest/inventory/terminal package.

The existing publisher's source guard runs original strict legacy
verify_unchanged and observed companion revalidate once after complete output
admission, before common commit. Preserve those original typed errors. Return
the retained File reader, actual sealed prepared log and existing warnings.
External immutable source/spool/parent custody, source completeness versus
architecture/config, official identity, power-loss/security/full memory/runtime/
distribution/independent release gates remain separate obligations.

Gate through actual D2/B3/S34 legacy packages, File/short-I/O adapters, actual
safetensors companions, dense precision/shape/assets, exact trits/FP16 bits,
source/companion mutations, empty/partial spool refusal/caps, unregistered log,
name collision/rank/transform/layout refusals and no-clobber foreign preservation.
An independently replayed imported log rejects changed manifest/lineage/bindings;
ordinary fit logs must not substitute for import provenance. Real four-profile
Qwen migration, CLI directory admission, full resource/bit/runtime replay and
legacy retirement are still required follow-on work.

### Original bundle CLI admission and replay (proposed implementation seam)

`tritium migrate salt-v2-bundle` admits the original pinned schema-v3 Qwen
language/MTP bundle and one explicitly selected profile. The legacy descriptor
types move to tritium-schema and are reused by the existing NN loader: do not
create a second wire interpretation. Require canonical basenames, both profile
descriptors, all eight exact HF assets, preserved safetensors and their original
namespaced PackageHasher identities/physical ledgers. Bound every original read
before allocation or strict indexing. Preserve the exact descriptor bytes as
`tritium.json`, including provisional/official-identity status; importing does not
authenticate the source, claim complete architecture coverage, fit, or qualify it.

Use a guarded actual File-backed companion WeightSource, deriving dense shape/
precision/inventory from safetensors and architecture from the original config.
Retain original file handles and recheck container bytes plus path identity at
inventory observation and after the last dense read. The strict legacy reader
still owns complete profile validation and terminal byte verification. Reject
symlinks, mismatched descriptors/assets/containers, replacement and unsupported
shape/transform/scale profiles. External immutable parent/source custody and
ABA/concurrent-writer security remain separate obligations, not an atomic snapshot
claim. Unix dev/inode file identity is the admitted filesystem adapter for this
candidate; non-Unix platforms refuse instead of treating size/mtime as identity.
The unselected profile is not read or claimed admitted.

Require an explicit import run ID and explicit new spool path; create it without
clobber, reuse the shared complete-model importer/directory publisher, and remove
only the owned spool on success/refusal. Receiving/source/working/spool ceilings
are logical/encoded caps, not aggregate process RSS. `migrate verify` reopens the
actual typed model and original prepared JSONL through the shared replay module;
it reports consistency, never source authentication/quality/release PASS. Existing
CLI summary evidence stays distinct from the mandatory prepared import log.

Gate via the real executable with D2/B3/S34 originals, both selected profiles,
exact retained assets/descriptor/dense interpretation and prepared replay; reject
tampered IDs/ledgers, future/unknown schema fields, incomplete inventories, path
traversal/symlinks, source caps, preexisting spool/destination, and changed model/
log. No large Qwen migration or legacy removal is authorized by fixture success.

### Borrowed directory decoding fast path (proposed implementation seam)

The retained reader still parses ordinary directory entries into a generic CBOR
Value tree, re-encodes it, then copies IDs/names into the retained inventory and
re-encodes that inventory again. Remove those transient copies for the existing
canonical directory profile, not by creating a second package or model format.
Use the same borrowed CBOR head/range primitives to preflight complete canonical
bytes and traverse the fixed versioned directory tuples. Reserve the final
inventory once, copy each retained asset name once, and retain the original
kind/dtype/order/cap checks. No generic Value or re-encoded directory is needed
for successful ordinary decoding. Wire bytes, directory version, PackageId,
writer ordering and the borrowed/seek reader interfaces remain unchanged.

Preserve the original Value-based decoder as a compatibility/error oracle for
inputs outside the fast profile (including oversized inventories and CBOR
forms needing the reference codec). This is an ordinary-data allocation
optimization, not complete adversarial metadata-memory admission. Malformed
inputs must retain the old error precedence rather than silently acquiring a
new format contract. Compare every accepted inventory and deterministic
malformed mutation against that original decoder, and probe cumulative heap
requests through the public borrowed and seek package readers with prepared
many-entry sources. Separate source construction, encoded metadata buffers,
retained directory storage, allocator/RSS and page cache in reported results.
Full typed seek model binding, aggregate admission and independent release
qualification remain open.

### Bounded canonical blob-source writer (proposed implementation seam)

Whole-model migration must not retain every imported AdditiveTensor or encoded
blob in RAM. Stage one encoded tensor at a time in a caller-owned seekable spool,
drop its owned tensor, and retain only bounded directory/manifest metadata. Add
`TritSpoolBlob { kind, id, offset, length }` and
`write_trit_package_from_spool(manifest, blobs, source, max_bytes, destination)`
to the existing format writer. A File and a Cursor are actual source adapters;
the borrowed writer remains the zero-copy adapter. All use one canonical layout
planner and chunk emitter, preserving every existing byte, alignment, dedup rule
and complete-output limit. This is an additive proposed interface, not a wire
change, accepted profile, completed migrator, or aggregate RSS qualification.

Before the first destination write, validate metadata, checked source ranges,
complete package size, every declared BLAKE3 digest and byte equality for duplicate
identities. Source reads/collision comparisons use fixed-size chunks, not a
blob-size allocation. Re-hash each unique payload while emitting it, and verify
all referenced source ranges again before writing the footer/returning success,
including duplicate ranges that were not emitted. Distinguish source I/O from
destination I/O and return no success identity on either error or mutation. A
failure after emission can leave partial pending bytes; the caller owns spool
immutability, no-clobber commit, flush/sync, reopen/bit verification and cleanup.
No claim of an atomic snapshot against an arbitrary concurrent writer is made.
Bytes outside referenced spool ranges are not model payloads and are not admitted.

Tests cross this writer interface using both actual temporary Files and bounded
seek/read adapters: byte-for-byte borrowed/stream parity, all blob kinds, empty
and duplicate ranges, ordering, exact size limit, overflow/truncation, bad digest,
same-length mutation during emission and of an unselected duplicate, source and
destination failures, short reads/writes and bounded largest source read request.
Model metadata/legacy lineage, dense asset staging, full migration replay and
physical resource measurement remain separate required work.

### Tile-wise V2 payload staging (proposed implementation seam)

The actual near-lossless lm_head would require about3.8GB for decoded trits
alone. Whole-model migration therefore needs
`import_salt_v2_tensor_to_spool(reader, name, layout, limits, spool)` in the same
legacy importer, returning verified canonical blob metadata and tile counts,
not an owned coefficient/scale master. Share the existing header/count preflight,
scale representability proof, source decoder and sealed row cursors with the
owned adapter. Reuse the canonical codec's ledger and pack_into; retain only a
bounded partial packing word across source tile/run/pruned-row boundaries.
Plane-major coefficient and exact FP16 scale streams occupy checked disjoint
spool ranges and use bounded per-plane buffers. Both File and Cursor are real
seek/read/write adapters. No schema, profile, geometry or quantization changes.

Separate caps admit source bytes, logical trits/scales, complete encoded payload
and importer working buffers (counts/row index/plane states/fixed decode/packing/
hash scratch); reader/caller/source/page-cache/allocator slack/full RSS remain
explicitly outside that logical cap. Reject metadata/representability and caps
before changing destination bytes. Require append-at-end on caller-owned pending
spools; reject overflow and never overwrite existing staged blobs. Failed source
verification, codec or destination I/O may leave an unpublished partial tail,
but never return a successful blob. Finish every plane/count/scale ledger exactly,
then re-read each segment, compare its digest to the emitted canonical stream
and hash those exact bytes in complete payload order with bounded scratch. The model caller still
must verify the whole legacy source unchanged once before publication, preserve
dense assets/original dimensions/legacy IDs/Imported lineage, and reopen/re-verify
all payload bits and runtime parity. No atomic concurrent-writer guarantee,
automatic sync, publication or full campaign migration is implied.

Compare all actual source codecs/groups and representable aligned/ragged/count/
scale cases against the existing owned importer plus encode_payload byte-for-byte.
Exercise partial packing words crossing ragged rows and absent higher-plane
regions. Legacy V2 requires1–3 planes per tile, so keep its zero-count refusal;
do not invent a zero-plane source fixture. Canonical .trit all-pruned coverage
remains separate. Exercise
short caps, source mutation/faults, source drop, destination short writes/seek/
read/WriteZero failures and preservation of an existing spool prefix. Bound
importer allocations independently of retained decoded coefficient/scale counts;
large model execution and physical memory measurement remain separate gates.

### Bounded metadata serialization and canonical-envelope checks

Large PerTile inventories must not create one generic CBOR Value per count or
clone the count vectors merely to serialize already sorted metadata. Keep the
Rust schema's derived serializer as the only model vocabulary. For metadata
that passes the existing sorted structural validator, serialize borrowed data
into the capped encoded output, then reorder map entries in place using checked
byte spans and the existing canonical primitive-key ordering. Retain only map
entry spans, not decoded array elements or an encoded shadow of each value.
Unsorted input normalization keeps its existing compatibility behavior; unusual
tagged/compound-key generic envelopes keep the existing reference path rather
than silently changing their accepted byte set or ordering. No wire/schema,
public limits or qualification contract changes are implied.

Canonical-envelope validation of the ordinary derived metadata must walk the
borrowed bytes with checked shortest heads, lengths, UTF-8, simple values,
depth, strict map ordering/duplicate refusal and exact terminal consumption.
Do not build a complete Value tree merely to validate a package writer's
already encoded metadata. Differentially compare both valid and invalid inputs
with the unchanged reference parser/canonicalizer, including unusual keys and
tags exercising the fallback. Prove full typed model bytes and package IDs are
unchanged for sorted and unsorted inventories, every existing model variant and
variable/all-pruned arrays. Measure encoder and envelope-check allocations
separately from the caller's retained counts, output capacity and full-process
RSS. Typed manifest decoding, semantic/prefix validation, source/caller memory,
shards and full-model publication/reopen/runtime parity remain separate work.

For typed manifest decoding, use the same canonical-envelope validation first,
then deserialize directly into the Rust-owned ModelManifest rather than a
generic Value tree. Keep structural validation and exact re-encoding comparison
to reject unknown/duplicate fields, aliases (including omitted optional fields),
unsorted inventories, tags, wrong versions and unsupported laws. Do not add a
second decoder/model vocabulary or change public limits. Compare accepted
decoded models and refused hostile variants against the previous reference
Value-based decoder; check actual complete package identities and frozen
semantic vectors. Allocation evidence must include the returned owned metadata
and temporary re-encoding while excluding preexisting input/caller vectors;
report cumulative requests separately from peak/live/full RSS. The generic
envelope fallback for unusual tagged/compound keys remains separately allocated,
and typed payload/semantic-prefix/model runtime admission remains open.

### Borrowed additive payload validation and semantic streaming

Add AdditivePayload::new(layout, planes, bytes), a format-owned borrowed view
over canonical raw payloads and externally bound Uniform/PerTile metadata. Share
one checked plane/scale payload plan with the owned decoder: Uniform retains its
existing geometry; PerTile uses the core's allocation-free PerTilePlan. Use the
existing codec ledger and decoders, not a new geometry/index/bit parser. Retain
only small per-plane ranges and fixed-size codec-word-aligned decode scratch;
never an owned coefficient/scale master merely to validate or hash a tensor.
Keep existing layout, count, exact length, code/padding, finite/nonnegative/
exact stored precision and tied-scale constraints. Error positions remain
relative to the complete plane, not a temporary chunk. All-pruned compact
payloads remain empty; S34 alignment and unknown transport/law refusal remain.

The view returns exact borrowed scale bytes and visits canonical plane-major
trits in bounded chunks after complete payload validation. Owned conversion is
explicit, fallibly reserves decoded storage and reuses the same plan/codecs.
Counts and input bytes stay borrowed; caller/input/capacity/page-cache/full RSS
are not covered by this view's temporary allocation behavior. It validates
payload structure, not BlobId/PackageId/ModelId/provenance or native capability.

Typed model validation/semantic hashing should use this view rather than a
decoded tensor master. Canonical semantic metadata stays derived from the Rust
schema; avoid generic Value-per-count staging while preserving its existing
frame bytes/domain and standalone size behavior. Hash logical trit chunks and
the exact stored scale bytes in the unchanged order. Prove equality with the
owned semantic digest for every admitted law/basis/codec/group, ragged and
variable/all-pruned payloads, and preserve all frozen tensor/model identities.
Compare typed failures (including invalid data after the first scratch chunk)
against the owned decoder. Measure actual full-model validation with generated
large raw payloads separately from retained metadata/input. Bounded logical
prefix checking, aggregate resource admission, seek/mmap/shards, full four-profile
migration/reopening/runtime parity and empirical release gates remain required.

### Bounded logical prefix comparison

Add AdditivePayload::is_logical_prefix_of(parent), comparing already validated
borrowed payloads under the existing core logical-prefix contract. Preserve
layout/actual-plane checks, present child tile inclusion, exact logical trits and
exact stored scale bits across Uniform/PerTile, codecs and all-pruned payloads.
The model caller retains its existing capacity/codec/allocation normalization
and imported lineage rules. Never infer a direct fit from an imported prefix.

Expose an allocation-free core UniformPlan/UniformTiles using the same checked
geometry and row cursor as AdditiveView, rather than synthesizing uniform count
vectors or adding format-owned index arithmetic. Keep existing constructor
error ordering by sharing coefficient and scale preflights separately. Compact
traversal uses PerTilePlan/build and its sealed ActiveTiles offsets. Prefix
comparison may fallibly allocate compact row spans (rows times present planes),
but counts/encoded coefficients/scales stay borrowed. Two fixed word-aligned
codec windows compare retained logical ranges; raw exact scale bits preserve
the existing lossless widened equality. No coefficient/scale master or dense
weights are needed. This is not aggregate resource admission or full RSS.

Compare results against the decoded core prefix oracle, including every
admitted law/basis/group/codec, variable/all-pruned counts, ragged and packing
word/chunk boundaries, extra parent tiles, missing retained tiles, changed
retained coefficients/scales and untouched unretained parent content. Exercise
actual imported-prefix model packages and malformed/refused payload behavior.
Measure large uniform and compact prefix reads independently of preexisting
input/metadata, with an explicit row-index allowance for compact layouts.
Frozen identities, backend/quality/reproduction and full migration gates remain.

Test actual strict seek-backed readers for all source codecs/groups, aligned and
ragged widths including `[2,257]`, varying counts, same/different scale partitions,
all admitted retained plane counts, rank flattening, exact trit/scale bits and
canonical D2/B3 roundtrips. A ragged case that is representable must pass; a count
or scale crossing that is not must return a typed refusal without mutation or
publication. Include corrupted/same-length-mutated streams, metadata, counts,
short limits, source-drop ownership and callback rollback. Then inventory both
durable campaigns for these actual preconditions and execute full model migration
and runtime parity. Unsupported known artifacts remain P6 blockers requiring an
explicit accepted geometry/transform amendment, not quiet exclusion or retirement.

1. Core index/view tests first: malformed counts, overflow and short storage;
   `[0,1,2,3]` variation, all-zero, ragged widths, G32/G128 and every admitted law.
   Compare all-equal counts to the unchanged uniform reference bit-for-bit;
   exercise actual matmul, gather and all three admitted basis variants. Run
   `cargo test -p tritium-core` and bare-metal no_std checks.
2. Owned tensor/codec support through the same view/index. Check exact precision,
   invalid scales/codes/padding, exact physical ledger/limits, canonical roundtrip
   and bounded/fallible allocations. Preserve every uniform fixture byte.
3. Typed model read/write, semantic hashing and imported-prefix checks. Exercise
   actual complete packages, malformed/corrupt counts/payloads, all-pruned models
   and wrong prefix/provenance; no manual manifest identity or generated edits.
4. Audit every direct plane-major consumer, especially CPU packed storage and
   native upload/capability paths. Run frozen vectors through real backend
   adapters. Until a native path supports the allocation, report explicit
   Emulated or unavailable, with correct admission and native-only rejection;
   never route compact data into a uniform kernel. Physical hardware gates are
   separate from check-only/emulated/vector results.
5. Extend the existing legacy import seam using actual readers. First prove
   geometry/scale partition representability; preserve mapped trits and scale
   bits and reject unsupported cases before publication. Re-open/re-verify .trit,
   verify original container/model IDs, retain dense assets/legacy IDs, and label
   levels Imported/ImportedPrefixOf. Test real row/tile/package fixtures, then
   separately qualify both durable campaigns. No campaign restart is implicit.
6. Resolve the flattened-ragged case and all other rejected legacy features
   through an explicit representability proof or accepted schema/law amendment,
   including migration/rollback/conformance. An aligned importer is useful but
   **does not close P6**. No old reader is removed until every required fixture
   and known artifact migrates with its original meaning.
7. Exact commit-tree canonical/hosted checks, normative generated projections,
   independent profile/vector review and owner acceptance before freeze. Existing
   CUDA/NN performance and all empirical release gates stay binding.

## Implementation checkpoint (2026-10-11, not profile acceptance)

Core candidate `34a9e692d7ba4cf60c82c6dfe735270b56ce721c` implements the
checked caller-owned row index, compact `AdditiveView`, allocation-aware plane
slices and actual reference matmul/gather. Mutually exclusive internal allocation
storage avoids duplicating uniform and compact geometry. Uniform scalar order
remains unchanged, including one Tensor/Free partial across tile boundaries.

The source/hash/content-guarded candidate suite passed 517 tests (six ignored,
35 targets), strict scoped lint, CUDA/wgpu all-feature check-only lint, all three
bare-metal foundation configurations, strict core docs and schema drift. The
commit passed ordinary precommit hooks. Its separate exact commit-tree canonical
and workspace verifier subsequently passed 2,032 tests (79 ignored, 275 targets),
including actual workflow tools and Windows cfg checks. The first publication
controller failed before pushing because systemd cleared its terminal
InvocationID property; the successful verifier was preserved. A recovery
controller checks terminal journal invocation custody, exit/log and exact clean
source, then performs ordinary hooked publication. Check its actual result;
this authored record is not publication evidence or empirical clearance.

Owned candidate `3a7c3cdff10f2a570f4f470724fefecaa4630e34` adds allocation-free
PerTilePlan preflight and fallibly allocated immutable OwnedPerTileIndex through
the same validator/builder. AdditiveTensor now retains compact counts/indexes,
copies views and encodes/decodes canonical compact planes using existing codecs.
Packing writes into the reserved output without per-plane temporary buffers;
compact decode reuses one reserved scratch plane. Uniform bytes and stored
precision remain unchanged. Its guarded suite passed 527 tests (six ignored,
36 targets), strict scoped/optional-feature lint, three bare-metal configurations,
strict docs and schema drift; normal precommit passed. Separate exact verification
and publication are queued after the core publisher is terminal, not assumed done.

At owned commit `3a7c3cd`, native adapters remain unavailable for compact
allocation; reference direct upload also rejects it until adapter admission.
That owned commit retains an
explicit model-digest rejection until the following model candidate is admitted;
it must not hash compact counts as Uniform.

Model candidate `2f9345918de060e3700a00a88f7b36eacd024766` passed ordinary
precommit hooks. Its seven-path source snapshot has SHA-256
`27bf9ac3ef930131c26633734298d4a12ebc68b9c4f1e3f82aa4d33d2f0d7562`.
It adds actual typed compact package decoding, count-bound semantic metadata and
the shared logical prefix comparator described above. A preliminary actual
package-regression run passed 38 tests (22 existing manifest, six compact model,
ten compact payload). This predates the final cross-codec fixture and guarded
suite; it is not an exact committed-tree result. Three fixed ordinary/tied-ragged/
all-pruned compact digests agree with the separate Python cbor2 preimage calculator,
alongside all four existing Uniform/dense/model vectors. Candidate hash agreement
does not establish owner acceptance or profile freeze. The broader guarded
software job `tritium-per-tile-model-scoped1-20261011.service`, invocation
`d0da54973096403c81f5cc812594e7a1`, subsequently terminated 0 with actual journal
invocation custody and both source guards: 534 tests, six ignored, 37 targets,
strict scoped/optional-feature check-only lint, three bare-metal configurations,
strict docs, schema drift and seven Python vectors. Its exact committed-tree
verifier/publisher is `tritium-per-tile-model-queue1-20261011.service`, invocation
`d2107fd4a3af47ebb0f244058eb5770b`; initial scoped custody passed, and it waits for
the previous storage publisher before advancing the separate verifier checkout.
This queue is not a passed exact gate or publication result. Backend vectors,
NN upload admission, both campaign migrations and flattened-ragged
representability remain required.

The original owned-storage verifier subsequently terminated 124 at its
1,200-second full workspace deadline; the model queue stopped 1 at that
prerequisite, without advancing the verifier or publishing. The workspace
compile consumed 19m21s, and the exact last Stage-7 test separately passed in
8.12s using its already-built binary. This supports deadline exhaustion but does
not prove a source bug fixed or the incomplete full suite passed. The failures
remain immutable evidence. Recovery `tritium-per-tile-owned-exact2-20261011`,
invocation `914ccdacf43142758b4927bcbf73026b`, retries unchanged source, commands
and deadlines. Replacement model queue `tritium-per-tile-model-queue2-20261011`,
invocation `ee8765f130894e3c947afcae902a5242`, waits for successful actual recovery
publication with the same source/journal/exact-test/remote guards. Both require
fresh terminal inspection; neither launch is a pass or publication claim.

Subsequent actual inspection confirms owned `exact2` terminal success (exit0,
systemd inactive/MainPID0/ExecMainStatus0/Resultsuccess, matching journal start
and terminal resource invocation). Its exact checks passed and ordinary hooked
publication of `3a7c3cd` was verified. The model queue advanced to its separate
exact verification; that still requires its own actual terminal/publication
inspection, not the owned job's result.

Packed execution candidate implements the interface above: one shared sealed
core cursor plus allocation-aware packed CPU kernels, without decoded/dense
weight residency. Initial core/CPU probes passed ten/seven tests. The stronger
shared candidate corpus has 624 cases in each of one/four-thread pools, 40 rows
and three batches (120 outputs), using bit-exact core matmul/gather/basis results,
all admitted laws/groups, valid D2/B3/S34, mixed/pruned/all-zero/ragged data,
owned lifetime and exact budget/error-before-mutation checks. A fixed ragged
fixture checks 213 D2 or 174 B3 data bytes **plus** count/row-span/plane-offset
buffer lengths; it is not full RSS. Strict scoped lint passes after documenting
intentional inline geometry in an already-boxed device handle (avoids a second
infallible allocation). Frozen Uniform vectors remain unchanged. Source snapshot
tar SHA-256 is `a40e1862283a27d5b7247804986cc1081cb868e9d67066b2425e663099ad208d`.
Guarded broader job `tritium-per-tile-packed-scoped1-20261011`, invocation
`93f7b562b9804fb7a3770b0acae8a7ff`, terminated 101 at strict testkit docs after
tests/lint/no_std passed. Existing documentation had unresolved/private links;
only their text/targets are repaired, not frozen vectors/version/assertions.
The original failed source/logs remain. Replacement `scoped2`, invocation
`32d3448a79a44441bd7727f8a169f804`, reruns all commands/limits against ten-path
snapshot SHA-256 `230b05756ee87d1df72aaa4279d6d2db94b3da7270cf01e3960c905f96574bb3`.
Actual rerun terminal inspection subsequently confirms exit0, systemd/journal
invocation custody and both source guards: 537 tests (six ignored, 37 targets),
strict scoped/check-only optional lint, three bare-metal configurations, strict
core/testkit docs, schema drift and seven Python identity vectors. Code commit
`5b18f98a0af17160623056e0d222575612f19a43` passed ordinary precommit, matches the
ten guarded paths and leaves the owned writer clean. Its separate exact verifier/
publisher is queued behind the model verifier; this is not its result. Exact
commit verification/publication, reference/accelerator compact adapters, NN
loader, capacity/full-runtime memory and all independent profile/physical/
migration/release requirements remain. Durable records are under
`~/Projects/Tritium/archive/verification/per-tile-packed-wip-20261011/`.

The model queue2 subsequently terminated 124 at its unchanged 1,200-second
workspace deadline; packed queue1 terminated 1 at that prerequisite. The model
log compiled the workspace in 7m21s and ended in
`admitted_qwen_execution_binds_campaign_packages_backend_tokens_and_outputs`.
The already-built exact test binary separately executed that one test and passed
in 67.38s (66 filtered); this rejects a deterministic hang in that probe, not
proves the full suite passed or a source bug fixed. An earlier cargo probe spent
its 180s compiling before test execution and provides no passing test result.
Original controllers/logs remain. New `tritium-per-tile-model-exact3-20261011`,
invocation `cc78012b5cf148128118cc1ff0170cc8`, retries the unchanged committed
source, commands and deadlines from clean verifier commit `2f934591`. Its actual
terminal/publication result is required; launch is not a gate pass.

Production-reference candidate rehomes semantic ownership/arithmetic admission
from the testkit adapter to runtime, retaining only legacy unit-block TQ
conformance in testkit. New production tests passed five cases: registered
compact ownership and fixed batched outputs, exact count/index bytes, pruning,
pre-mutation errors, logged/shared budget and emission rollback, dense/foreign
handles and explicit legacy rejection. Eight additive-reference tests passed,
including 624 compact cases through each production/compatibility adapter; a
further unchanged 180-case Uniform replay is included in the broader job.
The first wasm check really failed at unsupported linkme registration; the
explicit portable registry amendment above addresses that actual path. Candidate
source snapshot SHA-256 is
`103d2f04963634be06d5def7f087f40c420af5301d12ba5588831c507b63cc1e`.
Guarded `tritium-reference-backend-scoped1-20261011`, invocation
`6fec3c51bf05467eb51d1f7473c3d080`, runs broader tests/lint, unchanged bare-metal
checks, both full wasm library checks, strict docs, projections and seven identity
vectors. Actual terminal inspection remains required. No wasm runtime is
available in the inspected command path; these wasm checks are compile-only,
not browser/MCU or independent profile/physical/release qualification.
Archive: `~/Projects/Tritium/archive/verification/reference-backend-wip-20261011/`.

Fresh terminal inspection confirms reference scoped1 exit0, systemd inactive/
MainPID0/ExecMainStatus0/Resultsuccess, matching journal invocation start and
terminal resource messages, both source guards and the saved log checksum. It
passed 561 tests (six ignored, 41 targets), strict five-package and optional
CUDA/wgpu check-only lint, three actual bare-metal configurations, both full
wasm library compilation targets, strict docs, schema drift and seven identity
vectors. Normal precommit produced
`9b2fcbd6f4e2263fe6ebff1c4323c4186fcc3196`, matching all twelve guarded source
paths; the owned writer was clean. Separate exact-commit verifier/publisher
`tritium-reference-backend-queue1-20261011`, invocation
`5bfc32f7ddf9438b852f8b19fa40e282`, waits for actual packed queue2 publication
before advancing the separate verifier. Packed queue2 invocation is
`a6b5e568a1bd44c5a6fa50280f30618d`, waiting for model exact3. These launches are
not publication evidence. Wasm passes remain compile-only; no physical browser,
no_std MCU runtime, independent compact profile or public-release clearance.

Fresh model exact3 inspection subsequently confirms terminal exit0 and ordinary
hooked publication of `2f9345918de060e3700a00a88f7b36eacd024766`, with the current
remote feature ref independently read back at that exact revision. Packed queue2
advanced to its own exact verification; reference queue1 still waits behind it.
This does not transfer model verification to those newer candidates.

Compact source-loader candidate shares the existing format decoder with NN and
the dense test oracle, replacing the actual Uniform-only upload match. The real
pre-change test failed at `Backend("unsupported model tensor payload")`; the
one-package load passed after implementation. Actual tokenizer-enabled integration
then passed seven tests (42 filtered): 288 compact small-model profiles and 24
ragged multi-tile models through CPU/reference with bit-exact shared logits,
unchanged dense-oracle tolerance, source-drop ownership, exact payload budgets,
actual text generation, malformed rehashed payload/count rejection and partial
load/asset/vocab/unregistered-evidence failures without model success. One earlier
test-author assertion expected a late unregistered upload; source inspection
confirmed existing earlier preflight, and the corrected assertion requires zero
uploads without changing production behavior. Original failed logs remain.
Six-path source tar SHA-256:
`328e3c97a7f98ef26eb2f2e0ef72b04711a29aead3f4ea70877919890aa014ac`.
Guarded broader job `tritium-compact-source-scoped1-20261011`, invocation
`22c3d22be129498ebac1ab4a1fc3251c`, is confirmed live, not terminal/pass/committed
or published. Durable record:
`~/Projects/Tritium/archive/verification/compact-source-loading-wip-20261011/`.
Source checks and synthetic execution do not clear actual ADR0044 D14 physical
CUDA decode/per-kernel gates, Qwen27B quality, both campaign migrations, full
memory admission, profile freeze or release activation.

The compact source scoped job subsequently terminated0/MainPID0/Resultsuccess,
with saved journal start/terminal resource custody for its exact invocation and
both source guards. It completed 973 passing tests, 55 explicit ignores and 131
targets across the default six-package and explicit tokenizer phases, strict
scoped/optional-feature check-only lint, three bare-metal compile configurations,
strict docs, schema drift and seven Python vectors. Log SHA-256:
`b3bd2bdbdcaf7ffaed0a665d26b6cc152ca43e26a94369ec991f2bbdf639cd8f`.
Ordinary precommit produced
`e138d8523bfb811e0bcbca45af1ceee9457b1ed4`, matching all six guarded source paths
and leaving the owned writer clean. Exact-commit verifier/publisher
`tritium-compact-source-queue1-20261011` waits for actual reference publication;
its launch is not exact-gate success or publication. Required BitNet-2B4T decode
fixture was absent from the inspected default cache and `/mnt/4tb/models` GGUF
inventory; no physical D14 performance gate is claimed. Proposed profile,
full-memory, native accelerator, migration and whole-release gates remain open.

The compact legacy-row candidate now passes seven focused tests, including 736
actual dense/progressive and positive-uniform joint reader imports, exact trit/
FP16 scale bits, pruned rows, canonical roundtrips and one-byte-short limits.
The first expanded test incorrectly assumed TSLJ could carry zero planes and
failed with Code(UnsupportedPlanes(0)); its failed log is retained. The revised
test explicitly asserts the old zero/mixed refusals and retains variable/pruned
coverage through the formats that represent it. No legacy wire contract changed.
Three-path source tar SHA256:
`7b94e951d3bdfd3ac953b654c5d8253311fbeafec3fa4e8db317fa3b87f9e79e`.
Guarded broader invocation `9f567fc9cb1842a3ba93ee3d0e203b05` failed101 after
595 tests and strict lint, at an unchanged spec comment's unresolved cross-crate
CUDA rustdoc link. The narrow strict-doc command reproduced101 and passed after
changing that link to code text; no dependency, trait semantics or warning policy
changed. Failed source/log/exit/journal remains. Four-path corrected tar SHA256:
`015a636e7c8c24baad0cd4adb07d8ebd19a2430ca327ab11139685427661eb13`.
Full rerun `302049d32b4c4801a62b3a49dc9853fc` is now actually terminal0 with
systemd/journal invocation custody and both source guards: 595 tests, six explicit
ignores/47 targets, strict scoped/optional-feature check-only lint, all three
bare-metal compile configurations, strict docs, schema drift and seven Python
vectors. Log SHA256:
`4573ccfb44387a6ab64a61200339782bfcb645fbe2e2b673f8ec783e81780070`.
Ordinary precommit produced `fbfbd742c8b2c73f06a72404e8aec71973f273bd`, matching
all four source paths and leaving the owned writer clean. Its separate exact
verifier/publisher waits behind actual compact-source publication; launch is not
an exact-pass/publication claim. Flattened-V2/campaign migration, independent
profile acceptance and whole-release gates remain required. Durable custody:
`~/Projects/Tritium/archive/verification/compact-legacy-import-wip-20261011/`.
Packed queue2 is now actually terminal success and its ordinary hooked
publication of `5b18f98a0af17160623056e0d222575612f19a43` was verified by fresh
remote readback. Reference and compact-source exact jobs are still live; those
newer candidates require their own terminal inspection and do not inherit it.

Flattened-V2 candidate `285ef3b2f59b3f72ae095dcde95de5d2019a1766` now implements
the bounded strict-reader adapter above, returning the same AdditiveTensor.
The source count proof and bounded per-plane scale frontier precede fallible
output allocation; verified fill reuses codec scratch and monotonic sealed row
cursors. A shared internal owned-index constructor transfers the already-built
index without allocating it again; the existing public compact constructor uses
that same seam and retains its original validation. Source None/target Identity,
explicit PerTile Group/Free/F16 G32/G128 raw D2/B3 remain the supported scope.
Missing SignedRht block bindings and nonrepresentable counts/scales refuse; no
source law, geometry, absent plane, scale bit or legacy identity is invented.

Eight actual strict seek-reader tests pass, including 1,512 primary source
codec/group/shape/profile/target-group/target-codec cases, ragged `[2,257]`, exact
trit/FP16 scale bits and D2/B3 roundtrips, source-drop ownership, exact and
one-byte-short bounds, rank checks, count/scale crossing refusals even for all-zero
weights, short reads, fill-pass I/O and valid same-length mutations with no tensor
returned. Header/metadata/count/scale/trit mutations fail closed. Mutating an
unselected tensor correctly leaves selected output staged but fails terminal
whole-package verification: model callers must verify_unchanged once after their
final reads before publication, preserving dense assets/old IDs/Imported lineage.
Original red/compile/lint feedback remains in the durable archive.

Guarded scoped invocation `be68b216677e442aa89ef8d63588cffd` is actually terminal0,
inactive/MainPID0/ExecMainStatus0/Resultsuccess, with saved manager start/terminal
resource custody and both source guards: 603 tests, six explicit ignores/48
targets, strict seven-package and optional CUDA/wgpu check-only lint, three
bare-metal compile configurations, strict five-package docs, schema drift and
seven Python vectors. Five-path source tar SHA256:
`7d6feb96df36c216c757e88271743383a852780fea0c107139e857a0a01bc455`.
Log SHA256: `982b07601844388b422e97e1b2ce21fa634e9bae4f4b7faf3b136b643f827444`.
Ordinary precommit produced the exact candidate; source hashes still match and
the owned writer is clean. Separate exact verifier/publisher queue1, invocation
`c5cc5759366042a2a296a90ffbecd4db`, passed scoped custody and is live waiting behind
row queue2. Its launch is not exact success or publication. Durable record:
`~/Projects/Tritium/archive/verification/flattened-v2-import-wip-20261011/`.

Fresh reference queue1 inspection confirms actual terminal0/normal hooked
publication of `9b2fcbd6f4e2263fe6ebff1c4323c4186fcc3196`, independently read back
from the remote. Its historical manager start is no longer available; terminal
resource/log/source/publication evidence survives, but old start custody remains
UNKNOWN. Original source queue1 failed1 before advancing its verifier because it
required that missing start; original row queue1 then failed1 at that prerequisite.
Those failed controllers/logs/exits remain immutable. This is an orchestration
custody failure, not an observed numerical/model failure or a passed missing gate.

Fresh source queue2 `40ce0d44263f4f6d9ef767207cc3de3e` recovers from the observed
clean published parent and runs every unchanged exact command/deadline/ordinary
push hook. Fresh row queue2 `adf135505c384419a76f0d8391c2f8b3` waits for it; the
V2 queue then waits for row2. New controllers persist actual manager starts
immediately and combine them with freshly captured terminal resource records,
checking invocation, terminal state/exit, scoped logs, source/tar/parent/clean
checkout, exact software checks and remote publication identity. No public,
frozen numerical, performance or empirical gate is skipped/weakened. All three
remain live, not terminal/exact-pass/published, at this checkpoint. Full migration
of both durable campaigns, known unsupported features, profile/vector acceptance,
capacity/RSS/device admission and all P0–P7/ADR0033 release gates remain required.

Fresh bounded artifact inventory locates both populated provisional bundle
variants under `/mnt/2tb/tritium-release-evidence/qwen36-provisional/`, not the
older now-empty recovery bundle paths. Each has compact/near-lossless .tsalt2,
preserved safetensors and all declared HF assets with matching file sizes. Small
manifests still declare complete_model=false and official_payload_authenticated=false;
they share a
declared campaign/completion ID but have different selected package IDs. Two
package variants alone do not prove two independent completed master campaigns.
No physical package digest, full tensor inventory, scale/count representability
or runtime parity was established by this metadata-only observation. The saved
fresh operational probe of `/mnt/4tb/tritium-qwen36-campaign-20260813` still reports
stalled, 0/506 published masters, no seal and one dead 447,083,070-byte partial.
Detailed locations, observed sizes, small manifest checksums, saved status and
the required strict-reader/full-migration next gate are recorded in the V2
archive's `campaign-inventory-20261011.md`. No old artifacts/caches were deleted,
weights copied or campaign restarted. Physical/package/provenance claims remain
unverified until their actual canonical checks run.

Read-only inventory example candidate now passes four focused tests and strict
format all-target lint. It reuses actual strict D2/B3/legal S34 source reading,
records None or unresolved SignedRht without inferring a block, and emits no
success JSON for wrong/invalid IDs, malformed unselected data/truncation or
same-length source mutation. Original compile feedback and the invalid S34
test-author fixture remain in the archive; codec constraints were not weakened.
One-path source tar SHA256:
`1bca7e965cc1095a8f1e746752991ab5a6b78e76902c1c525828d279b0468e85`.
Broader guarded invocation `2237582e014b431a823a01144374eb0e` is live, not yet
committed/exact-pass/published or actual four-profile source-integrity evidence.
Durable record: `~/Projects/Tritium/archive/verification/salt-v2-input-inventory-wip-20261011/`.
Whole-model conversion still needs bounded source/spool handling: current
write_trit_package_to streams output but retains all borrowed source blobs.
No complete decoded model should be collected as a substitute for out-of-core
migration; full memory and source/identity/lineage/runtime gates stay binding.

Source queue2 subsequently terminated0 with actual saved start/fresh terminal
resource invocation custody, log/exit/source guards and exact software checks
(2,119 passes, 79 explicit ignores/279 targets). Ordinary hooked publication of
`e138d8523bfb811e0bcbca45af1ceee9457b1ed4` was independently read back from the
remote. Row2 advanced to its own exact checks; V2 still waits. No newer candidate
inherits the source result. Original failed queues and missing historical
reference start remain recorded; all independent/empirical release gates remain.

Inventory scoped1 subsequently terminated0 with actual saved start/fresh
terminal resource custody, log/exit and both source guards: 417 passes, five
declared ignores/24 targets, strict format all-target lint/docs, fmt, projections,
seven Python vectors and actual example build. Log SHA256:
`6867375fbf6c1340da73575366a0f7bffb920e434c80e796122d000bbcdc43c7`.
Ordinary precommit produced `1f3a44336cb488a566b8e3512d6c868c89631bdc`, matching
the guarded path and leaving the owned writer clean. Exact publisher invocation
`d1851604952f45c0802322538d9ed0db` waits behind actual V2 publication; launch is
not an exact gate or push result. No production decoder, wire or profile changed.
Read-only four-profile model input controller `4a8121047b4c4e7a82cdf6cef107adaa`
is live in optimized-build preparation, with source/scoped custody checked.
It freezes a committed binary/hash before actual model reads, then checks all
four expected legacy package IDs through strict construction and final source
verification, retaining per-case diagnostic output/log/exit. Its nice10/idle-I/O,
two-CPU/6-GiB service bounds are not runtime-memory or performance qualification.
Actual full-input integrity results, representability, migration/parity and
every independent/empirical release gate remain pending; no fitting restarted.

The exact inventory release build subsequently finished on clean `1f3a4433`.
Its frozen binary/revision/lock checksum custody is captured; the live writer is
no longer needed for model reads. Both supplied small-manifest checksum checks
passed and actual model1 is live reading the first b3-r2-r3 compact profile.
No profile has a terminal strict-input result yet; this is not package PASS.
Fresh row queue2 inspection confirms terminal0/inactive/MainPID0/ExecMainStatus0/
Resultsuccess, saved start plus fresh resource invocation custody, exit0 and
exact software/publication markers. Ordinary hooked publication of
`fbfbd742c8b2c73f06a72404e8aec71973f273bd` was independently read back from the
remote. Original queue1 remains failed. V2/inventory publishers remain live and
must prove their own results; empirical/profile/campaign gates remain separate.

First actual full profile inventory (b3-r2-r3 compact) subsequently terminated0;
its expected legacy package ID and saved JSON checksum matched. Strict source
construction plus final verify_unchanged reports 506 rank-two B3 tensors, G128
throughout, transform None on all tensors, all innermost dimensions divisible
by256 and 27,318,026,240 logical coefficients. Thus this profile has no observed
missing-RHT/ragged-row obstacle; actual migration, every output trit/scale bit,
package/model identity/Imported lineage and runtime parity still must be proved.
The real-input job advanced to the near-lossless profile; the remaining three
inputs and whole-job terminal custody remain pending. Diagnostic source-reading
timings are not inference/performance or official model qualification.

The actual four-input controller subsequently terminated0: inactive/MainPID0,
ExecMainStatus0/Resultsuccess and model1.exit0, saved Start plus fresh terminal
resource journal both bound to `4a8121047b4c4e7a82cdf6cef107adaa`. All four JSON
checksums, frozen binary and small-manifest checksums passed. Each actual profile
contains 506 rank-two B3/G128/None tensors, zero unaligned columns and
27,318,026,240 coefficients. Summed present tile-planes are respectively
136,693,780 / 212,915,951 / 151,279,585 / 258,422,443. Their supplied expected
legacy package IDs all matched consumed bytes. The journal reports 15min50.457s
wall, 6min48.894s CPU, 6G cgroup memory peak and 6.5M swap peak; this includes the
release build and file-cache charging, not a measured decode RSS/latency result.
This prerequisite now has actual results for all four populated inputs, not just
metadata. No whole-model migration, official source authentication, model quality,
runtime parity, profile admission or public release qualification is claimed.

The strict inventory tool `1f3a44336cb488a566b8e3512d6c868c89631bdc` and its
V2 importer parent `285ef3b2f59b3f72ae095dcde95de5d2019a1766` subsequently
completed their separate exact-commit checks and ordinary hooked pushes. Both
publisher invocations have terminal0, saved Start/fresh terminal custody and
log checksums; fresh remote readback reached1f3a4433. This establishes software
publication, not all P6 migration or empirical qualification.

Bounded canonical spool writer candidate
`e61d8d4e27862dd8cdd9746e41c35d9d10493c2e` implements the proposed seam above.
Borrowed/Vec/spooled adapters share one planner/emitter; exact source digests,
duplicate byte comparison, emission hashes and terminal verification of all
ranges precede successful sealing. Two fixed64KiB source buffers replace
model-sized source payload retention; no new schema/wire/profile is introduced.
Actual source File/Cursor/short-I/O tests and source/destination fault/mutation
checks passed, including a non-emitted alias and mutation after payload emission.
Typed compact model fixtures preserve file bytes, package/model/semantic IDs,
Imported lineage, actual trits and exact scale bits across admitted laws,
G32/G128, D2/B3, ragged and all-pruned counts. A separate heap-allocation test
uses generated1/16MiB inputs and hash sink, bounded to256KiB cumulative heap with
less than4KiB growth; this is not complete process RSS/model qualification.

Scoped1 terminated101 on a strict Clippy collapsible-if in the new test sink;
failed source/log/custody are retained. The corrected source's unchanged scoped2
checks terminated0, invocation `731f58a5361c46ceb1978b81f2c9a67e`, with427PASS,
five declared ignores/26 targets, strict format lint/docs, fmt/diff, schema
drift/seven Python vectors and both source guards. The ordinary precommit left
the writer clean at e61d8d4e. Exact verifier/publisher queue1 invocation
`ff11b9387ccf4b159a5e8a64516b1295` is launched, not an exact-pass/publication
claim. Durable controls/source/test records:
`~/Projects/Tritium/archive/verification/canonical-spool-writer-wip-20261011/`.
Actual whole-model staging/reopen/all-bit verification, dense assets/legacy ID
and lineage preservation, resource admission, runtime parity, independent
profile/vector/quality/performance/reproduction gates and owner acceptance
remain binding. No model refit, large spool, old artifact deletion or public
model activation occurred.

Canonical spool writer e61d8d4e subsequently completed its separate exact
canonical/workspace/tokenizer/both-wasm/strict-docs/projection/vector checks and
normal hooked push, with terminal0/custody/log checksum and fresh remote readback.
No whole-model or empirical qualification is inferred from software publication.

Tile-wise V2 staging candidate
`5a0e6673ff536b264dbb583ca78cd2062415ff94` implements the next proposed seam.
Owned and spool adapters share header/count admission and scale proof; spool
encoding uses the existing source decoder, sealed row cursors, codec ledger/
pack_into and codec word constants. No decoded coefficient/scale master is
allocated. Bounded per-plane coefficient/FP16-scale streams preserve canonical
order across variable/absent higher-plane/ragged runs. Actual re-read segments
must match emitted stream digests before the returned blob digest is assembled.
Conservative working/source/trit/scale/complete-payload limits and append-only
pending destination admission precede writes; failures return no success blob.
Reader/caller/capacity/source/page-cache/full RSS remain separate admission.

The1,512 real codec/group/geometry cases now compare staged byte/count/BlobId
parity against the existing owned import/encoder. Actual File staging flushes
both streams on a16Mi-coefficient source and re-verifies every trit/scale bit.
The separate allocation test observes no individual heap request above256KiB
during import of1/16Mi three-plane sources; this is not aggregate/process RSS.
Source mutation/read faults, spool short reads/writes/seek/read/write/WriteZero/
corruption, exact conservative caps and one-byte-short refusal passed. A complete
small typed package pipeline preserves dense bytes, assets, verified legacy
PackageId/Imported lineage and decoded source bits after source drop; its tiny
assets are structural, not runnable Qwen/model qualification.

Focused2/3 failures were authored fixtures: wrong presence-map length, then a
zero-plane tile rejected by the unchanged legacy constructor. Legacy V2 requires
positive counts; its refusal remains and the normative test scope above is
corrected. Canonical .trit's all-pruned tests remain separate. No gate/profile
was weakened to admit the invalid fixture.
Scoped1 invocation `521277ae5916497da1d1ddd97b9cbc63` terminated0 with435PASS,
five declared ignores/27 targets, strict format lint/docs, fmt/diff, schema
drift/seven Python vectors and both guarded source checks. Ordinary precommit
left the owned writer clean at5a0e6673. Separate exact verifier/publisher queue1
invocation `8c4da7382eee41eea20b32fb7a30d2bf` subsequently terminated0: canonical
gate, workspace, tokenizer, both wasm targets, strict five-package docs,
projections/seven vectors, guarded source, normal hooked push and fresh remote
readback passed. Actual Start/resource/exit/log custody is retained. This is
software publication, not whole-model or empirical qualification.
Durable source/controllers/evidence:
`~/Projects/Tritium/archive/verification/v2-tile-spool-import-wip-20261011/`.
Next full-model migration still needs bounded metadata construction, original
dimensions/all legacy IDs/dense asset preservation, source-terminal/no-clobber
commit, scalable payload reopening/all-bit/runtime parity and all P6/empirical/
owner gates. Typed metadata decode/semantic hashing and owned payload reopen
are not made full-memory-admitted by the output spool.
No large model write, fitting restart, model activation or old user artifact
deletion occurred; completed owned scratch/branches were cleaned up only after
their publication leases ended.

Borrowed metadata candidate `2c336503dddacb3f5cede46050dbee3601f7e5de` implements
the proposed encoder/envelope optimization. Already sorted manifests pass the
unchanged structural validator, borrow the schema's derived serializer, cap
encoded bytes and order checked map entry spans in place. Primitive-key,
untagged envelope validation uses borrowed shortest-head/length/UTF-8/depth/
order checks and exact consumption. Unsorted inventories and unusual tagged/
compound-key envelopes retain the reference paths and accepted byte behavior.
No schema, wire, public ceiling, profile admission or model identity changes.

Actual allocation regression baseline FAIL:1,743,063 requested heap bytes for
16,991 encoded metadata bytes/16,384 tile counts. Corrected implementation:
66,512 requests for that fixture,4,195,280 for1,049,187 encoded bytes/1,048,576
counts. Streaming package envelope requests3,094 bytes for both. These are
cumulative Rust allocator requests with counts prepared before tracking, not
peak/live/process RSS, caller capacity or performance. Differential tests retain
the unchanged reference codec,512 arbitrary+512 structured cases, boundary/
alias/depth/tag fallbacks and exact/short private output-cap cases. Typed byte/
package-ID parity covers all existing codecs/bases/admitted laws, dense
precisions, variable/all-pruned maps, ancestry/shards/legacy identities and
unsorted compatibility. An authored Bf16 Group/Free fixture failed the unchanged
UnsupportedLaw gate; corrected the fixture to admitted additive precisions and
dense Bf16, with no law admission/gate weakening.

Scoped1 invocation `46788e04f15d4ae6b011eef2375bc8a8` terminated0:441PASS/five
declared ignores/28 targets, strict format lint/docs, fmt/diff, schema drift/
seven vectors, frozen-source checks and Start/resource/exit/log custody.
Ordinary precommit left the owned writer clean at2c336503. Separate exact
verifier/publisher invocation `b708e51bf645418cbb0d1bb262e95767` subsequently
terminated0 with exact committed software gates, normal hooked publication and
fresh remote readback of2c336503 confirmed on2026-10-12. Start/resource/exit and
publication log custody were rechecked. Durable evidence/controllers/source:
`~/Projects/Tritium/archive/verification/borrowed-manifest-wip-20261011/`.
At this checkpoint typed decoder/semantic metadata hashing still built Value
trees; sorted encoder improvement is not full model memory admission. Original dimensions/legacy IDs,
dense/assets, atomic source-terminal publication, all four real-profile
migrations/reopen/all-bit/runtime parity and full public-release scope remain.

Direct typed metadata candidate `1defba7fc20acac85fc5f96c06ee253070788cb8`
implements the next optimization through the unchanged decode_model_manifest
interface. Validate the canonical envelope, directly deserialize via Ciborium
into the derived Rust schema, then structural validation and exact canonical
re-encoding comparison. Ordinary typed counts no longer create a generic Value
per integer. No new schema/parser/model vocabulary, wire/identity/limits/profile
admission change. Returned metadata still owns its inventories and temporary
re-encoding is retained; generic tagged/compound-key envelope fallback and
semantic metadata/payload validation remain separately allocated/admitted.

Actual same-fixture prior decoder allocation baseline failed:1,228,829 heap
request bytes for16,384 counts/16,991 encoded bytes. Direct typed decoder:
83,365 requests for that fixture and5,244,325 for1,048,576 counts/1,049,187
encoded bytes. Returned model metadata exactly matches the source fixture.
These include returned metadata and re-encoding, exclude prepared input/caller
vectors, and measure cumulative Rust allocator requests, not peak/live/RSS or
performance. Differential public decoder checks compare the prior Value workflow
for valid codec/law/basis/precision/ancestry/shard/legacy variants and hostile
omitted/wrong/unknown/duplicate/tagged/float/reversed/truncated/trailing metadata,
plus512 mutated-byte property cases. Existing complete-model and semantic-vector
checks remain; structural tiny model fixtures are not runnable Qwen evidence.

Scoped1 invocation `353f947bdd6f40e49b2aabe8c8ade3c6` terminated0:443PASS/five
declared ignores/28 targets, strict format lint/docs, fmt/diff, schema drift/
seven vectors, frozen-source checks and Start/resource/exit/log custody. Initial
commit command expired124 at the staged archive under an accidentally short
outer40-second deadline; no commit. After confirming terminal/missing own
archive process and unchanged source, retry with300-second deadline passed
ordinary staged diff/fmt and committed1defba7f. No hook bypass/gate weakening.
Separate exact verifier/publisher invocation
`c0b2138f85b4476ba14ad29027fca791` subsequently FAILED124 at the unchanged
1,200-second workspace deadline. A15m11s cold build consumed most of it, and
the last salt unit test was still running; no exact-pass/publication claim.
Durable controls/source/evidence:
`~/Projects/Tritium/archive/verification/direct-manifest-decode-wip-20261011/`.
Need bounded semantic metadata/payload/index/prefix validation and actual source/
caller/aggregate memory admission, original dimensions/legacy IDs/dense assets,
terminal-source atomic publication, all four real-profile migrations/reopen/
all-bit/runtime parity and the whole public-release scope. No heavy fitting,
large model output, user artifact cleanup or public model activation occurred.

Borrowed additive payload candidate
`a3029b8e1ede6141dfd9fff4425942e2b428d66e` (2026-10-12)
implements AdditivePayload and the model validation/hash path above. Existing
owned decoders share its plan/codecs; semantic metadata retains derived Rust
schema and old standalone size behavior without a Value per count. Initial
focused run FAILED an existing entropy refusal variant; restored the original
UnsupportedFeature("entropy model payloads") behavior. Subsequent focused run
PASS:3 new payload tests/928 all-profile complete-model cases,25 typed model,
1 allocation and9 compact model tests. A separate test-only prior Value-preimage
oracle proves exact semantic digests; full-plane reference decoders check error
offsets beyond the first640-trit scratch chunk. Existing frozen vectors remain.

Generated three-plane uniform B3 fixtures with1,048,576 and16,777,216 coefficients
PER PLANE both requested712 heap bytes for borrowed validation and12,185 for
the actual complete typed reader. All-pruned16,384/1,048,576-count model reads
requested173,041/10,494,961 heap bytes. These are cumulative Rust allocator
requests, not peak/live/RSS/performance. Preexisting counts/source/package and
generation are outside tracking; returned metadata/re-encoding/hash staging
are included. Tiny {} assets are structural, not executable Qwen evidence.
source1.tar.gz SHA25646573ea12afc0e7f237cf7b738e3bd1dc5039d6f03567a227ede6b6a44eaa00a,
eight guarded paths. Scoped invocation4595252fb62143d4a30b6c65024cf38f terminated0:
446PASS/five declared ignores/29 all-target runners, strict format Clippy/docs,
fmt/diff, schema drift/seven vectors, before/after source checks and actual
Start/resource/exit/log custody. Normal precommit staged diff/fmt PASS produced
a3029b8e with a clean owned writer. Exact verifier/publisher invocation
0b065b007d8342fda9455b0962898bcc subsequently FAILED1, refusing the preceding
c0b2138f85b4476ba14ad29027fca791 failure before advancing the verifier or running
this candidate's exact gates; no exact/publication PASS. Durable record:
`~/Projects/Tritium/archive/verification/borrowed-additive-payload-wip-20261011/`.
At that candidate, logical prefix checks still decoded both masters. Aggregate admission, seek/
mmap/shards, original dimensions/legacy identities/dense/assets, terminal-source
atomic publication, all four actual-profile migrations/reopen/all-bit/runtime
parity and all empirical/owner/public-release gates remain required. No heavy
fit, model activation, large model write or old cache deletion occurred.

Bounded prefix candidate `362b1f3591f4b655b4567a5e5d573fac8008da83` (2026-10-12)
implements the proposed
UniformPlan/UniformTiles and AdditivePayload::is_logical_prefix_of seams above.
Core and format share uniform preflight/row traversal without synthesized count
vectors; compact traversal borrows counts and uses sealed PerTilePlan row spans.
Two640-trit codec windows and exact raw scales replace decoded child/parent
masters. The model caller preserves existing layout/capacity normalization,
imported lineage and refusal contracts. No schema/wire/identity/admission change.

Focused PASS:11 core geometry tests,2 new prefix tests/2,496 actual complete
imported-prefix model cases,25 model,9 compact model,3 borrowed payload and
1 allocation test. Decoded core oracle parity covers admitted laws/bases/groups/
codecs, cross-allocation sparse/pruned/ragged/chunk cases. Changed retained bits
fail; unretained parent coefficients/scales are irrelevant. Compile iteration
FAILED unresolved existing public aliases and unmapped AdditiveError; corrected
without gate changes. Tiny {} assets remain structural, not runnable Qwen.

Complete prefix reader requests19,940 cumulative heap bytes for both4096x256 and
65536x256 uniform child/parent fixtures. In the larger shape, uniform/compact,
compact/uniform and compact/compact requests are3,818,724/1,721,572/5,522,404,
including explicit3,145,728/1,048,576/4,194,304-byte row indexes. Parent has three
planes, child one. These exclude prepared source/package/metadata/generation,
include returned metadata/hash/windows/indexes and are cumulative successful
Rust allocator requests, not peak/live/full RSS or performance. Compact index
memory remains rows times present planes; no aggregate admission is implied.

source1.tar.gz SHA256535ab5ca5b7fe80bb59ed69f1496aef9bb385e0bd8075b44d7bea4011a878315,
nine paths. Scoped c55752e1ffb64d608cc881a86470b49c terminated0:476PASS/five
declared ignores/33 runners, strict core/format lint/docs, fmt/diff, actual
thumbv7em-none-eabihf no_std compile check, schema drift/seven vectors and source/
Start/resource/exit/log custody. Compile check is not physical MCU clearance.
Normal staged-tree diff/fmt and commit PASS left the owned writer clean at
362b1f35. Exact verifier/publisher9478bc8120844eb8aaa34b8646eb0828 subsequently
FAILED1 behind failed predecessor0b065b007d8342fda9455b0962898bcc, without
advancing the verifier. Exact committed verification/publication has not passed.
Fresh manager state confirms all three jobs terminal/MainPID0; the verifier
remains clean1defba7f, not leased by these jobs. Standalone unchanged manifest
test reproduction timed out30 seconds too. Its360 preserved records total only
5,343,232 payload bytes; repeated durable publication, not model-sized payloads,
is implicated. Host full I/O stalls were55% during a syscall probe. No timeout,
production durability rule, qualification or release gate is changed here.
Durable record:
`~/Projects/Tritium/archive/verification/bounded-prefix-wip-20261012/`.
Source/caller/aggregate memory admission, seek/mmap/shards, full model metadata/
dense/assets/source-terminal atomic no-clobber publication, all four actual
profile migrations/reopen/all-bit/runtime parity, unified execution/fitting/
frontend/serving, native capability and all empirical/owner release gates remain.

Manifest codec recovery `70ed41f7bbe9019f121f2b3024afcf6ac8c53306` retains all360
actual preserved descriptors and506 additive slots, with cfg(test)-only,
explicitly synthetic receipt IDs. It separates serialization from360 durable
opaque-payload puts; production publication/syncs and real store/workspace
resume/reopen tests are unchanged. Exact re-encoding, missing/reordered source
binding and checksum refusal are tested. The prior prebuilt test timed out30s;
the corrected one passed0.01s with strace proving no fsync/fdatasync calls.
This is test isolation, not a fix or qualification of shared host I/O.

Scoped39bcd0b0309343fdaf165440fccfec7d actually terminated0, with saved Start/
fresh terminal resource join, source guards and log checksum:
9c0cda150a322acb5b9412f52a9a1bbb9f4046a31f2d57726808969f933219f0.
Salt all-target138PASS/three retained-model/receipt ignores; separate codec
probe1PASS; strict salt lint/docs/fmt PASS. Normal commit hooks passed, writer
clean. Combined16-path delta from actually published2c336503 is frozen in
`~/Projects/Tritium/archive/verification/manifest-codec-fixture-wip-20261012/`,
combined1.tar.gz SHA256b1c9e7b91ea0700a3e75ff1fba2b2672465da6c9aee2f11619da9c98ac377bc9.
Separate exact verifier/publisher7c3cfce58c5249abb85ee610d0ec8cd1 is confirmed
live on the existing verifier, after observing the original jobs terminal.
Explicit --no-run workspace build provisioning is not a test pass; the full
original workspace gate and1,200s deadline then run unchanged, alongside all
other gates and normal hooked push/fresh remote readback. Exact/publication
result remains pending. Three own dead synthetic fixture directories were
cleaned; no old August caches, real campaigns or provisional weights deleted.
Complete ADR0033/P0-P7 and empirical/independent/owner release scope remains.

Seek-backed package candidate `15f0a20cfde241ed3a0e0421e7577d60013ba9b7` implements
the proposed retained reader seam above. Both borrowed and seek adapters share
one envelope/metadata/range/dedup/overlap/alignment/padding validator. File and
Cursor ownership remain explicit; a Cursor<Vec> can retain its prepared caller
buffer, while the File reader creates no complete source/payload shadow. Source
and encoded metadata caps precede body scans/allocations. Blob visits accept
only admitted directory indices and rehash bounded chunks; source/visitor
errors are distinct, and full verify is required for terminal caller custody.
Wire, identities, borrowed-reader limits/error order, profiles and gates unchanged.

Focused8 tests PASS; the first fault test failed because a deliberately wrong
seek length correctly hit its exact source cap before the anticipated I/O check.
Adjusted the fault fixture cap to reach the intended wrong-position case, not
the implementation. Preliminary strict lint failed two unnecessary closures;
corrected ok_or without gate/semantic changes, retaining its original source.
Actual File open+visit+full terminal verify requested1,885 cumulative Rust heap
bytes at both1MiB/16MiB payloads (sources1,048,953/16,777,593 bytes). Prepared
source/payload/writer/File setup excluded; metadata/validator heap included;
fixed stack scratch is not heap. Not peak/live/full RSS/page cache/performance,
parsed metadata or aggregate runtime memory qualification. No typed model load.

Corrected six-path source2.tar.gz SHA256
8199c78173564926f3938fd9f5ed4bbfc711a33497e0977e3fd1b60958e0cc7e.
Scoped38ec4ae7ef8d4ddfbfaab09d5650d87b actually terminated0, saved Start/fresh
resource join TRUE, source guards and actual log checksum:
c111dc88a6c5ebe7cd1ec180e53f56e0e4ca7779a33470f079166094daef7eec.
456PASS/five existing ignores/32 runners; strict format lint/docs/fmt/diff,
schema drift and seven cross-language candidate vectors. Borrowed/seek refusal
parity covers1,815 malformed/truncated/mutated packages; canonical spool writer
output now reopens/visits/terminal-verifies through the retained reader too.
Normal staged diff/fmt/commit passed, owned writer clean. Separate exact/publisher
24e4e73bb49f431abb6d99a653ff3131 is actually live, queued behind the actual
7c3cfce58c5249abb85ee610d0ec8cd1 predecessor; leased verifier remains unchanged.
No exact or software publication result is assumed. Durable source/controllers:
`~/Projects/Tritium/archive/verification/seek-package-reader-wip-20261012/`.
Typed seek/mmap/shard model decoding, complete source/caller/aggregate physical
memory admission, original metadata/dense/assets/legacy identities, atomic
source-terminal publication, all four real-profile migrations/reopen/all-bit/
runtime parity and whole ADR0033/P0-P7/independent/owner scope still remain.

Durable source/evidence/controller records:
`~/Projects/Tritium/archive/verification/per-tile-core-wip-20261011/` and
`~/Projects/Tritium/archive/verification/per-tile-owned-wip-20261011/` and
`~/Projects/Tritium/archive/verification/per-tile-model-wip-20261011/`.
The previous published source `8ed89edd` now has all five hosted workflows green;
the published core `34a9e692` also has all five green as rechecked on 2026-10-11.
Those results do not cover the newer owned/model candidates. Status remains
PROPOSED.

### Checkpoint 2026-10-12 — exact bundle publication and directory allocation

The exact combined70ed41f7 software/publisher invocation
7c3cfce58c5249abb85ee610d0ec8cd1 is now actually terminal: inactive/MainPID0,
ExecMainStatus0/Resultsuccess and exit0. Saved Start and fresh resource journals
join the same invocation. Every unchanged canonical/workspace/tokenizer/wasm/
documentation/bare-metal/schema/vector command completed, then ordinary hooked
push and independent remote readback both confirmed70ed41f7. Actual full log
SHA2567963fdb03c609d7a6c6064642e46ce1ebc8e78d6eef01893d5a7d63de1128095.
The log records2163 passing test executions/79 declared ignores across286
runners, including repeated tests and zero-test doc runners; this is not2163
distinct tests or physical/model/release qualification. Original failed
invocations stay recorded above; this separately executed recovery clears
their combined software publication, not their original FAILED status.

Seek-reader exact/publisher24e4e73bb49f431abb6d99a653ff3131 has now actually
fast-forwarded its clean verifier checkout to15f0a20c and is running the exact
checks. It is no longer waiting on70ed41f7; no terminal PASS is assumed.

The proposed directory fast path has an implemented candidate on15f0a20c.
It reuses borrowed canonical CBOR head/range primitives, reserves retained
inventory once, copies retained names once and removes the successful ordinary
decode's generic Value/re-encoding temporaries. The original codec remains the
compatibility/diagnostic oracle; no complete adversarial metadata-memory
admission is claimed. Focused four tests actually PASS, including6099 mutated/
truncated directories, all ten admitted dtypes plus additive/assets, canonical
integer widths/Unicode, shared-ID distinct kinds and oversized inventory error
precedence. Initial duplicate-kind fixture failed and was corrected to a
shared exact range with duplicates removed, not relaxed production ordering.

The prepared4096-entry public borrowed-reader allocator probe initially
FAILED101 at4,735,512 cumulative heap bytes (direct tool observation, not an
independently frozen baseline log); candidate observes442,904 and passes its
512KiB bound. Existing actual-file open/visit/terminal verify observes681
heap bytes at both1MiB/16MiB payloads. Prepared source construction excluded;
not live/peak RSS, page cache, runtime or throughput. Source four-path snapshot
SHA256826ada8c4cf82d5e760dfa0098b009474d425927f96eb5dcd1b34fc3e366f41e.
Scoped invocation3828230272e34b9f87e94bc0b65d24f0 is now actually terminal0:
inactive/MainPID0/ExecMainStatus0/Resultsuccess/exit0; saved Start and fresh
resource journal join TRUE. Four source guards pass before and after. Actual
log SHA256d4146666f8580e398f374761f079a1cd7ca542301e6799555527f4c881b70f7f.
460PASS/five existing real-model ignores/32 runners; strict format Clippy/docs,
fmt/diff, schema drift and seven candidate semantic vectors PASS. Public seek
adapter plus full terminal verify observes659,998 cumulative heap requests on
the same prepared4096-entry source, including its encoded metadata buffers.
Both adapters keep their asserted512KiB/1MiB ordinary-directory bounds.
Normal staged diff/fmt/commit produced8f4b8702278d2da4c7084a494f7d14c81f7bcf54;
owned writer is clean. Separately executed exact/publisher
d042bfcb48a6479ba92d4c9b217e5f76 was confirmed live at dispatch, queued behind live
24e4e73bb49f431abb6d99a653ff3131 on the isolated verifier. It validated the
scoped terminal evidence and unchanged log checksum before waiting. It must
prove exact committed software gates, ordinary hooked push and actual remote
identity before publication. Neither queued/live job is terminal software PASS.
Durable record: `~/Projects/Tritium/archive/verification/borrowed-directory-wip-20261012/`.

Next is complete typed seek model binding through the shared payload validator,
not a second format/model decoder or full retained source Vec. Source/caller/
aggregate admission, all real-profile migrations and complete full-release
scope below remain open. Old Aug12 caches/campaigns/models were not deleted;
cleanup confirmation is absent. No profile acceptance or public activation.

### Latest terminal checkpoint 2026-10-12 — disk guard refusal

Exact seek-reader publisher24e4e73bb49f431abb6d99a653ff3131 now actually
FAILED1: failed/MainPID0/ExecMainStatus1/Resultexit-code/exit1, saved Start and
fresh resource join TRUE. Canonical prepush and explicit workspace no-run build
completed; the following disk guard observed90% reported usage and refused
before workspace test execution. Actual log SHA256
47a6a8d50ddc21837547e94f59b0d062218bcdf80da63cd9343346bf4a1c53cb.
No exact software PASS or publication marker occurred. Clean verifier remains
15f0a20c and all six source2 hashes recheck PASS. Fresh independent remote
readback remains70ed41f7;15f0a20c and8f4b8702 are committed, not published.

Downstreamd042bfcb48a6479ba92d4c9b217e5f76 actually FAILED1 refusing the failed
predecessor before verifier mutation. Saved Start/current exit/failure events
bind the invocation; no resource summary exists for this short-lived refusal
(Start/resource predicate FALSE, not a fabricated PASS). Log SHA256
606c648f47ede27b70522710f470e6770cf7d8aa2a82a9552e62c4672c38b26b.
Both terminal failures are preserved. Original scoped checks remain PASS but
full committed software/publication and every empirical release gate remain
separate. No restart or guard weakening. This turn's empty4KiB scratch was
removed after both jobs terminated; durable archive remains. Old Aug12 cache
deletion is still awaiting human confirmation; campaigns/models are untouched.
Cheap software work can continue; exact full publication needs fresh headroom.

### Latest typed retained-reader checkpoint 2026-10-12 — scoped candidate

Shared typed retained model validation is implemented and normally committed as
`76764e9a7ff9771644a96c871e778a8632c1fff4`, fourteen frozen source/test paths,
owned writer clean. The existing borrowed reader and new retained reader use
one binding/digest/prefix validator and checked payload range plan. Actual File,
Cursor, short-read/fault and mutation sources cover admission/visit/terminal
failure, pathname replacement, original visitor errors and source caps.
3,828 malformed-package cases and2,496 prefix oracle/profile pairs pass through
actual borrowed and retained interfaces. No full payload/master Vec retained.

Guarded scoped invocation`0a97f821037a467b8e9d73ada515d5d3` actually terminal0:
inactive/dead/MainPID0/ExecMainStatus0/Resultsuccess/exit0. Exact saved Start/done
and fresh resource events join TRUE. All fourteen source guards pass before,
after and on the committed tree. 469PASS/five existing artifact-backed ignores/
34runners; format tests, strict Clippy/docs, fmt/diff, schema drift and seven
candidate semantic vectors PASS. Source tar SHA256
`d14fb76057f33b43d9519dd2065792792c24cbc3d5f872e2d450ca79f9a6528b`;
actual log SHA256
`001f3b7c9f3ed199853144f21afe6b0eb2a6e025e8c4edee0f6eb6b4237f051c`.
Prepared actual-file synthetic dense1MiB/16MiB payloads observe151,971/151,957
cumulative heap requests through typed open/inventory/visit/terminal verify.
No payload-proportional heap growth in this probe; not stack/page cache/RSS,
physical/model runtime or complete aggregate memory admission.

Initial fixture-cap mismatch and strict lint failures are retained alongside
corrected passing checks; no production cap/gate relaxation. Durable record:
`~/Projects/Tritium/archive/verification/typed-seek-model-wip-20261012/`.
Existing full publisher disk failures remain FAILED; no restart/full workspace
build or code publication. Actual release-branch remote remains`70ed41f7`.
Old Aug12 cache deletion remains unconfirmed; no campaigns/models deleted.
Only already-warm bounded format checks estimated<1GiB writes were executed at
90% disk usage. Public code push requires fresh headroom and exact software
verification. Typed ordinary admission does not admit shards/entropy/joined
profiles, freeze the candidate profile, migrate/execute Qwen or clear quality.

Next: bounded real migration/output reopening and caller/source custody,
no-clobber publication and runtime loading through the shared reader, followed
by all four actual profile/identity/trit/scale/runtime proofs and legacy
retirement. The full ten-part release remainder is preserved in the durable
record; independent empirical clearance and human activation are still owed.

### Latest typed model spool checkpoint 2026-10-12 — scoped candidate

Normal commit`a999c6c0bf63b02160e8d79342272d84cbc141bb`, six frozen paths,
owned writer clean. `stage_trit_model_from_spool` composes the existing Rust
encoder, bounded canonical writer and retained typed validator. It refuses
nonempty pending streams, requires complete inventory and the emitted exact
PackageId, runs the original whole-source guard once, then terminal-verifies
the output. Original guard error type retained; no full package/master Vec.
Actual strict legacy import integration preserves compact tensor/dense/assets/
Imported lineage/legacy IDs and refuses original-source PackageChanged.

Scoped invocation`1abe0a9a10864ea8aad848236dccae13` actually terminal0:
inactive/dead/MainPID0/ExecMainStatus0/Resultsuccess/exit0; saved Start/done and
fresh resource join TRUE. Six source/hash/archive guards pass before/after and
on committed tree. 475PASS/five existing model-backed ignores/36runners;
format tests/strict Clippy/docs/fmt/diff/schema drift/seven candidate vectors
PASS. Source tar SHA256
`1ffd98398e15bd5f468cb13d2615de6ee7fd95caf8f4a755c644257f52bc2147`;
actual log SHA256
`017995f09adb269f6969b96d8d4d8fb9d913ccaf9faa1845d73a9299e4f1aa26`.
Actual File-to-File staging of prepared dense1MiB/16MiB observes162,631/162,617
cumulative successful heap requests; prepared source/manifest/File construction
excluded. Not live/peak allocator, stack/page-cache/RSS, GPU/runtime or actual
Qwen qualification. Source/destination/guard faults, short I/O, caps, output
replacement and post-guard mutation/growth/truncation return no staged success.
Caller hard-link test preserves an existing destination, but is not production
filesystem security/durability qualification or public activation.

Durable record:
`~/Projects/Tritium/archive/verification/model-spool-stage-wip-20261012/`.
Code unpublished; actual release-branch remote remains`70ed41f7`. Existing full
publisher disk failures remain FAILED, no restart or guard relaxation; only
already-warm bounded format work estimated<1GiB writes at90% disk. No old-cache,
campaign/model deletion. Full source/caller/aggregate memory and all ten release
workstreams remain, listed in the durable record.

Next production caller: reuse `DirectoryTensorSink::publish_with_writer`, which
already owns sealed log/sync/no-clobber/cleanup/warnings. Its pending File is
currently write-only; admit read access and invoke typed staging under its same
callback/commit path, with original guard/typed errors and evidence verification.
Do not create another publisher or promote ordinary structural staging to
joined-profile, Direct-fit, runtime/quality/security/physical qualification.
Actual four-profile Qwen migration and legacy retirement remain open.

### Latest typed spool publication checkpoint 2026-10-12 — scoped candidate

Normal code commit`183d248f7daa48115fa9cdce1768bdebeb1b6a73`, five frozen
paths, owned writer clean. `DirectoryTensorSink::publish_spooled_model` uses
the existing shared create-new/log/pending File/sync/no-clobber/cleanup/warning
implementation. Only this typed method receives a readable pending File;
existing writer callbacks preserve write-only access and their original errors.
It clones the pending handle into shared typed staging, preserves generic
staging/source errors separately from filesystem publication errors, and commits
only after complete inventory/exact emitted PackageId/once-only original source
guard/terminal output verification. No package/payload master Vec or second
filesystem publisher introduced.

Scoped invocation`c03da6df7974407f90e3c7e7d9df4264` actually terminal0:
inactive/dead/MainPID0/ExecMainStatus0/Resultsuccess/exit0. Saved Start/done and
fresh resource join TRUE. Five source/hash/archive guards PASS before/after and
on the committed tree. Format+quantize all-target tests916PASS/15 existing
manual/model-backed ignores/62runners; strict Clippy/docs/fmt/diff/schema drift
and seven candidate semantic vectors PASS. Actual fitted F32/F16/Bf16 engine
fixtures retain/reopen exact package IDs/bytes and replay the original sealed
log. Actual source mutation, malformed/capped spool/metadata, post-guard output
mutation and commit collision refuse success; preexisting and injected foreign
files survive owned cleanup. Ordinary and joined-stage writer tests remain.

Public File publisher + actual Engine::observe_source guard/inventory/terminal
verify observes144,613/144,618 cumulative successful requested heap bytes at
dense1MiB/16MiB. Engine-produced dense-only Imported fixture/source identity/
original sealed log are prepared outside measurement, complete prepared output
is dropped first. Caller source/manifest/inventory/log/expected IDs/File
construction excluded. Not allocator live/peak, stack/page-cache/RSS, runtime/
device/KV/throughput or actual Qwen qualification. The entire compiler/test
service's2.1GiB peak is not a publisher/model memory claim.

Source tar SHA256
`14fa0898c90cdb4118ceed3ae84d547bc64721e54848001af80874853e88965a`;
scoped log SHA256
`ea4b47431215e3f76b5f80331e47e5d3c0ce950a68a8760e48b688fa3a619a1b`.
First focused test compile FAILED101 on distinct format/schema PackageId types;
test fixed to compare exact physical digest bytes, failure retained, no domain
conflation or gate weakening. Durable record:
`~/Projects/Tritium/archive/verification/spooled-directory-publish-wip-20261012/`.

Code committed, not published; actual release-branch remote remains70ed41f7.
Existing full publisher disk failures remain FAILED; no restart/bypass/guard
relaxation. Only already-warm scoped checks estimated<2GiB writes at90% disk.
Old cache/campaign/model deletion not authorized. Next production caller is
complete model migration with original source dimensions/assets/inventory/legacy
identity/Imported provenance binding, tile-wise spool import and original strict
source terminal guard, not fabricated Direct-fit evidence. Actual four-profile
bit/runtime/full source/caller/aggregate memory proofs and legacy retirement
remain, as do all ten release workstreams in the durable record. Ordinary
publication still does not clear filesystem security/power-loss/profile/quality/
independent empirical gates or owner activation.

### Latest complete V2 model import checkpoint 2026-10-12 — scoped candidate

Normal code commit`02334e64e1c92e75fdb03217926b7b1dde07ea45`, nine frozen
paths, owned writer clean. One `import_salt_v2_model` caller joins original
strict legacy matrix inventory and observed raw dense/asset companions through
the existing tile spool importer, typed staging and common publisher. Exact
rank-two shapes/actual counts/maxima/dense precision/shape/assets/original legacy
identity preserved as Imported; no fit/prefix/inferred transform or new codec.
Rank other than two and assets-only companions remain explicit refusals under
current shape/raw-source identity profiles. Encoded caps do not admit companion
owned dense buffers, retained counts/metadata or aggregate RSS.

Rust-owned `LegacyModelImportPrepared` and generated JSON Schema record original
legacy/observed companion bindings plus exact Imported manifest, not publication
or fitting. Strict fold/replay rejects changed lineage/bindings/source identity,
unknown fields/version and ordinary conversion logs. Fresh recorder required.
Shared publisher guard revalidates companions then terminal-verifies original
legacy after all companion reads; original errors retained. No new fallible
post-commit controller step, decoded legacy master or complete package Vec.

Scoped invocation`5e0ec3a72f6a4484bbb5b4b8dc4c5cef` actually terminal0:
inactive/dead/MainPID0/ExecMainStatus0/Resultsuccess/exit0. Saved Start/done and
fresh resource join TRUE. Nine hashes/archive guards PASS before/after and
on committed tree. Schema/evidence/format/quantize all-target tests954PASS/
15 existing manual/model-backed ignores/67runners; strict Clippy/docs/fmt/diff,
thumb no_std+alloc schema, generated drift and seven candidate vectors PASS.
Seven integration tests cover36 actual File codec/precision/group combinations,
all trits/FP16 scale bits, safetensors companions, three-byte short File I/O,
metadata/assets/legacy IDs, no-clobber/log replay, caps/WriteZero/refusals,
actual companion/legacy mutations including during terminal companion read,
and independently re-sealed false recorded bindings. Tiny structural assets
do not establish runnable Qwen/architecture, quality, speed or full memory.

Source tar SHA256
`a5da6002ae3a0c6e263650ae3b000118915829dec0e950f2f2487d0009290ed5`;
scoped log SHA256
`bd97c2eaeaaffc5c24be0b8beb535878b56aa43c16860572825f8d738ba9737b`.
Early compile type mismatches and illegal S34/empty-log fixture assumptions
were corrected, failure evidence retained, no source/evidence gate weakened.
Durable record:
`~/Projects/Tritium/archive/verification/model-import-caller-wip-20261012/`.

Code committed, unpublished; actual release-branch remote remains70ed41f7.
Old full publishers remain FAILED under unchanged disk guard; only warm scoped
checks estimated<4GiB writes at90% disk. No old-cache/campaign/model deletion or
large migration/refit. Next: CLI original bundle/directory admission and shared
import/replay adapters, then full source/caller/aggregate resources and all four
real-profile bit/runtime/provenance proofs. Legacy retirement, all ten release
workstreams, independent empirical clearance and owner activation remain open.

### Latest original bundle CLI checkpoint 2026-10-12 — scoped candidate

Normal code commit `8a6dcc30765ce836782b392c4f1d3d520be984d1`, parent
`02334e64e1c92e75fdb03217926b7b1dde07ea45`, owned seek-package-reader branch.
Seven paths match frozen source3 and committed tree; normal diff/fmt/JSON hooks
PASS and owned writer clean. Normative adapter addition normally committed and
pushed as `deff79e988662b005533de39f5830ab1515be7f5`, with readback retained.
ADR/profile remain PROPOSED, not independently admitted.

Actual `migrate salt-v2-bundle` admits the pinned provisional descriptor, selected
profile physical identity/ledger/codec, complete preserved container and eight
HF assets; derives actual raw dense metadata/config architecture, retains the
exact descriptor as a ninth asset, and reuses the complete model importer and
no-clobber publisher. `migrate verify` reopens the typed File model and replays
its actual prepared log. Original model completeness/official-identity claims
stay unchanged and unverified by import. Unselected profile payload is not
read/admitted. Source caps are checked before original indexing/allocation;
guarded companion File bytes/path identity are rechecked before publication.
Only own new spool is cleaned, with refusal on replacement and explicit
post-commit cleanup warnings. Non-Unix file identity, immutable external custody,
ABA/concurrent writers, full physical memory and filesystem/security remain open.

Four actual executable integration tests cover12 original D2/B3/S34 × both
profiles × target D2/B3 combinations with exact trits/FP16 scale bits/BF16 bytes/
all assets/prepared replay,15 descriptor mismatches,11 cap refusals, preexisting
spool/destination, model/log corruption and four symlink leaves. Three new guard
tests check header-only/cached-asset mutation and substituted path preservation.
Frozen scoped1/scoped2 retained terminalFAILED101 lint errors; corrected without
gate changes. Scoped3 `tritium-bundle-cli-scoped3-20261012.service`, invocation
`2f02b2cffbdf4258921448aa855455d1`, terminal0 PASS with saved Start/done and fresh
terminal resource joinTRUE. **517 reported tests PASS,59 existing ignores,107
runners**, including four explicit existing real-model dynamic skips (not model
execution clearance). Scoped schema/NN/CLI tests+strict lint/docs, original
quantize importer suite, bare-metal no_std+alloc schema, generated drift and
seven candidate vectors PASS. Whole service peak4,944,576,512bytes and
116,516,789,000nsCPU/5min43.098s includes compilation/testing, not import RSS/perf.

Durable source archives, failures, exact controllers/commands, terminal joins,
committed tree hashes and full remaining10 workstreams:
`/home/brianklam/Projects/Tritium/archive/verification/bundle-cli-wip-20261012`.
Source3 tar SHA256 `028d6413817693a8f9c8d4e1bacd19b746b40c285a2bb930aef5ab31b9068bb5`;
scoped3 log SHA256 `e6e390c87a9627752440fa979b638d7bfb9b7f1c089102699c01dbb8100ace8c`.
Code committed, not published; actual release remote remains `70ed41f7`. SSD is
91%; full publisher disk guard unchanged. No large Qwen migration/refit,
legacy retirement, profile freeze, quality/runtime/memory/security/reproduction
clearance or public activation. Old caches/campaigns/model data untouched.
Next safe work remains complete source/shard/mmap/capacity admission and unified
Qwen architecture/loader/Runner; four real migrations/full publication resume
only when their unchanged resource and empirical gates permit them.

## Rollback and full-release scope

The candidate is add-only. Rollback removes new per-tile consumers, not old
artifacts, identities, receipts, fixtures or readers. No profile is frozen here.
Accepted P0–P7 and ADR0033's whole objective remain: differentiable Python/HF,
Qwen hybrid/MTP/loader/runner, SOTA/refinement, GPU/out-of-core/complete memory,
physical performance/backend/browser/training, serving/security, official model
quality/bytes/operator reproduction, audited zoo, packaging/ONNX/Colab/docs/
community, independent clearance and explicit human public activation.
