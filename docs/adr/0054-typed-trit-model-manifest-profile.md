# ADR 0054 — Typed `.trit` model-manifest profile

Status: **PROPOSED** (implementation candidate, 2026-10-10)

- Decider: Brian Lam; no owner acceptance is recorded here.
- Implements ADR 0044 D1/D4/D5/D7/D10/D13; does not supersede its decisions.
- Plan: `plans/0055-one-schema-one-core.md`.
- Public implementation: `tritium-schema::ModelManifest` and
  `tritium-format::trit_model`; profile remains pre-release/experimental until
  owner acceptance and the remaining identity/projection/migration gates.

## Context

The `.trit` envelope validates aligned content-addressed blobs, directory kinds,
hashes and canonical CBOR bytes. A generic canonical map or array is not a model
manifest. NN shared tensor loading now works through backend-owned handles,
but whole-model `.trit` loading needs a single typed binding between metadata,
payload interpretation, assets, quality levels and provenance.

## Proposed field profile

Rust types own the metadata; deterministic CBOR and JSON Schema are derived.
Enabling serde during schema generation makes existing layout/law/basis/transport
projections reject unknown object fields (`additionalProperties: false`), matching
the strict typed decoder. Their recognized fields, tags, law registry and numeric
payloads do not change. This stricter candidate profile is not owner-accepted yet.
Model metadata version `{major:1, minor:0}` is independent of the outer container
version. Unknown versions, tags and fields are errors. Explicit optional shard
references encode null when local; omission is not another canonical spelling.
The exact-spelling rule is enforced by the canonical CBOR decoder; generated JSON
Schema describes Rust field structure, not the semantic invariants in `validate`
or a new canonical JSON codec. A strict human JSON view remains loader/surface work.

`ModelManifest` contains `schema`, `architecture`, `assets`, `levels`, `shards`
and `legacy_ids`. Architecture is an identifier, not a declaration of executor
capability. Architecture graph/config admission is still the loader's job.

- `BlobReference { id, shard }`: stored-byte BLAKE3 blob identity; an optional
  declared sibling-file basename selects a shard. It is never a semantic tensor
  digest, evidence root or whole-package identity.
- `ManifestAsset { name, blob }`: safe basename and exact blob reference.
  `config.json` and `tokenizer.json` are required. A directory asset record must
  carry the same name; no filesystem extraction follows from this metadata.
- `Level { name, fit, tensors }`: a complete inventory, never an incremental
  patch. All levels have the same logical names and shapes; scalar precision,
  additive law/basis/plane counts and blob bytes may differ.
- `TensorMeta { name, blob, storage }`: dense raw little-endian data with shape
  and existing F16/Bf16/F32 storage vocabulary, or additive layout plus actual
  plane allocation. Dense low-bit integer/fp8/fp4 interpretation is not inferred
  from a floating-point declaration.
- `PlaneCounts::Uniform(count)` equals the layout maximum. `PerTile(counts)`
  has exactly `rows * ceil(cols/256)` row-major counts; zero is a pruned tile,
  each count is bounded by the law/layout maximum. This is representation, not
  backend or reader capability admission.
- `LevelFit::Direct { evidence }`: a nonempty, duplicate-free list of
  `{run, span, root}` evidence references. This records ancestry, not available
  or independently admitted evidence. `Imported` makes no direct-fit claim.
  `ImportedPrefixOf { level }` names a present parent level, with no cycles.
- `ModelShard { name, package }`: safe sibling basename and exact package
  identity. A reader without shard support rejects these declarations.
- `LegacyModelIdentity { id, level }`: retains an original namespaced id and
  its imported target level. Only verified migration can establish authenticity.

Named inventories are canonical sorted lists, rejecting duplicates rather than
silently collapsing map keys. Evidence references sort by run/span/root. Encoding
normalizes discovery order; decoding requires that normalized order and exact
Rust-derived CBOR spelling. Maps retain the existing canonical CBOR key ordering,
duplicate-key, no-float and depth rules. Safe basenames reject separators,
colon, dot/dot-dot and controls; logical names reject empty/control/oversized data.

## Validation and capability boundary

Schema validation checks sorted inventories, required assets, declared shard and
legacy references, geometry/overflow, plane counts, complete cross-level names/
shapes and noncyclic prefix ancestry. It does not inspect model architecture,
tokenizer contents or external evidence logs.

The first typed package reader checks **every** complete level against original
immutable directory entries. Kind, dtype and asset name must match. Dense payload
length and finiteness are checked; uniform/raw additive payloads reuse the existing
canonical codec/scale validator. Imported prefix relationships are checked against
logical trits and exact scale bits (or identical dense payloads), not asserted
merely because a parent name exists. Different plane codecs can encode the same
logical prefix; this is not a claim that stored package bytes are a byte prefix.

Single-file uniform/raw payload reading is the initial implementation. Per-tile,
sharded and entropy payload declarations remain representable, but an unavailable
reader capability is an explicit error, never success, dense substitution or
empty-model fallback. No backend combination is admitted by this ADR.

The validated view borrows source bytes and retains metadata/indexes. Additive
validation temporarily decodes one tensor, two during prefix comparisons. This
is not mmap zero-copy, streaming/out-of-core fitting or full-memory admission.

## Identity and remaining gates

### Candidate source-loading surface

The candidate implementation uses one `ModelSource::{HuggingFace,Trit}` selector,
`ModelWeights::load_admitted` and `ModelRunner::from_source_admitted`; existing HF
admitted methods delegate, not fork the model builder. These token-level helpers
do not fabricate a tokenizer. With the `tokenizer` feature, `tritium_nn::load`
returns an actual tokenizer, architecture variation data and shared runner.
Tokenizer JSON plus `tokenizer_config.json` are required for that adapter's
special-token contract; its IDs must fit the embedding vocabulary. This is
experimental standard-transformer loading, not yet the final hybrid/MTP resident
executor or receipt-view/semantic-identity surface required by ADR 0044 D10-D12.
The candidate text entrypoint bounds tokenizer JSON to 256 MiB and its config to
16 MiB, checks regular HF files and the actual bounded read, and parses package
assets directly from authenticated bytes. These input limits are not full-memory
admission or a security qualification; parsed tokenizer memory is not budgeted.
Config, exact complete tensor inventory, shape/storage and full tokenizer-ID
validation precede matrix upload. One private standard-model description drives
both metadata preflight and the existing numerical assembly; it is not a second
schema or a fake-model dry run. The prepared source retains parsed config,
selected level and already-open HF shard readers, so assembly does not reopen
config or rebuild a different inventory. The opt-in admitted HF path now rejects
extra tensors just like a selected complete typed level; the legacy dense-master
`load_hf` interface is not changed into a strict complete-inventory consumer.
HF payload finiteness remains checked during seek-read assembly. Preflight does
not freeze mutable files, establish HF content identity, scan all HF payloads,
admit aggregate capabilities/memory, or charge parsed tokenizer/source/KV/driver
memory to the tensor-payload budget.

Typed source config must match the manifest architecture, use existing config
geometry/feature detection and have complete consumed tensor coverage. Matrix
data uploads through the shared admission/evidence loader; norms/biases are dense
host vectors. Missing/wrong geometry or unexpected tensors reject the model, and
all unpublished handles/leases are released; earlier upload observations are not
a whole-model verdict. Tokenizer/shape/total-memory preflight and identity work
must not be confused with the implemented tensor-payload-only budget. Source
bytes are borrowed during package loading; decoded tensor sources are temporary.
No artifact migration, recipe freeze or public activation follows from this API.

### Candidate recorded load observation

The text entrypoint records a typed `ModelLoaded` event only after tokenizer,
weights, coverage/vocabulary and runner construction succeed. The schema-owned
`LoadedSourceIdentity` is either `Trit { package_id, model_id, level }`, taken
from the already checked reader without rereading bytes, or `HuggingFace {
reason: MissingCapability }`. The latter explicitly has no semantic identity;
neither a path nor a packed blob hash substitutes for one. The event also binds
loaded architecture, backend/physical-device labels, vocabulary and layer count.
It has no quality/release verdict or physical-memory/performance assertion.
The transitional format package-ID wrapper is copied by its exact 32 bytes into
the shared schema type; its legacy wire spelling/domain and pinned receipts are
not rewritten. This is not a semantic ModelId conversion from a PackageId.

`LoadedModel` returns an immutable `ModelLoadReceiptView` derived from the
recorded envelope (run/span/sequence/event digest and strictly typed observation).
It is a view, not an independently stored receipt or a completed-run root.
Replay folding checks event chains, the supplied log root, registered load-event
version and strict payload structure. It does not prove the artifact/producer's
truth or independent qualification merely by hashing a declaration. An invalid
payload or modified log/root fails replay. New errors are typed invalid-payload
and root-mismatch errors, not permissive fallback.
Payload error details expose only the decoder category, not untrusted contents.

Final event-recording failure rejects the load and drops its unpublished runner/
payload leases. Earlier tensor-upload observations remain in the log, without a
successful model-load observation. Existing weights-only helpers remain explicit
token-level loaders and do not fabricate this text-load observation. The view
describes the initial load, not later mutable runner state or legacy-id resolution.
This is still a proposed contract; HF identity, complete preflight/full-memory,
all surfaces/resident hybrid/MTP and independent release gates remain work.
Existing CLI `evidence verify` and `evidence view` invoke the same strict load
fold for recognized load events. Their output shape stays unchanged; generic
integrity is still not full event-registry or release qualification. A correctly
hashed but malformed recognized load payload now fails both commands.

The candidate recorder additionally exposes `check_emit<E>(span, parent, time)`:
the same nonmutating registration/version/span/parent/time/current-sequence checks
used by `emit`. It serializes no payload, reserves no sequence, establishes no
ancestry, and cannot guarantee a later emission. Actual emission rechecks context
and validates/records its payload. The text loader checks both ModelLoaded and
TensorUploaded contexts before parsing/loading a source; weights-only admitted
loading checks TensorUploaded. Missing registration or invalid current context
now rejects before backend upload rather than relying on a late recorder failure.
Evidence wire schemas, identities and frozen numerical/performance gates stay
unchanged. ADR status remains PROPOSED; this is not owner acceptance or release
qualification.

### Candidate semantic identity preimages

The following is a proposed implementation profile, not owner acceptance or a
release freeze. Rust-owned `TensorSemanticMeta` and `ModelSemanticMeta` describe
the metadata; canonical CBOR is derived through the same existing encoder.
BLAKE3 `new_derive_key(context)` supplies domain separation. Each metadata frame
is `u64-le byte length || canonical CBOR bytes`. Candidate contexts are
`tritium.trit.additive.v1`, `tritium.trit.dense.v1`, `tritium.trit.model.v1`.

Additive metadata binds rows, cols, tile, group, law, basis and actual plane
counts. Unused maximum capacity, physical codec and outer transport are excluded.
It is followed by `u64-le trit count || one byte per plane-major trit` (negative=0,
zero=1, positive=2), then `u64-le scale byte length || exact little-endian stored
scale bits` in existing canonical plane/unit order and declared precision. Tied
laws hash stored anchor scales, not widened/recomputed derived plane scales.
The initial calculator consumes validated uniform tensors; this does not add
per-tile, entropy or shard payload reading. Scale/data hashing is streaming with
bounded staging, not full tensor-preimage materialization or dense conversion.

Dense metadata binds shape and stored precision. The metadata frame is followed
by `u64-le payload byte length || exact finite raw little-endian payload`. This
preserves stored precision and signed-zero bits; it is not mathematical float
equivalence across precision changes, nor dense/additive equivalence.

Per-level model metadata binds exact architecture spelling, sorted named asset
content digests and sorted named tensor semantic digests. All declared assets
participate, including config/tokenizer/template bytes. Asset JSON is exact-byte
content, not a promise that reordered tokenizer/config text is equivalent.
The model digest hashes that metadata frame in the model domain. Level display
name, fit/evidence annotations, other levels, legacy mappings, shard locations,
stored tensor blob IDs and physical package layout are excluded. Thus identical
content under two level labels has the same ModelId; provenance remains separate
evidence and cannot be inferred from matching IDs. PackageId remains exact bytes.

The typed reader computes/cache-binds tensor digests during existing all-level
payload validation and exposes checked tensor/model identities. No hash of an
unvalidated caller manifest, claimed legacy-id resolution or identity substitution
in existing immutable receipts is introduced. Existing legacy identities remain
unchanged. Regression vectors test this candidate; owner acceptance, independent
vector verification, projections and verified migration remain release gates.
The separately executed Python preimage calculator uses its own cbor2 canonical
encoder and agrees on four fixed dense/additive/tied/model vectors. This is
candidate cross-encoder agreement, not independent human acceptance/profile
freeze or empirical release qualification.

Remaining before profile freeze: owner acceptance; normative generated CDDL/byte
layout/Python/TypeScript projections; identity vectors; physical shard/per-tile/
transport support; complete architecture/tokenizer/config loading; migration of
committed fixtures and known Qwen artifact with preserved trits/scale bits;
fuzz/resource/memory and independent review obligations. No release-quality,
performance, physical-byte or human-authorization claim follows from this draft.

## Migration and rollback

No existing format, reader, receipt or model artifact is rewritten/deleted here.
Existing generic `.trit` package APIs remain compatible; the typed reader is an
explicit stricter consumer. Experimental typed artifacts are not release inputs
until the gates above are satisfied. Rollback removes these candidate consumers/
projections; existing HF, GGUF, SALT and generic package paths remain unchanged.
If the owner changes a field or identity decision before freeze, regenerate all
projections and fixtures rather than editing generated records or receipts.
