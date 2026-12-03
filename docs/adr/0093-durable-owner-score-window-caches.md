# Durable owner score window caches

Status: **PROPOSED** implementation candidate, 2026-10-14. Extends 0092 and
0060–0062 without rewriting legacy caches, events or release obligations.

Persist one actual owner/window's immutable observations in the common `.trit`
container, using a separate typed profile rather than pretending mixed owner
uses are per-token K-FAC samples. Source/tensor interpretation, exact tokenizer
and objective bytes, logical tensor-window context and each actual invocation's
ordinal/alias paths/role/sample geometry and numerical bytes define content.
The only initial estimator is `ScalarWindowGradient`: a generic declared scalar
objective's row gradient, not model Fisher, GGN or an audited objective execution.
Multiple-window weighting/reduction, qualified probes and recorded fitting
remain separate required integration, not implicit semantics of this snapshot.

## Candidate identities and transport

Rust owns all schema, canonical metadata, scalar validation, identities and
transport. `OwnerScoreCacheContent` binds OriginalSourceId, QuantSourceTensor,
estimator, tokenizer/objective BlobIds, sorted context descriptors and ordered
invocation descriptors. Context retains original dtype/dimensions/sign-view
flags plus canonical contiguous logical-value bytes; physical strides/offsets
are excluded. Context names are unique/nonempty; input_ids is nonempty I32/I64
with u32-valued tokens. All supported floating/complex context components must
be finite and bool bytes must be 0/1, including unused context.

Invocation ordinals are strictly increasing global operator-entry ordinals,
not re-numbered per owner. Alias paths are sorted/unique; the empty root path is
allowed. Matmul inputs/adjoints are `[samples, columns]`/`[samples, rows]` f32;
ordinary gather inputs are i64 indices and adjoints `[samples, columns]` f32.
All numerical arrays use exact little-endian scalar bits and are validated by
the existing shared row collector. No dense owner-gradient matrix is stored.

Content preimage is the common canonical CBOR encoding of
`["tritium.owner-score-content.v1", OwnerScoreCacheContent]`. Cache ID is
BLAKE3 derive-key with context `tritium.owner-score.cache.v1` over that encoding.
Each BlobId is the ordinary exact-byte BLAKE3 digest. Producer/receiver limits,
paths, container alignment/offsets and PackageId are excluded from CacheId.
Binding additionally records derived payload/context byte and sample counts;
these are recomputed, not trusted assertions. Logical identity is not physical
package identity or independent source/corpus/recipe provenance.

Package manifest is `["tritium.owner-score-cache.v1", OwnerScoreCacheManifest]`
with binding and producer limits. Metadata cap is 1 MiB. Asset names are
`tokenizer`, `objective`, `context/{index}` and
`invocation/{index}/{input,adjoint}`. Require exact inventory/kinds/lengths,
canonical metadata, all common container/blob hashes and actual content identity.
Receiver source/tensor/tokenizer binding is separately checked against actual
source observation; a display name or supplied hash cannot substitute for it.

Positive limits cover logical payload/context bytes, invocation/sample/context
counts and physical package bytes before decoded payload copies. Receiving
limits can narrow admission without changing content identity. Metadata,
allocator overhead, input/decoded overlap, scalar staging, source/tapes and
process RSS remain separate. Initial owned whole-package transport is not
spooling, mmap, GPU/out-of-core or a production memory qualification.

## Integration and rollback

Reuse the common canonical `.trit`/CBOR encoder/reader/writer and numerical row
reconstruction, not a parallel Python codec/hash or another forward/fitter.
Torch capture supplies the actual immutable context, invocation metadata and
Rust-owned observations; a thin native receiver derives source interpretation
from its observed inventory. Save/reopen strictly through shared native code.
Keep the ephemeral capture interface additive, and reject owner snapshots as
old NativeModuleCalibration until the typed estimator/row-metric/recorded-fit
engine integration is implemented. Raw recipe bytes bind declarations only.

Check actual framework capture -> package -> fresh-process reopen -> identical
rows/metadata/content ID; source, tokenizer, objective, labels/masks, invocation
order/aliases/roles, every numerical buffer, malformed/extra/unknown data,
nonfinite/overflow/bounds, no-clobber publication and failed writes. Reuse the
actual previous native encoder to prove old calibration package byte stability
when sharing codec helpers. Generate schema projections and run exact gates.

This cache is a necessary durable seam, not the full calibration/fitting goal.
Remaining work includes multiple-window statistical units/normalization,
qualified probe profiles, exact additional embedding backward semantics,
immutable source/recipe custody, structured/lazy row metrics and recorded common
fitting/package replay, GPU/out-of-core/RSS, full language/MTP coverage and all
independent empirical/release gates. Rollback removes additive readers/adapters;
never relabel old evidence or weaken a frozen gate.
